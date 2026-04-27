"""
CT classification training script. 
Uses pretrained CT-CLIP encoder + global mean pooling + classification head.
"""

import os
import re
import glob
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.utils.class_weight import compute_class_weight
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix, balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
import nibabel as nib
from einops import repeat

from test_features import load_model
from transformer_maskgit.attention import Attention

# ---------- Label mapping (example) ----------
TYPE_TO_ID = {"DE": 0, "DIS": 1, "EX": 2, "ST": 3}
ID_TO_TYPE = {v: k for k, v in TYPE_TO_ID.items()}

# ---------- CT image loading ----------
def load_ct_image(image_path, target_shape=(480, 480, 240)):
    """Load and preprocess a CT image (no label)."""
    nii = nib.load(image_path)
    img = nii.get_fdata().astype(np.float32)
    # Normalize to [0,1]
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    # Resize to target shape (H, W, D) -> (D, H, W) for consistency
    from scipy.ndimage import zoom
    factors = (target_shape[2] / img.shape[2],   # D
               target_shape[0] / img.shape[0],   # H
               target_shape[1] / img.shape[1])   # W
    img_resized = zoom(img, factors, order=1)
    # Convert to tensor (D, H, W)
    img_tensor = torch.from_numpy(img_resized).float()
    return img_tensor

# ---------- Loss function ----------
class FocalLoss(nn.Module):
    """Multi-class Focal Loss"""
    def __init__(self, gamma=2.0, alpha=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is None:
            self.alpha = None
        elif isinstance(alpha, (list, tuple)):
            self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = float(alpha)

    def forward(self, inputs, targets):
        logpt = F.log_softmax(inputs, dim=1)
        logpt = logpt.gather(1, targets.view(-1, 1)).view(-1)
        pt = logpt.exp()
        if hasattr(self, "alpha") and isinstance(self.alpha, torch.Tensor):
            at = self.alpha.to(inputs.device).gather(0, targets)
        elif self.alpha is not None:
            at = torch.full_like(targets, self.alpha, dtype=inputs.dtype).to(inputs.device)
        else:
            at = torch.ones_like(targets, dtype=inputs.dtype).to(inputs.device)
        loss = -at * (1 - pt) ** self.gamma * logpt
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

# ---------- Classifiers ----------
class MeanPoolMLPClassifier(nn.Module):
    def __init__(self, dim=512, hidden_dim=256, num_classes=4, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        ) if hidden_dim > 0 else nn.Linear(dim, num_classes)

    def forward(self, region_features, region_mask=None):
        # region_features: (B, N, C), region_mask ignored (all tokens used)
        pooled = region_features.mean(dim=1)
        pooled = self.norm(pooled)
        return self.mlp(pooled)

class QueryCrossAttentionClassifier(nn.Module):
    def __init__(self, dim=512, num_queries=16, num_heads=8, dim_head=64, depth=2, num_classes=4, dropout=0.1):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.cross_attn_layers = nn.ModuleList([
            Attention(dim=dim, dim_context=dim, dim_head=dim_head, heads=num_heads,
                      causal=False, num_null_kv=1, dropout=dropout)
            for _ in range(depth)
        ])
        self.ff_layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(dim), nn.Linear(dim, dim*4), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(dim*4, dim), nn.Dropout(dropout)
            ) for _ in range(depth)
        ])
        self.norm_out = nn.LayerNorm(dim)
        self.pool = nn.Sequential(nn.Linear(dim*num_queries, dim), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Linear(dim, num_classes)

    def forward(self, region_features, region_mask=None):
        # region_features: (B, N, C)
        B = region_features.size(0)
        queries = repeat(self.queries, "q d -> b q d", b=B)
        # No mask needed for cross attention (all tokens valid)
        for attn, ff in zip(self.cross_attn_layers, self.ff_layers):
            attn_out = attn(queries, context=region_features) + queries
            queries = ff(attn_out) + attn_out
        queries = self.norm_out(queries)
        pooled = queries.reshape(B, -1)
        pooled = self.pool(pooled)
        return self.head(pooled)

# ---------- Dataset (no segmentation labels) ----------
def _resolve_excel_columns(df, excel_path):
    cols = [c.strip() for c in df.columns]
    df.columns = cols
    id_candidates = ["sample_id", "id", "case_id", "filename"]
    type_candidates = ["type", "label", "category"]
    id_col = next((c for c in id_candidates if c in cols), None)
    type_col = next((c for c in type_candidates if c in cols), None)
    if id_col is None or type_col is None:
        raise ValueError(f"Excel must contain sample ID column and type column: {excel_path}, found columns: {cols}")
    return id_col, type_col

def _stem_nii_basename(path):
    base = os.path.basename(path)
    if base.endswith(".nii.gz"):
        return base[:-7]
    if base.endswith(".nii"):
        return base[:-4]
    return os.path.splitext(base)[0]

def _loose_match_sid_stem(sid, stem):
    sid = str(sid).strip()
    if stem == sid or stem.startswith(sid+"_") or stem.startswith(sid+"-"):
        return True
    if sid not in stem:
        return False
    if sid.isdigit():
        return re.search(r"(^|_|-)"+re.escape(sid)+r"($|_|-)", stem) is not None
    return True

def _pick_path_for_sid(sid, paths, stem_fn):
    sid = str(sid).strip()
    if not paths:
        return None
    strict, loose = [], []
    for p in paths:
        stem = stem_fn(p)
        if stem == sid or stem.startswith(sid+"_") or stem.startswith(sid+"-"):
            strict.append(p)
        elif _loose_match_sid_stem(sid, stem):
            loose.append(p)
    pool = strict if strict else loose
    if not pool:
        return None
    return min(pool, key=lambda p: len(stem_fn(p))) if len(pool)>1 else pool[0]

class CTClassificationDataset(Dataset):
    def __init__(self, label_xlsx, image_dir, target_shape=(480,480,240)):
        self.target_shape = target_shape
        self.samples = []
        if isinstance(label_xlsx, (list, tuple)): label_list = list(label_xlsx)
        else: label_list = [label_xlsx]
        if isinstance(image_dir, (list, tuple)): image_dir_list = list(image_dir)
        else: image_dir_list = [image_dir]
        if len(label_list) != len(image_dir_list):
            raise ValueError("label_xlsx and image_dir must have the same length")
        self.n_total_images = 0
        self.n_excel_rows = 0
        for lx, img_dir in zip(label_list, image_dir_list):
            df = pd.read_excel(lx)
            id_col, type_col = _resolve_excel_columns(df, lx)
            image_files = glob.glob(os.path.join(img_dir, "**", "*.nii.gz"), recursive=True)
            self.n_total_images += len(image_files)
            self.n_excel_rows += len(df)
            for _, row in df.iterrows():
                sid = str(row[id_col]).strip()
                t = str(row[type_col]).strip().upper()
                if t not in TYPE_TO_ID: continue
                class_id = TYPE_TO_ID[t]
                stem_fn = _stem_nii_basename
                candidates = [p for p in image_files if stem_fn(p)==sid or stem_fn(p).startswith(sid+"_") or stem_fn(p).startswith(sid+"-")]
                if not candidates:
                    candidates = [p for p in image_files if _loose_match_sid_stem(sid, stem_fn(p))]
                img_path = _pick_path_for_sid(sid, candidates, stem_fn)
                if img_path is None: continue
                self.samples.append((img_path, class_id))

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        img_path, class_id = self.samples[idx]
        img_tensor = load_ct_image(img_path, target_shape=self.target_shape)
        return img_tensor, int(class_id)

# ---------- Training / validation functions ----------
def train_epoch(visual_encoder, classifier, train_loader, criterion, optimizer, scaler, device, args):
    visual_encoder.eval()
    classifier.train()
    total_loss = 0
    all_labels, all_preds, all_probs = [], [], []
    for batch in tqdm(train_loader, desc="Train"):
        img_batch, class_batch = [x.to(device) for x in batch]
        img_batch = img_batch.unsqueeze(1)  # (B,1,D,H,W)
        optimizer.zero_grad()
        with autocast(enabled=args.amp):
            with torch.no_grad():
                features = visual_encoder(img_batch, return_encoded_tokens=True)
                features = features.view(features.size(0), -1, features.size(-1))  # (B, N, C)
            # Global pooling: use all tokens (no mask)
            logits = classifier(features, region_mask=None)
            loss = criterion(logits, class_batch)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        probs = F.softmax(logits, dim=1)
        all_labels.extend(class_batch.cpu().numpy())
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_probs.extend(probs.cpu().detach().numpy())
    avg_loss = total_loss / len(train_loader)
    acc, auc, f1_w, f1_macro, bal_acc, cm = _aggregate_metrics(all_labels, all_preds, all_probs)
    return avg_loss, acc, auc, f1_w, f1_macro, bal_acc, cm

def validate(visual_encoder, classifier, val_loader, criterion, device, args, desc="Eval"):
    visual_encoder.eval()
    classifier.eval()
    total_loss = 0
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=desc):
            img_batch, class_batch = [x.to(device) for x in batch]
            img_batch = img_batch.unsqueeze(1)
            with autocast(enabled=args.amp):
                features = visual_encoder(img_batch, return_encoded_tokens=True)
                features = features.view(features.size(0), -1, features.size(-1))
                logits = classifier(features, region_mask=None)
                loss = criterion(logits, class_batch)
            total_loss += loss.item()
            probs = F.softmax(logits, dim=1)
            all_labels.extend(class_batch.cpu().numpy())
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    avg_loss = total_loss / len(val_loader)
    acc, auc, f1_w, f1_macro, bal_acc, cm = _aggregate_metrics(all_labels, all_preds, all_probs)
    return avg_loss, acc, auc, f1_w, f1_macro, bal_acc, cm

def _aggregate_metrics(all_labels, all_preds, all_probs):
    all_labels = np.asarray(all_labels)
    all_preds = np.asarray(all_preds)
    acc = accuracy_score(all_labels, all_preds)
    P = np.asarray(all_probs, dtype=np.float64)
    if P.ndim == 2 and P.shape[1] > 0:
        P = np.clip(P, 0, None)
        P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    try:
        auc = roc_auc_score(all_labels, P, multi_class="ovr")
    except Exception:
        auc = float("nan")
    f1_w = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    return acc, auc, f1_w, f1_macro, bal_acc, cm

def _stratified_train_eval_test_split(all_labels, n, eval_ratio, test_ratio, random_state):
    train_ratio = 1.0 - eval_ratio - test_ratio
    if train_ratio <= 0 or eval_ratio <= 0 or test_ratio <= 0:
        raise ValueError("Split ratios must be positive and sum to 1")
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=random_state)
    pool_idx, test_idx = next(sss1.split(np.zeros(n), all_labels))
    pool_labels = [all_labels[i] for i in pool_idx]
    eval_size_rel = eval_ratio / (1.0 - test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=eval_size_rel,
                                  random_state=int(random_state)+973733)
    rel_tr, rel_ev = next(sss2.split(np.zeros(len(pool_idx)), pool_labels))
    return pool_idx[rel_tr], pool_idx[rel_ev], test_idx

# ---------- Main training routine ----------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.device=="cuda" else "cpu")
    print(f"Using device: {device}")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # Load dataset (no label_dir)
    dataset = CTClassificationDataset(
        label_xlsx=args.label_xlsx,
        image_dir=args.image_dir,
        target_shape=(480,480,240)
    )
    print(f"Dataset size: {len(dataset)}")
    all_labels = [s[1] for s in dataset.samples]
    print(f"Label distribution: { {ID_TO_TYPE[k]:v for k,v in sorted(dict.fromkeys(all_labels).items())} }")

    # Load visual encoder (frozen)
    visual_encoder = load_model(device, args.pretrained_path,
                                use_multi_gpu=(args.device=="cuda" and torch.cuda.device_count()>1))
    for p in visual_encoder.parameters():
        p.requires_grad = False
    visual_encoder.eval()

    # Classifier
    feature_dim = args.feature_dim or 512
    if args.head_type == "mlp":
        classifier = MeanPoolMLPClassifier(
            dim=feature_dim, hidden_dim=args.mlp_hidden_dim,
            num_classes=4, dropout=args.dropout
        ).to(device)
    else:
        classifier = QueryCrossAttentionClassifier(
            dim=feature_dim, num_queries=args.num_queries, num_heads=8,
            dim_head=min(64, feature_dim//8) if feature_dim>=8 else 8,
            depth=args.classifier_depth, num_classes=4, dropout=args.dropout
        ).to(device)
    if device.type=="cuda" and torch.cuda.device_count()>1:
        classifier = nn.DataParallel(classifier)

    # Data split
    n = len(dataset)
    train_idx, val_idx, test_idx = _stratified_train_eval_test_split(
        all_labels, n, args.val_ratio, args.test_ratio, args.seed
    )
    train_set = Subset(dataset, train_idx)
    val_set   = Subset(dataset, val_idx)
    test_set  = Subset(dataset, test_idx) if len(test_idx)>0 else None
    print(f"Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx) if test_set else 0}")

    # Class weights
    train_labels_list = [all_labels[i] for i in train_idx]
    if args.class_weight == "auto":
        cw = compute_class_weight("balanced", classes=np.arange(4), y=np.array(train_labels_list))
        class_weights = torch.tensor(cw, dtype=torch.float32).to(device)
    else:
        class_weights = None

    # Loss function
    if args.loss_type == "ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    else:
        focal_alpha = class_weights.tolist() if class_weights is not None else args.focal_alpha
        criterion = FocalLoss(gamma=args.focal_gamma, alpha=focal_alpha)

    # Data loaders
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True) if test_set else None

    # Optimizer and mixed precision
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp)

    # Training loop
    best_val_monitor = 0.0
    epochs_no_improve = 0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs+1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss, train_acc, train_auc, train_f1, train_f1_macro, train_bal, _ = train_epoch(
            visual_encoder, classifier, train_loader, criterion, optimizer, scaler, device, args
        )
        val_loss, val_acc, val_auc, val_f1, val_f1_macro, val_bal, _ = validate(
            visual_encoder, classifier, val_loader, criterion, device, args, desc="Eval"
        )
        print(f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} AUC: {train_auc:.4f} F1: {train_f1:.4f}")
        print(f"Val   Loss: {val_loss:.4f} Acc: {val_acc:.4f} AUC: {val_auc:.4f} F1: {val_f1:.4f}")

        val_monitor = val_auc if np.isfinite(val_auc) else val_bal
        if val_monitor > best_val_monitor:
            best_val_monitor = val_monitor
            epochs_no_improve = 0
            ckpt = classifier.module.state_dict() if isinstance(classifier, nn.DataParallel) else classifier.state_dict()
            torch.save(ckpt, os.path.join(args.save_dir, "best_classifier.pth"))
            print(f"Saved best model (val_monitor={best_val_monitor:.4f})")
        else:
            epochs_no_improve += 1

        if args.early_stopping_patience > 0 and epochs_no_improve >= args.early_stopping_patience:
            print("Early stopping triggered")
            break

    # Final test with best model
    if test_loader:
        ckpt_path = os.path.join(args.save_dir, "best_classifier.pth")
        if os.path.exists(ckpt_path):
            raw_cls = classifier.module if isinstance(classifier, nn.DataParallel) else classifier
            raw_cls.load_state_dict(torch.load(ckpt_path, map_location=device))
            test_loss, test_acc, test_auc, test_f1, test_f1_macro, test_bal, _ = validate(
                visual_encoder, classifier, test_loader, criterion, device, args, desc="Test (best)"
            )
            print(f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f} AUC: {test_auc:.4f} F1: {test_f1:.4f}")

    print("Training completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CT classification using full CT images (no segmentation masks)")
    # Data paths
    parser.add_argument("--label_xlsx", type=str, required=True, help="Excel file with labels (sample_id, type)")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing CT images (.nii.gz)")
    parser.add_argument("--pretrained_path", type=str, required=True, help="Path to CT-CLIP pretrained weights")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Directory to save model checkpoints")
    # Model parameters
    parser.add_argument("--head_type", type=str, default="mlp", choices=["mlp","cross_attn"])
    parser.add_argument("--feature_dim", type=int, default=512, help="Feature dimension")
    parser.add_argument("--mlp_hidden_dim", type=int, default=128, help="Hidden dimension of MLP head")
    parser.add_argument("--num_queries", type=int, default=16, help="Number of query tokens for cross attention")
    parser.add_argument("--classifier_depth", type=int, default=2, help="Depth of cross attention layers")
    parser.add_argument("--dropout", type=float, default=0.2)
    # Training parameters
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation set ratio")
    parser.add_argument("--test_ratio", type=float, default=0.2, help="Test set ratio")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true", default=True)
    # Loss and regularization
    parser.add_argument("--loss_type", type=str, default="focal", choices=["ce","focal"])
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--focal_alpha", type=float, default=None)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--class_weight", type=str, default="none", choices=["none","auto"])
    # Early stopping and reproducibility
    parser.add_argument("--early_stopping_patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()
    main(args)