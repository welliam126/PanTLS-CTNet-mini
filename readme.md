```markdown
# CT Image Classification with CT‑CLIP + ROI Aggregation

This repository provides a complete training and validation pipeline for CT image classification using a pretrained [CT‑CLIP](https://github.com/ibrahimethemhamamci/CT-CLIP) encoder and ROI‑guided feature extraction.  
The model is designed for medical imaging tasks where tumor and normal pancreas regions are manually annotated.

## Table of Contents
- [Overview](#overview)
- [Main Features](#main-features)
- [Input Requirements](#input-requirements)
- [Installation & Dependencies](#installation--dependencies)
- [Usage](#usage)
  - [Training](#training)
  - [Example](#example)
- [Outputs](#outputs)
- [Pretrained CT‑CLIP Weights](#pretrained-ct-clip-weights)
- [Citation](#citation)
- [License](#license)

## Overview

The pipeline:
1. Loads CT images (NIfTI format) and corresponding segmentation masks (1 = tumor, 2 = normal pancreas).
2. Extracts patch‑level features **only** from the labeled regions using a frozen CT‑CLIP encoder.
3. Aggregates the variable‑length region features into a fixed‑dimensional vector via **masked mean pooling**.
4. Passes the vector through a classifier head (MLP or cross‑attention) to predict one of four classes (e.g., DE, DIS, EX, ST).

The code is modular, reproducible (fixed random seed), and supports mixed precision training, early stopping, and various loss functions.

## Main Features

- **Dataset loader** (`CTClassificationDataset`)  
  Reads CT images, segmentation labels, and an Excel file mapping sample IDs to class labels.
- **ROI feature extraction**  
  Uses the segmentation mask to select only relevant patches.
- **Two classifier heads**  
  - `MeanPoolMLPClassifier`: Global average pooling + MLP.  
  - `QueryCrossAttentionClassifier`: Learnable query tokens + cross‑attention over region features.
- **Training & validation**  
  Supports mixed precision (`--amp`), early stopping, ReduceLROnPlateau, class weights, Focal Loss, and label smoothing.
- **Data split**  
  Stratified split into train / validation / test sets (ratios adjustable).
- **Reproducibility**  
  Fixed random seed and deterministic data loading order.

## Input Requirements

- **CT images**: `.nii.gz` files (intensity normalized to [0,1] internally).
- **Segmentation labels**: `.nii.gz` files with the same spatial dimensions; values:
  - `1` = tumor
  - `2` = normal pancreas
  - (other values are ignored)
- **Excel file** (`.xlsx`): at least two columns:
  - Sample ID (must match the file stem, e.g., `case_001` → `case_001.nii.gz`)
  - Class name (must be one of `DE`, `DIS`, `EX`, `ST`)
- **Pretrained CT‑CLIP encoder weights** (see [Pretrained CT‑CLIP Weights](#pretrained-ct-clip-weights)).

## Installation & Dependencies

```bash
# Clone the repository (including CT‑CLIP submodules if needed)
git clone https://github.com/yourusername/your-repo.git
cd your-repo

# Install required Python packages
pip install torch torchvision nibabel pandas scikit-learn tqdm einops openpyxl
```

Additional dependencies from the CT‑CLIP repository:
- `test_features.py` and `transformer_maskgit` module (included in the CT‑CLIP codebase).  
  Make sure they are in your `PYTHONPATH` or copy them into the project directory.

## Usage

### Training

All parameters are passed via command line. Run the training script:

```bash
python train.py \
  --label_xlsx /path/to/labels.xlsx \
  --image_dir /path/to/ct_images \
  --label_dir /path/to/segmentation_labels \
  --pretrained_path /path/to/ct_clip_weights.pt \
  --save_dir ./checkpoints \
  --head_type mlp \
  --batch_size 4 \
  --epochs 50 \
  --lr 1e-3
```

**Important hard‑coded hyperparameters** (to match CT‑CLIP’s expected input):
- `patch_size = (20, 20, 10)`
- `target_shape = (240, 480, 480)` for the encoder (depth, height, width)

If you use a different encoder, you may change these constants in the source code.

### Example

A full training command with recommended settings:

```bash
python train.py \
  --label_xlsx data/labels.xlsx \
  --image_dir data/images \
  --label_dir data/masks \
  --pretrained_path pretrained/CT_VocabFine_v2.pt \
  --save_dir results/checkpoints \
  --head_type mlp \
  --batch_size 8 \
  --epochs 100 \
  --lr 1e-3 \
  --val_ratio 0.1 \
  --test_ratio 0.2 \
  --loss_type focal \
  --class_weight auto \
  --early_stopping_patience 15 \
  --seed 42
```

## Outputs

- `best_classifier.pth`: model state dict with the best validation performance.
- Console logs: at each epoch, train/val loss, accuracy, AUC, F1 score, balanced accuracy, and confusion matrix.
- Automatic final test set evaluation using the best checkpoint after training.

## Pretrained CT‑CLIP Weights

The CT image encoder is initialized with **CT‑ViT** weights from the CT‑CLIP project:

- **GitHub repository**: [https://github.com/ibrahimethemhamamci/CT-CLIP](https://github.com/ibrahimethemhamamci/CT-CLIP)
- **Pre‑trained model files** (e.g., `CT_VocabFine_v2.pt`) can be downloaded from the HuggingFace dataset:  
  [https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/main/models](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/tree/main/models)

After downloading the weight file, point `--pretrained_path` to it.

## Citation

If you use this code or the CT‑CLIP encoder, please cite:

> Hamamci, I. E., Er, S., & Alnajfar, F. (2024). CT-CLIP: CT Image & Text Contrastive Pre-training. In *International Conference on Medical Image Computing and Computer-Assisted Intervention (MICCAI)*.

For this training pipeline, you may also cite this repository (add DOI when available).

## License

This project is released under the [MIT License](LICENSE).  
The CT‑CLIP code and weights are subject to their own license (see the original repository).

---

**Questions?** Feel free to open an issue.
```