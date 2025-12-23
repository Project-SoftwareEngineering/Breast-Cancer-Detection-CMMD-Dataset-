# Breast Cancer Detection — Hybrid CNN + Clinical Features (In-Depth)

This repository implements an end-to-end, reproducible pipeline for patient-level breast cancer detection by fusing mammogram image representations from a strong CNN backbone with curated clinical features. The system is designed to be robust to class imbalance, prevent data leakage via patient-level splits, and report meaningful metrics with insightful visualizations.

- Source: [Breast_Cancer_Detection.py](Breast_Cancer_Detection.py)
- Outputs (auto-created): `optimized_balanced_results/`

---

## Table of Contents
- Overview
- Key Highlights
- Environment Setup (Windows-friendly)
- Dataset Preparation
- Configuration & Paths
- Methodology
  - Clinical Feature Engineering
  - DICOM Preprocessing Pipeline
  - Data Augmentation Strategy
  - Dataset Construction & Sampling
  - Patient-Level Splits & Leakage Prevention
- Model Architecture
  - Image Backbone (timm)
  - Clinical MLP
  - Fusion Head
- Loss, Optimization, and Metrics
  - Focal Loss (Imbalance-aware)
  - Optimizer, Scheduler, and Gradient Clipping
  - Balanced Accuracy and Per-Class Metrics
- Training & Evaluation Flow
- Cross-Validation Protocol
- Outputs & Visualizations
- Reproducibility & Determinism
- Practical Tips (Performance & Stability)
- Extending the Project (Backbones, Features, Inference)
- Troubleshooting & FAQ
- References & Acknowledgements

---

## Overview
This project tackles breast cancer detection by combining two complementary signals:
1) Deep image features extracted from mammography DICOMs via a pretrained CNN (default: `tf_efficientnetv2_l`).
2) Clinically relevant tabular metadata (age, laterality, abnormality descriptors, subtype, etc.).

These signals are fused in a hybrid network with separate encoders followed by a joint head. Training uses imbalance-aware techniques (Focal Loss + weighted sampling) and strong but controlled augmentations. Evaluation reports balanced accuracy and class-specific accuracies to ensure performance is not biased toward the majority class.

---

## Key Highlights
- Hybrid fusion model: CNN for images + MLP for clinical features.
- Imbalance-aware training: Focal Loss and `WeightedRandomSampler`.
- Patient-level `StratifiedKFold` to avoid leakage and ensure fair validation.
- Extensive augmentations, careful DICOM preprocessing with CLAHE.
- Robust metrics and plots saved under `optimized_balanced_results/`.

---

## Environment Setup (Windows-friendly)

Recommended: Python 3.9+ and an NVIDIA GPU with compatible CUDA drivers. CPU works but will be slower.

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows PowerShell or CMD
pip install --upgrade pip

# Choose the correct PyTorch wheel for your system:
# GPU example (CUDA 12.1); check pytorch.org for the latest index URL
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Or CPU-only (see official PyTorch instructions for your platform)
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Core libraries
pip install pandas numpy timm pydicom pillow opencv-python scikit-learn matplotlib seaborn tqdm
```

If you face dataloader multiprocessing issues on Windows, set `NUM_WORKERS=0` in the script while debugging.

---

## Dataset Preparation

The script expects a CMMD-like directory of DICOM files organized by patient ID and a CSV of clinical metadata.

Expected inputs:
- CMMD directory (DICOM mammograms) with a folder per patient: `CMMD/{ID1}/.../*.dcm`
- Clinical CSV with at least: `ID1` (patient ID) and `classification` (`Benign`/`Malignant`). Optional columns that improve performance if available: `Age`, `LeftRight`, `number`, `abnormality`, `subtype`.

Example directory layout (illustrative):

```
DATA_ROOT/
  CMMD/
    P0001/
      Study1/
        Image_1.dcm
        Image_2.dcm
      Study2/
        Image_3.dcm
    P0002/
      ...
  clinical_data.csv
```

Make sure your paths are correct and readable. The script will recursively scan patient folders for `.dcm` files.

---

## Configuration & Paths

At the top of [Breast_Cancer_Detection.py](Breast_Cancer_Detection.py), update these constants to your environment:

```python
BASE_PATH = r"C:\\data\\CMMD"          # Change to your dataset root
CMMD_DIR = os.path.join(BASE_PATH, "CMMD")
CLINICAL_DATA_PATH = r"C:\\data\\CMMD\\clinical_data.csv"
RESULTS_DIR = "optimized_balanced_results"  # Outputs are written here

IMAGE_SIZE = 384
BATCH_SIZE = 20
EPOCHS = 50
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
NUM_WORKERS = 4      # Set to 0 if you hit Windows worker issues
MODEL_NAME = 'tf_efficientnetv2_l'
K_FOLDS = 5
```

Run training:

```bash
python Breast_Cancer_Detection.py
```

---

## Methodology

### Clinical Feature Engineering
Function: `load_clinical_data()`

- Loads `clinical_data.csv` and prints dataset stats.
- Patient-level label resolution: if a patient has multiple entries with differing `classification`, the majority label is used; ties are resolved to `Malignant` to be conservative.
- Feature preparation (all operations are safe if columns are missing):
  - `Age`: impute with median.
  - `LeftRight`: `LabelEncoder` on values, unknown → `unknown` token.
  - `number`: impute with median.
  - `abnormality`: `LabelEncoder` with `unknown` fallback.
  - `subtype`: add binary `has_subtype`; map to integers: Luminal A=1, Luminal B=2, HER2-enriched=3, triple negative=4; NaN→0.
- The clinical feature matrix is standardized with `StandardScaler` fit on the training split and applied to the validation split to avoid leakage.

Why standardization? The clinical MLP benefits from inputs with zero mean and unit variance, improving optimization stability and enabling BatchNorm to be more effective.

### DICOM Preprocessing Pipeline
Function: `process_dicom_image()`

Steps:
1) Load DICOM with `pydicom.dcmread()` and access `pixel_array` as `float32`.
2) Min-max normalize to [0, 1], then scale to `[0, 255]` as `uint8`.
3) Apply CLAHE with OpenCV (`clipLimit=3.0`, `tileGridSize=(8,8)`) to enhance contrast and local details common in mammograms.
4) Convert to RGB PIL image and resize to `IMAGE_SIZE` with LANCZOS.

If any DICOM fails to load, a black fallback image is returned to avoid crashing. This allows training to proceed even with occasional corrupt files—consider logging such paths if you want to clean the dataset.

### Data Augmentation Strategy
Function: `get_transforms(train=True/False)`

- Train-time augmentations (probabilistic):
  - Horizontal flip, vertical flip
  - Small rotations (±20°)
  - Affine translate/scale
  - Perspective distortion
  - Color jitter (brightness/contrast/saturation)
  - Normalization (ImageNet mean/std)
  - Random erasing
- Val-time: normalization only.

Rationale: Controlled geometric and photometric perturbations improve generalization while respecting mammography semantics (avoid extreme deformations).

### Dataset Construction & Sampling
Class: `CMMDDataset`

- Builds a list of all DICOM paths per patient in the current split.
- Aligns each image with the patient’s standardized clinical feature vector.
- Computes label as `0` (Benign) or `1` (Malignant) based on patient-level label resolution.

Sampling: For the training loader, a `WeightedRandomSampler` uses inverse class frequencies so minority-class samples are sampled more often. This complements Focal Loss and reduces bias.

### Patient-Level Splits & Leakage Prevention
- A `StratifiedKFold` (K=5) is performed at the patient level using the resolved labels.
- Train/val splits are disjoint in patient IDs, eliminating leakage from multiple images of the same patient.

---

## Model Architecture

### Image Backbone (timm)
The image encoder is created via:

```python
self.cnn = timm.create_model(model_name, pretrained=True, num_classes=0)
```

Setting `num_classes=0` returns features before the classification head. Default `model_name` is `tf_efficientnetv2_l`, a high-capacity backbone with strong performance on medical images when fine-tuned.

Output: `cnn_features` with dimensionality `self.cnn.num_features`.

### Clinical MLP
Three-block MLP with BatchNorm, ReLU, and Dropout, ending in a 64-dim embedding:

```
[n_features]
  → Linear(256) → BN → ReLU → Dropout
  → Linear(128) → BN → ReLU → Dropout
  → Linear(64)  → BN → ReLU
```

This provides a compact, regularized representation of the tabular features. Standardization and BatchNorm together stabilize training.

### Fusion Head
Concatenates `[cnn_features ; clinical_64]` and feeds an MLP with BatchNorm and Dropout:

```
[cnn_dim + 64]
  → Linear(512) → BN → ReLU → Dropout
  → Linear(256) → BN → ReLU → Dropout
  → Linear(128) → BN → ReLU → Dropout(half)
  → Linear(1)   → logit
```

This joint head learns cross-modal interactions and outputs a single logit for binary classification.

---

## Loss, Optimization, and Metrics

### Focal Loss (Imbalance-aware)
The project uses a binary Focal Loss to focus learning on hard examples:

$$FL = \alpha (1 - p_t)^\gamma \cdot \text{BCE\_with\_logits}$$

Defaults: `alpha=0.25`, `gamma=2.0`. Larger `gamma` increases down-weighting of easy examples. `alpha` balances class priors.

### Optimizer, Scheduler, and Gradient Clipping
- Optimizer: `AdamW` with weight decay (`0.01`).
- Scheduler: Cosine annealing (`CosineAnnealingLR`) from initial LR to a small `eta_min`.
- Gradient clipping: `clip_grad_norm_` with `max_norm=1.0` to prevent exploding gradients.
- Early stopping: patience on validation balanced accuracy, saving the best checkpoint per fold.

### Balanced Accuracy and Per-Class Metrics
Primary metric is Balanced Accuracy (BA):

$$BA = \frac{TPR + TNR}{2} = \frac{\text{Recall}_{pos} + \text{Recall}_{neg}}{2}$$

We also report class-wise accuracies from the confusion matrix:
- Benign accuracy: correct benign predictions over total benign
- Malignant accuracy: correct malignant predictions over total malignant

This guards against inflated overall accuracy when classes are imbalanced.

---

## Training & Evaluation Flow

High-level sequence (implemented in `main()`):
1) Load clinical CSV → engineer and standardize features → resolve patient labels.
2) Create a patient-level DataFrame and join first-occuring clinical attributes.
3) Initialize `StratifiedKFold(K=5)` on patient IDs + labels.
4) For each fold:
   - Build `CMMDDataset` for train and val splits.
   - Fit `StandardScaler` on train clinical features; apply to val.
   - Construct loaders with weighted sampling for train.
   - Initialize `ImprovedHybridModel`, Focal Loss, AdamW, scheduler.
   - Train for up to `EPOCHS` with gradient clipping and early stopping.
   - Track `train_loss`, `train_acc` (balanced), `val_acc`, and per-class accuracies.
   - Save the best model state dict to `optimized_balanced_results/best_model_fold{fold}.pth`.
5) After all folds: compute mean ± std of best validation BA, and generate plots.

Thresholding: logits are converted via `sigmoid` and thresholded at 0.5. You can tune this threshold post-training for ROC/PR analysis (extension idea below).

---

## Cross-Validation Protocol

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` ensures each fold reflects the global class distribution.
- Splits are by patient ID, not by image, ensuring patient independence between train and validation sets.
- Each fold trains from scratch and reports the best validation balanced accuracy encountered.
- Final summary: per-fold best BA, overall mean ± std.

Why stratification? With potential class imbalance and varying patient counts, stratification stabilizes fold performance and evaluation.

---

## Outputs & Visualizations

Written to `optimized_balanced_results/`:

- `best_model_fold{K}.pth` — best checkpoint (per fold)
- `training_curves_all_folds.png` — per-fold balanced accuracy (train vs val)
- `per_class_accuracy.png` — benign vs malignant accuracies across epochs
- `final_accuracy_comparison.png` — bar chart of best val BA per fold with mean line
- `training_loss.png` — training loss by epoch for each fold
- `summary_statistics.png` — fold-level table plus mean ± std

How to interpret:
- If train BA rises while val BA stagnates or drops: potential overfitting; consider stronger regularization or lighter augmentations.
- Large benign/malignant accuracy gap: class-specific difficulty or imbalance in feature representation; try tuning Focal Loss `alpha`, rebalancing sampler, or augmentations.

---

## Reproducibility & Determinism

For strict reproducibility, set seeds across libraries (PyTorch, NumPy, Python) and configure deterministic backends. This script uses a fixed `random_state` for cross-validation but does not globally set all seeds. For higher determinism:

```python
import random, numpy as np, torch
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

Note: Determinism can reduce throughput on GPUs; enable only when needed.

---

## Practical Tips (Performance & Stability)

- GPU VRAM: If you hit OOM, decrease `IMAGE_SIZE` and/or `BATCH_SIZE`, or switch to a smaller `timm` backbone (e.g., `tf_efficientnet_b3`).
- Windows workers: If you encounter DataLoader issues, set `NUM_WORKERS=0` while diagnosing, then increase gradually.
- Mixed precision: You can wrap forward/backward with `torch.cuda.amp.autocast()` and use a `GradScaler` to speed up training on modern GPUs.
- Freezing backbone: Initially freezing early layers can stabilize training on small datasets; then unfreeze for fine-tuning.
- Check preprocessing: Incorrect windowing or rescales for DICOMs can degrade results—CLAHE helps, but feel free to experiment with window/level ops.

---

## Extending the Project (Backbones, Features, Inference)

### Alternative Backbones
You can swap `MODEL_NAME` for other `timm` models:
- EfficientNet (B0–L2), ConvNeXt, ViT/DeiT, Swin
- Trade-off between speed, memory, and accuracy

Ensure `num_classes=0` so the model returns feature embeddings.

### Additional Clinical Features
- Incorporate new columns in `clinical_data.csv` and extend `feature_list` in `load_clinical_data()` accordingly.
- Avoid leakage: only use features available at prediction time.

### Calibration & Threshold Tuning
- Post-training, sweep decision thresholds on validation folds for desired sensitivity/specificity trade-offs.
- Optionally fit a calibration method (Platt scaling, isotonic regression) on out-of-fold predictions.

### Inference Script (Sketch)
To run inference later, load a trained fold checkpoint and apply the same preprocessing/standardization. A minimal outline:

```python
model = ImprovedHybridModel(MODEL_NAME, len(feature_list), dropout=0.4)
model.load_state_dict(torch.load('optimized_balanced_results/best_model_fold1.pth', map_location='cpu'))
model.eval()
# Prepare image via process_dicom_image + transforms (val)
# Prepare standardized clinical vector (use scaler fitted on train)
# output = torch.sigmoid(model(image_tensor, clinical_tensor))
```

### ROC/PR Curves (Extension)
- Collect logits/probabilities and labels across the validation set.
- Use `sklearn.metrics.roc_curve`, `roc_auc_score`, `precision_recall_curve`, `average_precision_score`.

---

## Troubleshooting & FAQ

Q: I get DataLoader hanging or worker errors on Windows.
- A: Set `NUM_WORKERS=0` to debug. If resolved, gradually increase. Ensure your code is under `if __name__ == "__main__":` (it is) to avoid spawn issues.

Q: CUDA out of memory (OOM).
- A: Reduce `IMAGE_SIZE` and/or `BATCH_SIZE`. Try smaller backbones. Clear other GPU processes. Consider mixed precision.

Q: Some DICOMs fail to read.
- A: The code catches errors and uses a black image fallback. Consider logging failed paths and cleaning the dataset for better quality.

Q: Validation accuracy is unstable between folds.
- A: That’s expected on small/heterogeneous datasets. Use more folds, stratification (already enabled), or aggregate predictions across folds.

Q: How do I avoid data leakage?
- A: Splitting is by patient ID, not image. Do not add per-image metadata that directly encodes labels. Keep standardization fit only on train.

Q: Can I resume training?
- A: The current script trains each fold from scratch and saves the best checkpoint. You can add a resume mechanism if needed.

Q: Where are results saved?
- A: Check `optimized_balanced_results/` for checkpoints and figures.

---

## References & Acknowledgements

- PyTorch: flexible deep learning framework powering the training loop.
- timm (Ross Wightman): extensive collection of high-quality vision backbones.
- pydicom and the DICOM ecosystem: standardized medical imaging IO.
- scikit-learn: `StratifiedKFold`, metrics (balanced accuracy), and utilities.
- OpenCV: CLAHE for robust local contrast enhancement.
- Matplotlib/Seaborn/TQDM: plotting and progress utilities.

If you build on this work, please consider citing the relevant libraries and datasets (e.g., CMMD). Always follow dataset licenses and data-use agreements.

---

## Quick Start Recap

1) Install dependencies (see Environment Setup).
2) Update paths in [Breast_Cancer_Detection.py](Breast_Cancer_Detection.py) to your local dataset.
3) Run training:

```bash
python Breast_Cancer_Detection.py
```

4) Inspect results under `optimized_balanced_results/` (checkpoints + plots).

---

## Change Log (Informal)

- Current version: Optimized balanced training with CNN+Clinical fusion, Focal Loss, weighted sampling, 5-fold stratified CV, and comprehensive plotting.

---

Happy experimenting! For feature requests or ideas (e.g., k-fold ensembling for inference, TTA, calibration), feel free to extend the script and iterate.
# Breast Cancer Detection — Hybrid CNN + Clinical Features

A reproducible pipeline for breast cancer detection that fuses mammogram image features (from a strong CNN backbone) with patient clinical metadata. The training is class-imbalance aware (Focal Loss + weighted sampling), uses robust augmentations, and reports stratified k-fold cross-validated balanced accuracy with per-class metrics and plots.

- Code: [Breast_Cancer_Detection.py](Breast_Cancer_Detection.py)
- Outputs: generated under `optimized_balanced_results/` (models + plots)

---

## Overview
This project trains a hybrid model that combines:
- A pretrained CNN image encoder from `timm` (default: `tf_efficientnetv2_l`).
- A Multi-Layer Perceptron (MLP) for clinical features with BatchNorm and Dropout.
- A fusion head that concatenates image and clinical embeddings and predicts malignancy.

The training loop addresses class imbalance via:
- Focal Loss for harder-negative/positive mining.
- `WeightedRandomSampler` to balance batches.

Cross-validation uses `StratifiedKFold` with patient-level splits, and evaluation focuses on balanced accuracy along with per-class accuracies (benign vs malignant).

---

## Project Structure
```
Breast_Cancer_Detection.py   # Main training script
Results/                     # (Optional) Your local folder; code writes to optimized_balanced_results/
optimized_balanced_results/  # Auto-created; stores best models and plots
```

---

## Dataset & Paths
The script expects:
- A CMMD-like directory of DICOM mammograms, organized by patient ID directories.
- A `clinical_data.csv` with patient-level metadata and labels.

Configure these constants at the top of [Breast_Cancer_Detection.py](Breast_Cancer_Detection.py):
```python
BASE_PATH = "/workspace/3c18-2/manifest-1616439774456"
CMMD_DIR = os.path.join(BASE_PATH, "CMMD")
CLINICAL_DATA_PATH = "/workspace/3C18-2-m/clinical_data.csv"
RESULTS_DIR = "optimized_balanced_results"
```
On Windows, change them to your local paths, for example:
```python
BASE_PATH = r"C:\\data\\CMMD"  # adjust to your folder
CMMD_DIR = os.path.join(BASE_PATH, "CMMD")
CLINICAL_DATA_PATH = r"C:\\data\\CMMD\\clinical_data.csv"
```

Expected `clinical_data.csv` columns (the script safely handles missing ones):
- `ID1` (patient ID), `classification` (Benign/Malignant), `Age`, `LeftRight`, `number`, `abnormality`, `subtype`

---

## Methodology

### Clinical Feature Engineering
- Fills missing `Age` with median.
- Encodes `LeftRight` with `LabelEncoder` (or `unknown`).
- Fills missing `number` with median.
- Encodes `abnormality` with `LabelEncoder` (or `unknown`).
- Adds `has_subtype` and maps `subtype` to integers: Luminal A=1, Luminal B=2, HER2-enriched=3, triple negative=4; missing=0.
- Standardizes the clinical feature matrix with `StandardScaler` (fit on train, applied to val).
- Patient label resolution: if a patient has mixed study labels, the majority class is used; ties are resolved as Malignant.

### DICOM Preprocessing
- Read with `pydicom` and convert to `float32`.
- Min-max normalization to [0, 1], then scale to [0, 255] `uint8`.
- Apply CLAHE (OpenCV) to enhance contrast.
- Convert to RGB PIL image and resize to `IMAGE_SIZE` (default: 384) with LANCZOS.

### Data Augmentation
- Train-time: horizontal/vertical flips, small rotations, affine translate/scale, perspective, color jitter, normalization, and random erasing.
- Val-time: normalization only.

### Dataset & Sampling
- `CMMDDataset` collects all DICOMs for patients in the split and pairs each image with the corresponding standardized clinical vector.
- Uses `WeightedRandomSampler` with inverse class-frequency weights computed from the training subset to balance minibatches.

### Model Architecture
- CNN backbone: `timm.create_model(model_name, pretrained=True, num_classes=0)` to output a feature embedding (no classifier head).
- Clinical MLP: 3 linear blocks with BatchNorm, ReLU, and Dropout producing a 64-dim embedding.
- Fusion head: concatenates `[cnn_features ; clinical_features]` → MLP with BatchNorm, ReLU, Dropout → 1 logit.

### Loss, Optimization, and Metrics
- Focal Loss (binary, with logits):
  $$FL = \alpha \,(1 - p_t)^\gamma \cdot BCE\_with\_logits$$
  Default: `alpha=0.25`, `gamma=2.0`.
- Optimizer: `AdamW` with cosine annealing LR schedule, gradient clipping (max norm 1.0).
- Early stopping via patience on validation balanced accuracy; best model per fold is saved.
- Metrics: Balanced Accuracy overall, plus per-class accuracies from the confusion matrix.

### Cross-Validation
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on patient IDs to avoid data leakage.

---

## How to Run

### 1) Prerequisites
- Python 3.9+ recommended
- NVIDIA GPU + CUDA for speed (CPU also works but slower)

### 2) Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate  # on Windows
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  # pick CUDA/CPU as appropriate
pip install pandas numpy timm pydicom pillow opencv-python scikit-learn matplotlib seaborn tqdm
```
If you need CPU-only PyTorch, use the official CPU wheel index from PyTorch docs.

### 3) Configure Paths
Edit the constants near the top of [Breast_Cancer_Detection.py](Breast_Cancer_Detection.py) to point to your dataset directories on Windows.

### 4) Train
```bash
python Breast_Cancer_Detection.py
```
The script will:
- Build patient-level splits.
- Train across 5 folds.
- Save best model per fold and plots under `optimized_balanced_results/`.

---

## Outputs
Artifacts written to `optimized_balanced_results/` include:
- `best_model_fold{K}.pth` — best checkpoint per fold
- `training_curves_all_folds.png` — train vs val balanced accuracy per fold
- `per_class_accuracy.png` — benign vs malignant accuracy across epochs
- `final_accuracy_comparison.png` — bar chart of best val accuracy per fold + mean line
- `training_loss.png` — training loss per epoch for all folds
- `summary_statistics.png` — table with fold accuracies and mean ± std

The console will also print a summary:
- Per-fold best validation balanced accuracy
- Overall mean ± std balanced accuracy across folds

---

## Hyperparameters
Configured in the script:
- `MODEL_NAME='tf_efficientnetv2_l'`
- `IMAGE_SIZE=384`, `BATCH_SIZE=20`, `EPOCHS=50`
- `LEARNING_RATE=3e-5`, `WEIGHT_DECAY=0.01`
- `K_FOLDS=5`
- `NUM_WORKERS=4` (Windows uses spawn; reduce to 0 if you hit dataloader issues)

You can safely adjust these for your hardware and dataset size.

---

## Core Logic Reference
- Entry point and configuration: [Breast_Cancer_Detection.py](Breast_Cancer_Detection.py)
- Clinical processing: `load_clinical_data()`
- DICOM pipeline: `process_dicom_image()`
- Dataset: `CMMDDataset`
- Model: `ImprovedHybridModel`
- Augmentations: `get_transforms()`
- Training/Eval: `train_epoch()`, `validate()`, and `main()`

---

## Tips & Troubleshooting
- Path errors: ensure `BASE_PATH`, `CMMD_DIR`, and `CLINICAL_DATA_PATH` are correct and accessible.
- Dataloader workers: if Windows multiprocessing causes issues, set `NUM_WORKERS=0` to debug.
- Class imbalance: Focal Loss + sampler already help; you can also tune `alpha`/`gamma`.
- VRAM limits: lower `IMAGE_SIZE` or `BATCH_SIZE`, or try a smaller `timm` backbone.
- Missing columns: the script handles absent clinical columns, but better coverage usually helps accuracy.

---

## Acknowledgements
- `timm` (Ross Wightman) for image backbones
- CMMD dataset authors and the DICOM ecosystem
- PyTorch, scikit-learn, and the broader open-source community
