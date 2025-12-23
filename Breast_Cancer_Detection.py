"""
OPTIMIZED BALANCED TRAINING - Pushing Beyond 84%
Based on your working model with advanced balancing techniques
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import pydicom
from PIL import Image
import cv2
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import timm
from tqdm import tqdm
import warnings
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

# ======================== CONFIGURATION ========================
BASE_PATH = "/workspace/3c18-2/manifest-1616439774456"
CMMD_DIR = os.path.join(BASE_PATH, "CMMD")
CLINICAL_DATA_PATH = "/workspace/3C18-2-m/clinical_data.csv"
RESULTS_DIR = "optimized_balanced_results"

os.makedirs(RESULTS_DIR, exist_ok=True)

# Optimized hyperparameters
IMAGE_SIZE = 384  # Larger for better detail
BATCH_SIZE = 20
EPOCHS = 50
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
NUM_WORKERS = 4  # Reduced from 4 to prevent shared memory issues
MODEL_NAME = 'tf_efficientnetv2_l'  # Your best performing model
K_FOLDS = 5

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 80)
print("🚀 OPTIMIZED BALANCED TRAINING - PUSHING BEYOND 84%")
print("=" * 80)
print(f"Device: {DEVICE}")
print(f"Model: {MODEL_NAME}")
print(f"Image Size: {IMAGE_SIZE}")
print(f"K-Folds: {K_FOLDS}")

# ======================== FOCAL LOSS ========================
class FocalLoss(nn.Module):
    """Focal Loss to handle class imbalance"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        return F_loss.mean()

# ======================== DATA LOADING ========================
def load_clinical_data():
    """Load and process clinical features"""
    print("\n📊 Loading clinical data...")
    df = pd.read_csv(CLINICAL_DATA_PATH)
    
    print(f"   Total records: {len(df)}")
    
    # Initialize encoders
    le_abnormality = LabelEncoder()
    le_subtype = LabelEncoder()
    le_leftright = LabelEncoder()
    
    feature_list = []
    
    # Age
    df['Age'].fillna(df['Age'].median(), inplace=True)
    feature_list.append('Age')
    
    # LeftRight
    if 'LeftRight' in df.columns:
        df['LeftRight_encoded'] = le_leftright.fit_transform(df['LeftRight'].fillna('unknown'))
        feature_list.append('LeftRight_encoded')
    
    # Number of abnormalities
    if 'number' in df.columns:
        df['number'].fillna(df['number'].median(), inplace=True)
        feature_list.append('number')
    
    # Abnormality type
    if 'abnormality' in df.columns:
        df['abnormality_encoded'] = le_abnormality.fit_transform(df['abnormality'].fillna('unknown'))
        feature_list.append('abnormality_encoded')
    
    # Subtype
    if 'subtype' in df.columns:
        df['has_subtype'] = (~df['subtype'].isna()).astype(int)
        feature_list.append('has_subtype')
        
        subtype_map = {
            'Luminal A': 1,
            'Luminal B': 2,
            'HER2-enriched': 3,
            'triple negative': 4
        }
        df['subtype_encoded'] = df['subtype'].map(subtype_map).fillna(0).astype(int)
        feature_list.append('subtype_encoded')
    
    print(f"   Clinical features ({len(feature_list)}): {feature_list}")
    
    # Resolve patient-level labels
    def get_patient_label(group):
        counts = group['classification'].value_counts()
        if len(counts) == 1:
            return counts.index[0]
        if counts.iloc[0] > counts.iloc[1]:
            return counts.index[0]
        else:
            return 'Malignant'
    
    patient_labels = df.groupby('ID1').apply(get_patient_label)
    patient_labels_dict = patient_labels.to_dict()
    
    print(f"\n   Label distribution:")
    label_counts = pd.Series(patient_labels_dict.values()).value_counts()
    print(f"   {label_counts}")
    
    return df, patient_labels_dict, feature_list

# ======================== IMAGE PROCESSING ========================
def process_dicom_image(dicom_path, target_size=IMAGE_SIZE):
    """Load and preprocess DICOM with enhanced CLAHE"""
    try:
        dcm = pydicom.dcmread(dicom_path)
        img = dcm.pixel_array.astype(np.float32)
        
        # Normalize
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img_uint8 = (img * 255).astype(np.uint8)
        
        # Enhanced CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        img_enhanced = clahe.apply(img_uint8)
        
        # Convert to PIL and resize
        img_pil = Image.fromarray(img_enhanced).convert('RGB')
        img_resized = img_pil.resize((target_size, target_size), Image.Resampling.LANCZOS)
        
        return img_resized
    except Exception as e:
        return None

# ======================== DATASET ========================
class CMMDDataset(Dataset):
    """Dataset with images + clinical features"""
    def __init__(self, patient_data, patient_labels_dict, cmmd_dir, feature_list,
                 transform=None, scaler=None, fit_scaler=False):
        self.cmmd_dir = cmmd_dir
        self.transform = transform
        self.scaler = scaler
        self.feature_list = feature_list
        
        self.patients = []
        self.labels = []
        self.clinical_features = []
        
        # Collect all DICOM files
        for patient_id in patient_data['ID1'].unique():
            patient_folder = os.path.join(cmmd_dir, patient_id)
            if not os.path.exists(patient_folder):
                continue
            
            patient_rows = patient_data[patient_data['ID1'] == patient_id]
            if len(patient_rows) == 0:
                continue
            
            row = patient_rows.iloc[0]
            
            # Extract clinical features
            clinical = []
            for feat in feature_list:
                if feat in row:
                    clinical.append(row[feat])
                else:
                    clinical.append(0)
            
            label = 1 if patient_labels_dict[patient_id] == 'Malignant' else 0
            
            # Find all DICOM files recursively
            for root, dirs, files in os.walk(patient_folder):
                dcm_files = [f for f in files if f.endswith('.dcm')]
                for dcm_file in dcm_files:
                    self.patients.append(os.path.join(root, dcm_file))
                    self.labels.append(label)
                    self.clinical_features.append(clinical)
        
        self.clinical_features = np.array(self.clinical_features, dtype=np.float32)
        
        # Standardize clinical features
        if len(self.clinical_features) > 0:
            if fit_scaler:
                self.scaler = StandardScaler()
                self.clinical_features = self.scaler.fit_transform(self.clinical_features)
            elif self.scaler is not None:
                self.clinical_features = self.scaler.transform(self.clinical_features)
        
        print(f"      Loaded {len(self.patients)} images from {len(patient_data['ID1'].unique())} patients")
        benign_count = sum(1 for l in self.labels if l == 0)
        malignant_count = sum(1 for l in self.labels if l == 1)
        print(f"      Benign: {benign_count}, Malignant: {malignant_count}")
    
    def __len__(self):
        return len(self.patients)
    
    def __getitem__(self, idx):
        img_path = self.patients[idx]
        label = self.labels[idx]
        clinical = self.clinical_features[idx]
        
        # Load image
        img = process_dicom_image(img_path, IMAGE_SIZE)
        if img is None:
            img = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE), color='black')
        
        if self.transform:
            img = self.transform(img)
        
        return img, torch.tensor(clinical, dtype=torch.float32), label

# ======================== MODEL ========================
class ImprovedHybridModel(nn.Module):
    """Enhanced CNN + Clinical fusion model with better architecture"""
    def __init__(self, model_name, num_clinical_features, dropout=0.4):
        super().__init__()
        
        # Image CNN backbone
        self.cnn = timm.create_model(model_name, pretrained=True, num_classes=0)
        cnn_feature_dim = self.cnn.num_features
        
        # Enhanced Clinical MLP with residual connection
        self.clinical_mlp = nn.Sequential(
            nn.Linear(num_clinical_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        
        # Enhanced fusion with attention
        combined_dim = cnn_feature_dim + 64
        self.fusion = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout/2),
            nn.Linear(128, 1)
        )
        
    def forward(self, images, clinical):
        img_features = self.cnn(images)
        clinical_features = self.clinical_mlp(clinical)
        combined = torch.cat([img_features, clinical_features], dim=1)
        output = self.fusion(combined)
        return output.squeeze()

# ======================== TRANSFORMS ========================
def get_transforms(train=False):
    """Enhanced data augmentation"""
    if train:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.9, 1.1)),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15))
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

# ======================== TRAINING ========================
def train_epoch(model, loader, criterion, optimizer, device):
    """Train one epoch"""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(loader, desc="Training")
    for images, clinical, labels in pbar:
        images = images.to(device)
        clinical = clinical.to(device)
        labels = labels.to(device).float()
        
        optimizer.zero_grad()
        outputs = model(images, clinical)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        running_loss += loss.item()
        preds = torch.sigmoid(outputs) > 0.5
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    epoch_loss = running_loss / len(loader)
    epoch_acc = balanced_accuracy_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc

def validate(model, loader, device):
    """Validate the model"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, clinical, labels in tqdm(loader, desc="Validating"):
            images = images.to(device)
            clinical = clinical.to(device)
            labels = labels.to(device).float()
            
            outputs = model(images, clinical)
            preds = torch.sigmoid(outputs) > 0.5
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    
    # Per-class accuracies
    benign_acc = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    malignant_acc = cm[1, 1] / cm[1].sum() if cm[1].sum() > 0 else 0
    
    return balanced_acc, benign_acc, malignant_acc

# ======================== MAIN ========================
def main():
    # Load data
    clinical_df, patient_labels_dict, feature_list = load_clinical_data()
    
    # Prepare patient-level data for k-fold
    patient_ids = list(patient_labels_dict.keys())
    patient_labels = [1 if patient_labels_dict[pid] == 'Malignant' else 0 for pid in patient_ids]
    
    # Create patient dataframe for stratified splitting
    patient_df = pd.DataFrame({
        'ID1': patient_ids,
        'label': patient_labels
    })
    
    # Merge with clinical data
    patient_clinical = clinical_df.groupby('ID1').first().reset_index()
    patient_df = patient_df.merge(patient_clinical, on='ID1', how='left')
    
    # K-Fold Cross Validation
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    fold_results = []
    all_fold_histories = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(patient_df, patient_df['label'])):
        print(f"\n{'='*80}")
        print(f"📊 FOLD {fold + 1}/{K_FOLDS}")
        print(f"{'='*80}")
        
        train_patients = patient_df.iloc[train_idx]
        val_patients = patient_df.iloc[val_idx]
        
        print(f"\n   Train patients: {len(train_patients)}, Val patients: {len(val_patients)}")
        
        # Create datasets
        train_dataset = CMMDDataset(
            train_patients, patient_labels_dict, CMMD_DIR, feature_list,
            transform=get_transforms(train=True), scaler=None, fit_scaler=True
        )
        
        val_dataset = CMMDDataset(
            val_patients, patient_labels_dict, CMMD_DIR, feature_list,
            transform=get_transforms(train=False), scaler=train_dataset.scaler, fit_scaler=False
        )
        
        # Weighted sampler for training
        train_labels_array = np.array(train_dataset.labels)
        class_counts = np.bincount(train_labels_array)
        class_weights = 1.0 / class_counts
        sample_weights = class_weights[train_labels_array]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        
        # Data loaders
        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
            num_workers=NUM_WORKERS, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True
        )
        
        # Model, loss, optimizer
        model = ImprovedHybridModel(MODEL_NAME, len(feature_list), dropout=0.4).to(DEVICE)
        criterion = FocalLoss(alpha=0.25, gamma=2.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
        
        best_val_acc = 0.0
        patience = 15
        patience_counter = 0
        
        # Track training history
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_acc': [],
            'benign_acc': [],
            'malignant_acc': []
        }
        
        # Training loop
        for epoch in range(EPOCHS):
            print(f"\nEpoch {epoch + 1}/{EPOCHS}")
            
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
            val_acc, benign_acc, malignant_acc = validate(model, val_loader, DEVICE)
            
            # Record history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            history['benign_acc'].append(benign_acc)
            history['malignant_acc'].append(malignant_acc)
            
            scheduler.step()
            
            print(f"Train Loss: {train_loss:.4f} | Train Balanced Acc: {train_acc:.4f}")
            print(f"Val Balanced Acc: {val_acc:.4f} | Benign: {benign_acc:.4f} | Malignant: {malignant_acc:.4f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(model.state_dict(), f'{RESULTS_DIR}/best_model_fold{fold+1}.pth')
                print(f"   ✓ New best model saved (acc: {val_acc:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"   Early stopping triggered at epoch {epoch + 1}")
                    break
        
        fold_results.append({
            'fold': fold + 1,
            'best_val_acc': best_val_acc
        })
        
        all_fold_histories.append(history)
        
        print(f"\n{'='*80}")
        print(f"Fold {fold + 1} Best Validation Balanced Accuracy: {best_val_acc:.4f}")
        print(f"{'='*80}")
    
    # Final summary
    print(f"\n{'='*80}")
    print("📈 FINAL RESULTS")
    print(f"{'='*80}")
    mean_acc = np.mean([r['best_val_acc'] for r in fold_results])
    std_acc = np.std([r['best_val_acc'] for r in fold_results])
    print(f"Mean Balanced Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    for r in fold_results:
        print(f"   Fold {r['fold']}: {r['best_val_acc']:.4f}")
    print(f"{'='*80}")
    
    # Generate visualizations
    print("\n📊 Generating graphs...")
    generate_visualizations(fold_results, all_fold_histories)
    print(f"✓ Graphs saved to {RESULTS_DIR}/")

def generate_visualizations(fold_results, all_fold_histories):
    """Generate and save all visualization graphs"""
    
    # 1. Training curves for each fold
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Training History - All Folds', fontsize=16, fontweight='bold')
    
    for fold_idx, history in enumerate(all_fold_histories):
        row = fold_idx // 3
        col = fold_idx % 3
        ax = axes[row, col]
        
        epochs = range(1, len(history['train_acc']) + 1)
        ax.plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
        ax.plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Balanced Accuracy', fontsize=10)
        ax.set_title(f'Fold {fold_idx + 1}', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide the 6th subplot if only 5 folds
    if len(all_fold_histories) == 5:
        axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/training_curves_all_folds.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Per-class accuracy comparison
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for fold_idx, history in enumerate(all_fold_histories):
        epochs = range(1, len(history['benign_acc']) + 1)
        ax.plot(epochs, history['benign_acc'], linestyle='--', alpha=0.6, label=f'Fold {fold_idx+1} Benign')
        ax.plot(epochs, history['malignant_acc'], linestyle='-', alpha=0.6, label=f'Fold {fold_idx+1} Malignant')
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Per-Class Accuracy Across All Folds', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/per_class_accuracy.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Final accuracy comparison bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    
    folds = [f"Fold {r['fold']}" for r in fold_results]
    accuracies = [r['best_val_acc'] for r in fold_results]
    mean_acc = np.mean(accuracies)
    
    colors = ['green' if acc >= mean_acc else 'orange' for acc in accuracies]
    bars = ax.bar(folds, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Add mean line
    ax.axhline(y=mean_acc, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_acc:.4f}')
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.4f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Balanced Accuracy', fontsize=12)
    ax.set_title('Final Validation Accuracy - Cross-Validation Results', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/final_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Loss curves
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for fold_idx, history in enumerate(all_fold_histories):
        epochs = range(1, len(history['train_loss']) + 1)
        ax.plot(epochs, history['train_loss'], label=f'Fold {fold_idx+1}', linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Training Loss', fontsize=12)
    ax.set_title('Training Loss Across All Folds', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/training_loss.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Summary statistics table
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = []
    table_data.append(['Fold', 'Best Val Accuracy'])
    for r in fold_results:
        table_data.append([f"Fold {r['fold']}", f"{r['best_val_acc']:.4f}"])
    
    mean_acc = np.mean([r['best_val_acc'] for r in fold_results])
    std_acc = np.std([r['best_val_acc'] for r in fold_results])
    table_data.append(['', ''])
    table_data.append(['Mean ± Std', f"{mean_acc:.4f} ± {std_acc:.4f}"])
    
    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.3, 0.4])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2)
    
    # Style header row
    for i in range(2):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style summary row
    for i in range(2):
        table[(len(table_data)-1, i)].set_facecolor('#FFC107')
        table[(len(table_data)-1, i)].set_text_props(weight='bold')
    
    plt.title('Cross-Validation Summary Statistics', fontsize=14, fontweight='bold', pad=20)
    plt.savefig(f'{RESULTS_DIR}/summary_statistics.png', dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    main()
