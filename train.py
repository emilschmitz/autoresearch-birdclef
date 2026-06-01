# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas",
#     "scikit-learn",
#     "torch",
#     "torchaudio",
#     "timm",
#     "soundfile",
#     "librosa",
# ]
# ///

import os
import sys
import time
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchaudio
import torchaudio.transforms as T
import librosa
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# -------------------------------------------------------------
# Configuration and Constants
# -------------------------------------------------------------
SR = 32000
DURATION = 5  # seconds
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
F_MIN = 50
F_MAX = 15000
NUM_CLASSES = 234

def generate_pink_noise(length):
    white = np.random.randn(length)
    sys_fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length)
    scale = np.zeros_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    scale[0] = 0.0
    pink_fft = sys_fft * scale
    pink = np.fft.irfft(pink_fft, n=length)
    return pink

# -------------------------------------------------------------
# Dataset (CPU: Loads Waveform only)
# -------------------------------------------------------------
class BirdWaveformDataset(Dataset):
    def __init__(self, df, data_dir, is_train=True, classes=None, use_pink_noise=False):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.is_train = is_train
        self.classes = classes
        self.use_pink_noise = use_pink_noise
        
        if self.classes is None:
            self.classes = sorted(df['primary_label'].unique())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        
        if self.use_pink_noise and self.is_train:
            noise_array = generate_pink_noise(SR * 600)
            self.noise_buffer = torch.tensor(noise_array, dtype=torch.float32)

    def __len__(self):
        return len(self.df)

    def _cyclic_pad(self, waveform, target_len):
        if len(waveform) >= target_len:
            return waveform[:target_len]
        if len(waveform) == 0:
            return torch.zeros(target_len)
        repeats = (target_len // len(waveform)) + 1
        return waveform.repeat(repeats)[:target_len]

    def _load_audio(self, filepath):
        if not os.path.exists(filepath):
            return torch.zeros(SR * DURATION)
        try:
            import soundfile as sf
            info = sf.info(filepath)
            sr = info.samplerate
            num_frames = info.frames
            target_frames = int(DURATION * sr)
            if num_frames > target_frames:
                if self.is_train:
                    start_frame = np.random.randint(0, num_frames - target_frames)
                else:
                    start_frame = (num_frames - target_frames) // 2
            else:
                start_frame = 0
                target_frames = -1
            data, loaded_sr = sf.read(filepath, start=start_frame, frames=target_frames, dtype='float32')
            if len(data.shape) > 1 and data.shape[1] > 1:
                data = np.mean(data, axis=1)
            if loaded_sr != SR:
                data = librosa.resample(data, orig_sr=loaded_sr, target_sr=SR)
            waveform = torch.tensor(data, dtype=torch.float32)
            target_len = SR * DURATION
            return self._cyclic_pad(waveform, target_len)
        except Exception:
            return torch.zeros(SR * DURATION)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = self.data_dir / "train_audio" / row['filename']
        waveform = self._load_audio(audio_path)
        
        if self.is_train and self.use_pink_noise:
            if np.random.rand() < 0.5:
                if getattr(self, 'has_real_noise', False):
                    noise_file = np.random.choice(self.noise_files)
                    noise = self._load_audio(noise_file)
                    noise = noise - torch.mean(noise)
                else:
                    buffer_len = len(self.noise_buffer)
                    crop_len = SR * DURATION
                    if buffer_len > crop_len:
                        start_idx = np.random.randint(0, buffer_len - crop_len)
                        noise = self.noise_buffer[start_idx : start_idx + crop_len]
                    else:
                        noise = self.noise_buffer
                    noise = noise / (torch.std(noise) + 1e-6)
                
                # Heavy background noise mixing
                noise_std = torch.std(noise).item() + 1e-6
                signal_std = torch.std(waveform).item()
                if signal_std > 1e-6:
                    snr_db = np.random.uniform(0.0, 20.0) # VERY heavy noise, 0-20 SNR
                    scale = signal_std / noise_std * (10.0 ** (-snr_db / 20.0))
                    waveform = waveform + noise * scale

        target = torch.zeros(NUM_CLASSES)
        primary_label = row['primary_label']
        if primary_label in self.class_to_idx:
            target[self.class_to_idx[primary_label]] = 1.0
            
        if pd.notna(row.get('secondary_labels')):
            try:
                import ast
                secondary = ast.literal_eval(row['secondary_labels'])
                for sec in secondary:
                    if sec in self.class_to_idx:
                        target[self.class_to_idx[sec]] = 0.5
            except:
                pass
        
        return waveform, target

# -------------------------------------------------------------
# GPU Augmentations
# -------------------------------------------------------------
class SpecAugment(nn.Module):
    def __init__(self, freq_mask_param=15, time_mask_param=35):
        super().__init__()
        self.freq_mask = T.FrequencyMasking(freq_mask_param)
        self.time_mask = T.TimeMasking(time_mask_param)
        
    def forward(self, x):
        x = self.freq_mask(x)
        x = self.time_mask(x)
        return x

def mixup_waveform(x, y, alpha=0.4, device='cuda'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    mixed_y = lam * y + (1 - lam) * y[index, :]
    return mixed_x, mixed_y

# -------------------------------------------------------------
# Model & Loss
# -------------------------------------------------------------
class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        
    def forward(self, probs, targets):
        # probs are already sigmoid activated in SEDModel
        x_pos = probs
        x_neg = 1 - probs
        if self.clip > 0:
            x_neg = (x_neg + self.clip).clamp(max=1)
        loss_pos = targets * torch.log(x_pos.clamp(min=1e-8))
        loss_neg = (1 - targets) * torch.log(x_neg.clamp(min=1e-8))
        loss_pos = loss_pos * torch.pow(1 - x_pos, self.gamma_pos)
        loss_neg = loss_neg * torch.pow(x_pos, self.gamma_neg)
        loss = -loss_pos - loss_neg
        return loss.mean()

class SEDModel(nn.Module):
    """
    Sound Event Detection Architecture:
    Backbone -> Frame-wise Logits -> Attention Pooling -> Clip-wise Probabilities
    """
    def __init__(self, backbone_name='tf_efficientnet_b0_ns', pretrained=True):
        super().__init__()
        import timm
        
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
            global_pool=''
        )
        self.in_features = self.backbone.num_features
        
        self.fc1 = nn.Linear(self.in_features, self.in_features, bias=True)
        
        # Attention Pooling head
        self.att = nn.Conv1d(self.in_features, NUM_CLASSES, kernel_size=1, stride=1, padding=0, bias=True)
        self.cla = nn.Conv1d(self.in_features, NUM_CLASSES, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        # x: (B, 1, Mels, TimeFrames)
        x = self.backbone(x) # (B, C, H, W)
        
        # Average over frequency (H)
        x = torch.mean(x, dim=2) # (B, C, W)
        
        x = F.relu(self.fc1(x.transpose(1, 2))).transpose(1, 2) # (B, C, W)
        
        att = torch.softmax(torch.clamp(self.att(x), -10, 10), dim=-1) # (B, Classes, W)
        cla = torch.sigmoid(self.cla(x)) # (B, Classes, W)
        
        clipwise = torch.sum(att * cla, dim=-1) # (B, Classes) - THESE ARE PROBABILITIES
        return clipwise

# -------------------------------------------------------------
# Evaluation Helper
# -------------------------------------------------------------
def calculate_competition_metric(y_true, y_pred):
    roc_aucs = []
    for c in range(NUM_CLASSES):
        true_c = (y_true[:, c] > 0.0).astype(float)
        pred_c = y_pred[:, c]
        if sum(true_c == 1) > 0 and sum(true_c == 0) > 0:
            auc = roc_auc_score(true_c, pred_c)
            roc_aucs.append(auc)
    if not roc_aucs:
        return 0.0
    return np.mean(roc_aucs)

# -------------------------------------------------------------
# Training Logic
# -------------------------------------------------------------
def train_cv_full(args):
    torch.manual_seed(42)
    np.random.seed(42)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    kaggle_dir = Path("/kaggle/input/birdclef-2026")
    kaggle_comp_dir = Path("/kaggle/input/competitions/birdclef-2026")
    if kaggle_dir.exists():
        data_dir = kaggle_dir
    elif kaggle_comp_dir.exists():
        data_dir = kaggle_comp_dir
    else:
        data_dir = Path("data")
        
    train_csv_path = data_dir / "train.csv"
    if not train_csv_path.exists():
        train_csv_path = Path("data/train.csv")
    df = pd.read_csv(train_csv_path)
    all_classes = sorted(df['primary_label'].unique())
    
    class_counts = df['primary_label'].value_counts()
    single_sample_classes = class_counts[class_counts < 5].index
    few_samples = df[df['primary_label'].isin(single_sample_classes)]
    multi_samples = df[~df['primary_label'].isin(single_sample_classes)].reset_index(drop=True)
    
    n_splits = args.folds
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    kaggle_aug_csv = Path("/kaggle/input/birdclef-2026-aug-data/train_augmented.csv")
    local_aug_csv = data_dir / "train_augmented.csv"
    aug_csv_path = kaggle_aug_csv if kaggle_aug_csv.exists() else local_aug_csv
    
    aug_only_df = pd.DataFrame()
    if aug_csv_path.exists():
        aug_df = pd.read_csv(aug_csv_path)
        aug_only_df = aug_df[aug_df['filename'].str.contains("_aug")]

    # GPU Transforms
    mel_transform = T.MelSpectrogram(
        sample_rate=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, f_min=F_MIN, f_max=F_MAX
    ).to(device)
    amplitude_to_db = T.AmplitudeToDB().to(device)
    specaugment = SpecAugment(freq_mask_param=15, time_mask_param=35).to(device)

    best_epochs = []
    
    print(f"--- Starting Advanced SED {n_splits}-Fold CV for {args.backbone} ---")
    
    global_start_time = time.time()
    TIME_BUDGET = 1140 # 19 minutes
    time_limit_reached = False
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(multi_samples, multi_samples['primary_label'])):
        if time_limit_reached:
            break
        print(f"\n--- Fold {fold+1}/{n_splits} ---")
        
        train_fold_df = multi_samples.iloc[train_idx].copy()
        val_fold_df = multi_samples.iloc[val_idx].copy()
        train_fold_df = pd.concat([train_fold_df, few_samples])
        
        if not aug_only_df.empty:
            val_filenames = set(val_fold_df['filename'].unique())
            def is_val_leak(fname):
                import re
                orig_fname = re.sub(r'_aug\d+', '', fname)
                return orig_fname in val_filenames
            fold_aug_df = aug_only_df[~aug_only_df['filename'].apply(is_val_leak)]
            train_fold_df = pd.concat([train_fold_df, fold_aug_df])
            
        train_fold_df = train_fold_df.sample(frac=1, random_state=42).reset_index(drop=True)
        val_fold_df = val_fold_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        train_dataset = BirdWaveformDataset(train_fold_df, data_dir=data_dir, is_train=True, classes=all_classes, use_pink_noise=args.pink_noise)
        val_dataset = BirdWaveformDataset(val_fold_df, data_dir=data_dir, is_train=False, classes=all_classes, use_pink_noise=0)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        
        model = SEDModel(backbone_name=args.backbone, pretrained=True)
        model.to(device)
        
        criterion = AsymmetricLoss()
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler('cuda', enabled=args.amp and device.type == 'cuda')
        
        best_val_auc = 0.0
        best_epoch = 0
        epochs_no_improve = 0
        
        for epoch in range(args.epochs):
            if time_limit_reached:
                break
                
            model.train()
            train_loss = 0.0
            
            for waveforms, targets in train_loader:
                if time.time() - global_start_time > TIME_BUDGET:
                    print(f"Time limit of {TIME_BUDGET} seconds reached. Stopping training.")
                    time_limit_reached = True
                    break
                    
                waveforms, targets = waveforms.to(device), targets.to(device)
                
                # Waveform MixUp (GPU)
                if args.mixup and np.random.rand() < 0.5:
                    waveforms, targets = mixup_waveform(waveforms, targets, alpha=0.4, device=device)
                
                # Mel Spectrogram (GPU)
                mel_spec = mel_transform(waveforms)
                mel_spec_db = amplitude_to_db(mel_spec)
                
                # Normalize per batch item
                means = mel_spec_db.mean(dim=(1, 2), keepdim=True)
                stds = mel_spec_db.std(dim=(1, 2), keepdim=True) + 1e-6
                mel_spec_db = (mel_spec_db - means) / stds
                
                # Add channel dimension
                inputs = mel_spec_db.unsqueeze(1)
                
                # SpecAugment (GPU)
                if args.specaugment:
                    inputs = specaugment(inputs)
                
                optimizer.zero_grad()
                with torch.amp.autocast('cuda', enabled=args.amp and device.type == 'cuda'):
                    probs = model(inputs)
                    loss = criterion(probs, targets)
                    
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                train_loss += loss.item()
                
            model.eval()
            val_loss = 0.0
            all_preds = []
            all_trues = []
            
            with torch.no_grad():
                for waveforms, targets in val_loader:
                    waveforms, targets = waveforms.to(device), targets.to(device)
                    
                    mel_spec = mel_transform(waveforms)
                    mel_spec_db = amplitude_to_db(mel_spec)
                    means = mel_spec_db.mean(dim=(1, 2), keepdim=True)
                    stds = mel_spec_db.std(dim=(1, 2), keepdim=True) + 1e-6
                    mel_spec_db = (mel_spec_db - means) / stds
                    inputs = mel_spec_db.unsqueeze(1)
                    
                    with torch.amp.autocast('cuda', enabled=args.amp and device.type == 'cuda'):
                        probs = model(inputs)
                        loss = criterion(probs, targets)
                    val_loss += loss.item()
                    all_preds.append(probs.cpu().numpy())
                    all_trues.append(targets.cpu().numpy())
                    
            all_preds = np.concatenate(all_preds, axis=0)
            all_trues = np.concatenate(all_trues, axis=0)
            
            val_auc = calculate_competition_metric(all_trues, all_preds)
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            print(f"Fold {fold+1} Epoch {epoch+1}/{args.epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val ROC-AUC: {val_auc:.4f}")
            scheduler.step()
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch + 1
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                
            if epochs_no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
                
        print(f"Fold {fold+1} Best Epoch: {best_epoch} (AUC: {best_val_auc:.4f})")
        best_epochs.append(best_epoch)
        
    mean_best_epochs = int(np.ceil(np.mean(best_epochs)))
    print(f"\n--- Mean Best Epochs across {n_splits} Folds: {mean_best_epochs} ---")
    
    print(f"\n--- Starting Full Training for {args.backbone} on ALL data for {mean_best_epochs} epochs ---")
    
    full_df = pd.concat([multi_samples, few_samples])
    if not aug_only_df.empty:
        full_df = pd.concat([full_df, aug_only_df])
    full_df = full_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    full_dataset = BirdWaveformDataset(full_df, data_dir=data_dir, is_train=True, classes=all_classes, use_pink_noise=args.pink_noise)
    full_loader = DataLoader(full_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    
    final_model = SEDModel(backbone_name=args.backbone, pretrained=True)
    final_model.to(device)
    
    optimizer = optim.AdamW(final_model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=mean_best_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and device.type == 'cuda')
    
    for epoch in range(mean_best_epochs):
        final_model.train()
        train_loss = 0.0
        
        for waveforms, targets in full_loader:
            waveforms, targets = waveforms.to(device), targets.to(device)
            
            if args.mixup and np.random.rand() < 0.5:
                waveforms, targets = mixup_waveform(waveforms, targets, alpha=0.4, device=device)
            
            mel_spec = mel_transform(waveforms)
            mel_spec_db = amplitude_to_db(mel_spec)
            means = mel_spec_db.mean(dim=(1, 2), keepdim=True)
            stds = mel_spec_db.std(dim=(1, 2), keepdim=True) + 1e-6
            mel_spec_db = (mel_spec_db - means) / stds
            inputs = mel_spec_db.unsqueeze(1)
            
            if args.specaugment:
                inputs = specaugment(inputs)
            
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=args.amp and device.type == 'cuda'):
                probs = final_model(inputs)
                loss = criterion(probs, targets)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(full_loader)
        print(f"Full Train Epoch {epoch+1}/{mean_best_epochs} | Train Loss: {avg_train_loss:.4f}")
        scheduler.step()
        
    final_weights_path = f"{args.backbone}_sed_final.pth"
    torch.save({
        'model_state_dict': final_model.state_dict(),
        'backbone': args.backbone
    }, final_weights_path)
    print(f"--- Saved final model weights to {final_weights_path} ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BirdCLEF 2026 Advanced SED Training")
    parser.add_argument("--backbone", type=str, default="tf_efficientnet_b0_ns", help="Timm model backbone")
    parser.add_argument("--epochs", type=int, default=20, help="Max number of training epochs per fold")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--amp", type=int, default=1, help="Use AMP")
    parser.add_argument("--mixup", type=int, default=1, help="Use Waveform MixUp")
    parser.add_argument("--specaugment", type=int, default=1, help="Use SpecAugment")
    parser.add_argument("--pink-noise", type=int, default=1, help="Use Pink Noise")
    parser.add_argument("--wd", type=float, default=1e-2, help="Weight decay")
    
    args = parser.parse_args()
    train_cv_full(args)
