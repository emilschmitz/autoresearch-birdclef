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
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchaudio
import torchaudio.transforms as T
import librosa
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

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
# Configuration and Constants
# -------------------------------------------------------------
SR = 32000
DURATION = 5  # seconds
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
F_MIN = 50
F_MAX = 15000

# BirdCLEF 2026 has 234 target classes
NUM_CLASSES = 234

# -------------------------------------------------------------
# Dataset and Augmentation
# -------------------------------------------------------------
class BirdDataset(Dataset):
    """
    Loads audio, resamples, crops to 5s windows, and computes Mel-spectrograms.
    """
    def __init__(self, df, data_dir, is_train=True, classes=None, use_pink_noise=False):
        self.df = df
        self.data_dir = Path(data_dir)
        self.is_train = is_train
        self.classes = classes
        self.use_pink_noise = use_pink_noise
        
        # Build map from species label to integer
        if self.classes is None:
            self.classes = sorted(df['primary_label'].unique())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        
        # Pre-generate pink noise buffer if training with pink noise
        if self.use_pink_noise and self.is_train:
            noise_array = generate_pink_noise(SR * 600)  # 10 minutes buffer
            self.noise_buffer = torch.tensor(noise_array, dtype=torch.float32)

        # Prepare transforms
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=SR,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            f_min=F_MIN,
            f_max=F_MAX
        )
        self.amplitude_to_db = T.AmplitudeToDB()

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
            # Return silent dummy waveform (5 seconds of silence) if file is missing locally
            return torch.zeros(SR * DURATION)
            
        try:
            # Try optimized loading using soundfile slice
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
            
            # Convert to mono if stereo
            if len(data.shape) > 1 and data.shape[1] > 1:
                data = np.mean(data, axis=1)
                
            # Resample if needed
            if loaded_sr != SR:
                data = librosa.resample(data, orig_sr=loaded_sr, target_sr=SR)
                
            waveform = torch.tensor(data, dtype=torch.float32)
            
            # Pad/crop just in case
            target_len = SR * DURATION
            return self._cyclic_pad(waveform, target_len)
        except Exception:
            try:
                # Fallback to full torchaudio load
                waveform, sr = torchaudio.load(filepath)
                if sr != SR:
                    waveform = torchaudio.functional.resample(waveform, sr, SR)
                if waveform.shape[0] > 1:
                    waveform = torch.mean(waveform, dim=0, keepdim=True)
                waveform = waveform.squeeze(0)
                
                target_len = SR * DURATION
                if len(waveform) > target_len:
                    if self.is_train:
                        start = np.random.randint(0, len(waveform) - target_len)
                        waveform = waveform[start:start + target_len]
                    else:
                        start = (len(waveform) - target_len) // 2
                        waveform = waveform[start:start + target_len]
                return self._cyclic_pad(waveform, target_len)
            except Exception:
                try:
                    # Fallback to full librosa load
                    waveform, sr = librosa.load(filepath, sr=SR)
                    waveform = torch.tensor(waveform)
                    target_len = SR * DURATION
                    if len(waveform) > target_len:
                        if self.is_train:
                            start = np.random.randint(0, len(waveform) - target_len)
                            waveform = waveform[start:start + target_len]
                        else:
                            start = (len(waveform) - target_len) // 2
                            waveform = waveform[start:start + target_len]
                    return self._cyclic_pad(waveform, target_len)
                except Exception:
                    return torch.zeros(SR * DURATION)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = self.data_dir / "train_audio" / row['filename']
        
        # Load audio (raw waveform) pre-cropped/padded to 5 seconds
        waveform = self._load_audio(audio_path)
        
        # Apply Pink Noise Augmentation
        if self.is_train and self.use_pink_noise:
            if np.random.rand() < 0.5:
                buffer_len = len(self.noise_buffer)
                crop_len = SR * DURATION
                if buffer_len > crop_len:
                    start_idx = np.random.randint(0, buffer_len - crop_len)
                    noise = self.noise_buffer[start_idx : start_idx + crop_len]
                else:
                    noise = self.noise_buffer
                
                # Normalize noise std to 1
                noise = noise / (torch.std(noise) + 1e-6)
                
                # Scale relative to signal std
                signal_std = torch.std(waveform).item()
                if signal_std > 1e-6:
                    snr_db = np.random.uniform(30.0, 50.0)
                    scale = signal_std * (10.0 ** (-snr_db / 20.0))
                    waveform = waveform + noise * scale

        # Compute Mel-spectrogram
        # Add channel dimension: (1, time_steps) -> (1, n_mels, time_frames)
        mel_spec = self.mel_spectrogram(waveform.unsqueeze(0))
        mel_spec_db = self.amplitude_to_db(mel_spec)
        
        # Normalize
        mean = mel_spec_db.mean()
        std = mel_spec_db.std() + 1e-6
        mel_spec_db = (mel_spec_db - mean) / std

        # Target labels: multi-label target vector (one-hot or multi-hot)
        target = torch.zeros(NUM_CLASSES)
        
        # Primary label
        primary_label = row['primary_label']
        if primary_label in self.class_to_idx:
            target[self.class_to_idx[primary_label]] = 1.0
            
        # Secondary labels (if any)
        if pd.notna(row.get('secondary_labels')):
            try:
                import ast
                secondary = ast.literal_eval(row['secondary_labels'])
                for sec in secondary:
                    if sec in self.class_to_idx:
                        target[self.class_to_idx[sec]] = 0.5
            except:
                pass
        
        return mel_spec_db, target

# -------------------------------------------------------------
# Augmentations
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

def mixup_data(x, y, alpha=0.4, device='cuda'):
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
# Model Definition
# -------------------------------------------------------------
class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        
    def forward(self, logits, targets):
        x = torch.sigmoid(logits)
        x_pos = x
        x_neg = 1 - x
        if self.clip > 0:
            x_neg = (x_neg + self.clip).clamp(max=1)
        loss_pos = targets * torch.log(x_pos.clamp(min=1e-8))
        loss_neg = (1 - targets) * torch.log(x_neg.clamp(min=1e-8))
        loss_pos = loss_pos * torch.pow(1 - x_pos, self.gamma_pos)
        loss_neg = loss_neg * torch.pow(x_pos, self.gamma_neg)
        loss = -loss_pos - loss_neg
        return loss.mean()

class BirdClassifier(nn.Module):
    """
    Standard model based on a timm backbone.
    The agent is expected to optimize this architecture.
    """
    def __init__(self, backbone_name='efficientnet_b0', pretrained=True):
        super().__init__()
        import timm
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            in_chans=1, # Mel-spectrogram is single channel
            num_classes=NUM_CLASSES
        )

    def forward(self, x):
        return self.backbone(x)

# -------------------------------------------------------------
# Evaluation Helper
# -------------------------------------------------------------
def calculate_competition_metric(y_true, y_pred):
    """
    Calculates macro-averaged ROC-AUC skipping classes with no true positive labels.
    """
    roc_aucs = []
    for c in range(NUM_CLASSES):
        true_c = (y_true[:, c] > 0.0).astype(float)
        pred_c = y_pred[:, c]
        
        # Only evaluate if the class contains at least one positive and one negative sample
        if sum(true_c == 1) > 0 and sum(true_c == 0) > 0:
            auc = roc_auc_score(true_c, pred_c)
            roc_aucs.append(auc)
            
    if not roc_aucs:
        return 0.0
    return np.mean(roc_aucs)

# -------------------------------------------------------------
# CPU Benchmarking Mode
# -------------------------------------------------------------
def run_cpu_benchmark(backbone_name):
    print(f"--- Running CPU Inference Benchmark for '{backbone_name}' ---")
    device = torch.device("cpu")
    model = BirdClassifier(backbone_name=backbone_name, pretrained=False)
    model.to(device)
    model.eval()
    
    # 7,200 windows of 5 seconds is equivalent to ~600 one-minute test clips
    total_test_windows = 7200
    batch_size = 1
    
    # Dummy input representing one 5-second Mel-spectrogram: (1, 1, N_MELS, ~313 time frames)
    dummy_input = torch.randn(batch_size, 1, N_MELS, 313).to(device)
    
    # Warmup
    for _ in range(5):
        with torch.no_grad():
            _ = model(dummy_input)
            
    # Measure time
    n_iters = 50
    start_time = time.time()
    for _ in range(n_iters):
        with torch.no_grad():
            _ = model(dummy_input)
    elapsed = time.time() - start_time
    
    # Average time per window in ms
    time_per_window_ms = (elapsed / n_iters) * 1000
    
    # Extrapolate to 7,200 windows (in minutes)
    extrapolated_mins = (time_per_window_ms * total_test_windows) / (1000 * 60)
    
    status = "Passed" if extrapolated_mins < 85.0 else "Failed"
    
    print(f"Benchmark results:")
    print(f"  CPU Time per 5s window: {time_per_window_ms:.2f} ms")
    print(f"  Extrapolated Inference Time: {extrapolated_mins:.2f} minutes")
    print(f"  Max Allowed Target: 85.00 minutes")
    print(f"  Status: {status}")
    
    # Print the specific string the runner can grep
    print(f"BENCHMARK_RESULT: Model={backbone_name}, TimePerWindow={time_per_window_ms:.2f}, ExtrapolatedTime={extrapolated_mins:.2f}, Status={status}")
    
    # Return status code
    sys.exit(0 if status == "Passed" else 1)

# -------------------------------------------------------------
# Main Training Logic
# -------------------------------------------------------------
def train_model(args):
    # Set seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Detect data directory (Kaggle vs local)
    kaggle_dir = Path("/kaggle/input/birdclef-2026")
    kaggle_comp_dir = Path("/kaggle/input/competitions/birdclef-2026")
    if kaggle_dir.exists():
        data_dir = kaggle_dir
        print("Detected Kaggle environment. Loading data from:", data_dir)
    elif kaggle_comp_dir.exists():
        data_dir = kaggle_comp_dir
        print("Detected Kaggle environment. Loading data from:", data_dir)
    else:
        data_dir = Path("data")
        print("Detected local environment. Loading data from:", data_dir)
        
    train_csv_path = data_dir / "train.csv"
    if not train_csv_path.exists():
        print(f"Error: train.csv not found at {train_csv_path}")
        sys.exit(1)
        
    df = pd.read_csv(train_csv_path)
    
    # Extract unique classes
    all_classes = sorted(df['primary_label'].unique())
    
    # Perform deterministic train/val split (identical to prepare_data.py)
    class_counts = df['primary_label'].value_counts()
    single_sample_classes = class_counts[class_counts == 1].index
    
    single_samples = df[df['primary_label'].isin(single_sample_classes)]
    multi_samples = df[~df['primary_label'].isin(single_sample_classes)]
    
    train_multi, val_multi = train_test_split(
        multi_samples,
        test_size=0.2,
        stratify=multi_samples['primary_label'],
        random_state=42
    )
    
    train_df = pd.concat([train_multi, single_samples]).sample(frac=1, random_state=42).reset_index(drop=True)
    val_df = val_multi.sample(frac=1, random_state=42).reset_index(drop=True)

    # Inject offline augmented data if available
    kaggle_aug_csv = Path("/kaggle/input/birdclef-2026-aug-data/train_augmented.csv")
    local_aug_csv = data_dir / "train_augmented.csv"
    aug_csv_path = kaggle_aug_csv if kaggle_aug_csv.exists() else local_aug_csv

    if aug_csv_path.exists():
        print(f"Loading augmented data from {aug_csv_path}")
        aug_df = pd.read_csv(aug_csv_path)
        # Extract only the newly augmented rows
        aug_only_df = aug_df[aug_df['filename'].str.contains("_aug")]
        
        # Prevent data leak: Remove augmented rows derived from validation files
        val_filenames = set(val_df['filename'].unique())
        
        def is_val_leak(fname):
            import re
            orig_fname = re.sub(r'_aug\d+', '', fname)
            return orig_fname in val_filenames
            
        aug_only_df = aug_only_df[~aug_only_df['filename'].apply(is_val_leak)]
        
        # Append to training set
        train_df = pd.concat([train_df, aug_only_df]).sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"Added {len(aug_only_df)} non-leaking augmented samples to train set.")
    else:
        print("No offline augmented data found.")
    
    print(f"Dataset split loaded deterministically:")
    print(f"  Train samples: {len(train_df)}")
    print(f"  Val samples: {len(val_df)}")
    
    # Datasets & Dataloaders
    train_dataset = BirdDataset(train_df, data_dir=data_dir, is_train=True, classes=all_classes, use_pink_noise=args.pink_noise)
    val_dataset = BirdDataset(val_df, data_dir=data_dir, is_train=False, classes=all_classes, use_pink_noise=0)
    
    # Using small dataloader for local quick validation, but Kaggle will run full
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    # Instantiate Model
    model = BirdClassifier(backbone_name=args.backbone, pretrained=True)
    model.to(device)
    
    criterion = AsymmetricLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    # Instantiate augmentations and scaler
    specaugment = SpecAugment(freq_mask_param=15, time_mask_param=35).to(device)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == 'cuda')
    
    best_val_auc = 0.0
    start_time = time.time()
    
    print("Starting training loop...")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            # Check elapsed time for 20-min early termination
            elapsed_time = time.time() - start_time
            if elapsed_time > args.time_limit:
                print(f"\n[ALERT] Reached maximum training time limit of {args.time_limit} seconds (20 mins). Terminating training early.")
                break
                
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Apply SpecAugment on GPU during training
            if args.specaugment:
                inputs = specaugment(inputs)
                
            # Apply MixUp on GPU during training
            if args.mixup and np.random.rand() < 0.5:
                inputs, targets = mixup_data(inputs, targets, alpha=0.4, device=device)
            
            optimizer.zero_grad()
            
            # Forward pass with AMP autocast
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == 'cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            
        # Check elapsed time again
        elapsed_time = time.time() - start_time
        if elapsed_time > args.time_limit:
            # We break out of epoch loop
            break
            
        # Validation epoch
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_trues = []
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                # Forward pass with AMP autocast during validation
                with torch.cuda.amp.autocast(enabled=args.amp and device.type == 'cuda'):
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    
                val_loss += loss.item()
                
                # Apply sigmoid to get probabilities
                preds = torch.sigmoid(outputs).cpu().numpy()
                all_preds.append(preds)
                all_trues.append(targets.cpu().numpy())
                
        all_preds = np.concatenate(all_preds, axis=0)
        all_trues = np.concatenate(all_trues, axis=0)
        
        val_auc = calculate_competition_metric(all_trues, all_preds)
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val ROC-AUC: {val_auc:.4f} | Elapsed: {elapsed_time:.1f}s")
        
        # Step the scheduler
        scheduler.step()
        
        # Save best checkpoint (Robust Persistence)
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_auc,
                'elapsed_time': elapsed_time,
            }, "checkpoint.pth")
            print(f"  --> Saved new best checkpoint.pth (AUC: {val_auc:.4f})")
            
    # Final cleanup/save
    total_elapsed = time.time() - start_time
    print(f"\nTraining finished in {total_elapsed:.1f}s. Best Val ROC-AUC: {best_val_auc:.4f}")
    
    # Save final metrics JSON file for the experiment runner to parse
    metrics = {
        "best_val_auc": float(best_val_auc),
        "total_epochs_completed": epoch + 1,
        "elapsed_seconds": float(total_elapsed),
        "model_name": args.backbone
    }
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print("Metrics written to metrics.json")
    
    run_inference_and_submission(model, data_dir, device)

def run_inference_and_submission(model, data_dir, device):
    print("\n--- Running Inference and Generating submission.csv ---")
    test_audio_dir = data_dir / "test_audio"
    sample_sub_path = data_dir / "sample_submission.csv"
    
    if not sample_sub_path.exists():
        print(f"sample_submission.csv not found at {sample_sub_path}. Skipping submission generation.")
        return
        
    sample_sub = pd.read_csv(sample_sub_path)
    
    # Check if test_audio exists and contains files.
    # If not, write a dummy submission.csv to pass checks.
    is_submission_run = test_audio_dir.exists() and len(list(test_audio_dir.glob("*.ogg"))) > 0
    if not is_submission_run:
        print("Test audio folder empty or not found (running in training mode). Writing dummy submission.csv.")
        sample_sub.to_csv("submission.csv", index=False)
        return
        
    # Load best checkpoint if available
    if os.path.exists("checkpoint.pth"):
        print("Loading weights from checkpoint.pth...")
        checkpoint = torch.load("checkpoint.pth", map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
    model.eval()
    
    classes = list(sample_sub.columns[1:])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    
    # Map row_id to file_id and segment timestamp
    audio_segments = {}
    for idx, row in sample_sub.iterrows():
        row_id = row['row_id']
        parts = row_id.rsplit('_', 1)
        file_id = parts[0]
        end_sec = int(parts[1])
        
        if file_id not in audio_segments:
            audio_segments[file_id] = []
        audio_segments[file_id].append((end_sec, row_id))
        
    # Setup GPU spectrogram computation
    mel_transform = T.MelSpectrogram(
        sample_rate=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        f_min=F_MIN,
        f_max=F_MAX
    ).to(device)
    amplitude_to_db = T.AmplitudeToDB().to(device)
    
    results = []
    for file_id, segments in audio_segments.items():
        # Look for the file in the test_audio directory
        audio_path = test_audio_dir / f"{file_id}.ogg"
        if not audio_path.exists():
            audio_path = test_audio_dir / f"{file_id}.mp3"
            if not audio_path.exists():
                audio_path = test_audio_dir / f"{file_id}.wav"
                
        if not audio_path.exists():
            print(f"Warning: test audio file {file_id} not found. Predicting flat probabilities.")
            for _, row_id in segments:
                prob_row = {'row_id': row_id}
                for c in classes:
                    prob_row[c] = 1.0 / len(classes)
                results.append(prob_row)
            continue
            
        try:
            # Load audio using torchaudio
            waveform, sr = torchaudio.load(str(audio_path))
            if sr != SR:
                waveform = torchaudio.functional.resample(waveform, sr, SR)
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            waveform = waveform.squeeze(0)
            
            # Process each 5-second window
            for end_sec, row_id in segments:
                start_sample = (end_sec - DURATION) * SR
                end_sample = end_sec * SR
                
                # Crop
                segment_wf = waveform[start_sample:end_sample]
                target_len = SR * DURATION
                if len(segment_wf) < target_len:
                    pad_len = target_len - len(segment_wf)
                    segment_wf = torch.nn.functional.pad(segment_wf, (0, pad_len))
                elif len(segment_wf) > target_len:
                    segment_wf = segment_wf[:target_len]
                    
                with torch.no_grad():
                    # Compute log-mel spectrogram on GPU
                    mel_spec = mel_transform(segment_wf.unsqueeze(0).to(device))
                    mel_spec_db = amplitude_to_db(mel_spec)
                    
                    # Normalize
                    mean = mel_spec_db.mean()
                    std = mel_spec_db.std() + 1e-6
                    mel_spec_db = (mel_spec_db - mean) / std
                    
                    # Model inference
                    output = model(mel_spec_db.unsqueeze(0))
                    probs = torch.sigmoid(output).squeeze(0).cpu().numpy()
                    
                prob_row = {'row_id': row_id}
                for c in classes:
                    prob_row[c] = float(probs[class_to_idx[c]])
                results.append(prob_row)
                
        except Exception as e:
            print(f"Error processing test file {file_id}: {e}")
            for _, row_id in segments:
                prob_row = {'row_id': row_id}
                for c in classes:
                    prob_row[c] = 1.0 / len(classes)
                results.append(prob_row)
                
    # Create final dataframe
    sub_df = pd.DataFrame(results)
    sub_df = sub_df[sample_sub.columns]
    sub_df.to_csv("submission.csv", index=False)
    print("Saved submission.csv successfully!")

# -------------------------------------------------------------
# Entry Point
# -------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BirdCLEF 2026 Model Training & Benchmarking")
    parser.add_argument("--backbone", type=str, default="resnet34", help="Timm model backbone")
    parser.add_argument("--benchmark", action="store_true", help="Run CPU inference benchmark instead of training")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--time-limit", type=int, default=1200, help="Max time limit in seconds (default 20 mins)")
    parser.add_argument("--amp", type=int, default=1, help="Use Automatic Mixed Precision (1=True, 0=False)")
    parser.add_argument("--mixup", type=int, default=0, help="Use MixUp (1=True, 0=False)")
    parser.add_argument("--specaugment", type=int, default=0, help="Use SpecAugment (1=True, 0=False)")
    parser.add_argument("--pink-noise", type=int, default=0, help="Use Pink Noise (1=True, 0=False)")
    parser.add_argument("--wd", type=float, default=1e-2, help="Weight decay")
    
    args = parser.parse_args()
    
    if args.benchmark:
        run_cpu_benchmark(args.backbone)
    else:
        train_model(args)
