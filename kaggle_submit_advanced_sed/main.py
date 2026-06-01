# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas",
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
import pandas as pd
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
import soundfile as sf
import librosa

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

# -------------------------------------------------------------
# Model Definition
# -------------------------------------------------------------
class SEDModel(nn.Module):
    """
    Sound Event Detection Architecture:
    Backbone -> Frame-wise Logits -> Attention Pooling -> Clip-wise Probabilities
    """
    def __init__(self, backbone_name='tf_efficientnet_b0_ns', pretrained=False):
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
        import torch.nn.functional as F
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
# Inference Logic
# -------------------------------------------------------------
def run_submission(args):
    print("--- Starting CPU Inference Submission Pipeline ---")
    device = torch.device("cpu")
    print(f"Using device: {device}")

    # Detect data directory
    kaggle_dir = Path("/kaggle/input/birdclef-2026")
    kaggle_comp_dir = Path("/kaggle/input/competitions/birdclef-2026")
    if kaggle_dir.exists():
        data_dir = kaggle_dir
    elif kaggle_comp_dir.exists():
        data_dir = kaggle_comp_dir
    else:
        data_dir = Path("data")
    print(f"Data directory: {data_dir}")

    sample_sub_path = data_dir / "sample_submission.csv"
    if not sample_sub_path.exists():
        print(f"Error: sample_submission.csv not found at {sample_sub_path}")
        sys.exit(1)
        
    sample_sub = pd.read_csv(sample_sub_path)
    classes = list(sample_sub.columns[1:])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # Instantiate Model
    model = SEDModel(backbone_name=args.backbone)
    model.to(device)

    # Locate and load the checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        import glob
        # Dynamically search for the specific checkpoint file name in Kaggle inputs
        matches = glob.glob(f"/kaggle/input/**/{checkpoint_path.name}", recursive=True)
        if matches:
            checkpoint_path = Path(matches[0])
            
        if not checkpoint_path.exists():
            # Fallback to Kaggle input dataset paths with the correct name or old 'checkpoint.pth'
            candidates = [
                Path(f"/kaggle/input/birdclef26-best-weights/{checkpoint_path.name}"),
                Path(f"/kaggle/input/birdclef-2026-autoresearch-v2/{checkpoint_path.name}"),
                Path(checkpoint_path.name)
            ]
            matches_old = glob.glob("/kaggle/input/**/checkpoint.pth", recursive=True)
            for m in matches_old:
                candidates.append(Path(m))
                
            for path in candidates:
                if path.exists():
                    checkpoint_path = path
                    break

    if checkpoint_path.exists():
        print(f"Loading weights from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Check if we need to map old model outputs (206 classes) to submission columns (234 classes)
        use_old_mapping = "birdclef26-best-weights" in str(checkpoint_path)
        if use_old_mapping:
            print("Using old class mapping from training classes.")
            train_csv_path = data_dir / "train.csv"
            if not train_csv_path.exists():
                train_csv_path = Path("data/train.csv")
            if train_csv_path.exists():
                train_df = pd.read_csv(train_csv_path)
                train_classes = sorted(train_df["primary_label"].unique())
                train_class_to_idx = {c: i for i, c in enumerate(train_classes)}
            else:
                print("Warning: train.csv not found for mapping fallback!")
                use_old_mapping = False
        else:
            use_old_mapping = False
    else:
        print(f"Error: Checkpoint file not found. Inference will use random weights.")

    model.eval()

    test_soundscapes_dir = data_dir / "test_soundscapes"
    if not test_soundscapes_dir.exists():
        test_soundscapes_dir = data_dir / "test_audio"
    
    is_submission_run = test_soundscapes_dir.exists() and (
        len(list(test_soundscapes_dir.glob("*.ogg"))) > 0 or
        len(list(test_soundscapes_dir.glob("*.mp3"))) > 0 or
        len(list(test_soundscapes_dir.glob("*.wav"))) > 0
    )

    if not is_submission_run:
        print("Test soundscapes directory empty or not found (training/mock mode). Generating dummy submission.csv.")
        sample_sub.to_csv("submission.csv", index=False)
        print("Saved dummy submission.csv successfully!")
        return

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

    # Setup CPU spectrogram transforms
    mel_transform = T.MelSpectrogram(
        sample_rate=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        f_min=F_MIN,
        f_max=F_MAX
    ).to(device)
    amplitude_to_db = T.AmplitudeToDB().to(device)


    train_csv_path = data_dir / "train.csv"
    if not train_csv_path.exists():
        train_csv_path = Path("data/train.csv")
    train_df = pd.read_csv(train_csv_path)
    train_classes = sorted(train_df["primary_label"].unique())
    train_class_to_idx = {c: i for i, c in enumerate(train_classes)}

    results = []
    print("Processing test audio segments...")

    for file_id, segments in audio_segments.items():
        audio_path = test_soundscapes_dir / f"{file_id}.ogg"
        if not audio_path.exists():
            audio_path = test_soundscapes_dir / f"{file_id}.mp3"
            if not audio_path.exists():
                audio_path = test_soundscapes_dir / f"{file_id}.wav"

        if not audio_path.exists():
            for _, row_id in segments:

                prob_row = {'row_id': row_id}
                for c in classes:
                    if c in train_class_to_idx:
                        prob_row[c] = float(probs[train_class_to_idx[c]])
                    else:
                        prob_row[c] = 0.0
                results.append(prob_row)

            continue

        try:
            # Load audio using soundfile
            info = sf.info(audio_path)
            sr = info.samplerate
            num_frames = info.frames
            
            # Read full file for test segment extraction since we process multiple segments per file
            data, loaded_sr = sf.read(audio_path, dtype='float32')
            if len(data.shape) > 1 and data.shape[1] > 1:
                data = np.mean(data, axis=1)
            
            if loaded_sr != SR:
                data = librosa.resample(data, orig_sr=loaded_sr, target_sr=SR)
            
            waveform = torch.tensor(data, dtype=torch.float32)

            for end_sec, row_id in segments:
                start_sample = (end_sec - DURATION) * SR
                end_sample = end_sec * SR
                
                segment_wf = waveform[start_sample:end_sample]
                target_len = SR * DURATION
                if len(segment_wf) < target_len:
                    pad_len = target_len - len(segment_wf)
                    segment_wf = torch.nn.functional.pad(segment_wf, (0, pad_len))
                elif len(segment_wf) > target_len:
                    segment_wf = segment_wf[:target_len]

                with torch.no_grad():
                    mel_spec = mel_transform(segment_wf.unsqueeze(0))
                    mel_spec_db = amplitude_to_db(mel_spec)
                    
                    mean = mel_spec_db.mean()
                    std = mel_spec_db.std() + 1e-6
                    mel_spec_db = (mel_spec_db - mean) / std

                    output = model(mel_spec_db.unsqueeze(0))
                    probs = output.squeeze(0).numpy()


                prob_row = {'row_id': row_id}
                for c in classes:
                    if c in train_class_to_idx:
                        prob_row[c] = float(probs[train_class_to_idx[c]])
                    else:
                        prob_row[c] = 0.0
                results.append(prob_row)


        except Exception as e:
            print(f"Error processing test file {file_id}: {e}")
            for _, row_id in segments:

                prob_row = {'row_id': row_id}
                for c in classes:
                    if c in train_class_to_idx:
                        prob_row[c] = float(probs[train_class_to_idx[c]])
                    else:
                        prob_row[c] = 0.0
                results.append(prob_row)


    # Save final submission
    sub_df = pd.DataFrame(results)
    sub_df = sub_df[sample_sub.columns]
    sub_df.to_csv("submission.csv", index=False)
    print("Saved submission.csv successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BirdCLEF 2026 CPU Inference Submission Script")
    parser.add_argument("--backbone", type=str, default="tf_efficientnet_b0_ns", help="Timm model backbone")
    parser.add_argument("--checkpoint", type=str, default="checkpoint.pth", help="Path to checkpoint weights")
    args = parser.parse_args(["--backbone", "tf_efficientnet_b0_ns", "--checkpoint", "/kaggle/input/birdclef-advanced-sed-seed2026/tf_efficientnet_b0_ns_sed_final.pth"])
    
    run_submission(args)
