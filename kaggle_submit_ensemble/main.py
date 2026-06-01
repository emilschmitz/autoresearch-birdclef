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
import argparse
import pandas as pd
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torchaudio.transforms as T
import soundfile as sf
import librosa

SR = 32000
DURATION = 5
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
F_MIN = 50
F_MAX = 15000
NUM_CLASSES = 234

class BirdClassifier(nn.Module):
    def __init__(self, backbone_name='resnet34'):
        super().__init__()
        import timm
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            in_chans=1,
            num_classes=NUM_CLASSES
        )

    def forward(self, x):
        return self.backbone(x)

def run_ensemble_submission(args):
    print("--- Starting CPU Ensemble Inference ---")
    device = torch.device("cpu")
    
    data_dir = Path("data")
    if Path("/kaggle/input/birdclef-2026").exists():
        data_dir = Path("/kaggle/input/birdclef-2026")
    elif Path("/kaggle/input/competitions/birdclef-2026").exists():
        data_dir = Path("/kaggle/input/competitions/birdclef-2026")

    sample_sub_path = data_dir / "sample_submission.csv"
    if not sample_sub_path.exists():
        print(f"Error: sample_submission.csv not found at {sample_sub_path}")
        sys.exit(1)
        
    sample_sub = pd.read_csv(sample_sub_path)
    classes = list(sample_sub.columns[1:])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    backbones = args.backbones.split(",")
    checkpoints = args.checkpoints.split(",")
    
    if len(backbones) != len(checkpoints):
        print("Error: Number of backbones must match number of checkpoints.")
        sys.exit(1)

    models = []
    for bb, cp in zip(backbones, checkpoints):
        print(f"Loading {bb} from {cp}...")
        model = BirdClassifier(backbone_name=bb)
        model.to(device)
        
        cp_path = Path(cp)
        if not cp_path.exists():
            import glob
            # Try finding it in Kaggle inputs
            matches = glob.glob(f"/kaggle/input/**/{cp_path.name}", recursive=True)
            if matches:
                cp_path = Path(matches[0])
                
        if cp_path.exists():
            print(f"Found checkpoint at {cp_path}")
            checkpoint = torch.load(cp_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            print(f"Error: Could not find checkpoint {cp}")
            
        model.eval()
        models.append(model)

    test_soundscapes_dir = data_dir / "test_soundscapes"
    if not test_soundscapes_dir.exists():
        test_soundscapes_dir = data_dir / "test_audio"
    
    is_submission_run = test_soundscapes_dir.exists() and (
        len(list(test_soundscapes_dir.glob("*.ogg"))) > 0 or
        len(list(test_soundscapes_dir.glob("*.mp3"))) > 0 or
        len(list(test_soundscapes_dir.glob("*.wav"))) > 0
    )

    if not is_submission_run:
        print("Test soundscapes directory empty or not found. Generating dummy submission.csv.")
        sample_sub.to_csv("submission.csv", index=False)
        return

    audio_segments = {}
    for idx, row in sample_sub.iterrows():
        row_id = row['row_id']
        parts = row_id.rsplit('_', 1)
        file_id = parts[0]
        end_sec = int(parts[1])
        if file_id not in audio_segments:
            audio_segments[file_id] = []
        audio_segments[file_id].append((end_sec, row_id))

    mel_transform = T.MelSpectrogram(
        sample_rate=SR, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, f_min=F_MIN, f_max=F_MAX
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
                    prob_row[c] = 1.0 / len(classes)
                results.append(prob_row)
            continue

        try:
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
                    
                    # Ensemble averaging
                    all_probs = []
                    for model in models:
                        output = model(mel_spec_db.unsqueeze(0))
                        probs = torch.sigmoid(output).squeeze(0).numpy()
                        all_probs.append(probs)
                    
                    avg_probs = np.mean(all_probs, axis=0)


                prob_row = {'row_id': row_id}
                for c in classes:
                    if c in train_class_to_idx:
                        prob_row[c] = float(avg_probs[train_class_to_idx[c]])
                    else:
                        prob_row[c] = 0.0
                results.append(prob_row)


        except Exception as e:
            print(f"Error processing test file {file_id}: {e}")
            for _, row_id in segments:
                prob_row = {'row_id': row_id}
                for c in classes:
                    prob_row[c] = 1.0 / len(classes)
                results.append(prob_row)

    sub_df = pd.DataFrame(results)
    sub_df = sub_df[sample_sub.columns]
    sub_df.to_csv("submission.csv", index=False)
    print("Saved submission.csv successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", type=str, required=True, help="Comma separated list of backbones")
    parser.add_argument("--checkpoints", type=str, required=True, help="Comma separated list of checkpoints")
    args = parser.parse_args([
        "--backbones", "resnet34,efficientnet_b3,resnet50,efficientnet_b2", 
        "--checkpoints", "/kaggle/input/birdclef-2026-cv-resnet34/resnet34_final.pth,/kaggle/input/birdclef-2026-cv-efficientnet-b3/efficientnet_b3_final.pth,/kaggle/input/birdclef-2026-cv-resnet50/resnet50_final.pth,/kaggle/input/birdclef-2026-cv-efficientnet-b2/efficientnet_b2_final.pth"
    ])
    run_ensemble_submission(args)
