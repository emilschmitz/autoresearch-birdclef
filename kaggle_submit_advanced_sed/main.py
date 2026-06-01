import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
import glob

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
SR = 32000
DURATION = 5
NUM_CLASSES = 234

# -------------------------------------------------------------
# SED Model Definition
# -------------------------------------------------------------
class SEDModel(nn.Module):
    def __init__(self, backbone_name='resnet34', pretrained=False):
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
        self.att = nn.Conv1d(self.in_features, NUM_CLASSES, kernel_size=1, stride=1, padding=0, bias=True)
        self.cla = nn.Conv1d(self.in_features, NUM_CLASSES, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        x = self.backbone(x)
        x = torch.mean(x, dim=2)
        x = F.relu(self.fc1(x.transpose(1, 2))).transpose(1, 2)
        att = torch.softmax(torch.clamp(self.att(x), -10, 10), dim=-1)
        cla = torch.sigmoid(self.cla(x))
        clipwise = torch.sum(att * cla, dim=-1)
        return clipwise

def run_submission():
    device = torch.device("cpu")
    
    kaggle_dir = Path("/kaggle/input/birdclef-2026")
    kaggle_comp_dir = Path("/kaggle/input/competitions/birdclef-2026")
    data_dir = kaggle_dir if kaggle_dir.exists() else (kaggle_comp_dir if kaggle_comp_dir.exists() else Path("data"))
    
    sample_sub_path = data_dir / "sample_submission.csv"
    if not sample_sub_path.exists():
        # Handle training environment mock
        mock_sub = pd.DataFrame({"row_id": ["test_0_5"], "bird": [0.0]})
        mock_sub.to_csv("submission.csv", index=False)
        return
        
    sample_sub = pd.read_csv(sample_sub_path)
    classes = list(sample_sub.columns[1:])
    
    model = SEDModel(backbone_name='resnet34')
    
    # Locate checkpoint
    checkpoint_path = None
    matches = glob.glob("/kaggle/input/**/resnet34_sed_final.pth", recursive=True)
    if matches:
        checkpoint_path = Path(matches[0])
    elif Path("resnet34_sed_final.pth").exists():
        checkpoint_path = Path("resnet34_sed_final.pth")
            
    if checkpoint_path:
        print(f"Loading {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict)
    
    model.to(device).eval()
    
    mel_transform = T.MelSpectrogram(
        sample_rate=SR, n_fft=2048, hop_length=512, n_mels=128, f_min=50, f_max=15000
    ).to(device)
    amplitude_to_db = T.AmplitudeToDB().to(device)
    
    test_audio_dir = data_dir / "test_soundscapes"
    if not test_audio_dir.exists():
        test_audio_dir = data_dir / "test_audio"
        
    if not test_audio_dir.exists() or not any(test_audio_dir.iterdir()):
        sample_sub.to_csv("submission.csv", index=False)
        return

    results = []
    file_to_segments = {}
    for rid in sample_sub['row_id']:
        fid, end_s = rid.rsplit('_', 1)
        if fid not in file_to_segments: file_to_segments[fid] = []
        file_to_segments[fid].append((int(end_s), rid))

    for fid, segments in file_to_segments.items():
        audio_path = test_audio_dir / f"{fid}.ogg"
        if not audio_path.exists(): audio_path = test_audio_dir / f"{fid}.mp3"
        if not audio_path.exists(): continue
        
        try:
            waveform, _sr = torchaudio.load(audio_path)
            if waveform.shape[0] > 1: waveform = waveform.mean(0, keepdim=True)
            if _sr != SR:
                waveform = T.Resample(_sr, SR)(waveform)
            
            for end_s, rid in segments:
                start_f = (end_s - DURATION) * SR
                end_f = end_s * SR
                chunk = waveform[:, start_f:end_f]
                
                if chunk.shape[1] < SR * DURATION:
                    chunk = F.pad(chunk, (0, SR * DURATION - chunk.shape[1]))
                elif chunk.shape[1] > SR * DURATION:
                    chunk = chunk[:, :SR * DURATION]
                
                with torch.no_grad():
                    mel = mel_transform(chunk)
                    mel = amplitude_to_db(mel)
                    mel = (mel - mel.mean()) / (mel.std() + 1e-6)
                    output = model(mel.unsqueeze(0))
                    probs = output.squeeze(0).numpy()
                
                res = {'row_id': rid}
                for i, c in enumerate(classes):
                    res[c] = float(probs[i])
                results.append(res)
                
        except Exception as e:
            print(f"Error {fid}: {e}")
            for _, rid in segments:
                res = {'row_id': rid}
                for c in classes: res[c] = 0.0
                results.append(res)

    sub_df = pd.DataFrame(results)
    if not sub_df.empty:
        sub_df = sub_df[["row_id"] + classes]
        sub_df.to_csv("submission.csv", index=False)
    else:
        sample_sub.to_csv("submission.csv", index=False)

if __name__ == "__main__":
    run_submission()
