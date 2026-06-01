# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas",
#     "soundfile",
#     "librosa",
#     "audiomentations",
# ]
# ///

import os
os.system("pip install audiomentations")
import random
import pandas as pd
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from audiomentations import Compose, AddGaussianNoise, TimeStretch, PitchShift, Shift
import multiprocessing
from functools import partial
from tqdm import tqdm

SR = 32000
UPSAMPLE_TARGET = 150 # Target number of samples per class
MAX_AUGMENT_PER_FILE = 5 # Don't augment the same file too many times to prevent overfitting

augment = Compose([
    AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.5),
    TimeStretch(min_rate=0.8, max_rate=1.25, p=0.5),
    PitchShift(min_semitones=-3, max_semitones=3, p=0.5),
    Shift(p=0.5),
])

def process_row(args, base_dir, out_dir):
    idx, row, aug_idx = args
    audio_path = os.path.join(base_dir, "train_audio", row['filename'])
    
    try:
        # Load audio
        waveform, sr = librosa.load(audio_path, sr=SR)
        
        # Augment
        aug_waveform = augment(samples=waveform, sample_rate=SR)
        
        # Create output filename
        orig_filename = Path(row['filename'])
        new_filename = f"{orig_filename.parent}/{orig_filename.stem}_aug{aug_idx}.ogg"
        out_path = os.path.join(out_dir, new_filename)
        
        # Ensure dir exists
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        
        # Save
        sf.write(out_path, aug_waveform, SR, format='ogg', subtype='vorbis')
        
        # Return new row
        new_row = row.copy()
        new_row['filename'] = new_filename
        return new_row
        
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def main():
    import glob
    
    print("Contents of /kaggle/input/:")
    os.system("ls -la /kaggle/input/")
    print("Contents of /kaggle/input/birdclef-2026/ (if exists):")
    os.system("ls -la /kaggle/input/birdclef-2026/")
    
    # Try to find train.csv in Kaggle input directories
    kaggle_csvs = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    if kaggle_csvs:
        train_csv_path = kaggle_csvs[0]
        base_dir = os.path.dirname(train_csv_path)
    else:
        # Fallback to local
        base_dir = "data"
        train_csv_path = os.path.join(base_dir, "train.csv")
        
    out_dir = "train_audio_aug"
    df = pd.read_csv(train_csv_path)
    
    class_counts = df['primary_label'].value_counts()
    
    tasks = []
    
    # Identify classes that need upsampling
    for label, count in class_counts.items():
        if count < UPSAMPLE_TARGET:
            needed = UPSAMPLE_TARGET - count
            class_df = df[df['primary_label'] == label]
            
            # How many times do we need to augment each existing file?
            # E.g. needed = 100, count = 20 -> we need to augment each file 5 times
            files_to_augment = []
            while needed > 0:
                # Add all files from this class
                for _, row in class_df.iterrows():
                    if needed <= 0:
                        break
                    files_to_augment.append(row)
                    needed -= 1
                    
            # Count occurrences of each file to assign aug_idx
            file_counts = {}
            for row in files_to_augment:
                fname = row['filename']
                file_counts[fname] = file_counts.get(fname, 0) + 1
                if file_counts[fname] <= MAX_AUGMENT_PER_FILE:
                    tasks.append((0, row, file_counts[fname]))
    
    print(f"Total files to augment: {len(tasks)}")
    
    # Process in parallel
    pool = multiprocessing.Pool(processes=multiprocessing.cpu_count())
    func = partial(process_row, base_dir=base_dir, out_dir=out_dir)
    
    results = []
    for res in tqdm(pool.imap_unordered(func, tasks), total=len(tasks)):
        if res is not None:
            results.append(res)
            
    pool.close()
    pool.join()
    
    if len(results) > 0:
        aug_df = pd.DataFrame(results)
        
        # Combine original and augmented
        combined_df = pd.concat([df, aug_df], ignore_index=True)
        
        # Save combined csv
        combined_df.to_csv("train_augmented.csv", index=False)
        print(f"Saved train_augmented.csv with {len(combined_df)} rows (original: {len(df)})")
    else:
        print("No augmentations generated.")

if __name__ == "__main__":
    main()
