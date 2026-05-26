# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas",
#     "scikit-learn",
#     "kaggle",
# ]
# ///

import os
import subprocess
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

def run_cmd(cmd):
    print(f"Running: {cmd}")
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Error executing command: {res.stderr}")
        raise RuntimeError(res.stderr)
    return res.stdout

def main():
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # 1. Download metadata files
    metadata_files = ["train.csv", "sample_submission.csv", "taxonomy.csv"]
    for f in metadata_files:
        dest = data_dir / f
        if not dest.exists():
            print(f"Downloading {f} from Kaggle...")
            run_cmd(f"kaggle competitions download -c birdclef-2026 -f {f} -p {data_dir}")
            # The download command might download a zip file of that specific file or the raw file.
            # Usually kaggle CLI downloads single files as zip. Let's check and unzip if needed.
            zip_file = data_dir / f"{f}.zip"
            if zip_file.exists():
                print(f"Unzipping {zip_file}...")
                run_cmd(f"unzip -o {zip_file} -d {data_dir}")
                zip_file.unlink() # remove zip
        else:
            print(f"{f} already exists.")

    # 2. Read train.csv and create a stratified split
    train_csv_path = data_dir / "train.csv"
    if not train_csv_path.exists():
        raise FileNotFoundError(f"Could not find train.csv at {train_csv_path}")
        
    df = pd.read_csv(train_csv_path)
    print(f"Total training samples: {len(df)}")
    print(f"Total unique bird species (primary_label): {df['primary_label'].nunique()}")

    # Stratified split: split by primary_label. 
    # Some classes might only have 1 sample. We will isolate classes with 1 sample
    # and put them in the training split, and split the rest.
    class_counts = df['primary_label'].value_counts()
    single_sample_classes = class_counts[class_counts == 1].index
    
    single_samples = df[df['primary_label'].isin(single_sample_classes)]
    multi_samples = df[~df['primary_label'].isin(single_sample_classes)]
    
    # Split the multi-sample classes
    train_multi, val_multi = train_test_split(
        multi_samples,
        test_size=0.2,
        stratify=multi_samples['primary_label'],
        random_state=42
    )
    
    # Combine single samples back to train split
    train_df = pd.concat([train_multi, single_samples]).sample(frac=1, random_state=42).reset_index(drop=True)
    val_df = val_multi.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Split completed:")
    print(f"  Train split size: {len(train_df)}")
    print(f"  Val split size: {len(val_df)}")
    
    train_df.to_csv(data_dir / "train_split.csv", index=False)
    val_df.to_csv(data_dir / "val_split.csv", index=False)
    print(f"Saved splits to {data_dir / 'train_split.csv'} and {data_dir / 'val_split.csv'}")

    # 3. Download a small set of audio files for local testing/debugging
    # We download the first 5 audio files from the validation set
    print("Downloading a few audio files for local validation benchmarking/testing...")
    downloaded_count = 0
    for idx, row in val_df.iterrows():
        audio_path = row['filename'] # e.g. "1161364/iNat1216197.ogg"
        local_audio_dest = data_dir / "train_audio" / audio_path
        if not local_audio_dest.exists():
            local_audio_dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                kaggle_file_path = f"train_audio/{audio_path}"
                print(f"Downloading sample {kaggle_file_path}...")
                run_cmd(f"kaggle competitions download -c birdclef-2026 -f {kaggle_file_path} -p {local_audio_dest.parent}")
                zip_path = local_audio_dest.parent / f"{Path(audio_path).name}.zip"
                if zip_path.exists():
                    # Kaggle CLI might download it as a zip
                    run_cmd(f"unzip -o {zip_path} -d {local_audio_dest.parent}")
                    zip_path.unlink()
                downloaded_count += 1
            except Exception as e:
                print(f"Warning: Could not download {kaggle_file_path}: {e}")
        else:
            downloaded_count += 1
            
        if downloaded_count >= 5:
            break
            
    print("Setup completed successfully!")

if __name__ == "__main__":
    main()
