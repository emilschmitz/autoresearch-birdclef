# BirdCLEF 2026 AutoResearch Instructions and Log

Welcome, AI Research Agent. You are tasked with optimizing a machine learning model to identify wildlife species from passive acoustic monitoring recordings for the Kaggle BirdCLEF 2026 competition.

---

## Core Operational Rules

### 1. File Ownership and Boundaries
- **DO NOT modify `prepare_data.py`** or the validation data split (`data/val_split.csv`). The validation split is **fixed** and must not change to ensure consistent hill-climbing.
- **You are ONLY allowed to modify `train.py`**. You can modify the model architecture, hyperparameters, loss functions, optimizers, learning rate schedules, and any synthetic data generation/augmentation inside `train.py`.
- **Do not write files outside of `/home/emil/autoresearch-birdclef`** (except when downloading temporary tools or reference materials to the `scratch/` directory).

### 2. Search and Download Strategy
- **Primary Source**: Search for winning solutions, public code, or post-competition write-ups from previous BirdCLEF competitions (2021, 2022, 2023, 2024, 2025) using Kaggle search or web tools.
- **Secondary Source**: Machine learning papers, blog posts, and documentation.
- **External Data & Checkpoints**: You are explicitly allowed to download model weights, pre-trained checkpoints, and external datasets (such as BirdCLEF 2024/2025 data or xeno-canto audio recordings) via the Kaggle CLI or other web tools.
- **Organization**: Put any downloaded reference scripts, papers, notebooks, external datasets, and checkpoints into the `scratch/` directory to keep the workspace clean. Do not clutter the main workspace directory.

### 3. CPU Inference Speed Constraint (Critical)
- Kaggle submission notebooks have a strict **90-minute runtime limit** running on **CPU only** for the hidden test set (7,200 5-second evaluation windows).
- **Before training a model**, you MUST run its CPU inference benchmark using `python train.py --benchmark`.
- Extrapolate the benchmark time to the full 7,200 windows. The total extrapolated time must be **under 85 minutes** (to allow a 5-minute safety buffer).
- Log the timing and status in `benchmarks.md`. If the model fails the benchmark, **do not train it**.

### 4. Hill Climbing Loop & Time Budget
- Each experiment is pushed to Kaggle Kernels to run on GPU.
- To maintain a fast iteration cycle, training is limited to **10% of maximum time (max 20 minutes)**. `train.py` must contain a time-based early stopping check to stop training at the 20-minute mark and save the best weights/metrics.
- The training script must implement **robust checkpointing** (`checkpoint.pth`) so that partial runs are saved and can be evaluated.
- Measure your progress using the official competition metric: **macro-averaged ROC-AUC** (skipping classes with no true positive labels).
- **Asynchronous Waiting**: When you launch `python run_experiment.py`, do NOT run it synchronously or block your execution loop. Launch it as a background task. Since it will take around 20 minutes to complete on Kaggle, use your `schedule` tool to set a timer (e.g. 3-5 minutes) and stop calling tools to go idle. The system will automatically wake you up when the runner completes or sends output logs.
- Append every experiment's details and results to the **Experiment Log** below.
- **Git Protocol**:
  - If the experiment successfully finishes and validation ROC-AUC **improves** over the current baseline: commit the changes (`git add train.py && git commit -m "Exp X: description"`).
  - If it does **not improve** or fails: revert the changes (`git checkout train.py`).

---

## Getting Started

1. Set up the dataset split:
   ```bash
   python prepare_data.py
   ```
2. Benchmark your base model:
   ```bash
   python train.py --benchmark
   ```
3. Run your first experiment:
   ```bash
   python run_experiment.py --name baseline
   ```

---

## Experiment Log

| Exp ID | Date | Description | Base ROC-AUC | New ROC-AUC | Decision (Keep/Discard) | Commit Hash / Notes |
|---|---|---|---|---|---|---|
| baseline | 2026-05-26 | Baseline EfficientNet-B0 | 0.0000 | 0.8810 | Keep | Commit 71913fe |
| specaugment_mixup | 2026-05-26 | Add SpecAugment and Mixup | 0.8810 | 0.8634 | Discard | Reverted |
| cosine_lr | 2026-05-26 | Add CosineAnnealingLR scheduler | 0.8810 | 0.8845 | Keep | Commit e08fdfc |
| backbone_resnet34 | 2026-05-26 | Switch backbone to ResNet-34 | 0.8845 | 0.8911 | Keep | Commit fd29fea |
| pcen_n_mels256 | 2026-05-26 | Increase N_MELS to 256 for better frequency resolution | 0.8911 | 0.8854 | Discard | Reverted |
| baseline | 2026-05-26 | Baseline EfficientNet-B0 | 0.8911 | 0.8826 | Discard | Reverted |
| amp_fast_io | 2026-05-26 | Optimized soundfile loading + AMP | 0.8911 | 0.9483 | Keep | Commit adb0f54 |
| specaugment_mixup_v2 | 2026-05-26 | ResNet-34 + AMP + fast IO + SpecAugment + Mixup | 0.9483 | 0.9363 | Discard | Reverted |
