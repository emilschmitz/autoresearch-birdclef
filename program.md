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
- To maintain a fast iteration cycle, training is limited to **10% of maximum time (max 20 minutes)**. `train.py` must contain a time-based early stopping check to stop training at the 20-minute mark and save the best weights/metrics. This 20-minute limit is a proxy; do not test configurations or architectures (e.g., down-scaled backbones) if you know that a full, multi-hour training run with that configuration is unlikely to perform better.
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
| effnet_b3 | 2026-05-26 | EfficientNet-B3 with AMP + fast IO | 0.9483 | 0.9482 | Discard | Reverted |
| best_model | 2026-05-27 | Best Model (EfficientNet-B3) | 0.9483 | 0.9482 | Discard | Reverted |
| faster_resnet34 | 2026-05-27 | resnet34 + torchaudio + batch size 64 + lr 5e-4 | 0.9483 | 0.9455 | Discard | Reverted |
| effnet_b1_ns | 2026-05-27 | tf_efficientnet_b1_ns backbone | 0.9483 | 0.9467 | Discard | Reverted |
| asym_loss | 2026-05-27 | Asymmetric Loss and resnet34 | 0.9483 | 0.9494 | Keep | Commit 67d5b6c |
| asym_mixup | 2026-05-27 | Asymmetric Loss + Mixup | 0.9494 | 0.9449 | Discard | Reverted |
| densenet121 | 2026-05-27 | DenseNet-121 backbone | 0.9494 | 0.9446 | Discard | Reverted |
| onecycle_lr | 2026-05-27 | OneCycleLR Scheduler with ResNet-34 | 0.9494 | 0.9471 | Discard | Reverted |
| n_mels_160 | 2026-05-27 | Increase N_MELS to 160 | 0.9494 | 0.9484 | Discard | Reverted |
| wd_1e1 | 2026-05-27 | Weight decay 1e-1 | 0.9494 | 0.9477 | Discard | Reverted |
| noise_specaug | 2026-05-27 | Gaussian Noise + enhanced SpecAugment | 0.9494 | 0.9458 | Discard | Reverted |
| cyclic_pad | 2026-05-27 | Cyclic padding instead of zero padding | 0.9494 | 0.9495 | Keep | Commit 8cffa52 |
| pink_noise_resnet34 | 2026-05-27 | ResNet-34 + Pink Noise Augmentation | 0.9495 | 0.9447 | Discard | Reverted |
| pink_noise_specaug | 2026-05-27 | ResNet-34 + Pink Noise + SpecAugment | 0.9495 | 0.9451 | Discard | Reverted |
| pink_noise_mixup | 2026-05-27 | ResNet-34 + Pink Noise + Mixup | 0.9495 | 0.9326 | Discard | Reverted |
| pink_noise_resnet50 | 2026-05-27 | ResNet-50 + Pink Noise Augmentation | 0.9495 | 0.9374 | Discard | Reverted |
| pink_noise_effnet_b3 | 2026-05-27 | EfficientNet-B3 + Pink Noise Augmentation | 0.9495 | 0.9456 | Discard | Reverted |
| pink_noise_softer | 2026-05-27 | ResNet-34 + Softer Pink Noise (SNR 30-50 dB) | 0.9495 | 0.9380 | Discard | Reverted |
| pink_noise_lr5e4 | 2026-05-27 | ResNet-34 + Softer Pink Noise + LR 5e-4 | 0.9495 | 0.9437 | Discard | Reverted |
| pink_noise_wd1e3 | 2026-05-27 | ResNet-34 + Softer Pink Noise + WD 1e-3 | 0.9495 | 0.9446 | Discard | Reverted |
| effnet_b2_pink | 2026-05-27 | EfficientNet-B2 + Softer Pink Noise Augmentation | 0.9495 | 0.9472 | Discard | Reverted |
| resnet50_pink | 2026-05-27 | ResNet-50 + Softer Pink Noise Augmentation | 0.9495 | 0.9456 | Discard | Reverted |
| mixup_specaug | 2026-05-28 | Added mixup and specaugment defaults=1 | 0.9495 | 0.9447 | Discard | Reverted |
| train_aug_data | 2026-05-28 | Train with offline augmented data | 0.9495 | 0.9523 | Keep | Commit 2fa31d5 |
| sed_real_noise_v1 | 2026-06-01 | Advanced SED with heavy 0-20 SNR real background noise | 0.9523 | 0.9444 | Keep | Wait for LB evaluation |
| sed_convnext_nano | 2026-06-01 | Switch backbone to convnext_nano with real noise | 0.9444 | 0.5048 | Discard | ImageNet weights reset on 1-chan |
| sed_resnet34_real_noise | 2026-06-01 | resnet34 with REAL background noise datasets | 0.9523 | 0.9404 | Discard | Reverted |
