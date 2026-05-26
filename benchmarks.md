# Model CPU Inference Benchmarks

This file keeps track of CPU inference speeds for each model architecture tested. The competition has a strict **90-minute limit** on CPU-only inference for the hidden test set (~600 1-minute files, representing 7,200 5-second evaluation windows).

Before training any new model, the AI agent must run the model in benchmark mode, extrapolate the results to the full 7,200 windows, check if it finishes in **under 85 minutes** (safety buffer included), and record the results here.

| Model Architecture | Parameters | CPU Time per 5s window (ms) | Extrapolated Inference Time (mins) | Max Target (mins) | Status | Benchmark Date | Notes |
|---|---|---|---|---|---|---|---|
