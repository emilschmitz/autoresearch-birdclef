# Model CPU Inference Benchmarks

This file keeps track of CPU inference speeds for each model architecture tested. The competition has a strict **90-minute limit** on CPU-only inference for the hidden test set (~600 1-minute files, representing 7,200 5-second evaluation windows).

Before training any new model, the AI agent must run the model in benchmark mode, extrapolate the results to the full 7,200 windows, check if it finishes in **under 85 minutes** (safety buffer included), and record the results here.

| Model Architecture | Parameters | CPU Time per 5s window (ms) | Extrapolated Inference Time (mins) | Max Target (mins) | Status | Benchmark Date | Notes |
|---|---|---|---|---|---|---|---|
| efficientnet_b0 | - | 78.75 ms | 9.45 mins | 85.0 mins | Passed | 2026-05-26 14:39:22 | Auto-benchmarked |
| resnet34 | - | 52.73 ms | 6.33 mins | 85.0 mins | Passed | 2026-05-26 16:10:55 | Auto-benchmarked |
| efficientnet_b3 | - | 119.74 ms | 14.37 mins | 85.0 mins | Passed | 2026-05-26 21:24:11 | Auto-benchmarked |
| tf_efficientnet_b1_ns | - | 202.18 ms | 24.26 mins | 85.0 mins | Passed | 2026-05-27 12:00:00 | Auto-benchmarked |
| efficientnet_b2 | - | 39.57 ms | 4.75 mins | 85.0 mins | Passed | 2026-05-27 09:21:54 | Auto-benchmarked |
| densenet121 | - | 60.90 ms | 7.31 mins | 85.0 mins | Passed | 2026-05-27 09:23:08 | Auto-benchmarked |
| resnet50 | - | 74.49 ms | 8.94 mins | 85.0 mins | Passed | 2026-05-27 13:48:18 | Auto-benchmarked |
