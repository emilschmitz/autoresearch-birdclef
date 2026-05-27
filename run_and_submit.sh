#!/bin/bash
set -e

echo "=== Starting AutoResearch Run and Submission ==="
# 1. Run the ResNet-34 experiment and wait for it to complete
uv run run_experiment.py --name cosine_resnet34 --desc "ResNet-34 with Cosine Annealing" --backbone resnet34

echo "=== Submitting Completed Run to Competition ==="
# 2. Submit the resulting kernel output to the competition
./submit.sh
