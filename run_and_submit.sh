#!/bin/bash
set -e

# Default to "best" if no argument is passed
MODE=${1:-best}

if [ "$MODE" = "baseline" ]; then
    echo "=== Starting AutoResearch Baseline Run (EfficientNet-B0) ==="
    uv run run_experiment.py --name baseline --desc "Baseline EfficientNet-B0" --backbone efficientnet_b0
elif [ "$MODE" = "best" ]; then
    echo "=== Starting AutoResearch Best Model Run (ResNet-34 + CosineLR) ==="
    uv run run_experiment.py --name cosine_resnet34 --desc "ResNet-34 with Cosine Annealing" --backbone resnet34
else
    echo "Unknown mode: $MODE. Choose 'baseline' or 'best'."
    exit 1
fi

echo "=== Submitting Completed Run to Competition ==="
./submit.sh
