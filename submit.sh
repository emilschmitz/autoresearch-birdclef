#!/bin/bash
# Submit the latest run of our kernel to the BirdCLEF 2026 competition

KERNEL_ID="esedx12/birdclef-2026-autoresearch-v2"

echo "Submitting the output of kernel ${KERNEL_ID} to the BirdCLEF 2026 competition..."
kaggle competitions submit -c birdclef-2026 -k "$KERNEL_ID" -f submission.csv -m "AutoResearch submission"
