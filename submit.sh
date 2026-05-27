#!/bin/bash
# Submit the latest run of our kernel to the BirdCLEF 2026 competition

KERNEL_ID="esedx12/birdclef-2026-autoresearch-v2"

if [ -f latest_version.txt ]; then
    VERSION=$(cat latest_version.txt)
    echo "Submitting the output of kernel ${KERNEL_ID} version ${VERSION} to the BirdCLEF 2026 competition..."
    kaggle competitions submit -c birdclef-2026 -k "$KERNEL_ID" -v "$VERSION" -f submission.csv -m "AutoResearch submission"
else
    echo "Error: latest_version.txt not found. Cannot submit without version number."
    exit 1
fi
