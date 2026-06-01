import os
import subprocess
import time

def run_cmd(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

kernels = [
    "esedx12/birdclef-2026-cv-resnet34",
    "esedx12/birdclef-2026-cv-efficientnet-b3",
    "esedx12/birdclef-cv-tfeffnetb1ns"
]

print("Waiting for all kernels to complete...")
while True:
    all_done = True
    for kernel in kernels:
        status = run_cmd(f"uv run kaggle kernels status {kernel}").strip()
        print(f"{kernel}: {status}")
        if "RUNNING" in status or "QUEUED" in status or "unknown" in status.lower() or "not found" in status.lower():
            all_done = False
    
    if all_done:
        break
    print("Waiting 30 seconds...")
    time.sleep(30)

print("\nAll kernels completed! Downloading outputs...")
os.makedirs("final_weights", exist_ok=True)
for kernel in kernels:
    print(f"Downloading {kernel}...")
    run_cmd(f"uv run kaggle kernels output {kernel} -p final_weights")

print("Done! Weights are in the final_weights directory.")
