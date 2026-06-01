import os
import subprocess
import time

def run_cmd(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

kernels = [
    ("esedx12/birdclef-submit-resnet34", "ResNet-34 V3"),
    ("esedx12/birdclef-submit-effnetb3", "EfficientNet-B3 V3"),
    ("esedx12/birdclef-submit-ensemble", "Ensemble V3")
]

for kernel_id, desc in kernels:
    while True:
        status = run_cmd(f"uv run kaggle kernels status {kernel_id}").strip()
        print(f"{kernel_id}: {status}")
        if "COMPLETE" in status:
            print(f"Submitting {kernel_id} to competition...")
            res = run_cmd(f'uv run kaggle competitions submit -c birdclef-2026 -k "{kernel_id}" -v 3 -f "submission.csv" -m "{desc}"')
            print(res)
            break
        elif "ERROR" in status:
            print(f"Kernel {kernel_id} failed!")
            break
        time.sleep(10)
print("All submissions dispatched!")
