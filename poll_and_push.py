import os
import subprocess
import time

def run_cmd(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

while True:
    status1 = run_cmd("uv run kaggle kernels status esedx12/birdclef-2026-cv-resnet34")
    status2 = run_cmd("uv run kaggle kernels status esedx12/birdclef-2026-cv-efficientnet-b3")
    print(f"resnet34: {status1.strip()}")
    print(f"efficientnet_b3: {status2.strip()}")
    
    if "COMPLETE" in status1 or "ERROR" in status1 or "COMPLETE" in status2 or "ERROR" in status2:
        print("A slot opened up! Pushing the third kernel...")
        os.chdir("kaggle_cv_tf_efficientnet_b1_ns")
        print(run_cmd("uv run kaggle kernels push --accelerator NvidiaTeslaT4"))
        break
    time.sleep(30)
