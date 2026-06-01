import os
import subprocess
import time

def run_cmd(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout

while True:
    status1 = run_cmd("uv run kaggle kernels status esedx12/birdclef-2026-cv-effnetb2").strip()
    status2 = run_cmd("uv run kaggle kernels status esedx12/birdclef-2026-cv-resnet50").strip()
    print(f"effnet_b2: {status1}")
    print(f"resnet50: {status2}")
    
    if "COMPLETE" in status1 or "ERROR" in status1 or "COMPLETE" in status2 or "ERROR" in status2 or "denied" in status1 or "denied" in status2:
        print("A GPU slot is open! Pushing the Advanced SED kernel...")
        os.chdir("kaggle_cv_advanced_sed")
        res = run_cmd("uv run kaggle kernels push --accelerator NvidiaTeslaT4")
        print(res)
        break
    time.sleep(30)
