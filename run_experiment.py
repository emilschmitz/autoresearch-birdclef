# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "kaggle",
# ]
# ///

import os
import sys
import time
import argparse
import re
import json
import subprocess
from pathlib import Path

def run_cmd(cmd, check=True):
    print(f"Running: {cmd}")
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and res.returncode != 0:
        print(f"Error executing command:\n{res.stderr}")
        raise RuntimeError(f"Command failed with exit code {res.returncode}: {res.stderr}")
    return res.stdout, res.stderr

def get_current_backbone():
    """
    Parses train.py to extract the default value for the --backbone argument.
    """
    train_content = Path("train.py").read_text()
    # Find something like: parser.add_argument("--backbone", ..., default="efficientnet_b0")
    match = re.search(r'--backbone.*?default=["\'](.*?)["\']', train_content, re.DOTALL)
    if match:
        return match.group(1)
    return "unknown"

def set_train_py_backbone(backbone):
    """
    Modifies train.py to update the default value for the --backbone argument.
    """
    train_content = Path("train.py").read_text()
    new_content = re.sub(
        r'(--backbone.*?default=)["\'](.*?)["\']',
        rf'\1"{backbone}"',
        train_content
    )
    Path("train.py").write_text(new_content)
    print(f"Updated train.py default backbone to '{backbone}'")

def check_benchmark_status(backbone):
    """
    Checks benchmarks.md to see if the backbone is already benchmarked and passed.
    """
    benchmarks_file = Path("benchmarks.md")
    if not benchmarks_file.exists():
        return None
        
    content = benchmarks_file.read_text()
    # Look for a row containing the backbone name and Status "Passed"
    pattern = rf"\|\s*{re.escape(backbone)}\s*\|.*?\|\s*Passed\s*\|"
    if re.search(pattern, content, re.IGNORECASE):
        return "Passed"
    if re.search(rf"\|\s*{re.escape(backbone)}\s*\|.*?\|\s*Failed\s*\|", content, re.IGNORECASE):
        return "Failed"
    return None

def add_benchmark_result(backbone, time_per_window, extrapolated, status):
    """
    Appends a new benchmark result to benchmarks.md.
    """
    benchmarks_file = Path("benchmarks.md")
    date_str = time.strftime("%Y-%m-%d %H:%M:%S")
    row = f"| {backbone} | - | {time_per_window} ms | {extrapolated} mins | 85.0 mins | {status} | {date_str} | Auto-benchmarked |\n"
    
    if benchmarks_file.exists():
        with open(benchmarks_file, "a") as f:
            f.write(row)
    print(f"Logged benchmark to benchmarks.md: {status}")

def run_local_benchmark(backbone):
    """
    Runs train.py in benchmark mode and parses the result.
    """
    print(f"Backbone '{backbone}' not found in benchmarks.md. Running CPU benchmark...")
    stdout, stderr = run_cmd(f"uv run train.py --benchmark --backbone {backbone}", check=False)
    
    # Search for: BENCHMARK_RESULT: Model=..., TimePerWindow=..., ExtrapolatedTime=..., Status=...
    match = re.search(r"BENCHMARK_RESULT:\s*Model=(\S+),\s*TimePerWindow=(\S+),\s*ExtrapolatedTime=(\S+),\s*Status=(\S+)", stdout)
    if not match:
        print("Error: Could not parse benchmark output.")
        print(stdout)
        print(stderr)
        return False
        
    model_name, time_pw, extrapolated, status = match.groups()
    add_benchmark_result(model_name, time_pw, extrapolated, status)
    
    return status.lower() == "passed"

def prepare_kernel_metadata():
    """
    Generates kernel-metadata.json with the correct structure.
    """
    metadata = {
        "id": "esedx12/birdclef-2026-autoresearch-v2",
        "title": "BirdCLEF 2026 AutoResearch V2",
        "code_file": "train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": ["birdclef-2026"],
        "kernel_sources": [],
        "model_sources": []
    }
    with open("kernel-metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
    print("Prepared kernel-metadata.json")

def log_to_program_md(exp_id, description, base_score, new_score, decision, notes=""):
    """
    Appends the experiment details to program.md.
    """
    program_file = Path("program.md")
    if not program_file.exists():
        return
        
    date_str = time.strftime("%Y-%m-%d")
    row = f"| {exp_id} | {date_str} | {description} | {base_score:.4f} | {new_score:.4f} | {decision} | {notes} |\n"
    
    with open(program_file, "a") as f:
        f.write(row)
    print("Logged experiment to program.md")

def main():
    parser = argparse.ArgumentParser(description="AutoResearch Kaggle Runner")
    parser.add_argument("--name", type=str, required=True, help="Short name/tag for the experiment")
    parser.add_argument("--desc", type=str, default="Modified train.py", help="Description of the change")
    parser.add_argument("--backbone", type=str, default=None, help="Backbone to use (overrides train.py)")
    args = parser.parse_args()
    
    if args.backbone:
        set_train_py_backbone(args.backbone)
        
    # 1. Detect current backbone and run benchmark check
    backbone = get_current_backbone()
    print(f"Current backbone: {backbone}")
    
    bench_status = check_benchmark_status(backbone)
    if bench_status == "Failed":
        print(f"Aborting: Backbone '{backbone}' has previously failed the CPU inference benchmark.")
        sys.exit(1)
    elif bench_status is None:
        passed = run_local_benchmark(backbone)
        if not passed:
            print(f"Aborting: Backbone '{backbone}' failed the CPU inference benchmark.")
            sys.exit(1)
    else:
        print(f"Backbone '{backbone}' benchmark status: Passed (cached)")

    # 2. Push to Kaggle Kernels
    prepare_kernel_metadata()
    print("Pushing kernel to Kaggle...")
    stdout, _ = run_cmd("kaggle kernels push --accelerator NvidiaTeslaT4")
    
    # Parse version number, e.g. "Kernel version 5 successfully pushed."
    match = re.search(r"Kernel version (\d+) successfully pushed", stdout)
    if match:
        version = match.group(1)
        print(f"Pushed kernel version: {version}")
        Path("latest_version.txt").write_text(version)
    else:
        print("Warning: Could not parse kernel version from push output.")
        print(f"Push output was:\n{stdout}")
    
    # Wait for kernel to start and poll status
    kernel_id = "esedx12/birdclef-2026-autoresearch-v2"
    print(f"Polling kernel status for {kernel_id}...")
    
    # Poll loop
    max_poll_mins = 60
    poll_interval_secs = 30
    steps = (max_poll_mins * 60) // poll_interval_secs
    
    status = "unknown"
    for step in range(steps):
        time.sleep(poll_interval_secs)
        stdout, _ = run_cmd(f"kaggle kernels status {kernel_id}", check=False)
        
        # Parse status: e.g. "esedx12/birdclef-2026-autoresearch has status 'running'"
        match = re.search(r"has status ['\"]([\w.]+)['\"]", stdout)
        if match:
            status = match.group(1)
            print(f"[{time.strftime('%H:%M:%S')}] Kernel status: {status}")
            status_norm = status.lower().replace("kernelworkerstatus.", "")
            if status_norm in ["complete", "error", "cancel", "cancelled"]:
                status = "complete" if status_norm == "complete" else status_norm
                break
        else:
            print(f"Could not parse status output: {stdout.strip()}")
            
    if status != "complete":
        print(f"Kernel ended with non-complete status: {status}")
        # Fetch logs
        stdout, _ = run_cmd(f"kaggle kernels logs {kernel_id}", check=False)
        print("--- Kernel Logs ---")
        print(stdout)
        print("Reverting changes in train.py...")
        run_cmd("git checkout train.py")
        sys.exit(1)

    # 3. Kernel completed successfully, fetch outputs
    print("Downloading kernel output files...")
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    # Run kaggle kernels output
    run_cmd(f"kaggle kernels output {kernel_id} -p {output_dir}")
    
    # Download logs just in case
    stdout, _ = run_cmd(f"kaggle kernels logs {kernel_id}", check=False)
    
    # Check for metrics.json in output
    metrics_file = output_dir / "metrics.json"
    if not metrics_file.exists():
        print("Error: metrics.json not found in kernel output.")
        print("--- Kernel Logs ---")
        print(stdout)
        print("Reverting changes in train.py...")
        run_cmd("git checkout train.py")
        sys.exit(1)
        
    try:
        metrics = json.loads(metrics_file.read_text())
        new_score = metrics.get("best_val_auc", 0.0)
        print(f"Experiment completed successfully. New Val ROC-AUC: {new_score:.4f}")
    except Exception as e:
        print(f"Error parsing metrics.json: {e}")
        print("Reverting changes in train.py...")
        run_cmd("git checkout train.py")
        sys.exit(1)
        
    # 4. Hill Climbing Decision
    best_score_file = Path("best_score.txt")
    base_score = 0.0
    if best_score_file.exists():
        try:
            base_score = float(best_score_file.read_text().strip())
        except:
            pass
            
    print(f"Baseline Score: {base_score:.4f}")
    print(f"New Score: {new_score:.4f}")
    
    # Determine experiment ID (e.g. number of entries in program.md or count files)
    exp_id = args.name
    
    if new_score > base_score:
        print(f"IMPROVEMENT DETECTED! Keeping changes.")
        best_score_file.write_text(f"{new_score:.6f}")
        
        # Git commit
        run_cmd("git add train.py")
        commit_msg = f"Exp {exp_id}: {args.desc} (Val ROC-AUC: {new_score:.4f})"
        stdout, _ = run_cmd(f'git commit -m "{commit_msg}"')
        
        # Get short commit hash
        hash_out, _ = run_cmd("git rev-parse --short HEAD")
        commit_hash = hash_out.strip()
        
        log_to_program_md(
            exp_id=exp_id,
            description=args.desc,
            base_score=base_score,
            new_score=new_score,
            decision="Keep",
            notes=f"Commit {commit_hash}"
        )
    else:
        print(f"NO IMPROVEMENT. Discarding changes.")
        run_cmd("git checkout train.py")
        log_to_program_md(
            exp_id=exp_id,
            description=args.desc,
            base_score=base_score,
            new_score=new_score,
            decision="Discard",
            notes="Reverted"
        )

if __name__ == "__main__":
    main()
