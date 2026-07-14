
"""
Measure peak GPU memory for each of the 15 configurations by launching each
training script briefly (as a real subprocess, same entrypoint used by
seed_validator.py) under a disposable seed (99999, never used for real
results) and polling `nvidia-smi` for peak memory.used while it runs, then
terminating the process. Does NOT touch any existing seed_val/ directories
belonging to the real 5-seed results (seed 99999 writes to its own new
seed_val/seed_99999/ folder, deleted after each measurement).
"""
import os
import sys
import time
import shutil
import subprocess
import threading
import csv

ROOT = os.path.dirname(os.path.abspath(__file__))
PROBE_SEED = 99999
PROBE_SECONDS = 45  # long enough to get past data prep + reach steady-state memory

EXPERIMENTS = [
    ("Baseline", "train.py"),
    ("2A",  "experiments/2a_fp16/train_2a_fp16.py"),
    ("2B",  "experiments/2b_flash/train_2b_flash.py"),
    ("2C",  "experiments/2c_curriculum/train_2c_curriculum.py"),
    ("2D",  "experiments/2d_dynamic_batch/train_2d_dynamic_batch.py"),
    ("3A",  "experiments/3a_fp16_flash/train_3a.py"),
    ("3B",  "experiments/3b_fp16_curriculum/train_3b.py"),
    ("3C",  "experiments/3c_fp16_quant/train_3c.py"),
    ("3D",  "experiments/3d_fp16_dynbatch/train_3d.py"),
    ("3E",  "experiments/3e_flash_curriculum/train_3e.py"),
    ("3F",  "experiments/3f_flash_quant/train_3f.py"),
    ("3G",  "experiments/3g_flash_dynbatch/train_3g.py"),
    ("3H",  "experiments/3h_curriculum_quant/train_3h.py"),
    ("3I",  "experiments/3i_curriculum_dynbatch/train_3i.py"),
    ("4",   "experiments/4_all_five/train_4.py"),
]


def poll_gpu_memory(stop_event, samples):
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                timeout=5,
            )
            samples.append(int(out.decode().strip().split("\n")[0]))
        except Exception:
            pass
        time.sleep(0.5)


def measure(exp_id, script_rel_path):
    script_path = os.path.join(ROOT, script_rel_path)
    seed_val_dir = os.path.join(ROOT, os.path.dirname(script_rel_path) if "/" in script_rel_path else ".",
                                 "seed_val", f"seed_{PROBE_SEED}")

    env = os.environ.copy()
    env["TRAINING_SEED"] = str(PROBE_SEED)
    env["SEED_VAL_MODE"] = "1"

    # baseline idle memory (before launch)
    idle_samples = []
    poll_gpu_memory_once = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=5
    )
    idle_mb = int(poll_gpu_memory_once.decode().strip().split("\n")[0])

    samples = []
    stop_event = threading.Event()
    monitor = threading.Thread(target=poll_gpu_memory, args=(stop_event, samples))
    monitor.start()

    proc = subprocess.Popen(
        [sys.executable, script_path],
        cwd=os.path.dirname(script_path),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(PROBE_SECONDS)
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()

    stop_event.set()
    monitor.join(timeout=5)

    peak_mb = max(samples) if samples else None

    # cleanup the throwaway seed_val dir
    if os.path.isdir(seed_val_dir):
        shutil.rmtree(seed_val_dir, ignore_errors=True)

    return idle_mb, peak_mb, (peak_mb - idle_mb) if peak_mb is not None else None


def main():
    results = []
    for exp_id, script in EXPERIMENTS:
        print(f"Measuring {exp_id} ({script})...", flush=True)
        idle_mb, peak_mb, delta_mb = measure(exp_id, script)
        print(f"  idle={idle_mb}MB peak={peak_mb}MB delta={delta_mb}MB", flush=True)
        results.append({"exp_id": exp_id, "idle_mb": idle_mb, "peak_mb": peak_mb, "delta_mb": delta_mb})
        time.sleep(3)  # let GPU settle between configs

    with open(os.path.join(ROOT, "efficiency_gpu_memory.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["exp_id", "idle_mb", "peak_mb", "delta_mb"])
        writer.writeheader()
        writer.writerows(results)
    print("\nSaved: efficiency_gpu_memory.csv")


if __name__ == "__main__":
    main()
