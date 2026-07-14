
# ============================================================
#  Experiment Supervisor
#  Runs all experiments sequentially.
#  - Skips already-completed experiments (best_model.pt exists)
#  - Waits 10 minutes between experiments (GPU cooling)
#  - Logs progress to supervisor_log.txt
#
#  Usage:
#    python supervisor.py              # run all
#    python supervisor.py --start 3   # start from experiment #3
#    python supervisor.py --list      # list all experiments
# ============================================================

import os
import sys
import time
import subprocess
import argparse
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG  = os.path.join(ROOT, "supervisor_log.txt")

COOLDOWN_MINUTES = 2

# ── Experiment list (order matters) ──────────────────────────
# Each entry: (name, script_path, ckpt_dir)
# ckpt_dir is checked for best_model.pt to skip if already done
EXPERIMENTS = [
    (
        "Baseline FP32",
        "train.py",
        "checkpoints",
    ),
    (
        "2A — FP16 AMP",
        "experiments/2a_fp16/train_2a_fp16.py",
        "experiments/2a_fp16/checkpoints",
    ),
    (
        "2B — Flash Attention",
        "experiments/2b_flash/train_2b_flash.py",
        "experiments/2b_flash/checkpoints",
    ),
    (
        "2C — Curriculum Learning",
        "experiments/2c_curriculum/train_2c_curriculum.py",
        "experiments/2c_curriculum/checkpoints",
    ),
    (
        "2D — Dynamic Batching",
        "experiments/2d_dynamic_batch/train_2d_dynamic_batch.py",
        "experiments/2d_dynamic_batch/checkpoints",
    ),
    (
        "3A — FP16 + Flash Attention",
        "experiments/3a_fp16_flash/train_3a.py",
        "experiments/3a_fp16_flash/checkpoints",
    ),
    (
        "3B — FP16 + Curriculum (CONFLICT)",
        "experiments/3b_fp16_curriculum/train_3b.py",
        "experiments/3b_fp16_curriculum/checkpoints",
    ),
    (
        "3C — FP16 + Quantization (train)",
        "experiments/3c_fp16_quant/train_3c.py",
        "experiments/3c_fp16_quant/checkpoints",
    ),
    (
        "3D — FP16 + Dynamic Batching",
        "experiments/3d_fp16_dynbatch/train_3d.py",
        "experiments/3d_fp16_dynbatch/checkpoints",
    ),
    (
        "3E — Flash + Curriculum",
        "experiments/3e_flash_curriculum/train_3e.py",
        "experiments/3e_flash_curriculum/checkpoints",
    ),
    (
        "3F — Flash + Quantization (train)",
        "experiments/3f_flash_quant/train_3f.py",
        "experiments/3f_flash_quant/checkpoints",
    ),
    (
        "3G — Flash + Dynamic Batching",
        "experiments/3g_flash_dynbatch/train_3g.py",
        "experiments/3g_flash_dynbatch/checkpoints",
    ),
    (
        "3H — Curriculum + Quantization (train)",
        "experiments/3h_curriculum_quant/train_3h.py",
        "experiments/3h_curriculum_quant/checkpoints",
    ),
    (
        "3I — Curriculum + Dynamic Batching (CONFLICT)",
        "experiments/3i_curriculum_dynbatch/train_3i.py",
        "experiments/3i_curriculum_dynbatch/checkpoints",
    ),
    (
        "4 — All Five Combined",
        "experiments/4_all_five/train_4.py",
        "experiments/4_all_five/checkpoints",
    ),
]


def log(msg):
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def done_marker(ckpt_dir):
    return os.path.join(ROOT, ckpt_dir, "training_complete.txt")


def is_done(ckpt_dir):
    return os.path.exists(done_marker(ckpt_dir))


def run_experiment(name, script, ckpt_dir):
    script_path = os.path.join(ROOT, script)
    log(f"START  [{name}]  →  {script}")
    print(f"  Running: {script_path}")
    proc = subprocess.Popen(
        [sys.executable, script_path],
        cwd=ROOT,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    proc.wait()

    if proc.returncode == 0:
        with open(done_marker(ckpt_dir), "w") as f:
            f.write(datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
        log(f"DONE   [{name}]  exit=0")
        return True
    else:
        log(f"FAILED [{name}]  exit={proc.returncode} — stopping supervisor")
        return False


def cooldown(minutes):
    log(f"COOL   Waiting {minutes} min before next experiment...")
    for remaining in range(minutes * 60, 0, -30):
        mins, secs = divmod(remaining, 60)
        print(f"  Cooldown: {mins:02d}:{secs:02d} remaining", end="\r", flush=True)
        time.sleep(30)
    print()
    log("COOL   Done — starting next experiment")


def list_experiments():
    print("\nAll experiments:")
    for i, (name, script, ckpt_dir) in enumerate(EXPERIMENTS, 1):
        done = "DONE" if is_done(ckpt_dir) else "    "
        print(f"  {i:2d}. [{done}] {name}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1,
                        help="Start from experiment number (1-based)")
    parser.add_argument("--list", action="store_true",
                        help="List all experiments and exit")
    parser.add_argument("--cooldown", type=int, default=COOLDOWN_MINUTES,
                        help=f"Cooldown minutes between experiments (default {COOLDOWN_MINUTES})")
    args = parser.parse_args()

    if args.list:
        list_experiments()
        return

    log("=" * 55)
    log(f"SUPERVISOR START  |  {len(EXPERIMENTS)} experiments  |  cooldown={args.cooldown}min")
    log("=" * 55)

    exps = EXPERIMENTS[args.start - 1:]
    total = len(exps)

    for idx, (name, script, ckpt_dir) in enumerate(exps, 1):
        log(f"--- Experiment {idx}/{total} ---")

        if is_done(ckpt_dir):
            log(f"SKIP   [{name}]  best_model.pt already exists")
            continue

        success = run_experiment(name, script, ckpt_dir)
        if not success:
            sys.exit(1)

        if idx < total:
            cooldown(args.cooldown)

    log("=" * 55)
    log("SUPERVISOR COMPLETE — all experiments done!")
    log("=" * 55)


if __name__ == "__main__":
    main()
