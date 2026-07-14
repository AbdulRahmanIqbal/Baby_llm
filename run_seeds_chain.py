"""
run_seeds_chain.py — Auto-chains all 3 seed validations sequentially.

Start this in a NEW terminal while BabyLM seed_validator is already running.
It will:
  1. Wait for BabyLM seed validation to finish
  2. Run TinyStories seed validation
  3. Wait for WikiText TRAINING to complete
  4. Patch WikiText scripts
  5. Run WikiText seed validation

Usage:
    python run_seeds_chain.py
"""

import os
import sys
import time
import csv
import subprocess
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))

WIKITEXT_DIR = os.path.abspath(os.path.join(HERE, "../wikitext"))

WIKITEXT_EXPERIMENTS = [
    "checkpoints",
    "experiments/2a_fp16/checkpoints",
    "experiments/2b_flash/checkpoints",
    "experiments/2c_curriculum/checkpoints",
    "experiments/2d_dynamic_batch/checkpoints",
    "experiments/3a_fp16_flash/checkpoints",
    "experiments/3b_fp16_curriculum/checkpoints",
    "experiments/3c_fp16_quant/checkpoints",
    "experiments/3d_fp16_dynbatch/checkpoints",
    "experiments/3e_flash_curriculum/checkpoints",
    "experiments/3f_flash_quant/checkpoints",
    "experiments/3g_flash_dynbatch/checkpoints",
    "experiments/3h_curriculum_quant/checkpoints",
    "experiments/3i_curriculum_dynbatch/checkpoints",
    "experiments/4_all_five/checkpoints",
]


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def babylm_csv_complete():
    csv_path = os.path.join(HERE, "seed_results_machine_learning.csv")
    if not os.path.exists(csv_path):
        return False
    with open(csv_path, "r") as f:
        rows = [r for r in csv.DictReader(f) if r.get("mean_ppl")]
    return len(rows) >= 15


def wikitext_training_complete():
    for exp in WIKITEXT_EXPERIMENTS:
        marker = os.path.join(WIKITEXT_DIR, exp, "training_complete.txt")
        if not os.path.exists(marker):
            return False
    return True


def run_validator(folder_arg):
    log(f"Starting seed_validator --folder {folder_arg}")
    subprocess.run([sys.executable, os.path.join(HERE, "seed_validator.py"),
                    "--folder", folder_arg])


def patch_wikitext():
    log("Patching WikiText scripts...")
    subprocess.run([sys.executable, os.path.join(HERE, "patch_seeds.py"),
                    "--folder", "../wikitext"])


# ── Step 1: Wait for BabyLM seed validation ──────────────────
log("Waiting for BabyLM seed validation to finish...")
log("(Checking seed_results_machine_learning.csv every 10 min)")
while not babylm_csv_complete():
    log("  BabyLM not done yet — waiting 10 min...")
    time.sleep(600)
log("BabyLM seed validation complete!")

# ── Step 2: TinyStories ───────────────────────────────────────
run_validator("../tinystories")

# ── Step 3: Wait for WikiText TRAINING to complete ───────────
if not wikitext_training_complete():
    log("Waiting for WikiText training (supervisor) to finish...")
    log("(Checking training_complete.txt every 10 min)")
    while not wikitext_training_complete():
        done = sum(
            os.path.exists(os.path.join(WIKITEXT_DIR, e, "training_complete.txt"))
            for e in WIKITEXT_EXPERIMENTS
        )
        log(f"  WikiText: {done}/15 experiments done — waiting 10 min...")
        time.sleep(600)
    log("WikiText training complete!")
else:
    log("WikiText training already complete.")

# ── Step 4: Patch WikiText ────────────────────────────────────
patch_wikitext()

# ── Step 5: WikiText seed validation ─────────────────────────
run_validator("../wikitext")

log("=" * 60)
log("ALL SEED VALIDATIONS COMPLETE!")
log(f"Results in: seed_results_machine_learning.csv")
log(f"            seed_results_tinystories.csv")
log(f"            seed_results_wikitext.csv")
