"""
seed_validator.py — Run all 15 experiments with n=5 seeds for statistical validation.

Results saved to: seed_results_DATASETNAME.csv
Logs saved to:    experiments/EXP/seed_val/seed_X/training_log.txt

NEVER touches: checkpoints/, training_complete.txt, best_model.pt

Usage:
    python seed_validator.py --folder .                   # BabyLM
    python seed_validator.py --folder ../tinystories      # TinyStories
    python seed_validator.py --folder ../wikitext         # WikiText
    python seed_validator.py --folder . --start-exp 5    # resume from exp #5
    python seed_validator.py --folder . --seeds 42 123   # custom seeds
"""

import os
import sys
import csv
import math
import time
import shutil
import argparse
import subprocess
from datetime import datetime

SEEDS = [42, 123, 456, 789, 2024]

EXPERIMENTS = [
    ("Baseline",  "train.py",                                               "checkpoints"),
    ("2A",        "experiments/2a_fp16/train_2a_fp16.py",                  "experiments/2a_fp16/checkpoints"),
    ("2B",        "experiments/2b_flash/train_2b_flash.py",                "experiments/2b_flash/checkpoints"),
    ("2C",        "experiments/2c_curriculum/train_2c_curriculum.py",      "experiments/2c_curriculum/checkpoints"),
    ("2D",        "experiments/2d_dynamic_batch/train_2d_dynamic_batch.py","experiments/2d_dynamic_batch/checkpoints"),
    ("3A",        "experiments/3a_fp16_flash/train_3a.py",                 "experiments/3a_fp16_flash/checkpoints"),
    ("3B",        "experiments/3b_fp16_curriculum/train_3b.py",            "experiments/3b_fp16_curriculum/checkpoints"),
    ("3C",        "experiments/3c_fp16_quant/train_3c.py",                 "experiments/3c_fp16_quant/checkpoints"),
    ("3D",        "experiments/3d_fp16_dynbatch/train_3d.py",              "experiments/3d_fp16_dynbatch/checkpoints"),
    ("3E",        "experiments/3e_flash_curriculum/train_3e.py",           "experiments/3e_flash_curriculum/checkpoints"),
    ("3F",        "experiments/3f_flash_quant/train_3f.py",                "experiments/3f_flash_quant/checkpoints"),
    ("3G",        "experiments/3g_flash_dynbatch/train_3g.py",             "experiments/3g_flash_dynbatch/checkpoints"),
    ("3H",        "experiments/3h_curriculum_quant/train_3h.py",           "experiments/3h_curriculum_quant/checkpoints"),
    ("3I",        "experiments/3i_curriculum_dynbatch/train_3i.py",        "experiments/3i_curriculum_dynbatch/checkpoints"),
    ("4",         "experiments/4_all_five/train_4.py",                     "experiments/4_all_five/checkpoints"),
]


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def get_seed_val_dir(folder, ckpt_dir, seed):
    base = os.path.join(folder, os.path.dirname(ckpt_dir))
    return os.path.join(base, f"seed_val", f"seed_{seed}")


def is_done(seed_val_dir):
    log_path = os.path.join(seed_val_dir, "training_log.txt")
    if not os.path.exists(log_path):
        return False
    with open(log_path, "r") as f:
        lines = [l for l in f.readlines() if l.strip() and not l.startswith("step")]
    return len(lines) >= 8  # at least 8 eval checkpoints = training ran fully


def get_best_ppl(seed_val_dir):
    log_path = os.path.join(seed_val_dir, "training_log.txt")
    if not os.path.exists(log_path):
        return None
    best = float('inf')
    with open(log_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 4 and parts[0].strip() != "step":
                try:
                    ppl = float(parts[3])
                    if ppl < best:
                        best = ppl
                except ValueError:
                    pass
    return best if best < float('inf') else None


def run_seed(folder, script, seed_val_dir, seed, exp_name, seed_num, total_seeds):
    script_path = os.path.join(folder, script)

    # Clear previous incomplete run if exists but not done
    if os.path.exists(seed_val_dir) and not is_done(seed_val_dir):
        shutil.rmtree(seed_val_dir)

    os.makedirs(seed_val_dir, exist_ok=True)

    env = os.environ.copy()
    env["TRAINING_SEED"] = str(seed)
    env["SEED_VAL_MODE"] = "1"

    run_log = os.path.join(seed_val_dir, "run_output.txt")
    log(f"  Seed {seed} ({seed_num}/{total_seeds}) → {os.path.basename(seed_val_dir)}")

    with open(run_log, "w") as out:
        proc = subprocess.Popen(
            [sys.executable, script_path],
            cwd=folder,
            env=env,
            stdout=out,
            stderr=out,
        )
        proc.wait()

    if proc.returncode != 0:
        log(f"  WARNING: exit={proc.returncode} for {exp_name} seed={seed}")
        return None

    ppl = get_best_ppl(seed_val_dir)
    log(f"  Done — Best PPL: {ppl:.4f}" if ppl else "  Done — PPL not found")
    return ppl


def compute_stats(ppls):
    valid = [p for p in ppls if p is not None]
    if not valid:
        return None, None
    mean = sum(valid) / len(valid)
    std  = math.sqrt(sum((p - mean) ** 2 for p in valid) / len(valid)) if len(valid) > 1 else 0.0
    return round(mean, 4), round(std, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder",    default=".",  help="Dataset folder")
    parser.add_argument("--seeds",     nargs="+",    type=int, default=SEEDS)
    parser.add_argument("--start-exp", type=int,     default=1, help="Resume from experiment N (1-based)")
    parser.add_argument("--cooldown",  type=int,     default=5, help="Cooldown minutes between experiments")
    args = parser.parse_args()

    folder = os.path.abspath(args.folder)
    dataset_name = os.path.basename(folder)
    seeds = args.seeds

    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            f"seed_results_{dataset_name}.csv")

    log(f"Seed Validator — folder: {folder}")
    log(f"Dataset: {dataset_name} | Seeds: {seeds} | Experiments: {len(EXPERIMENTS)}")
    log(f"Results CSV: {csv_path}")
    log("=" * 60)

    # Load existing CSV results if resuming
    done_results = {}
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                done_results[row["exp_id"]] = row

    # Open CSV for writing (append mode friendly)
    csv_file  = open(csv_path, "w", newline="", encoding="utf-8")
    seed_cols = [f"seed_{s}" for s in seeds]
    fieldnames = ["exp_id", "mean_ppl", "std_ppl"] + seed_cols
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    # Write back existing results
    for row in done_results.values():
        writer.writerow(row)
    csv_file.flush()

    total_exps = len(EXPERIMENTS)

    for exp_idx, (exp_id, script, ckpt_dir) in enumerate(EXPERIMENTS, 1):
        if exp_idx < args.start_exp:
            continue

        if exp_id in done_results:
            log(f"[{exp_idx}/{total_exps}] SKIP {exp_id} (already in CSV)")
            continue

        log(f"\n[{exp_idx}/{total_exps}] === {exp_id} ===")

        ppl_per_seed = {}
        for seed_num, seed in enumerate(seeds, 1):
            seed_val_dir = get_seed_val_dir(folder, ckpt_dir, seed)

            if is_done(seed_val_dir):
                ppl = get_best_ppl(seed_val_dir)
                log(f"  Seed {seed} — already done, PPL={ppl:.4f}" if ppl else f"  Seed {seed} — already done")
            else:
                ppl = run_seed(folder, script, seed_val_dir, seed,
                               exp_id, seed_num, len(seeds))

            ppl_per_seed[seed] = ppl

        mean, std = compute_stats(list(ppl_per_seed.values()))

        row = {"exp_id": exp_id, "mean_ppl": mean, "std_ppl": std}
        for s in seeds:
            row[f"seed_{s}"] = ppl_per_seed.get(s)
        writer.writerow(row)
        csv_file.flush()

        log(f"  {exp_id} complete — Mean PPL: {mean} ± {std}")
        log(f"  Per-seed: {ppl_per_seed}")

        if exp_idx < total_exps:
            log(f"  Cooldown {args.cooldown} min...")
            time.sleep(args.cooldown * 60)

    csv_file.close()
    log("\n" + "=" * 60)
    log(f"Seed validation complete! Results: {csv_path}")

    # Print summary table
    print("\n=== SUMMARY ===")
    print(f"{'Exp':<12} {'Mean PPL':<12} {'Std':<8}")
    print("-" * 32)
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            print(f"{row['exp_id']:<12} {row['mean_ppl']:<12} {row['std_ppl']:<8}")


if __name__ == "__main__":
    main()
