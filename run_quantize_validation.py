"""
run_quantize_validation.py — Phase 2 for the 4 quantization experiments.

seed_validator.py only runs Phase 1 (training) for every experiment. For
3C, 3F, 3H, and 4 ("+Quant" experiments), the real INT8 quantization effect
was never measured across seeds — this script closes that gap by running
each experiment's quantize_*.py script against all 5 existing seed_val
checkpoints and aggregating mean/std, same statistical rigor as training.

Run AFTER seed_validator.py has produced experiments/<exp>/seed_val/seed_<N>/best_model.pt
for all 5 seeds.

Usage:
    python run_quantize_validation.py --folder .
"""

import os
import sys
import csv
import math
import re
import argparse
import subprocess

SEEDS = [42, 123, 456, 789, 2024]

QUANT_EXPERIMENTS = [
    ("3C", "experiments/3c_fp16_quant/quantize_3c.py",         "experiments/3c_fp16_quant/seed_val"),
    ("3F", "experiments/3f_flash_quant/quantize_3f.py",        "experiments/3f_flash_quant/seed_val"),
    ("3H", "experiments/3h_curriculum_quant/quantize_3h.py",   "experiments/3h_curriculum_quant/seed_val"),
    ("4",  "experiments/4_all_five/quantize_4.py",             "experiments/4_all_five/seed_val"),
]

RESULT_RE = re.compile(r"QUANT_RESULT pre=([\-\d.]+) post=([\-\d.]+) delta=([\-\d.]+)")


def run_quantize(folder, script, ckpt_path, out_path):
    env = os.environ.copy()
    env["QUANT_CKPT_OVERRIDE"] = ckpt_path
    env["QUANT_OUT_OVERRIDE"] = out_path
    proc = subprocess.run(
        [sys.executable, os.path.join(folder, script)],
        cwd=folder, env=env, capture_output=True, text=True,
    )
    m = RESULT_RE.search(proc.stdout)
    if not m:
        print(f"  WARNING: no QUANT_RESULT found. stdout tail:\n{proc.stdout[-500:]}\nstderr tail:\n{proc.stderr[-500:]}")
        return None, None, None
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def compute_stats(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return None, None
    mean = sum(valid) / len(valid)
    std = math.sqrt(sum((v - mean) ** 2 for v in valid) / len(valid)) if len(valid) > 1 else 0.0
    return round(mean, 4), round(std, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default=".")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    folder = os.path.abspath(args.folder)
    dataset_name = os.path.basename(folder)
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f"seed_results_{dataset_name}_quant.csv")

    fieldnames = ["exp_id", "pre_mean_ppl", "pre_std", "post_mean_ppl", "post_std",
                  "delta_mean", "delta_std"] + [f"seed_{s}_delta" for s in args.seeds]

    rows = []
    for exp_id, script, seed_val_dir in QUANT_EXPERIMENTS:
        print(f"\n=== {exp_id} ===")
        pre_vals, post_vals, delta_vals = [], [], {}
        for seed in args.seeds:
            ckpt = os.path.join(folder, seed_val_dir, f"seed_{seed}", "best_model.pt")
            if not os.path.exists(ckpt):
                print(f"  seed {seed}: MISSING checkpoint {ckpt}")
                delta_vals[seed] = None
                continue
            out = os.path.join(folder, seed_val_dir, f"seed_{seed}", "best_model_int8.pt")
            pre, post, delta = run_quantize(folder, script, ckpt, out)
            print(f"  seed {seed}: pre={pre} post={post} delta={delta}")
            if pre is not None:
                pre_vals.append(pre)
                post_vals.append(post)
            delta_vals[seed] = delta

        pre_mean, pre_std = compute_stats(pre_vals)
        post_mean, post_std = compute_stats(post_vals)
        delta_mean, delta_std = compute_stats(list(delta_vals.values()))

        row = {
            "exp_id": exp_id, "pre_mean_ppl": pre_mean, "pre_std": pre_std,
            "post_mean_ppl": post_mean, "post_std": post_std,
            "delta_mean": delta_mean, "delta_std": delta_std,
        }
        for s in args.seeds:
            row[f"seed_{s}_delta"] = delta_vals.get(s)
        rows.append(row)
        print(f"  {exp_id} quant delta: {delta_mean} +/- {delta_std}")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
