"""
run_quantize_extra11.py — Extend quantization measurement to the 11 configs
that were NOT originally designed with a "+Quant" variant (Baseline, 2A, 2B,
2C, 2D, 3A, 3B, 3D, 3E, 3G, 3I), using the existing parametrized quantize
scripts as generic post-hoc quantizers (architecture-compatibility verified:
manual-attention family via quantize_3h.py's model class, flash-attention
family via quantize_4.py's model class).

Combined with run_quantize_validation.py's original 4 (3C, 3F, 3H, 4), this
gives a full n=15-config quantization measurement instead of n=4.

Usage: python run_quantize_extra11.py --folder .
"""

import os
import sys
import csv
import math
import re
import argparse
import subprocess

SEEDS = [42, 123, 456, 789, 2024]

MANUAL_SCRIPT = "experiments/3h_curriculum_quant/quantize_3h.py"
FLASH_SCRIPT = "experiments/4_all_five/quantize_4.py"

# (exp_id, checkpoint_base_dir, quantize_script)
EXTRA_EXPERIMENTS = [
    ("Baseline", "seed_val", MANUAL_SCRIPT),
    ("2A", "experiments/2a_fp16/seed_val", MANUAL_SCRIPT),
    ("2B", "experiments/2b_flash/seed_val", FLASH_SCRIPT),
    ("2C", "experiments/2c_curriculum/seed_val", MANUAL_SCRIPT),
    ("2D", "experiments/2d_dynamic_batch/seed_val", MANUAL_SCRIPT),
    ("3A", "experiments/3a_fp16_flash/seed_val", FLASH_SCRIPT),
    ("3B", "experiments/3b_fp16_curriculum/seed_val", MANUAL_SCRIPT),
    ("3D", "experiments/3d_fp16_dynbatch/seed_val", MANUAL_SCRIPT),
    ("3E", "experiments/3e_flash_curriculum/seed_val", FLASH_SCRIPT),
    ("3G", "experiments/3g_flash_dynbatch/seed_val", FLASH_SCRIPT),
    ("3I", "experiments/3i_curriculum_dynbatch/seed_val", MANUAL_SCRIPT),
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
        print(f"  WARNING: no QUANT_RESULT. stdout tail:\n{proc.stdout[-400:]}\nstderr tail:\n{proc.stderr[-400:]}")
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
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "seed_results_babyllm_quant_extra11.csv")

    fieldnames = ["exp_id", "pre_mean_ppl", "pre_std", "post_mean_ppl", "post_std",
                  "delta_mean", "delta_std"] + [f"seed_{s}_delta" for s in args.seeds]

    rows = []
    for exp_id, seed_val_dir, script in EXTRA_EXPERIMENTS:
        print(f"\n=== {exp_id} (script: {os.path.basename(script)}) ===")
        pre_vals, post_vals, delta_vals = [], [], {}
        for seed in args.seeds:
            ckpt = os.path.join(folder, seed_val_dir, f"seed_{seed}", "best_model.pt")
            if not os.path.exists(ckpt):
                print(f"  seed {seed}: MISSING checkpoint {ckpt}")
                delta_vals[seed] = None
                continue
            out = os.path.join(folder, seed_val_dir, f"seed_{seed}", "best_model_int8_extra.pt")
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
