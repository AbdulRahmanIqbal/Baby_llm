
"""
Extract wall-clock time and tokens/sec from existing per-seed training logs
(steps_log.txt / training_log.txt) for all 15 configurations. No retraining
needed -- this data was already produced by the original seed-validation runs.
"""
import os
import csv
import statistics as st

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 123, 456, 789, 2024]

CONFIGS = [
    ("Baseline", "seed_val"),
    ("2A",  "experiments/2a_fp16/seed_val"),
    ("2B",  "experiments/2b_flash/seed_val"),
    ("2C",  "experiments/2c_curriculum/seed_val"),
    ("2D",  "experiments/2d_dynamic_batch/seed_val"),
    ("3A",  "experiments/3a_fp16_flash/seed_val"),
    ("3B",  "experiments/3b_fp16_curriculum/seed_val"),
    ("3C",  "experiments/3c_fp16_quant/seed_val"),
    ("3D",  "experiments/3d_fp16_dynbatch/seed_val"),
    ("3E",  "experiments/3e_flash_curriculum/seed_val"),
    ("3F",  "experiments/3f_flash_quant/seed_val"),
    ("3G",  "experiments/3g_flash_dynbatch/seed_val"),
    ("3H",  "experiments/3h_curriculum_quant/seed_val"),
    ("3I",  "experiments/3i_curriculum_dynbatch/seed_val"),
    ("4",   "experiments/4_all_five/seed_val"),
]


def get_wall_clock_s(seed_val_dir):
    """Last row's last column of training_log.txt = elapsed_s at final step."""
    path = os.path.join(seed_val_dir, "training_log.txt")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    if len(lines) < 2:
        return None
    last = lines[-1].split(",")
    return float(last[-1])


def get_mean_tok_s(seed_val_dir):
    """Mean tok_s across all logged steps in steps_log.txt (skip first 50 steps: warmup)."""
    path = os.path.join(seed_val_dir, "steps_log.txt")
    if not os.path.exists(path):
        return None
    vals = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i < 50:
                continue
            try:
                vals.append(float(row["tok_s"]))
            except (KeyError, ValueError):
                pass
    return st.mean(vals) if vals else None


results = []
for exp_id, rel_dir in CONFIGS:
    wall_clocks, tok_s_vals = [], []
    for seed in SEEDS:
        seed_dir = os.path.join(ROOT, rel_dir, f"seed_{seed}")
        wc = get_wall_clock_s(seed_dir)
        ts = get_mean_tok_s(seed_dir)
        if wc is not None:
            wall_clocks.append(wc)
        if ts is not None:
            tok_s_vals.append(ts)

    row = {
        "exp_id": exp_id,
        "wall_clock_min_mean": round(st.mean(wall_clocks) / 60, 2) if wall_clocks else None,
        "wall_clock_min_std":  round(st.stdev(wall_clocks) / 60, 2) if len(wall_clocks) > 1 else 0.0,
        "tok_s_mean": round(st.mean(tok_s_vals), 0) if tok_s_vals else None,
        "tok_s_std":  round(st.stdev(tok_s_vals), 0) if len(tok_s_vals) > 1 else 0.0,
        "n_seeds": len(wall_clocks),
    }
    results.append(row)
    print(f"{exp_id:<10} wall-clock: {row['wall_clock_min_mean']:>6.2f} +/- {row['wall_clock_min_std']:.2f} min | "
          f"tok/s: {row['tok_s_mean']:>7.0f} +/- {row['tok_s_std']:.0f} | n={row['n_seeds']}")

with open(os.path.join(ROOT, "efficiency_wallclock_tokspeed.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("\nSaved: efficiency_wallclock_tokspeed.csv")
