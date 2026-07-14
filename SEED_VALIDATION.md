# Seed Validation Guide

Statistical validation of all experiment results using n=5 random seeds.
Same methodology as Paper 1 — proves results are real, not run-to-run noise.

---

## Why Seed Validation

A single training run cannot prove that observed PPL differences are meaningful.
Seed validation re-runs each experiment 5 times with different random seeds and reports:
- **Mean PPL ± std** — average result with variance
- **Cohen's d** — effect size vs baseline (tells how "real" the difference is)
- **Noise floor** — σ of baseline tells us what counts as a real difference

Paper 1 noise floor was σ ≤ 0.01 PPL — any difference > 0.01 was real.

---

## Scripts

| Script | Purpose |
|---|---|
| `patch_seeds.py` | One-time: adds seed support to all 15 training scripts |
| `seed_validator.py` | Runs all 15 experiments × 5 seeds, saves results to CSV |

---

## How It Works

### patch_seeds.py
- Finds all `train*.py` files in the given folder
- Adds 2 things to each script:
  1. **Seed injection** — reads `TRAINING_SEED` env var, sets `torch.manual_seed` + `np.random.seed`
  2. **CKPT_DIR override** — if `SEED_VAL_MODE=1`, saves to `seed_val/seed_X/` instead of `checkpoints/`
- Safe to re-run — skips already-patched scripts (checks for `# <<SEED_VAL_PATCHED>>` marker)

### seed_validator.py
- For each experiment × each seed:
  - Sets `TRAINING_SEED=X` and `SEED_VAL_MODE=1` as environment variables
  - Runs training script as subprocess from the target folder (`cwd=folder`)
  - Reads best PPL from `seed_val/seed_X/training_log.txt`
- Saves all results to `seed_results_DATASETNAME.csv`
- Can resume if interrupted (`--start-exp N`)

---

## Directory Structure After Running

```
experiments/
└── 3e_flash_curriculum/
    ├── checkpoints/              ← ORIGINAL — never touched
    │   ├── training_log.txt
    │   ├── best_model.pt
    │   └── training_complete.txt
    └── seed_val/                 ← NEW — seed validation here
        ├── seed_42/
        │   ├── training_log.txt
        │   └── run_output.txt
        ├── seed_123/
        │   └── training_log.txt
        ├── seed_456/
        │   └── training_log.txt
        ├── seed_789/
        │   └── training_log.txt
        └── seed_2024/
            └── training_log.txt
```

**Original results, best_model.pt, and training_complete.txt are never modified.**
**Supervisor continues to work normally.**

---

## Usage

### Step 1 — Patch scripts (one time per folder)

```powershell
python patch_seeds.py --folder .               # BabyLM (run from machine_learning/)
python patch_seeds.py --folder ../tinystories  # TinyStories
python patch_seeds.py --folder ../wikitext     # WikiText
```

### Step 2 — Run seed validation

```powershell
# Run from machine_learning/ folder always
python seed_validator.py --folder .               # BabyLM
python seed_validator.py --folder ../tinystories  # TinyStories
python seed_validator.py --folder ../wikitext     # WikiText
```

### Resume if interrupted

```powershell
python seed_validator.py --folder . --start-exp 5   # resume from experiment 5
```

### Custom options

```powershell
python seed_validator.py --folder . --seeds 42 123 456 789 2024  # default seeds
python seed_validator.py --folder . --cooldown 3                  # 3 min between experiments
```

---

## Output

### CSV file (one per dataset)

```
seed_results_machine_learning.csv   ← BabyLM
seed_results_tinystories.csv        ← TinyStories
seed_results_wikitext.csv           ← WikiText
```

CSV columns:
```
exp_id, mean_ppl, std_ppl, seed_42, seed_123, seed_456, seed_789, seed_2024
```

### Console summary (printed at end)

```
=== SUMMARY ===
Exp          Mean PPL     Std
--------------------------------
Baseline     167.55       0.01
2A           165.77       0.01
2C           162.75       0.02
...
3I           184.08       0.15
```

---

## Scope

| | Count |
|---|---|
| Experiments per dataset | 15 |
| Seeds | 5 (42, 123, 456, 789, 2024) |
| Datasets | 3 (TinyStories, BabyLM, WikiText) |
| **Total runs** | **225** |
| Time per run | ~45 min (RTX 4050) |
| **Total time estimate** | **~169 hours** |

Run one dataset at a time. Each dataset = ~75 hours.

---

## What to Report in Paper

For each experiment, report:

| Experiment | Mean PPL | ± Std | vs Baseline | Cohen's d |
|---|---|---|---|---|
| Baseline | X.XX | 0.01 | — | — |
| 3G Flash+DynBatch | X.XX | 0.XX | +Y.YY | Z.ZZ |
| 3H Curriculum+Quant | X.XX | 0.XX | -Y.YY | Z.ZZ |
| ... | | | | |

**Cohen's d formula:**
```
d = (mean_exp - mean_baseline) / std_baseline
```

d > 2.0 = large effect (real difference)
d < 0.5 = small effect (borderline)

Paper 1 had d = 24.6 for FP16+Curriculum conflict — very strong.

---

## Notes

- data_dir difference across folders is handled automatically (`cwd=folder` in subprocess)
- WikiText folder path: update `--folder` to wherever WikiText folder is located
- Post-training quantization experiments (2E, 3J) are excluded — they use different scripts
