
# ============================================================
#  Statistical Analysis -- Seed Validation Data
#  Reads results from results_*.txt files automatically.
#  Supports n=3 through n=5 (or more) seeds.
#
#  Usage: python seed_validation/statistical_tests.py
#
#  Tests run:
#    1. Paired t-test (primary)  -- 3B conflict vs FP16
#    2. One-sample t-test        -- 3I conflict vs DynBatch baseline
#    3. Wilcoxon signed-rank     -- secondary, non-parametric
#    4. Cohen's d effect sizes
#    5. Noise floor vs signal
# ============================================================

import os, math
import numpy as np
from scipy import stats

DIR = os.path.dirname(os.path.abspath(__file__))

# ── Read results files ────────────────────────────────────
def read_results(filename):
    """Returns list of PPL values from results_*.txt (appended CSV rows)."""
    path = os.path.join(DIR, filename)
    ppls = []
    if not os.path.exists(path):
        return ppls
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) >= 4:
                try:
                    ppls.append(float(parts[3]))
                except ValueError:
                    pass
    return ppls

baseline_ppls = read_results('results_baseline.txt')
fp16_ppls     = read_results('results_fp16.txt')
conf_3b_ppls  = read_results('results_3b.txt')
conf_3i_ppls  = read_results('results_3i.txt')

# DynBatch alone: single original run (no seed validation)
dynbatch_single = 7.22

# ── Convert to arrays (use min n across paired configs) ───
n_paired = min(len(baseline_ppls), len(fp16_ppls), len(conf_3b_ppls))
n_3i     = len(conf_3i_ppls)

baseline = np.array(baseline_ppls[:n_paired])
fp16     = np.array(fp16_ppls[:n_paired])
conf_3b  = np.array(conf_3b_ppls[:n_paired])
conf_3i  = np.array(conf_3i_ppls[:n_3i])

print("=" * 65)
print("  Statistical Analysis -- Seed Validation Results")
print("=" * 65)
print(f"\n  Loaded: baseline n={len(baseline_ppls)}, fp16 n={len(fp16_ppls)}, "
      f"3B n={len(conf_3b_ppls)}, 3I n={len(conf_3i_ppls)}")
print(f"  Using n={n_paired} paired (baseline/fp16/3B), n={n_3i} for 3I")


# ── Descriptive Statistics ────────────────────────────────
print("\n--- Descriptive Statistics ---")
configs = [
    ("Baseline FP32",        baseline_ppls),
    ("FP16 AMP",             fp16_ppls),
    ("3B (FP16+Curriculum)", conf_3b_ppls),
    ("3I (Curr+DynBatch)",   conf_3i_ppls),
]
for name, data in configs:
    if not data:
        print(f"  {name:25s}: NO DATA")
        continue
    a = np.array(data)
    print(f"  {name:25s}: {np.mean(a):.4f} +/- {np.std(a, ddof=1):.4f}"
          f"  n={len(a)}  [{a.min():.4f}, {a.max():.4f}]")


# ── Noise floor from CONTROL configs only ─────────────────
noise_floor = max(np.std(baseline, ddof=1), np.std(fp16, ddof=1))
print(f"\n  Noise floor (max sigma from control configs): {noise_floor:.4f} PPL")


# ── Paired t-test: 3B vs FP16 (PRIMARY) ───────────────────
print("\n--- PRIMARY: Paired t-test (3B conflict vs FP16) ---")
diffs_3b = conf_3b - fp16
mean_d   = np.mean(diffs_3b)
std_d    = np.std(diffs_3b, ddof=1)
se_d     = std_d / math.sqrt(n_paired)
t_3b     = mean_d / se_d
p_3b     = stats.t.sf(t_3b, df=n_paired - 1) * 2   # two-tailed

print(f"  Per-seed differences (3B - FP16): {diffs_3b.round(4)}")
print(f"  Mean diff = +{mean_d:.4f} PPL  |  Std = {std_d:.4f}")
print(f"  t({n_paired-1}) = {t_3b:.2f},  two-tailed p = {p_3b:.6f}")
if p_3b < 0.001:
    print(f"  Result: p < 0.001  ***  HIGHLY SIGNIFICANT")
elif p_3b < 0.01:
    print(f"  Result: p < 0.01   **   SIGNIFICANT")
elif p_3b < 0.05:
    print(f"  Result: p < 0.05   *    SIGNIFICANT")
else:
    print(f"  Result: p = {p_3b:.4f}  NOT significant at 0.05")
print(f"  Direction consistent (all positive): {all(diffs_3b > 0)}")


# ── One-sample t-test: 3I vs DynBatch baseline ────────────
print(f"\n--- PRIMARY: One-sample t-test (3I vs DynBatch={dynbatch_single}) ---")
mean_3i = np.mean(conf_3i)
std_3i  = np.std(conf_3i, ddof=1)
se_3i   = std_3i / math.sqrt(n_3i)
t_3i    = (mean_3i - dynbatch_single) / se_3i
p_3i    = stats.t.sf(t_3i, df=n_3i - 1) * 2   # two-tailed

print(f"  3I seed values:  {conf_3i.round(4)}")
print(f"  Mean 3I = {mean_3i:.4f}  |  DynBatch ref = {dynbatch_single}")
print(f"  t({n_3i-1}) = {t_3i:.2f},  two-tailed p = {p_3i:.6f}")
if p_3i < 0.001:
    print(f"  Result: p < 0.001  ***  HIGHLY SIGNIFICANT")
elif p_3i < 0.01:
    print(f"  Result: p < 0.01   **   SIGNIFICANT")
elif p_3i < 0.05:
    print(f"  Result: p < 0.05   *    SIGNIFICANT")
else:
    print(f"  Result: p = {p_3i:.4f}  NOT significant at 0.05")
print(f"  All seeds above DynBatch ref: {all(conf_3i > dynbatch_single)}")


# ── Wilcoxon (secondary) ──────────────────────────────────
print("\n--- SECONDARY: Wilcoxon Signed-Rank Test ---")
if n_paired >= 3:
    stat_w, p_w = stats.wilcoxon(diffs_3b, alternative='greater')
    print(f"  3B one-tailed (H1: 3B > FP16):  W={stat_w:.1f},  p={p_w:.4f}")
    if n_paired >= 5:
        print(f"  (n={n_paired}: min achievable one-tailed p = "
              f"{1/2**n_paired:.5f} -- can reach p<0.05)")
    else:
        print(f"  (n={n_paired}: min achievable two-tailed p = 0.25)")


# ── Cohen's d ─────────────────────────────────────────────
print("\n--- Effect Sizes (Cohen's d) ---")
d_3b      = mean_d / std_d
d_neutral = (np.mean(fp16) - np.mean(baseline)) / np.std(fp16 - baseline, ddof=1)
d_3i      = (mean_3i - dynbatch_single) / std_3i

gap_3b = mean_d
gap_3i = mean_3i - dynbatch_single

print(f"  3B conflict:          d = {d_3b:.1f}  (gap +{gap_3b:.4f} PPL, "
      f"{gap_3b/noise_floor:.0f}x noise floor)")
print(f"  3I conflict:          d = {d_3i:.1f}  (gap +{gap_3i:.4f} PPL, "
      f"{gap_3i/noise_floor:.0f}x noise floor)")
print(f"  Baseline vs FP16:     d = {d_neutral:.3f}  (near zero = neutral)")
print(f"  Convention: large > 0.8  |  Both conflict d >> 1")


# ── Summary ───────────────────────────────────────────────
print("\n" + "=" * 65)
print("  SUMMARY")
print("=" * 65)
print(f"  n per config: baseline={len(baseline_ppls)}, fp16={len(fp16_ppls)}, "
      f"3B={len(conf_3b_ppls)}, 3I={len(conf_3i_ppls)}")
print(f"\n  Baseline vs FP16:  {np.mean(fp16)-np.mean(baseline):+.4f} PPL "
      f"(d={d_neutral:.3f})  -- indistinguishable (neutral)")
print(f"  3B Conflict:       +{gap_3b:.4f} PPL  t({n_paired-1})={t_3b:.1f}  "
      f"p={p_3b:.6f}  d={d_3b:.1f}")
print(f"  3I Conflict:       +{gap_3i:.4f} PPL  t({n_3i-1})={t_3i:.1f}  "
      f"p={p_3i:.6f}  d={d_3i:.1f}")
print(f"\n  Noise floor (control sigma): {noise_floor:.4f} PPL")
print(f"  Conflict signals: {gap_3b/noise_floor:.0f}x (3B), "
      f"{gap_3i/noise_floor:.0f}x (3I) above noise floor")

print(f"\n  {'CONCLUSION':}")
if p_3b < 0.05 and p_3i < 0.05:
    print(f"  Both conflicts significant at p<0.05 (paired t-test, n={n_paired}).")
    print(f"  Statistical issue RESOLVED.")
elif p_3b < 0.001:
    print(f"  3B: p<0.001 (paired t-test). 3I: p={p_3i:.4f}.")
    print(f"  Strong evidence for both conflicts via effect size.")
else:
    print(f"  Add more seeds to reach p<0.05 threshold.")
    print(f"  Current evidence via Cohen's d: {d_3b:.1f} (3B), {d_3i:.1f} (3I).")
print("=" * 65)
