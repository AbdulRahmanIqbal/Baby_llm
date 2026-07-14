
"""
Two-way interaction analysis (linear-model ANOVA) on the PPL ablation.

Design: 4 binary training-time factors (FP16, Flash, Curriculum, DynBatch).
Quantization is excluded as a factor here because it is a post-hoc,
non-training-time step that does not change training PPL by construction
(3C/3F/3H's training PPL is identical to 2A/2B/2C's, per Section 3.3 of the
paper) -- including it would double-count those three configs' PPL values
as if they were independent replicates, which they are not (bit-identical
runs, not fresh seeds).

Covered design cells (12 of the 16 possible 2^4 combinations; the four
3-way-without-quant combinations -- FP16+Flash+Curriculum,
FP16+Flash+DynBatch, FP16+Curriculum+DynBatch, Flash+Curriculum+DynBatch --
were not run, so this is a fractional design, not a full factorial):
  Baseline(0000), 2A(1000), 2B(0100), 2C(0010), 2D(0001),
  3A(1100), 3B(1010), 3D(1001), 3E(0110), 3G(0101), 3I(0011), 4(1111)

n=5 seeds per cell -> 60 observations. Fits OLS with all 4 main effects
and all 6 two-way interaction terms, reports a type-II ANOVA table.
"""
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

df = pd.read_csv("seed_results_babyllm.csv")

# (FP16, Flash, Curriculum, DynBatch) per config -- excludes 3C/3F/3H (quant duplicates of 2A/2B/2C)
DESIGN = {
    "Baseline": (0, 0, 0, 0),
    "2A": (1, 0, 0, 0),
    "2B": (0, 1, 0, 0),
    "2C": (0, 0, 1, 0),
    "2D": (0, 0, 0, 1),
    "3A": (1, 1, 0, 0),
    "3B": (1, 0, 1, 0),
    "3D": (1, 0, 0, 1),
    "3E": (0, 1, 1, 0),
    "3G": (0, 1, 0, 1),
    "3I": (0, 0, 1, 1),
    "4":  (1, 1, 1, 1),
}
SEED_COLS = ["seed_42", "seed_123", "seed_456", "seed_789", "seed_2024"]

rows = []
for _, row in df.iterrows():
    exp_id = row["exp_id"]
    if exp_id not in DESIGN:
        continue
    fp16, flash, curr, dynb = DESIGN[exp_id]
    for sc in SEED_COLS:
        rows.append({
            "exp_id": exp_id, "ppl": row[sc],
            "FP16": fp16, "Flash": flash, "Curriculum": curr, "DynBatch": dynb,
        })

data = pd.DataFrame(rows)
print(f"Design: {len(DESIGN)} cells x {len(SEED_COLS)} seeds = {len(data)} observations\n")

formula = "ppl ~ FP16*Flash + FP16*Curriculum + FP16*DynBatch + Flash*Curriculum + Flash*DynBatch + Curriculum*DynBatch"
model = smf.ols(formula, data=data).fit()

print("=== OLS coefficients ===")
print(model.summary())

print("\n=== Type-II ANOVA table ===")
anova_table = anova_lm(model, typ=2)
print(anova_table)

anova_table.to_csv("anova_results.csv")
with open("anova_summary.txt", "w") as f:
    f.write(str(model.summary()))
    f.write("\n\n=== Type-II ANOVA table ===\n")
    f.write(str(anova_table))
print("\nSaved: anova_results.csv, anova_summary.txt")
