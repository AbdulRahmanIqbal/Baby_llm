"""
Generate figures for paper2_babylm.tex (BabyLM Workshop 2026 submission).
Run from project root: python figures/generate_babylm_figures.py
Output (this folder): fig_ablation.pdf, fig_training_curves.pdf, fig_quant_delta.pdf
"""

import os
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── palette (validated, from dataviz skill reference/palette.md) ──────────
INK_PRIMARY   = '#0b0b0b'
INK_SECONDARY = '#52514e'
INK_MUTED     = '#898781'
GRIDLINE      = '#e1e0d9'
BASELINE_AXIS = '#c3c2b7'
SURFACE       = '#fcfcfb'

# Validated via scripts/validate_palette.js (dataviz skill): the documented
# status triplet (good/warning/critical) failed CVD separation (deltaE 4.5);
# this categorical-palette triplet (green/orange/red, slots 4/8/6) passes,
# CVD in the 8-12 floor band mitigated by the direct value labels on each bar.
STATUS_GOOD     = '#008300'
STATUS_WARNING  = '#eb6834'
STATUS_CRITICAL = '#e34948'

CAT_BLUE   = '#2a78d6'
CAT_VIOLET = '#4a3aa7'
CAT_RED    = '#e34948'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': INK_SECONDARY,
    'axes.labelcolor': INK_PRIMARY,
    'xtick.color': INK_PRIMARY,
    'ytick.color': INK_PRIMARY,
    'text.color': INK_PRIMARY,
    'figure.facecolor': SURFACE,
    'axes.facecolor': SURFACE,
    'savefig.facecolor': SURFACE,
    'font.size': 11,
    'axes.labelsize': 11,
})


# ============================================================
# Figure 1: 15-config PPL ablation bar chart, colored by tier
# ============================================================
def fig_ablation():
    # (label, mean_ppl, std, tier)  tier: 'good' | 'warning' | 'critical'
    rows = [
        ("Baseline",            136.786, 0.838, 'good'),
        ("FP16+Flash",          136.822, 0.582, 'good'),
        ("Flash+Quant",         137.058, 0.628, 'good'),
        ("Flash",               137.060, 0.621, 'good'),
        ("FP16",                137.198, 0.925, 'good'),
        ("FP16+Quant",          137.306, 1.127, 'good'),
        ("FP16+Curriculum",     139.908, 0.893, 'warning'),
        ("Flash+Curriculum",    140.182, 0.897, 'warning'),
        ("Curriculum",          140.202, 0.856, 'warning'),
        ("Curriculum+Quant",    140.202, 0.856, 'warning'),
        ("FP16+DynBatch",       143.094, 1.424, 'critical'),
        ("Flash+DynBatch",      143.366, 1.349, 'critical'),
        ("Dynamic Batching",    144.228, 1.891, 'critical'),
        ("Curriculum+DynBatch", 146.712, 1.561, 'critical'),
        ("All Five",            147.126, 1.555, 'critical'),
    ]
    rows.sort(key=lambda r: r[1])  # ascending PPL (best first)
    labels = [r[0] for r in rows]
    means  = [r[1] for r in rows]
    stds   = [r[2] for r in rows]
    colors = {'good': STATUS_GOOD, 'warning': STATUS_WARNING, 'critical': STATUS_CRITICAL}
    bar_colors = [colors[r[3]] for r in rows]

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    y = range(len(rows))
    ax.barh(y, means, xerr=stds, color=bar_colors, height=0.66,
             error_kw=dict(ecolor=INK_PRIMARY, elinewidth=1.2, capsize=2.5, capthick=1.2))
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=10.5)
    ax.invert_yaxis()  # best (lowest PPL) at top
    ax.set_xlabel('Mean validation perplexity (n=5 seeds, ± std)', fontsize=11)
    ax.tick_params(axis='x', labelsize=10)
    ax.set_xlim(130, 152)
    ax.grid(axis='x', color=GRIDLINE, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    for yi, (m, s) in enumerate(zip(means, stds)):
        ax.text(m + s + 0.35, yi, f'{m:.1f}', va='center', ha='left',
                 fontsize=9.5, color=INK_PRIMARY, fontweight='bold')

    # legend (status colors always ship with icon+label; here a text legend suffices for print)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=STATUS_GOOD, label='Tied with baseline'),
        plt.Rectangle((0, 0), 1, 1, color=STATUS_WARNING, label='Curriculum tier'),
        plt.Rectangle((0, 0), 1, 1, color=STATUS_CRITICAL, label='Dynamic-batching tier'),
    ]
    ax.legend(handles=handles, loc='upper right', frameon=False, fontsize=9.5,
              labelcolor=INK_PRIMARY)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig_ablation.pdf'))
    plt.close(fig)
    print('wrote fig_ablation.pdf')


# ============================================================
# Figure 2: training curves, Baseline vs Curriculum vs All Five
# ============================================================
def read_training_log(path):
    steps, ppls = [], []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        ppl_key = 'ppl' if 'ppl' in reader.fieldnames else 'perplexity'
        for row in reader:
            steps.append(int(row['step']))
            ppls.append(float(row[ppl_key]))
    return steps, ppls


def fig_training_curves():
    series = [
        ('Baseline (winner)', os.path.join(ROOT, 'seed_val', 'seed_789', 'training_log.txt'), CAT_BLUE),
        ('Curriculum', os.path.join(ROOT, 'experiments', '2c_curriculum', 'seed_val', 'seed_789', 'training_log.txt'), CAT_VIOLET),
        ('All Five (worst)', os.path.join(ROOT, 'experiments', '4_all_five', 'seed_val', 'seed_789', 'training_log.txt'), CAT_RED),
    ]

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for label, path, color in series:
        if not os.path.exists(path):
            continue
        steps, ppls = read_training_log(path)
        ax.plot(steps, ppls, color=color, linewidth=2.0, label=label)

    ax.set_xlabel('Training step (seed 789)', fontsize=11)
    ax.set_ylabel('Validation perplexity', fontsize=11)
    ax.tick_params(labelsize=10)
    ax.grid(color=GRIDLINE, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, loc='upper right', labelcolor=INK_PRIMARY)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig_training_curves.pdf'))
    plt.close(fig)
    print('wrote fig_training_curves.pdf')


# ============================================================
# Figure 3: quantization delta, all 15 configs, colored by whether
# curriculum/dynbatch is involved (the pattern found at full n=15)
# ============================================================
def fig_quant_delta():
    # (label, delta, std, has_curriculum_or_dynbatch)
    rows = [
        ("FP16+Quant",          1.120, 0.123, False),
        ("Flash Attention",     1.059, 0.109, False),
        ("Flash+Quant",         1.033, 0.094, False),
        ("Baseline",            1.074, 0.130, False),
        ("FP16",                1.015, 0.136, False),
        ("FP16+Flash",          0.959, 0.110, False),
        ("FP16+Curriculum",     0.924, 0.165, True),
        ("Flash+Curriculum",    0.920, 0.149, True),
        ("FP16+DynBatch",       0.887, 0.129, True),
        ("Dynamic Batching",    0.886, 0.083, True),
        ("Curriculum+Quant",    0.835, 0.118, True),
        ("Curriculum",          0.835, 0.118, True),
        ("Curriculum+DynBatch", 0.775, 0.120, True),
        ("Flash+DynBatch",      0.760, 0.141, True),
        ("All Five",            0.643, 0.128, True),
    ]
    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]
    deltas = [r[1] for r in rows]
    stds   = [r[2] for r in rows]
    colors = [CAT_VIOLET if r[3] else CAT_BLUE for r in rows]

    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    y = range(len(rows))
    ax.barh(y, deltas, xerr=stds, color=colors, height=0.66,
            error_kw=dict(ecolor=INK_PRIMARY, elinewidth=1.2, capsize=2.5, capthick=1.2))
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlabel('INT8 post-training perplexity delta (n=5 seeds, $\\pm$ std)', fontsize=11)
    ax.tick_params(axis='x', labelsize=10)
    ax.set_xlim(0, 1.4)
    ax.grid(axis='x', color=GRIDLINE, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    for yi, (v, s) in enumerate(zip(deltas, stds)):
        ax.text(v + s + 0.02, yi, f'{v:.2f}', va='center', ha='left',
                 fontsize=9.5, color=INK_PRIMARY, fontweight='bold')

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=CAT_BLUE, label='Neither curriculum nor dynamic batching'),
        plt.Rectangle((0, 0), 1, 1, color=CAT_VIOLET, label='Curriculum and/or dynamic batching'),
    ]
    # Placed above the axes (figure-relative), well clear of every bar/label.
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.0, 1.01),
              frameon=False, fontsize=9.5, ncol=1, labelcolor=INK_PRIMARY)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig_quant_delta.pdf'))
    plt.close(fig)
    print('wrote fig_quant_delta.pdf')


# ============================================================
# Figure 4: model architecture — standard GPT-2-style decoder stack,
# drawn exactly as implemented in model.py / config.py (no invented
# components: pre-norm blocks, manual causal self-attention, tied
# LM head). Not an "optimization map" — a plain reference diagram,
# the form most architecture-uses-a-standard-block papers show.
# ============================================================
def fig_architecture():
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    # Compressed vertical layout (smaller gaps than the original) so a larger
    # on-page \includegraphics width renders bigger text without costing more
    # vertical space than the original, more-sparse version did.
    fig, ax = plt.subplots(figsize=(4.8, 6.7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13.95)
    ax.axis('off')

    def box(cx, cy, w, h, text, fc=SURFACE, ec=INK_SECONDARY, tc=INK_PRIMARY,
            fontsize=10, lw=1.3, zorder=3):
        b = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                            boxstyle='round,pad=0.06,rounding_size=0.12',
                            linewidth=lw, edgecolor=ec, facecolor=fc, zorder=zorder)
        ax.add_patch(b)
        ax.text(cx, cy, text, ha='center', va='center', fontsize=fontsize,
                 color=tc, zorder=zorder + 1, linespacing=1.3)
        return cx, cy, w, h

    def arrow(x1, y1, x2, y2, color=INK_PRIMARY, lw=1.3):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=10,
                             linewidth=lw, color=color, zorder=2)
        ax.add_patch(a)

    def plus(cx, cy, r=0.19):
        c = plt.Circle((cx, cy), r, facecolor=SURFACE, edgecolor=INK_PRIMARY,
                        linewidth=1.3, zorder=4)
        ax.add_patch(c)
        ax.text(cx, cy, '+', ha='center', va='center', fontsize=10.5,
                 color=INK_PRIMARY, zorder=5, fontweight='bold')

    cx = 5.0
    w_main = 6.6
    GAP = 0.22

    # --- input / embeddings ---
    box(cx, 0.70, 4.4, 0.7, 'Input token IDs', fontsize=10)
    arrow(cx, 1.05, cx, 1.05 + GAP)
    box(cx, 1.72, w_main, 0.9,
        'Token Embedding (50,257 × 384)\n⊕ Positional Embedding (256 × 384)',
        fc='#eef1fa', ec=CAT_BLUE, fontsize=9.5)
    arrow(cx, 2.17, cx, 2.17 + GAP)
    box(cx, 2.69, w_main, 0.6, 'Dropout ($p$=0.1)', fontsize=10)
    arrow(cx, 2.99, cx, 2.99 + GAP)

    # --- transformer block (outer dashed container, drawn last so lines sit under label) ---
    blk_y0, blk_y1 = 3.21, 9.82
    outer = FancyBboxPatch((cx - w_main / 2 - 0.35, blk_y0), w_main + 0.7, blk_y1 - blk_y0,
                            boxstyle='round,pad=0.08,rounding_size=0.18',
                            linewidth=1.3, edgecolor=INK_SECONDARY, facecolor='none',
                            linestyle=(0, (4, 2)), zorder=1)
    ax.add_patch(outer)
    ax.text(cx + w_main / 2 - 0.05, blk_y1 - 0.16, '$\\times\\,8$ blocks',
             ha='right', va='top', fontsize=10.5, color=INK_PRIMARY,
             style='italic', fontweight='bold', zorder=6)

    y = 3.715
    box(cx, y, w_main, 0.65, 'LayerNorm', fontsize=10)
    arrow(cx, y + 0.325, cx, y + 0.325 + GAP)

    y = 4.735
    box(cx, y, w_main, 0.95,
        'Masked Multi-Head Self-Attention\n6 heads $\\times$ 64 dim (causal)',
        fc='#f0eefa', ec=CAT_VIOLET, fontsize=9.5)
    arrow(cx, y + 0.475, cx, y + 0.475 + 0.18)

    y_add1 = 5.56
    plus(cx, y_add1)
    # residual: from just after dropout (bottom of block) around to add-1
    arrow(cx - w_main / 2 - 0.15, blk_y0, cx - w_main / 2 - 0.15, y_add1)
    arrow(cx - w_main / 2 - 0.15, y_add1, cx - 0.19, y_add1)
    arrow(cx, y_add1 + 0.19, cx, y_add1 + 0.19 + GAP)

    y = 6.275
    box(cx, y, w_main, 0.65, 'LayerNorm', fontsize=10)
    arrow(cx, y + 0.325, cx, y + 0.325 + GAP)

    y = 7.395
    box(cx, y, w_main, 1.15,
        'Feed-Forward\nLinear (384 $\\to$ 1536) $\\to$ GELU $\\to$\nLinear (1536 $\\to$ 384)',
        fc='#eef1fa', ec=CAT_BLUE, fontsize=9.5)
    arrow(cx, y + 0.575, cx, y + 0.575 + 0.18)

    y_add2 = 8.32
    plus(cx, y_add2)
    arrow(cx + w_main / 2 + 0.15, y_add1, cx + w_main / 2 + 0.15, y_add2)
    arrow(cx + w_main / 2 + 0.15, y_add2, cx + 0.19, y_add2)
    arrow(cx, y_add2 + 0.19, cx, blk_y1 - 0.35)

    # small dots to hint at the 7 remaining stacked blocks
    for dy in (-0.22, 0, 0.22):
        ax.plot(cx, (blk_y1 + y_add2) / 2 + dy, marker='o', markersize=2.2,
                 color=INK_SECONDARY, zorder=6)

    arrow(cx, blk_y1, cx, blk_y1 + GAP)

    # --- output head ---
    y = 10.365
    box(cx, y, w_main, 0.65, 'Final LayerNorm', fontsize=10)
    arrow(cx, y + 0.325, cx, y + 0.325 + GAP)

    y = 11.36
    box(cx, y, w_main, 0.9, 'Linear LM Head (384 × 50,257)\n(weight-tied with token embedding)',
        fc='#eef1fa', ec=CAT_BLUE, fontsize=9.5)
    arrow(cx, y + 0.45, cx, y + 0.45 + GAP)

    y = 12.355
    box(cx, y, w_main, 0.65, 'Softmax', fontsize=10)
    arrow(cx, y + 0.325, cx, y + 0.325 + GAP)

    box(cx, 13.25, 5.4, 0.7, 'Next-token probability distribution',
        fc='#eef1fa', ec=CAT_BLUE, fontsize=9.8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig_architecture.pdf'))
    plt.close(fig)
    print('wrote fig_architecture.pdf')


if __name__ == '__main__':
    fig_ablation()
    fig_training_curves()
    fig_quant_delta()
    fig_architecture()
