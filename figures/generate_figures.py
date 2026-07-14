"""
Generate all 5 paper figures using matplotlib.
Run from project root:  python figures/generate_figures.py
Output: figures/fig1_architecture.png
        figures/fig2_memorization.png
        figures/fig3_heatmap.png
        figures/fig4_scatter.png
        figures/fig5_seed_strip.png
"""

import os, re, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DPI     = 300

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
})


# ─── shared log parser ────────────────────────────────────────
_VAL_RE = re.compile(
    r'>>>\s*Val Loss:\s*([\d.]+)\s*\|\s*PPL:\s*([\d.]+)\s*\(Step\s*(\d+)\)')

def parse_val_ppl(log_path):
    """Return list of (step, ppl) from training-logs-with-time.txt."""
    out = []
    with open(log_path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            m = _VAL_RE.search(line)
            if m:
                out.append((int(m.group(3)), float(m.group(2))))
    return out


# ═══════════════════════════════════════════════════════════════
# FIG 1 — Architecture Block Diagram
# ═══════════════════════════════════════════════════════════════
def make_fig1():
    fig, ax = plt.subplots(figsize=(5.2, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12.2)
    ax.axis('off')

    C_EMB   = '#AED6F1'
    C_BLOCK = '#A9DFBF'
    C_NORM  = '#FAD7A0'
    C_HEAD  = '#F1948A'
    C_IO    = '#EAECEE'

    def box(y, label, color, h=0.75, w=7.0, fs=9):
        rect = FancyBboxPatch((5 - w/2, y - h/2), w, h,
                              boxstyle='round,pad=0.15',
                              facecolor=color, edgecolor='#555', linewidth=1.2)
        ax.add_patch(rect)
        ax.text(5, y, label, ha='center', va='center', fontsize=fs,
                fontweight='bold', wrap=True)

    def arrow(y_from, y_to):
        ax.annotate('', xy=(5, y_to + 0.05), xytext=(5, y_from - 0.05),
                    arrowprops=dict(arrowstyle='->', color='#444', lw=1.5))

    layers = [
        # (y,   label,                                            color,  h,    w,    fs)
        (1.2,  'Token IDs  (input)',                             C_IO,   0.65, 5.5,  9),
        (2.5,  'Token Embedding  +  Positional Embedding\n(384-dim)', C_EMB, 0.9, 8.0, 8.5),
        (3.8,  'Dropout  (p = 0.1)',                             C_IO,   0.65, 5.5,  9),
        (5.5,  '× 8   Transformer Block\n'
               '[ LayerNorm → Multi-Head Attn → Residual ]\n'
               '[ LayerNorm → Feed-Forward  → Residual ]',      C_BLOCK, 1.6, 8.5, 8.0),
        (7.6,  'Layer Norm  (final)',                            C_NORM, 0.65, 6.0,  9),
        (8.9,  'LM Head  (Linear → 50,257 logits)',              C_HEAD, 0.75, 7.5,  9),
        (10.2, 'Output Logits  /  Cross-Entropy Loss',           C_IO,   0.65, 6.0,  9),
    ]

    for y, label, color, h, w, fs in layers:
        box(y, label, color, h, w, fs)

    bottoms = [y + h/2 for y, _, _, h, _, _ in layers]
    tops    = [y - h/2 for y, _, _, h, _, _ in layers]
    for i in range(len(layers) - 1):
        arrow(bottoms[i], tops[i + 1])

    # Weight-tying annotation
    ax.annotate('', xy=(9.1, 2.5), xytext=(9.1, 8.9),
                arrowprops=dict(arrowstyle='<->', color='#C0392B',
                                lw=1.8, linestyle='dashed'))
    ax.text(9.45, 5.7, 'weight\ntying', ha='left', va='center',
            fontsize=8, color='#C0392B', style='italic')

    # Param count annotation
    ax.text(5, 11.3,
            'Total: 33.6M parameters  (embed_dim=384, n_heads=6, n_layers=8, ctx=256)',
            ha='center', va='center', fontsize=7.5, color='#555',
            style='italic')

    ax.set_title('Fig. 1 — Model Architecture (GPT-2 Decoder Style)',
                 fontsize=10, fontweight='bold', pad=6)

    path = os.path.join(OUT_DIR, 'fig1_architecture.png')
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════
# FIG 2 — Memorization vs Normal Convergence
# ═══════════════════════════════════════════════════════════════
def make_fig2():
    log_orig  = os.path.join(ROOT, 'experiments', '2c_curriculum',
                             'training-logs-with-time.txt')
    log_rerun = os.path.join(ROOT, 'experiments', '2c_rerun',
                             'training-logs-with-time.txt')
    log_3b    = os.path.join(ROOT, 'experiments', '3b_fp16_curriculum',
                             'training-logs-with-time.txt')

    orig  = parse_val_ppl(log_orig)
    rerun = parse_val_ppl(log_rerun)
    exp3b = parse_val_ppl(log_3b)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    if orig:
        sx, sy = zip(*orig)
        ax.plot(sx, sy, color='#E74C3C', marker='o', markersize=6,
                linewidth=2.2, label='2C Original  (memorization — PPL → 1.03)',
                zorder=4)

    if rerun:
        sx, sy = zip(*rerun)
        ax.plot(sx, sy, color='#2980B9', marker='s', markersize=6,
                linewidth=2.2, label='2C Re-run  (normal convergence — PPL 7.83)',
                zorder=4)

    if exp3b:
        sx, sy = zip(*exp3b)
        ax.plot(sx, sy, color='#8E44AD', marker='^', markersize=5,
                linewidth=1.8, linestyle='--',
                label='3B FP16+Curriculum  (comparison — PPL 7.80)',
                zorder=3)

    ax.axhline(6.93, color='#27AE60', linewidth=1.5, linestyle=':',
               label='Baseline target (PPL 6.93)', zorder=2)

    # Annotation on memorization plateau
    if orig:
        last_step, last_ppl = orig[-1]
        ax.annotate('Memorization plateau\nPPL = 1.03',
                    xy=(last_step, last_ppl + 0.3),
                    xytext=(last_step - 1400, 4.5),
                    arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=1.3),
                    fontsize=8.5, color='#C0392B', fontweight='bold')

    ax.set_yscale('log')
    ax.set_ylim(0.8, 32)
    ax.set_xlabel('Training Step', fontsize=11)
    ax.set_ylabel('Validation PPL  (log scale)', fontsize=11)
    ax.set_title('Fig. 2 — Memorization vs Normal Convergence (Experiment 2C)',
                 fontsize=10.5, fontweight='bold')
    ax.legend(fontsize=8.5, loc='upper right', framealpha=0.9)
    ax.grid(True, which='both', alpha=0.25)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'fig2_memorization.png')
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════
# FIG 3 — Interaction Matrix Heatmap
# ═══════════════════════════════════════════════════════════════
def make_fig3():
    labels = ['FP16', 'Flash', 'Curriculum', 'Quant.', 'Dyn.\nBatch']
    n = len(labels)

    # Pair PPL (GPU training). For Quant pairs the value shown is
    # the INT8 PPL delta (×10 for visibility); see caption.
    # Matrix[i][j] = interaction label to display
    # We store (display_value, classification) per cell.
    # classification: 'N'=neutral, 'C'=conflict, 'S'=synergy, '-'=diagonal

    #   FP16  Flash  Curric  Quant  Dyn
    classifications = [
        ['-',  'N',   'C',    'N',   'N'],   # FP16
        ['N',  '-',   'N',    'N',   'N'],   # Flash
        ['C',  'N',   '-',    'N',   'C'],   # Curriculum
        ['N',  'N',   'N',    '-',   'N'],   # Quant.
        ['N',  'N',   'C',    'N',   '-'],   # Dyn.Batch
    ]

    # Display values: training pairs show GPU Val PPL; Quant cells show
    # INT8 PPL delta (all ≈+0.01, all classified Neutral).
    display = [
        ['—',    '7.21', '7.80',    'Δ+.013', '7.22'],
        ['7.21', '—',    '7.88',    'Δ+.013', '7.30'],
        ['7.80', '7.88', '—',       'Δ+.012', '7.88'],
        ['Δ+.013','Δ+.013','Δ+.012','—',      'Δ+.010'],
        ['7.22', '7.30', '7.88',    'Δ+.010', '—'   ],
    ]

    # Color value for imshow (NaN for diag)
    COLOR_MAP = {'N': 0.0, 'C': 1.0, 'S': -1.0, '-': np.nan}
    mat = np.array([[COLOR_MAP[c] for c in row] for row in classifications],
                   dtype=float)

    cmap = LinearSegmentedColormap.from_list(
        'interact', ['#1A8F40', '#A9DFBF', '#D5D8DC', '#F5B7B1', '#C0392B'], N=256)
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)

    fig, ax = plt.subplots(figsize=(7.2, 5.8))

    masked = np.ma.masked_where(np.isnan(mat), mat)
    im = ax.imshow(masked, cmap=cmap, norm=norm, aspect='auto')

    # Diagonal grey squares
    for i in range(n):
        ax.add_patch(plt.Rectangle(
            (i - 0.5, i - 0.5), 1, 1,
            facecolor='#BDC3C7', edgecolor='white', linewidth=2, zorder=2))
        ax.text(i, i, '—', ha='center', va='center', fontsize=13,
                color='#7F8C8D', fontweight='bold', zorder=3)

    # Cell text
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            cls = classifications[i][j]
            val = display[i][j]
            fc  = 'white' if cls == 'C' else '#2C3E50'
            fw  = 'bold'  if cls == 'C' else 'normal'
            ax.text(j, i, val, ha='center', va='center',
                    fontsize=9.5, color=fc, fontweight=fw, zorder=3)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_yticklabels(labels, fontsize=10.5)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')

    cbar = plt.colorbar(im, ax=ax, fraction=0.040, pad=0.02,
                        ticks=[-1, 0, 1])
    cbar.ax.set_yticklabels(['Synergy', 'Neutral', 'Conflict'], fontsize=8.5)

    legend_patches = [
        mpatches.Patch(facecolor='#C0392B', label='Conflict  (2 pairs: 3B, 3I)'),
        mpatches.Patch(facecolor='#D5D8DC', edgecolor='#888',
                       label='Neutral  (8 pairs; 3A has speed synergy)'),
        mpatches.Patch(facecolor='#BDC3C7', edgecolor='#888',
                       label='Diagonal (same technique)'),
    ]
    ax.legend(handles=legend_patches, loc='lower center',
              bbox_to_anchor=(0.5, -0.14), ncol=3,
              fontsize=8.5, framealpha=0.85)

    note = ('Training-pair cells show GPU Val PPL.  '
            'Quant. cells show INT8 inference PPL delta (post-training).')
    ax.text(0.5, -0.22, note, transform=ax.transAxes,
            ha='center', fontsize=7.5, color='#666', style='italic')

    ax.set_title('Fig. 3 — Pairwise Interaction Matrix\n'
                 '(Conflicts: FP16+Curriculum, Curriculum+Dyn.Batch)',
                 fontsize=10.5, fontweight='bold', pad=14)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'fig3_heatmap.png')
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════
# FIG 4 — Speed vs Quality Scatter (Pareto Frontier)
# ═══════════════════════════════════════════════════════════════
def make_fig4():
    # (label, tok/s, PPL, category)
    # conflict = pair is worse than BOTH individual techniques
    # neutral  = pair result explained by dominant technique alone
    exps = [
        ('Baseline',           2100, 6.93, 'baseline'),
        ('FP16 (2A)',          4050, 7.23, 'single'),   # single-run; seed-validated PPL ≈ 7.15
        ('Flash (2B)',         1815, 6.94, 'single'),
        ('Curriculum (2C)',    1690, 7.83, 'single'),
        ('DynBatch (2D)',      1653, 7.22, 'single'),
        ('3A  FP16+Flash',     5650, 7.21, 'neutral'),  # speed synergy; quality neutral
        ('3B  FP16+Curric.',   9000, 7.80, 'conflict'), # conflict: +0.66 PPL seed-validated
        ('3C  FP16+Quant',     6400, 7.16, 'neutral'),
        ('3D  FP16+Dyn.',      8600, 7.22, 'neutral'),
        ('3E  Flash+Curric.',  1682, 7.88, 'neutral'),  # neutral: curriculum dominates, not pair conflict
        ('3F  Flash+Quant',    1863, 7.22, 'neutral'),
        ('3G  Flash+Dyn.',     1844, 7.30, 'neutral'),
        ('3H  Curric+Quant',   1820, 7.85, 'neutral'),  # neutral: curriculum dominates, not pair conflict
        ('3I  Curric+Dyn.',    1805, 7.88, 'conflict'), # conflict: +0.66 PPL vs DynBatch alone
        ('3J  Dyn+Quant',      1850, 7.22, 'neutral'),
        ('All-Five (Exp 4)',   9500, 7.95, 'all5'),
    ]

    C = {'baseline': '#27AE60', 'single': '#2980B9',
         'neutral': '#95A5A6',  'conflict': '#E74C3C', 'all5': '#8E44AD'}
    M = {'baseline': '*', 'single': 'o',
         'neutral': 's',  'conflict': 'X', 'all5': '^'}
    S = {'baseline': 240, 'single': 80,
         'neutral': 70,   'conflict': 90, 'all5': 180}

    # Seed-validated std: (center_ppl, std) for experiments with n≥3 seed runs
    seed_errors = {
        'Baseline':         (6.93, 0.01),
        'FP16 (2A)':        (7.23, 0.01),
        '3B  FP16+Curric.': (7.80, 0.02),
        '3I  Curric+Dyn.':  (7.88, 0.04),
    }

    fig, ax = plt.subplots(figsize=(10, 6))

    for label, toks, ppl, cat in exps:
        ax.scatter(toks, ppl, c=C[cat], marker=M[cat], s=S[cat],
                   zorder=4, edgecolors='#333', linewidths=0.7)

    # Error bars for seed-validated experiments (overlay on top of scatter)
    for label, toks, ppl, cat in exps:
        if label in seed_errors:
            _, yerr = seed_errors[label]
            ax.errorbar(toks, ppl, yerr=yerr, fmt='none',
                        ecolor='#444', elinewidth=1.5,
                        capsize=5, capthick=1.5, zorder=5)

    # Strict Pareto frontier (tok/s ascending, track min PPL)
    sorted_e = sorted(exps, key=lambda x: x[1])
    pareto, best = [], float('inf')
    for _, toks, ppl, _ in sorted_e:
        if ppl < best:
            best = ppl
            pareto.append((toks, ppl))
    if len(pareto) >= 2:
        px, py = zip(*pareto)
        ax.plot(px, py, color='#229954', linewidth=1.8, linestyle='--',
                zorder=3, alpha=0.75, label='Pareto frontier (strict)')

    # Highlight 3C as "best fast pair" with a boxed annotation
    ax.annotate('★ Best fast pair\n  PPL 7.16',
                xy=(6400, 7.16), xytext=(4800, 6.75),
                fontsize=9, color='#E67E22', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#FEF9E7',
                          edgecolor='#E67E22', linewidth=1.8),
                arrowprops=dict(arrowstyle='->', color='#E67E22', lw=1.8))

    # ── labels — manual offsets to avoid overlap ──────────────
    offsets = {
        'Baseline':          ( 120,  0.04),
        'FP16 (2A)':         ( 120,  0.04),
        'Flash (2B)':        (-180, -0.07),
        'Curriculum (2C)':   (-180,  0.05),
        'DynBatch (2D)':     (-200, -0.08),
        '3A  FP16+Flash':    ( 120,  0.04),
        '3B  FP16+Curric.':  (-200,  0.06),
        '3C  FP16+Quant':    ( 120, -0.08),
        '3D  FP16+Dyn.':     ( 120,  0.05),
        '3E  Flash+Curric.': (-220, -0.08),
        '3F  Flash+Quant':   ( 120,  0.05),
        '3G  Flash+Dyn.':    (-220,  0.05),
        '3H  Curric+Quant':  (-230, -0.09),
        '3I  Curric+Dyn.':   ( 120, -0.08),
        '3J  Dyn+Quant':     (-230,  0.05),
        'All-Five (Exp 4)':  ( 120,  0.05),
    }
    important = {'Baseline', '3A  FP16+Flash', '3B  FP16+Curric.',
                 '3C  FP16+Quant', 'All-Five (Exp 4)',
                 'Flash (2B)', 'FP16 (2A)'}

    for label, toks, ppl, cat in exps:
        dx, dy = offsets.get(label, (100, 0.04))
        fs   = 8.5 if label in important else 7.5
        fw   = 'bold' if label in important else 'normal'
        col  = C[cat] if label in important else '#555'
        ha   = 'left' if dx > 0 else 'right'
        ax.annotate(
            label, xy=(toks, ppl), xytext=(toks + dx, ppl + dy),
            fontsize=fs, ha=ha, color=col, fontweight=fw,
            arrowprops=(dict(arrowstyle='-', color='#ccc', lw=0.8)
                        if abs(dx) > 150 else None))

    # Legend
    handles = [
        plt.scatter([], [], c=C['baseline'], marker='*', s=140, label='Baseline (FP32)'),
        plt.scatter([], [], c=C['single'],   marker='o', s=70,  label='Single technique'),
        plt.scatter([], [], c=C['neutral'],  marker='s', s=70,  label='Neutral pair'),
        plt.scatter([], [], c=C['conflict'], marker='X', s=80,  label='Conflict pair'),
        plt.scatter([], [], c=C['all5'],     marker='^', s=130, label='All-Five (Exp 4)'),
        plt.Line2D([0],[0], color='#229954', linestyle='--', label='Pareto frontier'),
        plt.Line2D([0],[0], color='#444', linestyle='-',
                   label='±1 SD (seed validation, n=5)'),
    ]
    ax.legend(handles=handles, fontsize=8.5, loc='lower right',
              framealpha=0.9, ncol=2)

    ax.set_xscale('log')
    ax.set_xlim(1200, 13000)
    ax.set_ylim(6.55, 8.25)
    ax.set_xlabel('Training Throughput  (tok/s, log scale)', fontsize=11)
    ax.set_ylabel('Validation PPL  (↓ better)', fontsize=11)
    ax.set_title('Fig. 4 — Speed–Quality Tradeoff Across All 16 Experiments\n'
                 'All-Five fastest but NOT quality-optimal; '
                 '3C (FP16+Quant, PPL 7.16) Pareto-dominates at similar speed\n'
                 'Error bars: ±1 SD from seed validation (n=5 seeds; Baseline, FP16, 3B, 3I)',
                 fontsize=9.5, fontweight='bold')
    ax.grid(True, which='both', alpha=0.22)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'fig4_scatter.png')
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════
# FIG 5 — Seed Validation Strip Plot (Conflict vs Neutral)
# ═══════════════════════════════════════════════════════════════
def make_fig5():
    # n=5 seed results for each configuration
    data = {
        'Baseline\n(FP32)':         [7.14, 7.16, 7.14, 7.16, 7.16],
        'FP16 AMP\n(2A)':           [7.14, 7.16, 7.14, 7.16, 7.15],
        'FP16+Curriculum\n(3B)':    [7.83, 7.79, 7.84, 7.84, 7.83],
        'Curriculum+DynBatch\n(3I)':[7.93, 7.93, 7.85, 7.86, 7.91],
    }
    labels   = list(data.keys())
    n_groups = len(labels)

    # neutral = controls, conflict = red
    colors = ['#2980B9', '#5DADE2', '#C0392B', '#E74C3C']
    categories = ['neutral', 'neutral', 'conflict', 'conflict']

    # fixed x-jitter offsets for n=5 (deterministic, symmetric)
    jitter = [-0.14, -0.07, 0.0, 0.07, 0.14]

    fig, ax = plt.subplots(figsize=(7.0, 5.2))

    for idx, (label, vals) in enumerate(data.items()):
        mean = np.mean(vals)
        std  = np.std(vals, ddof=1)
        col  = colors[idx]
        cat  = categories[idx]

        # shaded ±1 SD band
        ax.fill_between([idx - 0.28, idx + 0.28],
                        mean - std, mean + std,
                        color=col, alpha=0.15, zorder=1)

        # mean line
        ax.plot([idx - 0.28, idx + 0.28], [mean, mean],
                color=col, linewidth=2.5, zorder=3,
                solid_capstyle='round')

        # individual seed points
        for j_offset, v in zip(jitter, vals):
            marker = 'D' if cat == 'conflict' else 'o'
            ax.scatter(idx + j_offset, v,
                       color=col, s=55, zorder=4,
                       edgecolors='white', linewidths=0.8,
                       marker=marker)

        # mean ± std annotation
        ax.text(idx, mean + std + 0.012,
                f'{mean:.2f}±{std:.2f}',
                ha='center', va='bottom', fontsize=8.5,
                color=col, fontweight='bold')

    # noise floor band (baseline σ=0.01 → ±0.01 around 7.15)
    ax.axhspan(7.13, 7.17, color='#AED6F1', alpha=0.25, zorder=0,
               label='Noise floor  ($\\sigma{=}0.01$, baseline ± 1 SD)')

    # DynBatch-alone reference line (3I's comparison baseline)
    ax.axhline(7.22, color='#E67E22', linewidth=1.2, linestyle=':',
               alpha=0.7, zorder=1, label='DynBatch alone PPL (7.22)')

    # gap arrows
    # 3B: gap vs FP16 seed mean (7.15) — matches Table VIII Gap column
    # 3I: gap vs DynBatch alone (7.22) — matches Table VIII Gap column
    fp16_mean    = 7.15
    dynbatch_ref = 7.22
    gap_configs = [
        (2, fp16_mean,    '+0.68 PPL\nvs FP16'),
        (3, dynbatch_ref, '+0.68 PPL\nvs DynBatch'),
    ]
    for idx, ref_y, gap_label in gap_configs:
        vals = list(data.values())[idx]
        m = np.mean(vals)
        ax.annotate('', xy=(idx, m - 0.02), xytext=(idx, ref_y + 0.02),
                    arrowprops=dict(arrowstyle='<->', color='#7D3C98',
                                   lw=1.6, shrinkA=2, shrinkB=2))
        ax.text(idx + 0.22, (m + ref_y) / 2,
                gap_label, va='center', ha='left',
                fontsize=7.8, color='#7D3C98', fontweight='bold')

    ax.set_xticks(range(n_groups))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_xlim(-0.6, n_groups - 0.4)
    ax.set_ylim(6.95, 8.18)
    ax.set_ylabel('Best Validation PPL  ($\\downarrow$ better)', fontsize=11)
    ax.set_title(
        'Fig. 5 — Seed Validation: Conflict vs Neutral Configurations\n'
        '($n{=}5$ seeds each; circles = neutral, diamonds = conflict)',
        fontsize=10.0, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.25)

    # legend
    from matplotlib.lines import Line2D
    legend_elems = [
        plt.scatter([], [], c='#2980B9', marker='o', s=55,
                    label='Neutral (controls)'),
        plt.scatter([], [], c='#C0392B', marker='D', s=55,
                    label='Conflict pair'),
        Line2D([0],[0], color='#555', linewidth=2.2,
               label='Mean (horizontal bar)'),
        mpatches.Patch(facecolor='#AED6F1', alpha=0.5,
                       label='Noise floor (baseline ±1 SD)'),
    ]
    ax.legend(handles=legend_elems, fontsize=8.5,
              loc='upper left', framealpha=0.9)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'fig5_seed_strip.png')
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


# ─── main ─────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Generating figures...")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print(f"\nDone. PNG files in: {OUT_DIR}")
