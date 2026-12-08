#!/usr/bin/env python3
"""Report figures, drawn from all_scores.csv (same per-task values as final_results.csv) and the
learned-head run folders.

fig_main_84.pdf    84 tasks, delta vs real PBS: r_delta and MSE (relative to shared scGen) per method.
fig_cd14_nk.pdf    CD14 Mono + NK: each method against real and against decoded PBS.
fig_training.pdf   Learned head: training vs validation error per epoch, and epochs selected.
fig_weights.pdf    Cosine-attention weights for every held-out cell type.

python make_figures.py ../../data      (folder that holds anchor_heads_<cell type>/)
Sized for a NeurIPS text column (5.5 in), Times, vector output with embedded fonts.
"""
import glob
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from build_final_results import per_task

WIDTH = 5.5
INK, MUTED, LIGHT, GRID = '#222222', '#6b6b6b', '#bdbdbd', '#ececec'
BLUE, VERMILION = '#0072B2', '#D55E00'          # Okabe-Ito, colorblind safe
OURS = {'S2', 'S3', 'S4', 'S7'}                  # methods that share the per-cell-type VAE with S1

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'axes.linewidth': 0.6, 'axes.edgecolor': '#444444', 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 0, 'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})


def label(ax, s, x=-0.02):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight='bold', ha='right', va='bottom')


def boot_ci(v, log=False, n=10000, seed=0):
    v = np.log(v) if log else np.asarray(v)
    m = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    lo, hi, mid = np.percentile(m, 2.5), np.percentile(m, 97.5), v.mean()
    return (np.exp(mid), np.exp(lo), np.exp(hi)) if log else (mid, lo, hi)


def save(fig, name):
    fig.savefig(f'{name}.pdf')
    fig.savefig(f'{name}.png', dpi=300)


def figure_main(tasks):
    methods = [('R02', 'Naive mean shift'), ('R03', 'scGen'), ('S1', 'Shared scGen'), ('S2', 'Uniform weights'),
               ('S3', 'Cosine attention'), ('S4', 'Learned head'), ('S7', 'Blend')]
    ids = [m for m, _ in methods]
    t = tasks[tasks.delta_vs.eq('real_pbs')]
    r = t.pivot_table(index='cell_type', columns='id', values='r_all')[ids]
    mse = t.pivot_table(index='cell_type', columns='id', values='mse')[ids]
    assert len(r) == 14 and r.notna().all().all()
    rel = mse.div(mse['S1'], axis=0)
    y = np.arange(len(ids))[::-1]
    jitter = np.random.default_rng(1).uniform(-0.17, 0.17, len(r))

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.15), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, table, log in [(axes[0], r, False), (axes[1], rel, True)]:
        for yi, mid in zip(y, ids):
            ax.scatter(table[mid], yi + jitter, s=6, color=LIGHT, lw=0, zorder=1)
            m, lo, hi = boot_ci(table[mid].values, log)
            col = BLUE if mid in OURS else INK
            ax.plot([lo, hi], [yi, yi], color=col, lw=1.3, zorder=2, solid_capstyle='butt')
            ax.scatter(m, yi, s=20, color=col, zorder=3, lw=0)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False)
    axes[0].set_yticks(y, [n for _, n in methods])
    axes[0].set_xlabel(r'$r_\Delta$ (Pearson, all genes)')
    axes[0].set_xlim(0.4, 0.92)
    axes[1].set_xscale('log')
    axes[1].set_xticks([0.3, 0.5, 0.7, 1, 1.4], ['0.3', '0.5', '0.7', '1', '1.4'])
    axes[1].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[1].axvline(1, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    axes[1].set_xlabel(r'MSE$_\Delta$ relative to shared scGen (log)')
    label(axes[0], 'a', -0.33)
    label(axes[1], 'b')
    save(fig, 'fig_main_84')


def figure_reference(tasks):
    methods = [('R03', 'scGen'), ('S1', 'Shared scGen'), ('S3', 'Cosine attention'), ('R11b', 'Attention model'),
               ('S4', 'Learned head'), ('S7', 'Blend')]
    t = tasks[tasks.cell_type.isin(['CD14 Mono', 'NK'])]
    y = np.arange(len(methods))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.75), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, m, xl in [(axes[0], 'r_all', r'$r_\Delta$ (Pearson, all genes)'),
                      (axes[1], 'mse', r'MSE$_\Delta$ ($\times 10^{-3}$)')]:
        scale = 1e3 if m == 'mse' else 1
        for yi, (mid, _) in zip(y, methods):
            v = {ref: t[t.id.eq(mid) & t.delta_vs.eq(ref)][m].mean() * scale for ref in ['real_pbs', 'decoded_pbs']}
            ax.annotate('', xy=(v['decoded_pbs'], yi), xytext=(v['real_pbs'], yi),
                        arrowprops=dict(arrowstyle='-', color=LIGHT, lw=1.6), zorder=1)
            ax.scatter(v['real_pbs'], yi, s=22, color=BLUE, lw=0, zorder=3)
            ax.scatter(v['decoded_pbs'], yi, s=22, facecolor='white', edgecolor=VERMILION, lw=1.1, zorder=2)
        ax.set_xlabel(xl)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False)
    axes[0].set_yticks(y, [n for _, n in methods])
    axes[0].set_ylim(-0.6, len(methods) - 0.4)
    label(axes[0], 'a', -0.25)
    label(axes[1], 'b')
    handles = [Line2D([], [], marker='o', ls='', ms=4.5, color=BLUE, label=r'$\Delta$ vs. real PBS'),
               Line2D([], [], marker='o', ls='', ms=4.5, markerfacecolor='white', markeredgecolor=VERMILION,
                      label=r'$\Delta$ vs. decoded PBS')]
    fig.legend(handles=handles, frameon=False, loc='lower center', ncol=2, bbox_to_anchor=(0.55, 0.97),
               handletextpad=0.2, columnspacing=1.5)
    save(fig, 'fig_cd14_nk')


def figure_training(data_dir):
    frames = []
    for f in sorted(glob.glob(os.path.join(data_dir, 'anchor_heads_*', 'training_history.csv'))):
        d = pd.read_csv(f)
        frames.append(d[d.variant.eq('none')].assign(run=os.path.dirname(f)))
    h = pd.concat(frames)
    sel = h[h.phase.eq('selection')]
    chosen = h[h.phase.eq('refit')].groupby(['run', 'seed']).epoch.max()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.75), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.3))
    ax = axes[0]
    for col, name, c in [('train_gene_mse', 'training cell types', BLUE),
                         ('val_gene_mse', 'validation cell types', VERMILION)]:
        g = sel.groupby('epoch')[col]
        n = g.size()
        q = g.quantile([0.25, 0.5, 0.75]).unstack()[n >= 21] * 1e3   # epochs reached by at least half the runs
        ax.fill_between(q.index, q[0.25], q[0.75], color=c, alpha=0.18, lw=0)
        ax.plot(q.index, q[0.5], color=c, lw=1.3, label=name)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'MSE$_\Delta$ ($\times 10^{-3}$)')
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(True)
    ax.tick_params(axis='y', length=2.5)
    ax.legend(frameon=False, loc='upper right')
    label(ax, 'a', -0.1)
    ax = axes[1]
    ax.hist(chosen.values, bins=np.arange(10, 81, 10), color=MUTED, edgecolor='white', lw=0.8)
    ax.set_xlabel('Epochs selected')
    ax.set_ylabel('Runs')
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.tick_params(axis='y', length=2.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    label(ax, 'b', -0.12)
    save(fig, 'fig_training')
    return chosen


def figure_weights(data_dir):
    w = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(data_dir, 'anchor_heads_*', 'anchor_weights.csv'))])
    w = w[w.variant.eq('cosine')].pivot_table(index='holdout', columns='source', values='weight')
    groups = [('Myeloid', ['CD14 Mono', 'CD16 Mono', 'cDC']), ('B', ['B Naive', 'B Intermediate/Memory']),
              ('T', ['CD4 Naive', 'CD4 Memory', 'Treg', 'CD8 Naive', 'CD8 Memory', 'MAIT']),
              ('NK/NKT', ['NKT', 'NK', 'NK CD56bright'])]
    order = [c for _, cs in groups for c in cs]
    names = [c.replace('B Intermediate/Memory', 'B Int./Mem.').replace('NK CD56bright', 'NK CD56$^{\\rm bright}$')
             for c in order]
    w = w.reindex(index=order, columns=order)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(np.ma.masked_invalid(w.values), cmap='Blues', vmin=0, vmax=1)
    ax.set_facecolor('#f4f4f4')
    for i in range(len(order)):
        for j in range(len(order)):
            v = w.values[i, j]
            if np.isfinite(v) and v >= 0.2:
                ax.text(j, i, f'{v:.2f}'.lstrip('0'), ha='center', va='center', fontsize=5.5,
                        color='white' if v > 0.55 else INK)
    edges = np.cumsum([len(cs) for _, cs in groups])[:-1] - 0.5
    for e in edges:
        ax.axhline(e, color='white', lw=1.5)
        ax.axvline(e, color='white', lw=1.5)
    ax.set_xticks(range(len(order)), names, rotation=55, ha='right', rotation_mode='anchor', fontsize=6.5)
    ax.set_yticks(range(len(order)), names, fontsize=6.5)
    ax.set_xlabel('Training cell type $t$')
    ax.set_ylabel('Held-out cell type $k$')
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_visible(False)
    cb.set_label('$w_{k,t}$', fontsize=8)
    save(fig, 'fig_weights')


if __name__ == '__main__':
    data_dir = sys.argv[1] if len(sys.argv) > 1 else '../../data'
    tasks = per_task(pd.read_csv('all_scores.csv', low_memory=False))
    figure_main(tasks)
    figure_reference(tasks)
    chosen = figure_training(data_dir)
    print(f'epochs selected: median {chosen.median():.0f}, range {chosen.min()}-{chosen.max()}')
    figure_weights(data_dir)
