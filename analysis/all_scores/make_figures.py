#!/usr/bin/env python3
"""Report figures, drawn only from all_scores.csv (same per-task values as final_results.csv).

fig_main_84.pdf   Figure 1. All 84 tasks (14 held-out cell types x 6 cytokines), delta vs real PBS.
                  (a) r_delta per cell type for each method, lines join the same cell type;
                  (b) MSE relative to shared scGen, per cell type.
                  Black marker: mean over cell types with a 95% bootstrap CI (resampling cell types).
fig_cd14_nk.pdf   Figure 2. CD14 Mono + NK (12 tasks, where attention was run): every method scored
                  against real PBS and against its own decoded PBS.

Sized for a NeurIPS text column (5.5 in), Times-style fonts, vector output.
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from build_final_results import per_task

FIG1 = [('R02', 'Naive'), ('R03', 'scGen'), ('S1', 'Shared scGen'), ('S2', 'Mean anchor'),
        ('S3', 'Cosine anchor'), ('S4', 'Learned head'), ('S7', 'Blend')]
FIG2 = [('R03', 'scGen'), ('S1', 'Shared scGen'), ('S3', 'Cosine anchor'), ('R11b', 'Attention'),
        ('S4', 'Learned head'), ('S7', 'Blend')]
OURS = {'S3', 'S4', 'S7'}
INK, MUTED, LINE, GRID = '#1a1a1a', '#666666', '#c2c2c2', '#e7e7e7'
BLUE, ORANGE = '#257de0', '#f47230'
WIDTH = 5.5

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'axes.edgecolor': '#474747', 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})


def boot_ci(values, n=10000, seed=0):
    v = np.asarray(values)
    idx = np.random.default_rng(seed).integers(0, len(v), (n, len(v)))
    return np.percentile(v[idx].mean(1), [2.5, 97.5])


def panel_label(ax, s):
    ax.text(-0.16, 1.0, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')


def paired_panel(ax, table, ids, ylabel, ref_line=None, log=False):
    """table: cell types x method ids."""
    x = np.arange(len(ids))
    for _, row in table[ids].iterrows():
        ax.plot(x, row.values, color=LINE, lw=0.5, zorder=1)
    for i, mid in enumerate(ids):
        col = BLUE if mid in OURS else MUTED
        ax.scatter(np.full(len(table), i), table[mid], s=7, color=col, alpha=0.75, lw=0, zorder=2)
        v = table[mid].values
        m = np.exp(np.log(v).mean()) if log else v.mean()
        lo, hi = boot_ci(np.log(v)) if log else boot_ci(v)
        if log:
            lo, hi = np.exp(lo), np.exp(hi)
        ax.errorbar(i + 0.22, m, yerr=[[m - lo], [hi - m]], fmt='o', ms=3.2, color=INK, elinewidth=0.8,
                    capsize=1.5, zorder=3)
    if ref_line is not None:
        ax.axhline(ref_line, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    if log:
        ax.set_yscale('log')
    ax.set_xlim(-0.5, len(ids) - 0.3)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def figure1(tasks):
    t = tasks[tasks.delta_vs.eq('real_pbs')]
    ids = [m for m, _ in FIG1]
    r = t.pivot_table(index='cell_type', columns='id', values='r_all', aggfunc='mean')
    mse = t.pivot_table(index='cell_type', columns='id', values='mse', aggfunc='mean')
    assert r[ids].notna().all().all() and len(r) == 14, 'Figure 1 needs all 14 cell types for every method'
    rel = mse[ids].div(mse['S1'], axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.25), gridspec_kw=dict(wspace=0.32))
    paired_panel(axes[0], r, ids, r'$r_\Delta$ (Pearson, all genes)')
    paired_panel(axes[1], rel, ids, 'MSE relative to shared scGen', ref_line=1.0, log=True)
    axes[1].yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.3, 0.5, 0.7, 1.0, 1.4]))
    axes[1].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    for ax, lab in zip(axes, 'ab'):
        ax.set_xticks(range(len(ids)), [n for _, n in FIG1], rotation=35, ha='right', rotation_mode='anchor')
        ax.tick_params(axis='x', length=0, pad=2)
        panel_label(ax, lab)
    handles = [Line2D([], [], marker='o', ls='', ms=3, color=MUTED, alpha=0.75, label='held-out cell type'),
               Line2D([], [], marker='o', ls='', ms=3, color=BLUE, alpha=0.75, label='held-out cell type (shared-VAE methods)'),
               Line2D([], [], marker='o', ls='-', ms=3.2, lw=0.8, color=INK, label='mean, 95% CI')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.93),
               handletextpad=0.3, columnspacing=1.2)
    fig.savefig('fig_main_84.pdf')
    fig.savefig('fig_main_84.png', dpi=300)


def figure2(tasks):
    t = tasks[tasks.cell_type.isin(['CD14 Mono', 'NK'])]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.9), gridspec_kw=dict(wspace=0.08), sharey=True)
    y = np.arange(len(FIG2))[::-1]
    for ax, m, lab in [(axes[0], 'r_all', r'$r_\Delta$ (Pearson, all genes)'),
                       (axes[1], 'mse', r'MSE of $\Delta$ (all genes)')]:
        for yi, (mid, _) in zip(y, FIG2):
            v = {ref: t[t.id.eq(mid) & t.delta_vs.eq(ref)][m].mean() for ref in ['real_pbs', 'decoded_pbs']}
            ax.plot([v['real_pbs'], v['decoded_pbs']], [yi, yi], color=LINE, lw=1.2, zorder=1)
            ax.scatter(v['decoded_pbs'], yi, s=22, facecolor='white', edgecolor=ORANGE, marker='s', lw=1.0, zorder=2)
            ax.scatter(v['real_pbs'], yi, s=14, color=BLUE, zorder=3, lw=0)
        ax.set_xlabel(lab)
        ax.xaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(y, [n for _, n in FIG2])
    axes[0].set_ylim(-0.6, len(FIG2) - 0.4)
    axes[1].spines['left'].set_visible(False)
    panel_label(axes[0], 'a')
    axes[1].text(-0.02, 1.0, 'b', transform=axes[1].transAxes, fontsize=9, fontweight='bold', va='bottom')
    handles = [Line2D([], [], marker='o', ls='', ms=4, color=BLUE, label=r'$\Delta$ vs real PBS'),
               Line2D([], [], marker='s', ls='', ms=4, markerfacecolor='white', markeredgecolor=ORANGE,
                      label=r'$\Delta$ vs decoded PBS')]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.55, 0.93))
    fig.savefig('fig_cd14_nk.pdf')
    fig.savefig('fig_cd14_nk.png', dpi=300)


if __name__ == '__main__':
    tasks = per_task(pd.read_csv('all_scores.csv', low_memory=False))
    figure1(tasks)
    figure2(tasks)
