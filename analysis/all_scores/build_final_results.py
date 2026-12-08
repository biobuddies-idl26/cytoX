#!/usr/bin/env python3
"""One table with every reportable result, scored the same way.

Reads all_scores.csv (one row per model x run x cell type x cytokine) and writes
final_results.csv: one row per model x task set x reference.

Rules applied to every row
  - one held-out cell type per model (rows that broke this are labelled in `note`)
  - metrics over all 7,000 genes: r_all (Pearson of predicted vs observed delta),
    r_top100 (same, on the 100 genes with the largest observed |delta|), mse
  - delta = prediction - PBS mean. reference "real_pbs" (main) uses the real PBS
    mean; "decoded_pbs" uses the model's reconstruction of the held-out PBS cells
    (VAE models only)
  - seeds are averaged within a task first; mean and sd are over tasks
  - each row is compared with one other model (`vs`) on the tasks both have:
    mean difference, tasks won, paired Wilcoxon p, and cell types won (cell-type means)

Task sets
  all_84        14 held-out cell types x 6 cytokines
  CD14+NK, CD14 Mono, NK   subsets of the above, plus models run only there
  width_sweep_12           CD14 Mono, CD4 Naive, NK, Treg x IFN-beta, IL-1-beta, IL-4
                           (R05: 3-seed Mac sweep; the single-seed Delta sweep stays in all_scores.csv
                           as sweep_n_hidden_h*)

A row with complete = False doesn't have every task of its set yet.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ['r_all', 'r_top100', 'mse']
ALL_TYPES = ['B Intermediate/Memory', 'B Naive', 'CD14 Mono', 'CD16 Mono', 'CD4 Memory', 'CD4 Naive',
             'CD8 Memory', 'CD8 Naive', 'MAIT', 'NK', 'NK CD56bright', 'NKT', 'Treg', 'cDC']
CYTOKINES = ['IFN-beta', 'IFN-gamma', 'IL-1-beta', 'IL-15', 'IL-32-beta', 'IL-4']
SWEEP_TYPES = ['CD14 Mono', 'CD4 Naive', 'NK', 'Treg']
SWEEP_CYTOKINES = ['IFN-beta', 'IL-1-beta', 'IL-4']


def runs(*names):
    return lambda d: d.run.isin(names)


def prefix(p):
    return lambda d: d.run.str.startswith(p)


def regex(p):
    return lambda d: d.run.str.fullmatch(p)


# id, label, selector on all_scores rows, model column value, compare with, note
MODELS = [
    ('R02', 'Naive mean shift (gene space)', runs('scgen_runs_L2_H800_Z100'), 'naive', None, ''),
    ('R03', 'scGen default, one VAE per cytokine (2x800, Z100)', runs('scgen_runs_L2_H800_Z100'), 'scgen', 'R02',
     'Vedika local run'),
    ('R03b', 'scGen default, second run (Delta)', runs('scgen_runs_L2_H800_Z100_delta'), 'scgen', 'R03', ''),
    ('R04', 'scGen 4x800', runs('scgen_runs_L4_H800_Z100'), 'scgen', 'R03', 'Vedika local run'),
    ('R04b', 'scGen 2x1024', runs('scgen_runs_L2_H1024_Z100'), 'scgen', 'R03', ''),
    ('R04c', 'scGen 2x2048', runs('scgen_runs_L2_H2048_Z100'), 'scgen', 'R03', ''),
    ('R04d', 'scGen 4x1024', runs('scgen_runs_L4_H1024_Z100'), 'scgen', 'R03', ''),
    ('R04e', 'scGen 4x2048', runs('scgen_runs_L4_H2048_Z100'), 'scgen', 'R03', ''),
    ('R04f', 'scGen 4x800, older loss', runs('scgen_runs_L4_H800_Z100_old_elbo'), 'scgen', 'R03', ''),
    ('R05_h256', 'scGen width 256', runs('width_sweep_3seed_h256'), 'scgen', 'R05_h800', 'width sweep, 3 seeds'),
    ('R05_h512', 'scGen width 512', runs('width_sweep_3seed_h512'), 'scgen', 'R05_h800', 'width sweep, 3 seeds'),
    ('R05_h800', 'scGen width 800', runs('width_sweep_3seed_h800'), 'scgen', 'R03', 'width sweep, 3 seeds'),
    ('R05_h1024', 'scGen width 1024', runs('width_sweep_3seed_h1024'), 'scgen', 'R05_h800', 'width sweep, 3 seeds'),
    ('R05_h1536', 'scGen width 1536', runs('width_sweep_3seed_h1536'), 'scgen', 'R05_h800', 'width sweep, 3 seeds'),
    ('R06', 'Shared scGen Z100 (team runs)',
     runs('scgen_shared_L2_H800_Z100', 'scgen_shared_L2_H800_Z100_seed1', 'scgen_shared_L2_H800_Z100_seed2',
          'shared_NK'), 'scgen', 'R03', 'CD14 seeds 0-2, NK seed 0'),
    ('R07', 'Shared scGen Z200 (team runs)',
     runs('scgen_shared_L2_H800_Z200', 'scgen_shared_L2_H800_Z200_seed1', 'scgen_shared_L2_H800_Z200_seed2',
          'shared_NK_Z200'), 'scgen', 'R03', 'CD14 seeds 0-2, NK seed 0'),
    ('R07b', 'Shared scGen Z200, all 14 types (Vedika)', regex(r'shared_.+_Z200(_s\d)?'), 'scgen', 'R03',
     'seeds 0-2; excludes R07 runs'),
    ('R08', 'Learned head, hybrid, Z100 (team runs)',
     regex(r'heads_Z100_E32_srcval_seed4\d|nonlinear_shared_NK_Z100_E32_srcval_seed42'), 'head_hybrid', 'R06',
     'CD14 seeds 42-44, NK seed 42'),
    ('R09', 'Learned head, hybrid, Z200 (team runs)',
     regex(r'heads_Z200_E32_srcval_seed4\d|nonlinear_shared_NK_Z200_E32_srcval_seed42'), 'head_hybrid', 'R07',
     'CD14 seeds 42-44, NK seed 42'),
    ('R10_affine', 'Learned head, affine, Z100',
     regex(r'heads_Z100_E32_srcval_seed4\d|nonlinear_shared_NK_Z100_E32_srcval_seed42'), 'head_affine', 'R08', ''),
    ('R10_global', 'Learned head, global, Z100',
     regex(r'heads_Z100_E32_srcval_seed4\d|nonlinear_shared_NK_Z100_E32_srcval_seed42'), 'head_global', 'R08', ''),
    ('R10_nonlinear', 'Learned head, nonlinear, Z100',
     regex(r'heads_Z100_E32_srcval_seed4\d|nonlinear_shared_NK_Z100_E32_srcval_seed42'), 'head_nonlinear',
     'R08', ''),
    ('R10_fixed100', 'Learned head, hybrid, Z100, fixed 100 epochs', regex(r'heads_Z100_E32_fixed100_seed4\d'),
     'head_hybrid', 'R08', 'CD14 only'),
    ('R11', 'Attention + cosine shift (CD14 and NK held out together)', regex(r'hybrid_cosine_s\d'),
     'attention_hybrid_cosine', 'R11b', 'two cell types held out in one model; real PBS only'),
    ('R11b', 'Attention + cosine shift', regex(r'(CD14_Mono|NK)__hybrid_cosine_s\d'), 'attention_hybrid_cosine',
     'R03', ''),
    ('R12', 'Attention + learned shift (CD14 and NK held out together)', regex(r'hybrid_learned_s\d'),
     'attention_hybrid_learned', 'R11', 'two cell types held out in one model; real PBS only'),
    ('R13', "Alfred's scGen re-implementation (CD14 and NK held out together)", runs('mlp_mean_s0'),
     'attention_mlp_mean', 'R03', 'two cell types held out in one model; real PBS only'),
    # Dec 7-8 runs: one shared Z100 VAE per held-out type (seed 0); everything below uses the same VAE
    ('S1', 'Shared scGen Z100', regex(r'shared_.+_local|shared_NK'), 'scgen', 'R03',
     'VAE seed 0, same VAE as S2-S8'),
    ('S2', 'Mean anchor (equal-weight latent shift, no training)', prefix('anchor_heads_'), 'anchor_only_mean', 'S1',
     ''),
    ('S3', 'Cosine anchor (similarity-weighted latent shift, no training)', prefix('anchor_heads_'),
     'anchor_only_cosine', 'S2', 'R21b'),
    ('S4', 'Learned head, hybrid, Z100', prefix('anchor_heads_'), 'hybrid_anchor_none', 'S1', 'seeds 42-44'),
    ('S4e', 'Learned head, 3-seed ensemble', prefix('blend_'), 'head_ensemble', 'S4', ''),
    ('S5', 'Head + mean anchor', prefix('anchor_heads_'), 'hybrid_anchor_mean', 'S4', 'R21; CD14 and NK only'),
    ('S6', 'Head + cosine anchor', prefix('anchor_heads_'), 'hybrid_anchor_cosine', 'S4', 'R21; CD14 and NK only'),
    ('S7', 'Blend of head and cosine anchor (alpha by leave-one-source-out)', prefix('blend_'), 'blend_loo', 'S4',
     'R22; seeds 42-44'),
    ('S7e', 'Blend, 3-seed ensemble head', prefix('blend_'), 'blend_ensemble_loo', 'S4e', ''),
    ('S8', 'Blend, alpha fixed at 0.5', prefix('blend_'), 'blend_fixed', 'S4', 'seeds 42-44'),
]
TASK_SETS = {
    'all_84': (ALL_TYPES, CYTOKINES),
    'CD14+NK': (['CD14 Mono', 'NK'], CYTOKINES),
    'CD14 Mono': (['CD14 Mono'], CYTOKINES),
    'NK': (['NK'], CYTOKINES),
    'width_sweep_12': (SWEEP_TYPES, SWEEP_CYTOKINES),
}


def per_task(d):
    """One value per (model, reference, cell type, cytokine); seeds averaged first."""
    out = []
    for mid, label, sel, model, vs, note in MODELS:
        x = d[sel(d) & d.model.eq(model)]
        if mid == 'R07b':
            x = x[~x.run.isin(['shared_NK_Z200'])]
        if mid == 'S1':
            # the NK VAE came from Delta (shared_NK); a local copy of its results is the same run
            x = x.drop_duplicates(['cell_type', 'cytokine', 'delta_vs', 'seed'], keep='last')
        if x.empty:
            continue
        g = x.groupby(['delta_vs', 'cell_type', 'cytokine'])
        t = g[METRICS].mean().reset_index()
        t['n_seeds'] = g.seed.nunique(dropna=False).values
        t['runs'] = g.run.agg(lambda r: ';'.join(sorted(set(r)))).values
        out.append(t.assign(id=mid))
    return pd.concat(out, ignore_index=True)


def compare(a, b):
    """a, b: per-task frames indexed by (cell_type, cytokine)."""
    both = a.index.intersection(b.index)
    if len(both) == 0:
        return {}
    a, b = a.loc[both], b.loc[both]
    out = dict(n_paired=len(both))
    for m in METRICS:
        diff = a[m] - b[m]
        win = diff < 0 if m == 'mse' else diff > 0
        out[f'{m}_diff'] = diff.mean()
        out[f'{m}_wins'] = f'{int(win.sum())}/{len(diff)}'
        out[f'{m}_p'] = 1. if (diff == 0).all() or len(diff) < 2 else wilcoxon(diff).pvalue
    ta = a.groupby(level=0).r_all.mean()
    tb = b.groupby(level=0).r_all.mean()
    out['cell_types_won_r_all'] = f'{int((ta > tb).sum())}/{len(ta)}'
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scores', default='all_scores.csv')
    p.add_argument('--out', default='final_results.csv')
    args = p.parse_args()

    tasks = per_task(pd.read_csv(args.scores, low_memory=False))
    info = {m[0]: m for m in MODELS}
    rows = []
    for ts, (types, cyts) in TASK_SETS.items():
        sub = tasks[tasks.cell_type.isin(types) & tasks.cytokine.isin(cyts)]
        if ts == 'width_sweep_12':
            sub = sub[sub.id.isin(['R02', 'R03']) | sub.id.str.startswith('R05')]
        else:
            sub = sub[~sub.id.str.startswith('R05')]
        need = len(types) * len(cyts)
        for (mid, ref), t in sub.groupby(['id', 'delta_vs'], sort=False):
            t = t.set_index(['cell_type', 'cytokine'])
            if ts == 'all_84' and t.index.get_level_values(0).nunique() < 3:
                continue  # models run only on CD14 / NK belong in those task sets
            _, label, _, _, vs, note = info[mid]
            row = dict(task_set=ts, reference=ref, id=mid, model=label, complete=len(t) == need,
                       n_cell_types=t.index.get_level_values(0).nunique(), n_tasks=len(t),
                       seeds=';'.join(sorted(set(t.n_seeds.astype(str)))))
            for m in METRICS:
                row[f'{m}_mean'] = t[m].mean()
                row[f'{m}_sd'] = t[m].std()
            other = sub[sub.id.eq(vs) & sub.delta_vs.eq(ref)].set_index(['cell_type', 'cytokine'])
            if vs and len(other):
                row['vs'] = vs
                row.update(compare(t, other))
            row['note'] = note
            row['runs'] = ';'.join(sorted(set(';'.join(t.runs).split(';'))))
            rows.append(row)
    out = pd.DataFrame(rows)
    order = {m[0]: i for i, m in enumerate(MODELS)}
    out['_o'] = out.id.map(order)
    out['_t'] = out.task_set.map({k: i for i, k in enumerate(TASK_SETS)})
    out['_r'] = out.reference.map({'real_pbs': 0, 'decoded_pbs': 1})
    out = out.sort_values(['_t', '_r', '_o']).drop(columns=['_o', '_t', '_r'])
    out.to_csv(args.out, index=False, float_format='%.5g')
    show = out[out.reference.eq('real_pbs')][['task_set', 'id', 'complete', 'n_tasks', 'r_all_mean', 'r_top100_mean',
                                            'mse_mean', 'vs', 'r_all_diff', 'r_all_wins', 'r_all_p']]
    with pd.option_context('display.width', 200, 'display.max_rows', 200):
        print(show.round(4).to_string(index=False))
    print(f'\n{len(out)} rows -> {args.out}')


if __name__ == '__main__':
    main()
