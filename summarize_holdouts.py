#!/usr/bin/env python3
"""Summarize run_all_holdouts.py over every held-out cell type x cytokine task.

Seeds are averaged within a task first. Naive is scored against the real PBS mean,
everything else against the decoded PBS mean (as in the rest of the project).
Pairs of models are compared with a paired Wilcoxon signed-rank test over tasks.

Writes data/holdout_summary/{tasks,per_cell_type,models,comparisons}.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

MODELS = {  # label: (file, family, alpha_source)
    'naive': ('anchor', 'naive', None),
    'shared scGen (mean anchor)': ('anchor', 'anchor_only_mean', None),
    'cosine anchor': ('anchor', 'anchor_only_cosine', None),
    'learned head': ('anchor', 'hybrid_anchor_none', None),
    'learned head, 3-seed ensemble': ('blend', 'head_ensemble', None),
    'blend': ('blend', 'blend', 'loo'),
    'blend, 3-seed ensemble': ('blend', 'blend_ensemble', 'loo'),
}
PAIRS = [('blend', 'learned head'), ('blend, 3-seed ensemble', 'learned head, 3-seed ensemble'),
         ('learned head', 'shared scGen (mean anchor)'), ('cosine anchor', 'shared scGen (mean anchor)'),
         ('learned head', 'cosine anchor'), ('blend', 'cosine anchor'), ('shared scGen (mean anchor)', 'naive')]
METRICS = ['r_all', 'r_top100', 'mse']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--outdir', type=Path, default=Path('data/holdout_summary'))
    args = p.parse_args()

    files = {k: [f for f in sorted(args.data.glob(f'{k}_*/results.csv')) if '_failed_' not in f.parent.name]
             for k in ['anchor_heads', 'blend']}
    files['anchor'] = files.pop('anchor_heads')
    frames = {k: pd.concat([pd.read_csv(f) for f in v]) for k, v in files.items() if v}
    rows = []
    for label, (src, fam, alpha_src) in MODELS.items():
        d = frames.get(src)
        if d is None:
            continue
        d = d[d.family.eq(fam)]
        if alpha_src:
            d = d[d.alpha_source.eq(alpha_src)]
        d = d[d.reference.eq('real_PBS' if fam == 'naive' else 'reconstructed_PBS')]
        t = d.groupby(['holdout', 'cytokine'])[METRICS].mean().reset_index()
        rows.append(t.assign(model=label))
    tasks = pd.concat(rows)

    # only tasks that every model has, so the comparison is paired
    n_models = tasks.model.nunique()
    full = tasks.groupby(['holdout', 'cytokine']).model.transform('nunique').eq(n_models)
    tasks = tasks[full]
    holdouts = sorted(tasks.holdout.unique())
    print(f'{len(holdouts)} held-out cell types, {tasks.groupby(["holdout", "cytokine"]).ngroups} tasks: '
          + ', '.join(holdouts))

    per_type = tasks.groupby(['model', 'holdout'])[METRICS].mean().reset_index()
    order = list(MODELS)
    models = tasks.groupby('model')[METRICS].agg(['mean', 'std']).reindex(order).dropna(how='all')
    print('\nmean (sd) over tasks')
    print(models.round(4).to_string())

    wide = tasks.pivot_table(index=['holdout', 'cytokine'], columns='model', values=METRICS)
    comps = []
    for a, b in PAIRS:
        if a not in wide['r_all'] or b not in wide['r_all']:
            continue
        for m in METRICS:
            diff = wide[m][a] - wide[m][b]
            better = (diff < 0) if m == 'mse' else (diff > 0)
            comps.append(dict(model=a, vs=b, metric=m, mean_diff=diff.mean(), wins=int(better.sum()),
                              tasks=len(diff),
                              p_wilcoxon=1. if (diff == 0).all() else wilcoxon(diff).pvalue))
    comps = pd.DataFrame(comps)
    print('\npaired comparisons (wins = tasks where the first model is better)')
    print(comps.round({'mean_diff': 4, 'p_wilcoxon': 5}).to_string(index=False))

    print('\nr_all by held-out cell type')
    print(per_type.pivot(index='holdout', columns='model', values='r_all')[[m for m in order if m in set(per_type.model)]]
          .round(3).to_string())

    alphas = {}
    for f in files.get('blend', []):
        cfg = json.loads((f.parent / 'run_config.json').read_text())
        alphas[cfg['holdout']] = cfg['alpha_loo']
    print('\nblend alpha (leave-one-source-out): ' + ', '.join(f'{k} {v}' for k, v in sorted(alphas.items())))

    args.outdir.mkdir(parents=True, exist_ok=True)
    tasks.to_csv(args.outdir / 'tasks.csv', index=False, float_format='%.10g')
    per_type.to_csv(args.outdir / 'per_cell_type.csv', index=False, float_format='%.10g')
    models.to_csv(args.outdir / 'models.csv', float_format='%.10g')
    comps.to_csv(args.outdir / 'comparisons.csv', index=False, float_format='%.10g')
    pd.Series(alphas, name='alpha_loo').to_csv(args.outdir / 'blend_alpha.csv')


if __name__ == '__main__':
    main()
