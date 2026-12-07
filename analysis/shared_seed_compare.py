"""Shared scGen Z100 vs Z200 on the CD14 Mono holdout, 3 seeds each (0 = original run, 1, 2).

Per seed: mean over the 6 cytokines. Reported: mean +/- sd across seeds of that mean,
plus the per-cytokine seed-averaged table. Delta vs decoded PBS (model 'scGen').

Usage (from cytoX): python analysis/shared_seed_compare.py
"""
import pandas as pd

RUNS = {('Z100', 0): 'data/shared_CD14_Mono', ('Z100', 1): 'data/shared_CD14_Mono_Z100_seed1',
        ('Z100', 2): 'data/shared_CD14_Mono_Z100_seed2', ('Z200', 0): 'data/shared_CD14_Mono_Z200',
        ('Z200', 1): 'data/shared_CD14_Mono_Z200_seed1', ('Z200', 2): 'data/shared_CD14_Mono_Z200_seed2'}

rows = []
for (z, s), d in RUNS.items():
    r = pd.read_csv(f'{d}/results.csv')
    r['latent'], r['seed'] = z, s
    rows.append(r)
df = pd.concat(rows)
df.to_csv('analysis/shared_seed_results.csv', index=False)

pd.set_option('display.width', 200)
for model in ['scGen', 'scGen_vs_real_ctrl']:
    m = df[df.model == model]
    per_seed = m.groupby(['latent', 'seed'])[['r_all', 'r_top100', 'mse']].mean()
    print(f'\n== {model}: per seed (mean over 6 cytokines)')
    print(per_seed.round(4).unstack('latent'))
    print(f'-- {model}: mean +/- sd across seeds')
    print(per_seed.groupby('latent').agg(['mean', 'std']).round(4))
    print(f'-- {model}: per cytokine r_all, seed mean (sd)')
    pc = m.groupby(['cytokine', 'latent']).r_all.agg(['mean', 'std']).round(3)
    print(pc.unstack('latent'))
