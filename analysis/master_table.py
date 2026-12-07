"""Master comparison table: r_all, r_top100, R^2, MSE (mean +/- sd over the 6 CD14 Mono cytokines).

r_all, r_top100, MSE come from analysis/results_all.csv (delta vs decoded PBS for scGen/heads,
vs real PBS for naive). Learned heads (seeds 42/43/44) and shared scGen (seeds 0/1/2): per-cytokine mean over seeds first.
R^2 = squared Pearson r between predicted and observed treated mean expression over all genes
(scGen-paper R^2, the r2_meanexpr_all column in comparison/results/scgen_scores.csv). Computed here from
saved predictions; blank where no predictions were saved (per-cytokine scGen L2/L4 runs).

Needs data/ (subset .h5ad + saved predictions) for R^2; everything else comes from results_all.csv.
Writes master_table_ours.csv (mean +/- sd) and master_table_per_cytokine.csv (the values behind it).

Usage (from cytoX): python analysis/master_table.py
"""
import glob
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

CYT = ['IFN-beta', 'IFN-gamma', 'IL-1-beta', 'IL-15', 'IL-32-beta', 'IL-4']
RARE = ['pDC', 'HSPC', 'ILC', 'Plasmablast']
HOLD = 'CD14 Mono'


def dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def r2(pred, obs):
    return float(np.corrcoef(pred, obs)[0, 1] ** 2)


data = ad.read_h5ad('data/subset/hcd_subset.h5ad', backed='r')
ct = data.obs.cell_type.astype(str).values
cy = data.obs.cytokine.astype(str).values
keep = ~np.isin(ct, RARE)


def mean_expr(t, c):
    idx = np.where(keep & (ct == t) & (cy == c))[0]
    return dense(data.X[idx]).mean(0).ravel()


obs = {c: mean_expr(HOLD, c) for c in CYT}
ctrl = mean_expr(HOLD, 'PBS')
sources = sorted(set(ct[keep]) - {HOLD})
src_pbs = {t: mean_expr(t, 'PBS') for t in sources}

r2_rows = []  # (model, cytokine, R2)
# naive: target PBS + mean source gene-space shift
for c in CYT:
    shift = np.mean([mean_expr(t, c) - src_pbs[t] for t in sources], axis=0)
    r2_rows.append(('naive', c, r2(ctrl + shift, obs[c])))
# shared scGen, 3 seeds (seed 0 = original run dir); averaged per cytokine later
SHARED = {'shared_Z100': ['shared_CD14_Mono', 'shared_CD14_Mono_Z100_seed1', 'shared_CD14_Mono_Z100_seed2'],
          'shared_Z200': ['shared_CD14_Mono_Z200', 'shared_CD14_Mono_Z200_seed1', 'shared_CD14_Mono_Z200_seed2']}
for name, runs in SHARED.items():
    for run in runs:
        for c in CYT:
            p = ad.read_h5ad(f'data/{run}/{c}__CD14_Mono_pred.h5ad')
            r2_rows.append((name, c, r2(dense(p.X).mean(0).ravel(), obs[c])))
# learned heads (per seed, averaged later)
for z in ['Z100', 'Z200']:
    for mode in ['srcval', 'fixed100']:
        for d in sorted(glob.glob(f'data/nonlinear_shared_{z}_E32_{mode}*')):
            n = np.load(d + '/target_prediction_means.npz', allow_pickle=True)
            for h, c, pe in zip(n['heads'], n['cytokines'], n['predicted_expression']):
                r2_rows.append((f'heads_{z}_{mode}_{h}', str(c), r2(pe, obs[str(c)])))
R2 = pd.DataFrame(r2_rows, columns=['key', 'cytokine', 'R2']).groupby(['key', 'cytokine']).R2.mean()

res = pd.read_csv('analysis/results_all.csv')
res = res[res.holdout == HOLD]


def pick(run_prefix, model):
    d = res[res.run.str.startswith(run_prefix) & (res.model == model)]
    return d.groupby('cytokine')[['r_all', 'r_top100', 'mse']].mean()


specs = [('naive', 'scgen_runs_L2_H800_Z100', 'naive'),
         ('scgen_L2_H800_Z100', 'scgen_runs_L2_H800_Z100', 'scGen'),
         ('scgen_L4_H800_Z100', 'scgen_runs_L4_H800_Z100', 'scGen'),
         ('shared_Z100', 'scgen_shared_L2_H800_Z100', 'scGen'),  # seed 0 run + _seed1, _seed2
         ('shared_Z200', 'scgen_shared_L2_H800_Z200', 'scGen')]
for z in ['Z100', 'Z200']:
    for mode in ['srcval', 'fixed100']:
        for h in ['global', 'affine', 'nonlinear', 'hybrid']:
            specs.append((f'heads_{z}_{mode}_{h}', f'heads_{z}_E32_{mode}', f'learned_{h}'))

rows, per_cyt = [], []
for key, prefix, model in specs:
    m = pick(prefix, model)
    if key in R2.index.get_level_values(0):
        m = m.join(R2.loc[key].rename('R2'))
    else:
        m['R2'] = np.nan
    per_cyt.append(m.reset_index().assign(key=key))
    row = {'key': key, 'n_cytokines': len(m)}
    for col in ['r_all', 'r_top100', 'R2', 'mse']:
        row[col] = m[col].mean()
        row[col + '_sd'] = m[col].std(ddof=1)
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv('analysis/master_table_ours.csv', index=False)
# per-cytokine values (seed-averaged) behind every row, so the table can be rebuilt without the .h5ad files
pd.concat(per_cyt)[['key', 'cytokine', 'r_all', 'r_top100', 'R2', 'mse']].to_csv(
    'analysis/master_table_per_cytokine.csv', index=False)
pd.set_option('display.width', 200)
print(out.round(4).to_string(index=False))
