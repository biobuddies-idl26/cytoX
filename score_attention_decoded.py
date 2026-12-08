#!/usr/bin/env python3
"""Score saved cytoX_attention runs against the decoded PBS reference.

cytoX_attention/train.py scores predictions as  pred - real PBS mean. The VAE models
are also scored as  pred - decoded PBS mean  (the model's reconstruction of the
held-out PBS cells), which takes the decoder's smoothing out of the delta. This
reloads each saved run, decodes the held-out PBS cells with model.decoded_control(),
and writes both versions to <run>/results_decoded.csv. Nothing is retrained.

The real-PBS scores are recomputed as a check: they should match the run's own
results.csv.

python score_attention_decoded.py data/attn_single/CD14_Mono__hybrid_cosine_s0 data/attn_single/NK__hybrid_cosine_s0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from cytoX_attention.data import load_adata, split_holdout
from cytoX_attention.model import CytoXAttention


def score(pred, base, real_delta):
    # same arithmetic as scgen_shared.py and train_nonlinear_shared_scgen.py
    d = pred - base
    top = np.argsort(-np.abs(real_delta))[:100]
    return dict(r_all=float(np.corrcoef(d, real_delta)[0, 1]),
                r_top100=float(np.corrcoef(d[top], real_delta[top])[0, 1]),
                mse=float(np.mean((d - real_delta) ** 2)))


def model_dir(run):
    found = [p.parent for p in run.glob('*/model.pt')]
    if len(found) != 1:
        raise SystemExit(f'{run}: expected one saved model folder, found {len(found)}')
    return found[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path, help='output folders of cytoX_attention/train.py')
    p.add_argument('--data', default='data/hcd_subset.h5ad')
    p.add_argument('--keep-rare', action='store_true', help='only if the runs were trained with --keep-rare')
    p.add_argument('--device', default='cpu')
    args = p.parse_args()

    adata = None
    for run in args.runs:
        saved = pd.read_csv(run / 'results.csv')
        mdir = model_dir(run)
        cfg = json.loads((mdir / 'config.json').read_text())
        holdouts = sorted(saved.holdout.unique())
        tag = mdir.name
        encoder, shift, seed = saved.encoder.iloc[0], saved['shift'].iloc[0], int(saved.seed.iloc[0])

        if adata is None:
            adata = load_adata(args.data, ctrl=cfg['ctrl'], keep_rare=args.keep_rare)
        train, ho_ctrl, ho_stim = split_holdout(adata, holdouts, cfg['ctrl'])
        if list(train.var_names) != cfg['var_names']:
            raise SystemExit(f'{run}: genes differ from the saved model')
        model = CytoXAttention.load(str(mdir), train, device=args.device)

        rows = []
        for k in holdouts:
            ctrl_k = ho_ctrl[ho_ctrl.obs['cell_type'] == k]
            stim_k = ho_stim[ho_stim.obs['cell_type'] == k]
            real_ctrl = np.asarray(ctrl_k.X).mean(0)
            decoded = model.decoded_control(ctrl_k).mean(0)
            kt = k.replace(' ', '_').replace('/', '-')
            for c in cfg['cytokines']:
                stim = np.asarray(stim_k[stim_k.obs['cytokine'] == c].X)
                if len(stim) == 0:
                    continue
                f = run / f'{tag}__{kt}__{c}_pred.h5ad'
                pred = np.asarray(ad.read_h5ad(f).X).mean(0) if f.exists() else \
                    np.asarray(model.predict(ctrl_k, k, c)[0].X).mean(0)
                real_delta = stim.mean(0) - real_ctrl
                for ref, base in [('real_PBS', real_ctrl), ('decoded_PBS', decoded)]:
                    rows.append(dict(cytokine=c, holdout=k, model='cytoX_attention', encoder=encoder, shift=shift,
                                     seed=seed, reference=ref, pred_from='file' if f.exists() else 'model',
                                     **score(pred, base, real_delta)))
        out = pd.DataFrame(rows)
        out.to_csv(run / 'results_decoded.csv', index=False, float_format='%.10g')

        # check: recomputed real-PBS scores against the run's own results.csv
        old = saved[saved.model.eq('cytoX_attention')].set_index(['holdout', 'cytokine'])
        new = out[out.reference.eq('real_PBS')].set_index(['holdout', 'cytokine'])
        gap = (old.r_all - new.r_all.reindex(old.index)).abs().max()
        means = out.groupby('reference')[['r_all', 'r_top100', 'mse']].mean()
        print(f'\n{run.name}: real-PBS r_all matches results.csv to within {gap:.4f} (results.csv rounds to 4 decimals)')
        print(means.round(4).to_string())


if __name__ == '__main__':
    main()
