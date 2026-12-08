#!/usr/bin/env python3
"""Blend the learned hybrid head with the training-free cosine anchor.

    pred(alpha) = alpha * head + (1 - alpha) * cosine_anchor        (decoded gene means)

Uses the heads already trained by train_anchor_heads.py (variant 'none') and the
same frozen shared VAE. Nothing about the held-out type's treated cells is used to
choose alpha:

  loo   : alpha picked by leave-one-source-out. For each source type s, a head is
          trained on the other source types (same epoch count as the saved head),
          s's cosine anchor is built from the other source types, and the blend is
          scored on s. alpha = lowest mean gene MSE over sources and cytokines.
  fixed : alpha = 0.5, decided before looking at anything.
  grid  : every alpha on the grid, for a sensitivity plot only (this one does look
          at the held-out type, so it is not a result).

Also scores the 3-seed head ensemble (average of the seeds' predicted means).

python blend_heads.py --vae-run data/shared_CD14_Mono --anchor-run data/anchor_heads_CD14_Mono --holdout "CD14 Mono" --outdir data/blend_CD14_Mono
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from train_anchor_heads import AnchoredHybrid, borrow_weights, new_head, predict_mean, run_epoch
from train_nonlinear_shared_scgen import CYTOKINES, dense, load_data, score, tensor

HEAD_ARGS = ['embedding_dim', 'hidden', 'dropout', 'batch_size', 'lr', 'weight_decay', 'grad_clip',
             'latent_loss_weight', 'latent_dim', 'tau', 'seeds']


def load_head(path, args):
    ck = torch.load(path, map_location=args.device, weights_only=False)
    head = AnchoredHybrid(args.latent_dim, len(args.cytokines), args.embedding_dim, args.hidden,
                          args.dropout).to(args.device)
    head.load_state_dict(ck['state_dict'])
    head.eval()
    return head, int(ck['epochs'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/hcd_subset.h5ad'))
    p.add_argument('--vae-run', type=Path, required=True)
    p.add_argument('--anchor-run', type=Path, required=True, help='output folder of train_anchor_heads.py')
    p.add_argument('--holdout', required=True)
    p.add_argument('--cytokines', nargs='+', default=CYTOKINES)
    p.add_argument('--keep-rare', action='store_true')
    p.add_argument('--alphas', nargs='+', type=float, default=[round(a, 1) for a in np.arange(0, 1.01, .1)])
    p.add_argument('--fixed-alpha', type=float, default=.5)
    p.add_argument('--loo-seeds', nargs='+', type=int, default=[42])
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--outdir', type=Path, required=True)
    args = p.parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        p.error('use a new or empty --outdir')

    cfg = json.loads((args.anchor_run / 'run_config.json').read_text())
    for k in HEAD_ARGS:
        setattr(args, k, cfg[k])

    data, ct, cc, train, tc, c0, z, sources, model, checkpoint = load_data(args)
    module = model.module
    if sources != cfg['sources']:
        raise ValueError('source types differ from the anchor run')
    args.outdir.mkdir(parents=True, exist_ok=True)
    zero = torch.zeros(args.latent_dim, device=args.device)

    def xmean(t, c):
        return np.asarray(dense(data.X[(ct == t) & (cc == c)]).mean(0), dtype=np.float32).reshape(-1)

    def pbs_z(t):
        return tensor(z[(tc == t) & (c0 == 'PBS')], args.device)

    pbs_mean = np.stack([z[(tc == t) & (c0 == 'PBS')].mean(0) for t in sources])
    deltas = np.stack([[z[(tc == t) & (c0 == c)].mean(0) - pbs_mean[i] for c in args.cytokines]
                       for i, t in enumerate(sources)])

    def anchor_preds(zq, query, idx):
        w = borrow_weights(query, pbs_mean[idx], 'cosine', args.tau)
        a = np.einsum('s,scd->cd', w, deltas[idx])
        return np.stack([predict_mean(module, None, zq, ci, tensor(a[ci], args.device),
                                      args.eval_batch_size).cpu().numpy() for ci in range(len(args.cytokines))])

    def head_preds(head, zq):
        return np.stack([predict_mean(module, head, zq, ci, zero, args.eval_batch_size).cpu().numpy()
                         for ci in range(len(args.cytokines))])

    # ---- alpha by leave-one-source-out ----
    loo_rows = []
    for seed in args.loo_seeds:
        _, epochs = load_head(args.anchor_run / f'head_none_s{seed}.pt', args)
        for i, s in enumerate(sources):
            others = [j for j in range(len(sources)) if j != i]
            groups = []
            for j in others:
                t = sources[j]
                for ci, c in enumerate(args.cytokines):
                    groups.append(dict(cell_type=t, cytokine_idx=ci, pbs_z=pbs_z(t),
                                       pbs_mean_x=tensor(xmean(t, 'PBS'), args.device),
                                       treated_mean_x=tensor(xmean(t, c), args.device),
                                       treated_mean_z=tensor(z[(tc == t) & (c0 == c)].mean(0), args.device),
                                       anchor=zero))
            head, opt, rng = new_head(args, seed)
            for _ in range(epochs):
                run_epoch(module, head, groups, opt, rng, args)
            zs = pbs_z(s)
            hp = head_preds(head, zs)
            ap = anchor_preds(zs, pbs_mean[i], others)
            ctrl_s = xmean(s, 'PBS')
            recon_s = predict_mean(module, None, zs, 0, zero, args.eval_batch_size).cpu().numpy()
            for ci, c in enumerate(args.cytokines):
                real = xmean(s, c) - ctrl_s
                for a in args.alphas:
                    loo_rows.append(dict(seed=seed, source=s, cytokine=c, alpha=a,
                                         **score(a * hp[ci] + (1 - a) * ap[ci], recon_s, real)))
            print(f'leave-one-out seed {seed}: {s} done ({epochs} epochs)')
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(args.outdir / 'loo_alpha.csv', index=False, float_format='%.10g')
    curve = loo.groupby(['alpha', 'source', 'cytokine'])[['r_all', 'mse']].mean().groupby('alpha').mean()
    alpha_loo = float(curve.mse.idxmin())
    print('\nleave-one-source-out (mean over sources and cytokines):')
    print(curve.round(5).to_string())
    print(f'-> alpha = {alpha_loo}')

    # ---- held-out type ----
    zt = pbs_z(args.holdout)
    target_query = z[(tc == args.holdout) & (c0 == 'PBS')].mean(0)
    ctrl = xmean(args.holdout, 'PBS')
    recon = predict_mean(module, None, zt, 0, zero, args.eval_batch_size).cpu().numpy()
    observed = np.stack([xmean(args.holdout, c) for c in args.cytokines])
    anchor = anchor_preds(zt, target_query, list(range(len(sources))))
    heads = {seed: head_preds(load_head(args.anchor_run / f'head_none_s{seed}.pt', args)[0], zt)
             for seed in args.seeds}
    heads['ensemble'] = np.mean([heads[s] for s in args.seeds], 0)

    rows = []

    def add(family, seed, alpha, alpha_source, pred):
        for ci, c in enumerate(args.cytokines):
            real = observed[ci] - ctrl
            for ref, base in [('real_PBS', ctrl), ('reconstructed_PBS', recon)]:
                rows.append(dict(holdout=args.holdout, cytokine=c, family=family, seed=seed, alpha=alpha,
                                 alpha_source=alpha_source, reference=ref, **score(pred[ci], base, real)))

    add('anchor_only_cosine', None, 0., None, anchor)
    for seed, h in heads.items():
        fam = 'head_ensemble' if seed == 'ensemble' else 'head'
        sd = None if seed == 'ensemble' else seed
        add(fam, sd, 1., None, h)
        for a, src in [(alpha_loo, 'loo'), (args.fixed_alpha, 'fixed')] + [(a, 'grid') for a in args.alphas]:
            add('blend_ensemble' if seed == 'ensemble' else 'blend', sd, a, src, a * h + (1 - a) * anchor)

    res = pd.DataFrame(rows)
    res.to_csv(args.outdir / 'results.csv', index=False, float_format='%.10g')
    np.savez_compressed(args.outdir / 'blend_prediction_means.npz', genes=np.asarray(data.var_names, dtype=str),
                        cytokines=np.array(args.cytokines), anchor_only_cosine=anchor,
                        head_seeds=np.array(args.seeds), head=np.stack([heads[s] for s in args.seeds]),
                        target_PBS_expression=ctrl, reconstructed_PBS_expression=recon,
                        observed_treated_expression=observed)
    run_cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_cfg.update(checkpoint=str(checkpoint), alpha_loo=alpha_loo,
                   loo_curve=curve.reset_index().to_dict('records'))
    (args.outdir / 'run_config.json').write_text(json.dumps(run_cfg, indent=2) + '\n')

    # sanity check: the reloaded heads should give the same scores as train_anchor_heads.py
    old = pd.read_csv(args.anchor_run / 'results.csv')
    old = old[old.family.eq('hybrid_anchor_none') & old.reference.eq('reconstructed_PBS')].r_all.mean()
    new = res[res.family.eq('head') & res.reference.eq('reconstructed_PBS')].r_all.mean()
    print(f'\nhead r_all, saved run vs reloaded: {old:.4f} vs {new:.4f}')

    d = res[res.reference.eq('reconstructed_PBS') & res.alpha_source.ne('grid')]
    s = (d.groupby(['family', 'alpha_source', 'alpha', 'cytokine'], dropna=False)[['r_all', 'r_top100', 'mse']]
         .mean().groupby(['family', 'alpha_source', 'alpha'], dropna=False).mean())
    print(f'\n{args.holdout}: mean over cytokines (seeds averaged first; vs decoded PBS)')
    print(s.round(4).to_string())


if __name__ == '__main__':
    main()
