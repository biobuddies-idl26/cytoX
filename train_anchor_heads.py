#!/usr/bin/env python3
"""Learned hybrid shift head on top of a similarity-weighted anchor shift.

    z_pred = z + anchor(target, cytokine) + global(e_c) + net(z, e_c)

The anchor borrows the latent response of the other cell types:
    anchor = sum_s w_s * (mean z[s, cytokine] - mean z[s, PBS])
    none   : w = 0                 (plain hybrid head, same as train_nonlinear_shared_scgen.py)
    mean   : w = 1 / n_sources     (shared scGen latent arithmetic)
    cosine : w = softmax(cos(mean z[target, PBS], mean z[s, PBS]) / tau)   (as in cytoX_attention)

The head's output layers start at zero, so before training each variant is exactly
its anchor. While training, a source group's anchor never uses its own cell type
(leave-one-out), so the head learns to correct an anchor that never saw the answer,
which is the situation it faces on the held-out type. tau is picked by leave-one-out
error over the source types only. The held-out type's treated cells are used only
for the final scores.

python train_anchor_heads.py --vae-run data/shared_CD14_Mono --holdout "CD14 Mono" --outdir data/anchor_heads_CD14_Mono
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from train_nonlinear_shared_scgen import (CYTOKINES, PerturbationHead, decode, group_loss,
                                          load_data, score, seed_all, tensor, dense)

TAUS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


class AnchoredHybrid(PerturbationHead):
    def __init__(self, latent_dim, n_cytokines, embedding_dim, hidden, dropout):
        super().__init__(latent_dim, n_cytokines, embedding_dim, hidden, dropout, kind='hybrid')

    def forward(self, z, ci, anchor):
        return z + anchor + self.shift(z, ci)


def borrow_weights(query, keys, variant, tau):
    n = len(keys)
    if variant == 'none':
        return np.zeros(n)
    if variant == 'mean':
        return np.full(n, 1 / n)
    q = query / np.linalg.norm(query)
    k = keys / np.linalg.norm(keys, axis=1, keepdims=True)
    s = k @ q / tau
    w = np.exp(s - s.max())
    return w / w.sum()


def loo_anchors(pbs_mean, deltas, sources, variant, tau):
    """anchor[t][ci] for every source t, built from the other sources only."""
    out = {}
    for i, t in enumerate(sources):
        others = [j for j in range(len(sources)) if j != i]
        w = borrow_weights(pbs_mean[i], pbs_mean[others], variant, tau)
        out[t] = np.einsum('s,scd->cd', w, deltas[others])
    return out


def pick_tau(pbs_mean, deltas, sources):
    errs = {}
    for tau in TAUS:
        a = loo_anchors(pbs_mean, deltas, sources, 'cosine', tau)
        errs[tau] = float(np.mean([np.mean((a[t] - deltas[i]) ** 2) for i, t in enumerate(sources)]))
    best = min(errs, key=errs.get)
    print('cosine tau (leave-one-out over source types): ' +
          ', '.join(f'{t}={e:.5f}' for t, e in errs.items()) + f' -> {best}')
    return best, errs


def run_epoch(module, head, groups, opt, rng, args):
    module.eval()
    head.train()
    losses = []
    for j in rng.permutation(len(groups)):
        g = groups[j]
        z = g['pbs_z']
        if len(z) > args.batch_size:
            z = z[torch.as_tensor(rng.choice(len(z), args.batch_size, replace=False), device=z.device)]
        opt.zero_grad(set_to_none=True)
        zp = head(z, g['cytokine_idx'], g['anchor'])
        loss, gene, _ = group_loss(decode(module, zp).mean(0), zp.mean(0), g, args.latent_loss_weight)
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite loss; try a smaller --lr')
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip, error_if_nonfinite=True)
        opt.step()
        losses.append(gene.item())
    return float(np.mean(losses))


@torch.no_grad()
def predict_mean(module, head, z, ci, anchor, batch_size):
    module.eval()
    if head is not None:
        head.eval()
    total = None
    for block in z.split(batch_size):
        zp = head(block, ci, anchor) if head is not None else block + anchor
        s = decode(module, zp).sum(0)
        total = s if total is None else total + s
    return total / len(z)


def val_mse(module, head, groups, args):
    return float(np.mean([group_loss(predict_mean(module, head, g['pbs_z'], g['cytokine_idx'], g['anchor'],
                                                  args.eval_batch_size), g['treated_mean_z'], g, 0.)[1].item()
                          for g in groups]))


def new_head(args, seed):
    seed_all(seed)
    head = AnchoredHybrid(args.latent_dim, len(args.cytokines), args.embedding_dim, args.hidden,
                          args.dropout).to(args.device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    return head, opt, np.random.default_rng(seed + 1)


def fit(module, groups, args, seed, label):
    """Same schedule as the srcval heads: pick the epoch on the validation types, refit on all."""
    tr = [g for g in groups if g['cell_type'] not in args.val_types]
    va = [g for g in groups if g['cell_type'] in args.val_types]
    head, opt, rng = new_head(args, seed)
    best, best_ep, wait, hist = np.inf, 0, 0, []
    for ep in range(1, args.epochs + 1):
        t = run_epoch(module, head, tr, opt, rng, args)
        v = val_mse(module, head, va, args)
        hist.append(dict(variant=label, seed=seed, phase='selection', epoch=ep, train_gene_mse=t, val_gene_mse=v))
        if v < best:
            best, best_ep, wait = v, ep, 0
        else:
            wait += 1
        if wait >= args.patience:
            break
    head, opt, rng = new_head(args, seed)
    for ep in range(1, best_ep + 1):
        t = run_epoch(module, head, groups, opt, rng, args)
        hist.append(dict(variant=label, seed=seed, phase='refit', epoch=ep, train_gene_mse=t))
    print(f'{label:7s} seed {seed}: best epoch {best_ep}, validation gene MSE {best:.6f}')
    return head, hist, best_ep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path('data/hcd_subset.h5ad'))
    p.add_argument('--vae-run', type=Path, required=True, help='folder from scgen_shared.py (contains shared__<holdout>/)')
    p.add_argument('--holdout', required=True)
    p.add_argument('--cytokines', nargs='+', default=CYTOKINES)
    p.add_argument('--keep-rare', action='store_true')
    p.add_argument('--variants', nargs='+', choices=['none', 'mean', 'cosine'], default=['none', 'mean', 'cosine'])
    p.add_argument('--head-variants', nargs='+', choices=['none', 'mean', 'cosine'], default=None,
                   help='variants to train heads for (default: all of --variants); the others are scored as anchors only')
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--val-types', nargs='+', default=['B Naive', 'NKT'])
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--embedding-dim', type=int, default=32)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--dropout', type=float, default=.1)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--grad-clip', type=float, default=5.)
    p.add_argument('--latent-loss-weight', type=float, default=0.)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--outdir', type=Path, required=True)
    args = p.parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        p.error('use a new or empty --outdir')
    if args.head_variants is None:
        args.head_variants = args.variants

    data, ct, cc, train, tc, c0, z, sources, model, checkpoint = load_data(args)
    module = model.module
    if set(args.val_types) - set(sources):
        p.error(f'--val-types must be source types: {sources}')
    args.outdir.mkdir(parents=True, exist_ok=True)

    def xmean(t, c):
        return np.asarray(dense(data.X[(ct == t) & (cc == c)]).mean(0), dtype=np.float32).reshape(-1)

    # latent PBS means and latent responses of the source types (frozen VAE, posterior means)
    pbs_mean = np.stack([z[(tc == t) & (c0 == 'PBS')].mean(0) for t in sources])
    deltas = np.stack([[z[(tc == t) & (c0 == c)].mean(0) - pbs_mean[i] for c in args.cytokines]
                       for i, t in enumerate(sources)])                      # sources x cytokines x latent
    tau, tau_errs = pick_tau(pbs_mean, deltas, sources)
    target_z_np = z[(tc == args.holdout) & (c0 == 'PBS')]
    target_z = tensor(target_z_np, args.device)
    target_query = target_z_np.mean(0)

    ctrl = xmean(args.holdout, 'PBS')
    zero = torch.zeros(args.latent_dim, device=args.device)
    recon = predict_mean(module, None, target_z, 0, zero, args.eval_batch_size).cpu().numpy()
    gene_pbs = np.stack([xmean(t, 'PBS') for t in sources])
    observed = {c: xmean(args.holdout, c) for c in args.cytokines}

    rows, hist, weights, means = [], [], [], []

    def add(family, seed, c, pred):
        real_delta = observed[c] - ctrl
        for ref, base in [('real_PBS', ctrl), ('reconstructed_PBS', recon)]:
            if family == 'naive' and ref == 'reconstructed_PBS':
                continue
            rows.append(dict(holdout=args.holdout, cytokine=c, family=family, seed=seed, reference=ref,
                             **score(pred, base, real_delta)))

    for c in args.cytokines:
        add('naive', None, c, ctrl + (np.stack([xmean(t, c) for t in sources]) - gene_pbs).mean(0))

    for variant in args.variants:
        loo = loo_anchors(pbs_mean, deltas, sources, variant, tau)
        w_target = borrow_weights(target_query, pbs_mean, variant, tau)
        a_target = np.einsum('s,scd->cd', w_target, deltas)
        if variant != 'none':
            weights += [dict(holdout=args.holdout, variant=variant, tau=tau if variant == 'cosine' else None,
                             source=s, weight=float(w)) for s, w in zip(sources, w_target)]
            for ci, c in enumerate(args.cytokines):
                add(f'anchor_only_{variant}', None, c,
                    predict_mean(module, None, target_z, ci, tensor(a_target[ci], args.device),
                                 args.eval_batch_size).cpu().numpy())
        if variant not in args.head_variants:
            continue
        groups = []
        for i, t in enumerate(sources):
            pz = tensor(z[(tc == t) & (c0 == 'PBS')], args.device)
            px = tensor(xmean(t, 'PBS'), args.device)
            for ci, c in enumerate(args.cytokines):
                groups.append(dict(cell_type=t, cytokine_idx=ci, pbs_z=pz, pbs_mean_x=px,
                                   treated_mean_x=tensor(xmean(t, c), args.device),
                                   treated_mean_z=tensor(z[(tc == t) & (c0 == c)].mean(0), args.device),
                                   anchor=tensor(loo[t][ci], args.device)))
        for seed in args.seeds:
            head, h, best_ep = fit(module, groups, args, seed, variant)
            hist += h
            torch.save(dict(state_dict={k: v.cpu() for k, v in head.state_dict().items()}, variant=variant,
                            seed=seed, tau=tau, epochs=best_ep, anchor_target=a_target, sources=sources),
                       args.outdir / f'head_{variant}_s{seed}.pt')
            for ci, c in enumerate(args.cytokines):
                pred = predict_mean(module, head, target_z, ci, tensor(a_target[ci], args.device),
                                    args.eval_batch_size).cpu().numpy()
                add(f'hybrid_anchor_{variant}', seed, c, pred)
                means.append(dict(variant=variant, seed=seed, cytokine=c, pred=pred))

    res = pd.DataFrame(rows)
    res.to_csv(args.outdir / 'results.csv', index=False, float_format='%.10g')
    pd.DataFrame(hist).to_csv(args.outdir / 'training_history.csv', index=False)
    pd.DataFrame(weights).to_csv(args.outdir / 'anchor_weights.csv', index=False)
    np.savez_compressed(args.outdir / 'target_prediction_means.npz', genes=np.asarray(data.var_names, dtype=str),
                        variants=np.array([m['variant'] for m in means]), seeds=np.array([m['seed'] for m in means]),
                        cytokines=np.array([m['cytokine'] for m in means]),
                        predicted_expression=np.stack([m['pred'] for m in means]), target_PBS_expression=ctrl,
                        reconstructed_PBS_expression=recon,
                        observed_treated_expression=np.stack([observed[c] for c in args.cytokines]))
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update(checkpoint=str(checkpoint), sources=sources, tau=tau, tau_loo_mse=tau_errs)
    (args.outdir / 'run_config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    s = (res[res.reference.eq('reconstructed_PBS') | res.family.eq('naive')]
         .groupby(['family', 'cytokine'])[['r_all', 'r_top100', 'mse']].mean()   # seeds first
         .groupby('family').agg(['mean', 'std']))
    print(f'\n{args.holdout}: mean over cytokines (seeds averaged first; naive vs real PBS, others vs decoded PBS)')
    print(s.round(4).to_string())
    top = pd.DataFrame(weights)
    if len(top):
        top = top[top.variant.eq('cosine')].nlargest(3, 'weight')
        print('cosine anchor borrows most from: ' + ', '.join(f'{r.source} {r.weight:.2f}' for r in top.itertuples()))


if __name__ == '__main__':
    main()
