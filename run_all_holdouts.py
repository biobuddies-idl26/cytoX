#!/usr/bin/env python3
"""Shared VAE -> anchors + learned head -> blend, for every held-out cell type.

For each held-out type, three steps, each skipped if its output already exists
(so the script can be stopped and restarted, and reuses the CD14 Mono / NK runs):

  1. scgen_shared.py       data/shared_<type>/shared__<type>/model.pt   (Z100, seed 0)
  2. train_anchor_heads.py data/anchor_heads_<type>/results.csv         (naive, mean and cosine
                           anchors; learned head without anchor, seeds 42-44)
  3. blend_heads.py        data/blend_<type>/results.csv                (head/anchor blend, alpha by
                           leave-one-source-out)

Each step writes its own log to logs/holdouts/. A step that fails is reported and the
script moves on to the next cell type. The big per-cytokine .h5ad files from step 1
are deleted after the run unless --keep-h5ad (steps 2-3 save their own mean predictions).

When B Naive or NKT is held out (the default validation types for choosing the head's
epoch count), the validation pair is swapped as in VAL_TYPES below.

python run_all_holdouts.py
python run_all_holdouts.py --holdouts "CD4 Naive" Treg
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HOLDOUTS = ['CD14 Mono', 'NK', 'B Intermediate/Memory', 'B Naive', 'CD16 Mono', 'CD4 Memory', 'CD4 Naive',
            'CD8 Memory', 'CD8 Naive', 'MAIT', 'NK CD56bright', 'NKT', 'Treg', 'cDC']
VAL_TYPES = {'B Naive': ['B Intermediate/Memory', 'NKT'], 'NKT': ['B Naive', 'NK CD56bright']}
DEFAULT_VAL = ['B Naive', 'NKT']


def slug(cell_type):
    return cell_type.replace(' ', '_').replace('/', '-')


def run(cmd, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, 'w') as f:
        f.write(' '.join(map(str, cmd)) + '\n\n')
        f.flush()
        ok = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT).returncode == 0
    return ok, (time.time() - t0) / 60


def set_aside(folder):
    """Move a half-finished output folder out of the way so the step can rerun."""
    if folder.exists() and any(folder.iterdir()):
        new = folder.with_name(folder.name + time.strftime('_failed_%m%d_%H%M'))
        folder.rename(new)
        print(f'    moved unfinished {folder} -> {new.name}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--holdouts', nargs='+', default=HOLDOUTS)
    p.add_argument('--data', default='data/hcd_subset.h5ad')
    p.add_argument('--keep-h5ad', action='store_true')
    p.add_argument('--logs', type=Path, default=Path('logs/holdouts'))
    args = p.parse_args()
    py = sys.executable
    data = Path('data')
    status = []

    for i, h in enumerate(args.holdouts, 1):
        s = slug(h)
        vae, anchor, blend = data / f'shared_{s}', data / f'anchor_heads_{s}', data / f'blend_{s}'
        print(f'\n[{i}/{len(args.holdouts)}] {h}  ({time.strftime("%H:%M")})')
        steps = [
            ('vae', vae / f'shared__{s}' / 'model.pt', vae,
             [py, 'scgen_shared.py', '--holdout', h, '--data', args.data, '--outdir', vae, '--seed', 0]),
            ('anchor', anchor / 'results.csv', anchor,
             [py, 'train_anchor_heads.py', '--data', args.data, '--vae-run', vae, '--holdout', h,
              '--variants', 'none', 'mean', 'cosine', '--head-variants', 'none',
              '--val-types', *VAL_TYPES.get(h, DEFAULT_VAL), '--outdir', anchor]),
            ('blend', blend / 'results.csv', blend,
             [py, 'blend_heads.py', '--data', args.data, '--vae-run', vae, '--anchor-run', anchor,
              '--holdout', h, '--outdir', blend]),
        ]
        for name, done, folder, cmd in steps:
            if done.exists():
                print(f'  {name:6s} already done')
                continue
            set_aside(folder)
            ok, minutes = run(cmd, args.logs / f'{s}_{name}.log')
            print(f'  {name:6s} {"done" if ok else "FAILED"} in {minutes:.1f} min')
            status.append(dict(holdout=h, step=name, ok=ok, minutes=round(minutes, 1)))
            if not ok:
                print(f'    see {args.logs / f"{s}_{name}.log"}')
                break
            if name == 'vae' and not args.keep_h5ad:
                for f in vae.glob('*.h5ad'):
                    f.unlink()

    failed = [r for r in status if not r['ok']]
    print(f'\nfinished {time.strftime("%H:%M")}: {len(status) - len(failed)} steps ran, {len(failed)} failed')
    for r in failed:
        print(f'  FAILED: {r["holdout"]} / {r["step"]}')
    if not failed:
        print('next: python summarize_holdouts.py')


if __name__ == '__main__':
    main()
