"""Gather every results.csv from the team's Delta runs into one file.

Run from anywhere on Delta (plain python3, no extra packages):
    python3 collect_delta.py --out ~/delta_scores.csv
Each row keeps its original columns plus `path`, the folder it came from
(relative to /projects/bjhm).
"""
import argparse
import csv
import glob
import os

ROOT = "/projects/bjhm"
PATTERNS = [
    "data/scgen_runs_*/task_*/results.csv",
    "nthakar/cytox-repo/data/scgen_runs/task_*/results.csv",
    "nthakar/cytox-repo/data/sweeps/n_hidden/*/results.csv",
    "nthakar/cytox-repo/data/shared_NK*/results.csv",
    "nthakar/cytox-repo/data/nonlinear_shared_NK_*/results.csv",
]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.expanduser("~/delta_scores.csv"))
args = ap.parse_args()

rows, cols = [], ["path"]
for pat in PATTERNS:
    files = sorted(glob.glob(os.path.join(ROOT, pat)))
    print(f"{len(files):4d}  {pat}")
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                r["path"] = os.path.relpath(f, ROOT)
                rows.append(r)
                cols += [c for c in r if c not in cols]

with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} rows -> {args.out}")
