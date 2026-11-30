"""Convert results from every experiment into the scgen_baseline format and stack them.

The format everyone already uses is the per-run results.csv written by
scgen_baseline.py / scgen_baseline_gpu.py / scgen_shared.py:

    cytokine,holdout,model,r_all,mse,r_top100

and the combined table made by analysis/combine_results.py, which adds two
columns at the front:

    run,task,cytokine,holdout,model,r_all,mse,r_top100

`task` is the row index in delta/tasks.tsv (task_002 = IFN-beta / CD14 Mono),
so rows from different experiments line up on the same task id.

Model-name convention (unchanged from scgen_baseline.py):
    <name>                 delta = pred - decoded (reconstructed) ctrl   (primary)
    <name>_vs_real_ctrl    delta = pred - real ctrl
    naive                  gene-space mean source shift (always vs real ctrl)

Supported inputs (detected from the columns, extra columns are kept):
    baseline   cytokine,holdout,model,r_all,mse,r_top100[,...]   passed through
    combined   run,task,cytokine,...                             passed through
    heads      train_nonlinear_shared_scgen.py results.csv (family/reference)
               -> learned_<head> and learned_<head>_vs_real_ctrl; only rows the
                  script computed itself (naive + heads); imported baselines are
                  skipped because their own results.csv files are added directly.
    pseudobulk pseudobulk_experiments.py results.csv
               -> model scGen_vs_real_ctrl, one run per strategy/min_cells

Usage (from the cytoX folder). Each input is RUN=PATH; use "-" as RUN for a file
that already has a run column:

    python analysis/build_results.py \\
        -  analysis/results_L2_vs_L4_H800_Z100.csv \\
        scgen_shared_L2_H800_Z100=data/shared_CD14_Mono/results.csv \\
        scgen_shared_L2_H800_Z200=data/shared_CD14_Mono_Z200/results.csv \\
        heads_Z200_E32_fixed100_seed42=data/nonlinear_shared_Z200_E32_fixed100/results.csv \\
        --out analysis/results_all.csv

    # convert a single file to the per-run format without stacking:
    python analysis/build_results.py --convert-only heads=path/results.csv --out path/results_baseline_format.csv
"""

import argparse
import os

import pandas as pd

KEYS = ["cytokine", "holdout", "model"]
METRICS = ["r_all", "mse", "r_top100"]
BASE_COLS = KEYS + METRICS
TASKS_TSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "delta", "tasks.tsv")


def detect(df):
    cols = set(df.columns)
    if {"family", "reference", "origin"} <= cols:
        return "heads"
    if {"scgen_pearson_all", "aggregation_strategy"} <= cols:
        return "pseudobulk"
    if set(BASE_COLS) <= cols:
        return "combined" if {"run", "task"} <= cols else "baseline"
    raise ValueError(f"Unrecognized results format; columns: {list(df.columns)}")


def from_heads(df):
    """train_nonlinear_shared_scgen.py -> baseline format (computed rows only)."""
    d = df[df.origin.eq("computed")].copy()
    fam = d.family.str.replace(r"^original_naive$", "naive", regex=True)
    real = d.reference.eq("real_PBS") & ~fam.eq("naive")
    d["model"] = fam.where(~real, fam + "_vs_real_ctrl")
    extra = [c for c in d.columns if c not in BASE_COLS + ["family", "reference", "origin"]]
    return d[BASE_COLS + extra]


def from_pseudobulk(df, run):
    """pseudobulk_experiments.py -> baseline format. Its scGen delta is vs real ctrl."""
    d = df.copy()
    if "status" in d:
        d = d[d.status.eq("success")]
    d = d.rename(columns={"scgen_pearson_all": "r_all", "scgen_mse": "mse",
                          "scgen_pearson_top100": "r_top100"})
    # pseudobulk_experiments.py appends each row twice (with and without the
    # training-loss columns); the scores are identical, so keep one copy.
    d = d.drop_duplicates(["cytokine", "holdout", "aggregation_strategy", "min_cells"] + METRICS)
    d["model"] = "scGen_vs_real_ctrl"
    prefix = run if run and run != "-" else "pseudobulk"
    d["run"] = prefix + "_" + d.aggregation_strategy.astype(str) + "_n" + d.min_cells.astype(str)
    keep = ["run"] + BASE_COLS + [c for c in ["seed", "evaluation_mode", "n_eval_donors",
                                              "scgen_sign_agreement", "max_epochs"] if c in d]
    return d[keep]


def to_baseline(path, run=None):
    """Read any supported results file and return it in the baseline (+run) format."""
    df = pd.read_csv(path)
    kind = detect(df)
    if kind == "heads":
        df = from_heads(df)
    elif kind == "pseudobulk":
        return from_pseudobulk(df, run)
    if "run" not in df.columns:
        if not run or run == "-":
            raise ValueError(f"{path}: no run column, pass it as RUN={path}")
        df.insert(0, "run", run)
    elif run and run != "-":
        df["run"] = run
    return df


def task_ids(df, tasks_tsv=TASKS_TSV):
    """Fill task from delta/tasks.tsv; keep existing ids, flag pairs not in the list."""
    tasks = pd.read_csv(tasks_tsv, sep="\t", header=None, names=["cytokine", "holdout"])
    lookup = {(c, h): f"task_{i:03d}" for i, (c, h) in enumerate(zip(tasks.cytokine, tasks.holdout))}
    ids = [lookup.get((c, h), "") for c, h in zip(df.cytokine, df.holdout)]
    if "task" in df.columns:
        old = df.task.fillna("").astype(str)
        mismatch = (old != "") & (pd.Series(ids, index=df.index) != "") & (old != pd.Series(ids, index=df.index))
        if mismatch.any():
            raise ValueError(f"{mismatch.sum()} rows have task ids that disagree with {tasks_tsv}")
        df["task"] = old.where(old != "", pd.Series(ids, index=df.index))
    else:
        df.insert(1, "task", ids)
    return df


def build(inputs, tasks_tsv=TASKS_TSV):
    frames = []
    for spec in inputs:
        run, _, path = spec.partition("=") if "=" in spec else ("-", None, spec)
        frames.append(to_baseline(path, run))
    df = pd.concat(frames, ignore_index=True, sort=False)
    df = task_ids(df, tasks_tsv)
    front = ["run", "task"] + BASE_COLS
    df = df[front + [c for c in df.columns if c not in front]]
    dup = df.duplicated(["run"] + KEYS, keep=False)
    if dup.any():
        raise ValueError("Duplicate (run, cytokine, holdout, model) rows:\n"
                         + df.loc[dup, ["run"] + KEYS].to_string(index=False))
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help='RUN=PATH, or "-" PATH pairs written as -=PATH or a bare PATH')
    p.add_argument("--out", default="analysis/results_all.csv")
    p.add_argument("--tasks", default=TASKS_TSV)
    p.add_argument("--convert-only", action="store_true",
                   help="write one file in the per-run format (cytokine,holdout,model,...), no run/task")
    a = p.parse_args()
    # allow "- path" as two tokens
    specs, it = [], iter(a.inputs)
    for tok in it:
        specs.append(f"-={next(it)}" if tok == "-" else tok)
    if a.convert_only:
        if len(specs) != 1:
            p.error("--convert-only takes exactly one input")
        run, _, path = specs[0].partition("=")
        df = to_baseline(path, run or "-")
        df = df[BASE_COLS + [c for c in df.columns if c not in BASE_COLS + ["run", "task"]]]
    else:
        df = build(specs, a.tasks)
        print(df.groupby("run", sort=False).agg(rows=("model", "size"), tasks=("task", "nunique"),
                                                models=("model", lambda s: ",".join(sorted(s.unique())))).to_string())
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False, float_format="%.6g")
    print(f"saved {a.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
