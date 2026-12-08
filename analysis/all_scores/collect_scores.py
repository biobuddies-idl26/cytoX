"""Collect every per-pair score we have into one long table.

Sources
  results_all.csv              analysis-final: scGen L2/L4 H800, heads (CD14), shared CD14
  attention_all_results.csv    main: attention runs (CD14 + NK)
  shared_Z200_results.csv      scgen-shared-VAE: shared Z200, 14 cell types x seeds
  delta_scores.csv (optional)  every results.csv found on Delta (see collect_delta.py)
  data/sweeps/width_3seed      width sweep, 3 seeds (Mac run, copied from the Passport drive)

One row = one model's prediction for one (cell type, cytokine) pair in one run.
Columns that a source doesn't report are left empty.
"""
import argparse
import re

import numpy as np
import pandas as pd

COLS = ["source", "owner", "run", "family", "n_layers", "n_hidden", "n_latent", "variant",
        "seed", "trained_without", "cell_type", "cytokine", "model", "delta_vs",
        "r_all", "mse", "r_top100", "R2", "r_deg100", "mse_deg100", "has_preds_on_delta"]


def split_model(m):
    # "<model>_vs_real_ctrl" means the same prediction scored against real PBS
    # instead of decoded PBS
    if m.endswith("_vs_real_ctrl"):
        return m[: -len("_vs_real_ctrl")], "real_pbs"
    if m in ("naive", "unchanged"):
        return m, "real_pbs"
    return m, "decoded_pbs"


def from_results_all(path):
    d = pd.read_csv(path)
    rows = []
    for r in d.itertuples(index=False):
        model, ref = split_model(r.model)
        row = dict(source="git:analysis-final/results_all.csv", run=r.run,
                   cell_type=r.holdout, cytokine=r.cytokine, delta_vs=ref,
                   r_all=r.r_all, mse=r.mse, r_top100=r.r_top100)
        m = re.match(r"scgen_runs_L(\d)_H(\d+)_Z(\d+)", r.run)
        if m:
            row.update(family="scgen_per_cytokine", owner="vedika (local)",
                       n_layers=int(m[1]), n_hidden=int(m[2]), n_latent=int(m[3]), seed=0,
                       trained_without=f"{r.holdout} x {r.cytokine}",
                       model="scgen" if model == "scGen" else model,
                       has_preds_on_delta=False)
        m = re.match(r"heads_Z(\d+)_E32_(\w+?)_seed(\d+)", r.run)
        if m:
            row.update(family="shared_heads", owner="ahmed", n_layers=2, n_hidden=800,
                       n_latent=int(m[1]), variant=m[2], seed=int(m[3]),
                       trained_without=r.holdout,
                       model=model.replace("learned_", "head_") if model != "naive" else "naive",
                       has_preds_on_delta=False)
        m = re.match(r"scgen_shared_L2_H800_Z(\d+)(?:_seed(\d+))?$", r.run)
        if m:
            row.update(family="shared_scgen", owner="unconfirmed", n_layers=2, n_hidden=800,
                       n_latent=int(m[1]), seed=int(m[2] or 0), trained_without=r.holdout,
                       model="scgen" if model == "scGen" else model,
                       has_preds_on_delta=False)
        rows.append(row)
    return rows


def from_attention(path):
    d = pd.read_csv(path)
    rows = []
    for r in d.itertuples(index=False):
        model = {"cytoX_attention": f"attention_{r.encoder}_{r.shift}"}.get(r.model, r.model)
        rows.append(dict(source="git:main/cytoX_attention/all_results.csv", owner="alfred",
                         run=r.run, family="attention", n_layers=2, n_hidden=800, n_latent=100,
                         variant=f"{r.encoder}/{r.shift}", seed=r.seed,
                         trained_without="CD14 Mono + NK", cell_type=r.holdout,
                         cytokine=r.cytokine, model=model, delta_vs="real_pbs",
                         r_all=r.r_all, mse=r.mse, r_top100=r.r_top100, R2=r.R2,
                         r_deg100=r.r_delta, mse_deg100=r.mse_delta,
                         has_preds_on_delta=True))
    return rows


def from_shared_z200(path):
    d = pd.read_csv(path)
    rows = []
    for r in d.itertuples(index=False):
        # one CD16 Mono run has no seed in its name (an extra run before the seed loop)
        m = re.match(r"shared_(.+)_Z(\d+)(?:_s(\d+))?$", r.task)
        model, ref = split_model(r.model)
        rows.append(dict(source="git:scgen-shared-VAE/shared_Z200_results.csv",
                         owner="vedika (local)", run=r.task, family="shared_scgen",
                         n_layers=2, n_hidden=800, n_latent=int(m[2]), seed=int(m[3]) if m[3] else None,
                         variant=None if m[3] else "no_seed_in_name",
                         trained_without=r.holdout, cell_type=r.holdout,
                         cytokine=r.cytokine, model="scgen" if model == "scGen" else model,
                         delta_vs=ref, r_all=r.r_all, mse=r.mse, r_top100=r.r_top100,
                         has_preds_on_delta=False))
    return rows


def from_delta(path):
    d = pd.read_csv(path)
    rows = []
    for r in d.to_dict("records"):
        p = r["path"]
        if isinstance(r.get("family"), str):
            # heads results.csv: keep only the heads' own rows. the original/shared
            # rows in these files repeat numbers from other runs (and the Z100 file's
            # "shared_scgen_Z200" rows are a copy of Z100), so they come from those runs
            if not r["family"].startswith("learned_"):
                continue
            r["model"] = r["family"] + ("_vs_real_ctrl" if r["reference"] == "real_PBS" else "")
        model, ref = split_model(str(r.get("model", "")))
        row = dict(source="delta:" + p, run=p.rsplit("/", 2)[-2], cell_type=r.get("holdout"),
                   cytokine=r.get("cytokine"), delta_vs=ref,
                   model="scgen" if model == "scGen" else model,
                   r_all=r.get("r_all"), mse=r.get("mse"), r_top100=r.get("r_top100"),
                   has_preds_on_delta=True)
        m = re.search(r"scgen_runs_L(\d)_H(\d+)_Z(\d+)(_old_elbo)?/", p)
        if m:
            row.update(family="scgen_per_cytokine", n_layers=int(m[1]), n_hidden=int(m[2]),
                       n_latent=int(m[3]), variant="old_elbo" if m[4] else None, seed=0,
                       run=m[0].rstrip("/"),
                       trained_without=f"{row['cell_type']} x {row['cytokine']}")
        elif "/data/scgen_runs/" in p:
            row.update(family="scgen_per_cytokine", n_layers=2, n_hidden=800, n_latent=100,
                       variant="delta_rerun", seed=None, run="scgen_runs_L2_H800_Z100_delta",
                       trained_without=f"{row['cell_type']} x {row['cytokine']}")
        elif "/sweeps/n_hidden/" in p:
            h = int(re.search(r"__h(\d+)/", p)[1])
            row.update(family="scgen_per_cytokine", n_layers=2, n_hidden=h, n_latent=100,
                       variant="width_sweep", seed=0, run=f"sweep_n_hidden_h{h}",
                       trained_without=f"{row['cell_type']} x {row['cytokine']}")
        elif re.search(r"/shared_NK(_Z200)?(_s\d+)?/", p):
            m = re.search(r"/shared_NK(_Z200)?(?:_s(\d+))?/", p)
            row.update(family="shared_scgen", n_layers=2, n_hidden=800,
                       n_latent=200 if m[1] else 100, seed=int(m[2] or 0),
                       trained_without="NK")
        elif "nonlinear_shared_NK" in p:
            m = re.search(r"_Z(\d+)_E32_(\w+?)_seed(\d+)", p)
            row.update(family="shared_heads", n_layers=2, n_hidden=800, n_latent=int(m[1]),
                       variant=m[2], seed=int(m[3]), trained_without="CD14 Mono + NK",
                       model=row["model"].replace("learned_", "head_"))
        owner = p.split("/")[0]
        row["owner"] = {"nthakar": "neha", "tliu16": "alfred"}.get(owner, owner)
        if p.startswith("data/"):
            # L2_H1024 files are owned by vsridhar on Delta; the rest weren't checked
            row["owner"] = "vedika" if "L2_H1024" in p else "unconfirmed"
        rows.append(row)
    return rows


def from_attn_single(paths):
    # attention rerun with one held-out cell type per model (Dec 7)
    rows = []
    for p in paths:
        run = p.rstrip("/").split("/")[-2]
        d = pd.read_csv(p)
        for r in d.itertuples(index=False):
            model = {"cytoX_attention": f"attention_{r.encoder}_{r.shift}"}.get(r.model, r.model)
            rows.append(dict(source="delta:nthakar/cytox-repo/data/attn_single/" + run, owner="neha",
                             run=run, family="attention", n_layers=2, n_hidden=800, n_latent=100,
                             variant=f"{r.encoder}/{r.shift}/single_holdout", seed=r.seed,
                             trained_without=r.holdout, cell_type=r.holdout,
                             cytokine=r.cytokine, model=model, delta_vs="real_pbs",
                             r_all=r.r_all, mse=r.mse, r_top100=r.r_top100, R2=r.R2,
                             r_deg100=r.r_delta, mse_deg100=r.mse_delta,
                             has_preds_on_delta=True))
    return rows


def from_attn_decoded(paths):
    # score_attention_decoded.py: the same attention runs scored against decoded PBS.
    # its real-PBS rows repeat results.csv, so only the decoded ones are kept
    rows = []
    for p in paths:
        run = p.rstrip("/").split("/")[-2]
        d = pd.read_csv(p)
        for r in d[d.reference.eq("decoded_PBS")].itertuples(index=False):
            rows.append(dict(source="delta:nthakar/cytox-repo/data/attn_single/" + run, owner="neha",
                             run=run, family="attention", n_layers=2, n_hidden=800, n_latent=100,
                             variant=f"{r.encoder}/{r.shift}/single_holdout", seed=r.seed,
                             trained_without=r.holdout, cell_type=r.holdout, cytokine=r.cytokine,
                             model=f"attention_{r.encoder}_{r.shift}", delta_vs="decoded_pbs",
                             r_all=r.r_all, mse=r.mse, r_top100=r.r_top100, has_preds_on_delta=True))
    return rows


def from_anchor_heads(paths):
    # train_anchor_heads.py: hybrid head on top of a none / mean / cosine anchor (Dec 7)
    rows = []
    for p in paths:
        run = p.rstrip("/").split("/")[-2]
        d = pd.read_csv(p)
        for r in d.to_dict("records"):
            fam = r["family"]
            seed = None if pd.isna(r["seed"]) else int(r["seed"])
            rows.append(dict(source="delta:nthakar/cytox-repo/data/" + run, owner="neha", run=run,
                             family="anchor_heads", n_layers=2, n_hidden=800, n_latent=100,
                             variant=fam, seed=seed, trained_without=r["holdout"], cell_type=r["holdout"],
                             cytokine=r["cytokine"], model=fam,
                             delta_vs="real_pbs" if r["reference"] == "real_PBS" else "decoded_pbs",
                             r_all=r["r_all"], mse=r["mse"], r_top100=r["r_top100"],
                             has_preds_on_delta=True))
    return rows


def from_local_shared(paths):
    # scgen_shared.py results.csv from the 14-cell-type run on the local GPU (Dec 7–8):
    # data/shared_<cell type>/results.csv, Z100, seed 0
    rows = []
    for p in paths:
        run = p.rstrip("/").split("/")[-2]
        for r in pd.read_csv(p).to_dict("records"):
            model, ref = split_model(r["model"])
            rows.append(dict(source="local:data/" + run, owner="neha", run=run + "_local",
                             family="shared_scgen", n_layers=2, n_hidden=800, n_latent=100,
                             variant="all_holdouts_run", seed=0, trained_without=r["holdout"],
                             cell_type=r["holdout"], cytokine=r["cytokine"],
                             model="scgen" if model == "scGen" else model, delta_vs=ref,
                             r_all=r["r_all"], mse=r["mse"], r_top100=r["r_top100"],
                             has_preds_on_delta=False))
    return rows


def from_blend(paths):
    # blend_heads.py: head / cosine-anchor blend, alpha by leave-one-source-out ("loo")
    # or fixed at 0.5. The head and anchor-only rows repeat anchor_heads results and the
    # alpha grid looks at the held-out type, so only these are kept.
    keep = {("head_ensemble", None): "head_ensemble", ("blend", "loo"): "blend_loo",
            ("blend", "fixed"): "blend_fixed", ("blend_ensemble", "loo"): "blend_ensemble_loo",
            ("blend_ensemble", "fixed"): "blend_ensemble_fixed"}
    rows = []
    for p in paths:
        run = p.rstrip("/").split("/")[-2]
        for r in pd.read_csv(p).to_dict("records"):
            src = None if pd.isna(r["alpha_source"]) else r["alpha_source"]
            model = keep.get((r["family"], src))
            if model is None:
                continue
            seed = None if pd.isna(r["seed"]) else int(r["seed"])
            rows.append(dict(source="local:data/" + run, owner="neha", run=run, family="blend",
                             n_layers=2, n_hidden=800, n_latent=100, variant=f"alpha={r['alpha']}",
                             seed=seed, trained_without=r["holdout"], cell_type=r["holdout"],
                             cytokine=r["cytokine"], model=model,
                             delta_vs="real_pbs" if r["reference"] == "real_PBS" else "decoded_pbs",
                             r_all=r["r_all"], mse=r["mse"], r_top100=r["r_top100"],
                             has_preds_on_delta=False))
    return rows


def from_width_sweep(paths):
    # run_width_sweep.sh on the Mac (Nov 18-19): 4 cell types x 3 cytokines x 5 widths x 3 seeds,
    # one VAE per cytokine. Copied from the Passport drive (cytox-local/width_sweep) to
    # data/sweeps/width_3seed/<cytokine>__<cell type>/h<width>_s<seed>/results.csv
    rows = []
    for p in paths:
        h, seed = re.search(r"/h(\d+)_s(\d+)/results\.csv$", p).groups()
        for r in pd.read_csv(p).to_dict("records"):
            model, ref = split_model(r["model"])
            rows.append(dict(source="local:data/sweeps/width_3seed", owner="neha",
                             run=f"width_sweep_3seed_h{h}", family="scgen_per_cytokine",
                             n_layers=int(r["n_layers"]), n_hidden=int(h), n_latent=int(r["n_latent"]),
                             variant="width_sweep", seed=int(seed),
                             trained_without=f"{r['holdout']} x {r['cytokine']}",
                             cell_type=r["holdout"], cytokine=r["cytokine"],
                             model="scgen" if model == "scGen" else model, delta_vs=ref,
                             r_all=r["r_all"], mse=r["mse"], r_top100=r["r_top100"],
                             has_preds_on_delta=False))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-all", default="results_all.csv")
    ap.add_argument("--attention", default="attention_all_results.csv")
    ap.add_argument("--shared-z200", default="shared_Z200_results.csv")
    ap.add_argument("--delta", default=None)
    ap.add_argument("--attn-single", nargs="*", default=[])
    ap.add_argument("--attn-decoded", nargs="*", default=[])
    ap.add_argument("--anchor-heads", nargs="*", default=[])
    ap.add_argument("--local-shared", nargs="*", default=[])
    ap.add_argument("--blend", nargs="*", default=[])
    ap.add_argument("--width-sweep", nargs="*", default=[])
    ap.add_argument("--out", default="all_scores.csv")
    a = ap.parse_args()

    rows = from_results_all(a.results_all) + from_attention(a.attention) \
        + from_shared_z200(a.shared_z200)
    if a.delta:
        rows += from_delta(a.delta)
    rows += from_attn_single(a.attn_single)
    rows += from_attn_decoded(a.attn_decoded)
    rows += from_anchor_heads(a.anchor_heads)
    rows += from_local_shared(a.local_shared)
    rows += from_blend(a.blend)
    rows += from_width_sweep(a.width_sweep)
    df = pd.DataFrame(rows).reindex(columns=COLS)
    df = df.replace({np.nan: None})
    df.to_csv(a.out, index=False)
    print(f"{len(df)} rows -> {a.out}")
    where = df.source.str.split(":").str[0]
    summary = df.assign(where=where).groupby(["family", "run", "where"]).agg(
        rows=("model", "size"), pairs=("cytokine", lambda s: s.size))
    print(summary[["rows"]].to_string())


if __name__ == "__main__":
    main()
