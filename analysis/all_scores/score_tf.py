"""TF-space scores for scGen and the naive baseline on all 84 tasks: Pearson, Spearman,
top-10 recovery (overlap of the 10 TFs with the largest |delta TF|) and sign agreement.

Same scoring as hcd_tf.py pred (ULM + CollecTRI on the 7,000 genes, predicted delta TF =
pred - decoded ctrl, donor-averaged); Pearson and sign agreement match data/all_tf_results.csv.
Naive: mean real delta TF of the other 13 cell types, on the same 526 TFs.
Reads only X/obs/var from the h5ad files, so it also runs with older anndata.

    python3 analysis/all_scores/score_tf.py ~/cytox-repo    -> analysis/all_scores/tf_results.csv
"""
import glob, os, sys
import anndata as ad, numpy as np, pandas as pd
from scipy.stats import spearmanr
import h5py, scipy.sparse as sp
from anndata.io import read_elem


def load(path, rows=None):
    # read X, obs, var only (uns from a newer anndata can't be read here)
    with h5py.File(path, "r") as f:
        obs, var = read_elem(f["obs"]), read_elem(f["var"])
        X = f["X"]
        if isinstance(X, h5py.Group):
            ip = X["indptr"][:]
            idx = np.arange(len(ip) - 1) if rows is None else np.flatnonzero(rows)
            data, ind, ptr = [], [], [0]
            for i in idx:
                a, b = ip[i], ip[i + 1]
                data.append(X["data"][a:b]); ind.append(X["indices"][a:b]); ptr.append(ptr[-1] + b - a)
            M = sp.csr_matrix((np.concatenate(data), np.concatenate(ind), ptr), shape=(len(idx), X.attrs["shape"][1]))
        else:
            M = X[:] if rows is None else X[:][rows]
            idx = np.arange(M.shape[0]) if rows is None else np.flatnonzero(rows)
    return ad.AnnData(X=M, obs=obs.iloc[idx].copy(), var=var)
repo = sys.argv[1]
os.chdir(repo); sys.path.insert(0, repo)
from collecTRI import get_net, filter_net, tf_scores, delta_tf
RARE = ["pDC", "HSPC", "ILC", "Plasmablast"]
FULL = "data/hcd_subset_allgenes.h5ad"
with h5py.File(FULL, "r") as fh:
    OBS = read_elem(fh["obs"])
keep = ~OBS["cell_type"].isin(RARE).values
net = get_net("collectri")
def metrics(p, t):
    ok = ~(np.isnan(p) | np.isnan(t)); p, t = p[ok], t[ok]
    tp = set(np.argsort(-np.abs(p))[:10]); tt = set(np.argsort(-np.abs(t))[:10])
    return dict(pearson=np.corrcoef(p, t)[0, 1], spearman=spearmanr(p, t)[0],
                top10=len(tp & tt), sign_agree=np.mean(np.sign(p) == np.sign(t)), n_tfs=int(ok.sum()))
rows = []
real = {}

for f in sorted(glob.glob("data/scgen_runs/task_*/*_pred.h5ad")):
    pred = load(f); cyto = os.path.basename(f).split("__")[0]
    holdout = str(pred.obs["cell_type"].iloc[0]); genes = pred.var_names
    n = filter_net(net, genes)
    m = keep & (OBS["cell_type"].astype(str) == holdout).values & OBS["cytokine"].astype(str).isin(["PBS", cyto]).values
    real = load(FULL, m)[:, genes].copy(); real.obs_names_make_unique()
    real.obs["cond"] = np.where(real.obs["cytokine"].astype(str) == "PBS", "ctrl", "stim")
    real.obs["cell_type"] = real.obs["cell_type"].astype(str)
    dec = []
    for tag, x in [("pred", pred), ("recon", load(f.replace("_pred.h5ad", "_recon.h5ad")))]:
        dd = ad.AnnData(X=np.asarray(x.X), obs=x.obs[["cell_type", "donor"]].copy(), var=pd.DataFrame(index=genes))
        dd.obs["cell_type"] = dd.obs["cell_type"].astype(str)
        dd.obs["cond"] = tag; dd.obs_names = [f"{tag}_{i}" for i in range(dd.n_obs)]; dec.append(dd)
    both = ad.concat([real] + dec, join="inner"); both.obs = both.obs[["cell_type", "donor", "cond"]]
    s = tf_scores(both, n)
    dr = delta_tf(s, both.obs, "cond", "ctrl", "stim", "cell_type", donor_key="donor").iloc[0]
    dp = delta_tf(s, both.obs, "cond", "recon", "pred", "cell_type", donor_key="donor").iloc[0]
    tfs = dp.index.intersection(dr.index)
    real[(cyto, holdout)] = dr
    r = metrics(dp[tfs].values, dr[tfs].values); r.update(cytokine=cyto, holdout=holdout, model="scgen"); rows.append(r)

s = pd.DataFrame(rows)
d = pd.DataFrame(real).T
naive = []
for c, k in zip(s.cytokine, s.holdout):
    true, guess = d.loc[(c, k)], d.loc[c].drop(k).mean()
    r = metrics(guess.values, true.values); r.update(cytokine=c, holdout=k, model="naive"); naive.append(r)
out = pd.concat([s, pd.DataFrame(naive)])[["model", "cytokine", "holdout", "pearson", "spearman", "top10", "sign_agree", "n_tfs"]]
out.to_csv("analysis/all_scores/tf_results.csv", index=False)
print(out.groupby("model")[["pearson", "spearman", "top10", "sign_agree"]].mean().round(3))
