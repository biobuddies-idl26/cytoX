"""How do the learned cytokine embeddings group?

Each perturbation head trained by train_nonlinear_shared_scgen.py has its own
6 x 32 cytokine embedding table (cytokine_embeddings_<head>.csv). This script
compares how those six vectors group with two references:

  * response  - the real gene-space response of the SOURCE cell types
                (treated mean - PBS mean per cell type, averaged; the held-out
                cell type is excluded, so this is what the heads trained on)
  * scgen_dc  - the shared scGen Z200 latent shift delta_c per cytokine

Embedding axes are arbitrary per seed, so seeds are compared through their 6x6
cosine-similarity matrices (rotation invariant), not through raw coordinates.

Outputs (in --outdir):
  embedding_similarity.png/.pdf   cosine heatmaps: each head (first seed) + references
  embedding_dendrograms.png/.pdf  average-linkage trees, hybrid per seed + references
  embedding_pca.png/.pdf          2-D PCA of the hybrid embeddings, one panel per seed
  embedding_agreement.csv         Spearman r of similarity matrices (upper triangle)
                                  vs the references and across seeds, per head

Usage (from the cytoX folder):
  python analysis/plot_cytokine_embeddings.py \\
      --heads-dirs data/nonlinear_shared_Z200_E32_fixed100 \\
                   data/nonlinear_shared_Z200_E32_fixed100_seed43 \\
                   data/nonlinear_shared_Z200_E32_fixed100_seed44 \\
      --seeds 42 43 44
"""

import argparse
import itertools
import os

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

HEADS = ["global", "affine", "nonlinear", "hybrid"]
RARE = ["pDC", "HSPC", "ILC", "Plasmablast"]  # same exclusion as the training scripts


def cosine(X):
    X = np.asarray(X, float)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return X @ X.T


def upper(S):
    return S[np.triu_indices_from(S, k=1)]


def tree(S):
    """Average-linkage tree on cosine distance."""
    D = np.clip(1 - S, 0, None)
    np.fill_diagonal(D, 0)
    return linkage(squareform((D + D.T) / 2, checks=False), "average")


def load_embeddings(d, head):
    e = pd.read_csv(os.path.join(d, f"cytokine_embeddings_{head}.csv")).set_index("cytokine")
    return e


def source_response(h5ad, holdout, cytokines):
    a = ad.read_h5ad(h5ad)
    obs = a.obs
    keep = obs.cytokine.isin(["PBS"] + cytokines) & ~obs.cell_type.isin(RARE + [holdout])
    a = a[keep.to_numpy()]
    X = a.X
    ct, cy = a.obs.cell_type.astype(str).to_numpy(), a.obs.cytokine.astype(str).to_numpy()

    def mean(mask):
        m = X[mask].mean(0)
        return np.asarray(m).ravel() if sp.issparse(X) else m

    rows = []
    for c in cytokines:
        deltas = [mean((ct == t) & (cy == c)) - mean((ct == t) & (cy == "PBS"))
                  for t in sorted(set(ct)) if ((ct == t) & (cy == c)).any() and ((ct == t) & (cy == "PBS")).any()]
        rows.append(np.mean(deltas, 0))
    return np.vstack(rows)


def heatmap(ax, S, labels, title):
    im = ax.imshow(S, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i, j in itertools.product(range(len(labels)), repeat=2):
        ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if abs(S[i, j]) > 0.6 else "black")
    ax.set_title(title, fontsize=10)
    return im


def save(fig, outdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--heads-dirs", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", help="labels for --heads-dirs (default: 1..n)")
    p.add_argument("--shared-z200", default="data/shared_CD14_Mono_Z200")
    p.add_argument("--data", default="data/subset/hcd_subset.h5ad")
    p.add_argument("--holdout", default="CD14 Mono")
    p.add_argument("--outdir", default="analysis/figures/cytokine_embeddings")
    a = p.parse_args()
    seeds = a.seeds or [str(i + 1) for i in range(len(a.heads_dirs))]
    assert len(seeds) == len(a.heads_dirs)
    os.makedirs(a.outdir, exist_ok=True)

    emb = {(s, h): load_embeddings(d, h) for s, d in zip(seeds, a.heads_dirs) for h in HEADS}
    cytokines = list(emb[(seeds[0], "hybrid")].index)
    sim = {k: cosine(v.loc[cytokines].to_numpy()) for k, v in emb.items()}

    hold = a.holdout.replace(" ", "_")
    dc = np.vstack([np.load(os.path.join(a.shared_z200, f"{c}__{hold}_latent_shift.npy")) for c in cytokines])
    refs = {"response": cosine(source_response(a.data, a.holdout, cytokines)),
            "scgen_dc": cosine(dc)}
    for s, d in zip(seeds, a.heads_dirs):
        g = pd.read_csv(os.path.join(d, "hybrid_global_shifts.csv")).set_index("cytokine").loc[cytokines]
        refs[f"hybrid_global_shift_seed{s}"] = cosine(g.filter(like="dZ").to_numpy())

    order = leaves_list(tree(refs["response"]))
    lab = [cytokines[i] for i in order]
    re = lambda S: S[np.ix_(order, order)]

    # 1. similarity heatmaps (first seed) + references
    panels = [(f"{h} embedding (seed {seeds[0]})", sim[(seeds[0], h)]) for h in HEADS]
    panels += [("real source response (genes)", refs["response"]),
               ("shared scGen Z200 δ_c", refs["scgen_dc"]),
               (f"hybrid global shift (seed {seeds[0]})", refs[f"hybrid_global_shift_seed{seeds[0]}"])]
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), gridspec_kw=dict(wspace=0.55, hspace=0.5))
    for ax, (t, S) in zip(axes.flat, panels):
        im = heatmap(ax, re(S), lab, t)
    axes.flat[-1].axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, label="cosine similarity")
    fig.suptitle("Cytokine similarity: learned embeddings vs references (order = clustering of real response)")
    save(fig, a.outdir, "embedding_similarity")

    # 2. dendrograms: hybrid per seed + references
    trees = [(f"hybrid embedding, seed {s}", sim[(s, "hybrid")]) for s in seeds]
    trees += [("real source response", refs["response"]), ("scGen Z200 δ_c", refs["scgen_dc"])]
    fig, axes = plt.subplots(1, len(trees), figsize=(3.4 * len(trees), 3.4))
    for ax, (t, S) in zip(np.atleast_1d(axes), trees):
        dendrogram(tree(S), labels=cytokines, ax=ax, orientation="left", color_threshold=0)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("1 − cosine")
    fig.tight_layout()
    save(fig, a.outdir, "embedding_dendrograms")

    # 3. PCA of hybrid embeddings, one panel per seed
    colors = dict(zip(cytokines, plt.cm.tab10.colors))
    fig, axes = plt.subplots(1, len(seeds), figsize=(4.2 * len(seeds), 4))
    for ax, s in zip(np.atleast_1d(axes), seeds):
        E = emb[(s, "hybrid")].loc[cytokines].to_numpy()
        E = E - E.mean(0)
        U, sv, _ = np.linalg.svd(E, full_matrices=False)
        P = U[:, :2] * sv[:2]
        ev = sv ** 2 / (sv ** 2).sum()
        for c, (x, y) in zip(cytokines, P):
            ax.scatter(x, y, s=70, color=colors[c])
            ax.annotate(c, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.axhline(0, color="0.85", lw=0.8); ax.axvline(0, color="0.85", lw=0.8)
        ax.set_title(f"hybrid embedding PCA, seed {s}", fontsize=10)
        ax.set_xlabel(f"PC1 ({ev[0]:.0%})"); ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
    fig.tight_layout()
    save(fig, a.outdir, "embedding_pca")

    # 4. agreement table
    rows = []
    for h in HEADS:
        for s in seeds:
            u = upper(sim[(s, h)])
            rows.append(dict(head=h, seed=s,
                             vs_response=spearmanr(u, upper(refs["response"]))[0],
                             vs_scgen_dc=spearmanr(u, upper(refs["scgen_dc"]))[0],
                             vs_hybrid_global_shift=spearmanr(u, upper(refs[f"hybrid_global_shift_seed{s}"]))[0]))
        pairs = list(itertools.combinations(seeds, 2))
        if pairs:
            rows.append(dict(head=h, seed="across_seeds_mean",
                             across_seeds=np.mean([spearmanr(upper(sim[(x, h)]), upper(sim[(y, h)]))[0]
                                                   for x, y in pairs])))
    rows.append(dict(head="reference", seed="scgen_dc",
                     vs_response=spearmanr(upper(refs["scgen_dc"]), upper(refs["response"]))[0]))
    for s in seeds:
        rows.append(dict(head="reference", seed=f"hybrid_global_shift_seed{s}",
                         vs_response=spearmanr(upper(refs[f"hybrid_global_shift_seed{s}"]), upper(refs["response"]))[0],
                         vs_scgen_dc=spearmanr(upper(refs[f"hybrid_global_shift_seed{s}"]), upper(refs["scgen_dc"]))[0]))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(a.outdir, "embedding_agreement.csv"), index=False, float_format="%.3f")
    print(tab.round(3).to_string(index=False))
    print(f"saved figures and table to {a.outdir}")


if __name__ == "__main__":
    main()
