# All CytoX scores in one table

`all_scores.csv` has every per-pair score the team has produced. Each row is one model's prediction for one held-out (cell type, cytokine) pair in one run. There are 7,083 rows covering 133 runs, including the Dec 7-8 run that holds out every cell type. Every table and figure in the report is a filter plus an average over this file.

## Rebuilding it

```bash
# on Delta: gathers every results.csv in the team folders into ~/delta_scores.csv
python3 collect_delta.py

# anywhere: merges the git score tables with the Delta file
python3 collect_scores.py \
  --results-all results_all.csv \            # analysis-final:analysis/results_all.csv
  --attention attention_all_results.csv \    # main:cytoX_attention/all_results.csv
  --shared-z200 shared_Z200_results.csv \    # scgen-shared-VAE:analysis/shared_Z200/shared_Z200_results.csv
  --delta delta_scores.csv \
  --attn-single data/attn_single/*/results.csv \  # attention, one held-out type per run (Dec 7)
  --attn-decoded data/attn_single/*/results_decoded.csv \  # same runs vs decoded PBS (score_attention_decoded.py)
  --anchor-heads data/anchor_heads_*/results.csv \  # hybrid heads on a none / mean / cosine anchor (Dec 7)
  --local-shared data/shared_*/results.csv \       # shared Z100 VAE per held-out type (Dec 7-8 run)
  --blend data/blend_*/results.csv \                # head / cosine-anchor blend (Dec 7-8 run)
  --width-sweep data/sweeps/width_3seed/*/*/results.csv  # width sweep, 3 seeds (Mac run, Nov 18-19)

# TF space: scGen and naive on all 84 tasks (Pearson, Spearman, top-10, sign agreement)
python3 score_tf.py ~/cytox-repo    # -> tf_results.csv (needs data/scgen_runs, data/hcd_subset_allgenes.h5ad)

# the results table everything in the report comes from, and the two report figures
python3 build_final_results.py
python3 make_tables.py    # tab_main, tab_ablation, tab_cd14_nk, tab_width (LaTeX)
python3 make_figures.py ../../data   # fig_main_84, fig_cd14_nk, fig_training, fig_weights (data dir holds anchor_heads_*); fig_main_84 (84 tasks, real PBS), fig_cd14_nk (with attention, both references); captions in figure_captions.tex
```

## final_results.csv

The summary of `all_scores.csv`: one row per model x task set x reference, every model scored the same way.

| Column | Meaning |
|---|---|
| `task_set` | `all_84` (14 held-out cell types x 6 cytokines), `CD14+NK`, `CD14 Mono`, `NK`, `width_sweep_12` (4 cell types x 3 cytokines) |
| `reference` | `real_pbs` (main): delta = prediction - real PBS mean. `decoded_pbs`: delta = prediction - the VAE's reconstruction of the held-out PBS cells (VAE models only) |
| `id`, `model` | tracker run ID (Runs tab) and description. `S1`-`S8` are the Dec 7-8 runs that share one VAE per held-out type |
| `complete` | False if the model doesn't have every task of the set yet |
| `n_cell_types`, `n_tasks`, `seeds` | coverage; `seeds` is the number of seeds averaged per task |
| `r_all_*`, `r_top100_*`, `mse_*` | mean and sd over tasks (seeds averaged first), all 7,000 genes |
| `vs` | the model this row is compared with, on the tasks both have |
| `n_paired`, `*_diff`, `*_wins`, `*_p` | mean difference (this row - `vs`), tasks where this row is better, paired Wilcoxon p |
| `cell_types_won_r_all` | cell types where this row's mean r_all is higher than `vs` |
| `note`, `runs` | caveats and the runs that went into the row |

Rows that hold out CD14 Mono and NK together in one model (R11, R12, R13) are labelled in `note`.

## Columns

| column | meaning |
|---|---|
| `source` | the file the row came from: `git:<branch>/<path>` or `delta:<path under /projects/bjhm>` |
| `owner` | who ran it. `unconfirmed` means file ownership wasn't checked |
| `run` | the run's folder or tag |
| `family` | one of `scgen_per_cytokine`, `shared_scgen`, `shared_heads`, `attention` |
| `n_layers`, `n_hidden`, `n_latent`, `variant`, `seed` | settings |
| `trained_without` | what was left out of training. A single (cell type × cytokine) pair for per-cytokine scGen; the whole cell type for shared runs; CD14 Mono + NK for the pooled runs |
| `cell_type`, `cytokine` | the pair being scored |
| `model` | the predictor scored in this row. Includes `naive` and `unchanged` baselines and `head_<kind>` for the learned shift heads |
| `delta_vs` | which PBS profile the prediction's change is measured from (see below) |
| `r_all`, `mse`, `r_top100` | reported for every row |
| `R2`, `r_deg100`, `mse_deg100` | attention rows only |
| `has_preds_on_delta` | whether the prediction files exist on Delta, so new metrics can be computed |

## How each metric is calculated

These definitions are taken from `scgen_baseline.py` (lines 116–146) and `cytoX_attention/metrics.py`. Notation:

- `real` is the mean expression of the held-out type's stimulated cells.
- `ctrl` is the mean of its real PBS cells.
- `pred` is the mean of the predicted cells.

All vectors cover 7,000 genes.

- **Observed change:** `Δ_real = real − ctrl`. This is always measured against real PBS.
- **Predicted change:** `Δ_pred = pred − ref`. Here `ref` depends on `delta_vs`:
  - `decoded_pbs`: the mean of the VAE's reconstruction of the held-out PBS cells. Decoded cells are smoother than real ones, and subtracting decoded PBS cancels that smoothing. This is the team default for VAE models.
  - `real_pbs`: `ctrl`. Used for naive, attention, and the `_vs_real_ctrl` rows.
- **r_all:** the Pearson correlation of `Δ_pred` and `Δ_real` over all 7,000 genes.
- **mse:** `mean((Δ_pred − Δ_real)²)` over all 7,000 genes.
- **r_top100:** Pearson again, restricted to the 100 genes with the largest `|Δ_real|`.
- **r_deg100 / mse_deg100:** Alfred's `r_delta` / `mse_delta`, which is what the report's Methods paragraph describes. The 100 genes are chosen differently: they are the 100 smallest Wilcoxon rank-sum p-values comparing the held-out type's stimulated cells with its PBS cells, with ties broken by `|mean difference|`.
- **R2:** `Pearson(pred, real)²` on raw mean expression, not on the change. It is high for every model, including `unchanged`.
- **unchanged:** predicts `pred = ctrl`. That gives `Δ_pred = 0`, so r is undefined and `mse = mean(Δ_real²)`.

### What computing a metric needs

Every metric above uses only:

1. The **predicted mean vector** for the pair (7,000 numbers).
2. For `decoded_pbs` only, the **mean reconstruction of the PBS cells** (7,000 numbers).
3. The real cells. These come from `hcd_subset.h5ad`, which is on Delta.

The Wilcoxon gene lists come from the real cells alone. So once a run's predicted mean vectors exist, any metric can be computed for it. Without them, the metrics already in this file are the only ones available for that run.

## Why the prediction files aren't in git

- Every branch's `.gitignore` has `data/` and `*.h5ad`. All scripts write their outputs to `data/`, so nothing a run produces gets committed, only the CSVs copied out by hand.
- The per-cell `.h5ad` files are tens of MB each, and there are thousands of them. GitHub rejects files over 100 MB, and repos slow down past a few GB.
- So a run done on someone's laptop has its predictions only on that laptop. A run done on Delta has them on Delta. What git has is the scores.

**Going forward:** save the mean vectors instead of, or alongside, the `.h5ad` files. That's 7,000 floats per pair, about 28 KB, or about 56 KB with the PBS reconstruction. A full 84-pair run is about 5 MB, which is small enough to commit. `train_nonlinear_shared_scgen.py` already does this with `target_prediction_means.npz`.

## Coverage

| runs | scores | predictions |
|---|---|---|
| scGen L2/L4 H800, 84 pairs (the report's rows) | git | Vedika's laptop |
| scGen L2 H800, 84 pairs (separate run of the same config) | Delta | Delta (`nthakar/cytox-repo/data/scgen_runs`) |
| scGen L2/L4 × H1024/H2048, 84 pairs each | Delta | Delta (`data/scgen_runs_*`) |
| scGen L4 H800 `old_elbo` | Delta | Delta |
| Width sweep: 3 cytokines × 4 cell types × 5 widths, 1 seed (`sweep_n_hidden_h*`, not used in final_results) | Delta | Delta |
| Width sweep: same tasks × 3 seeds (`width_3seed_h*`, R05 rows; source of the video's 0.746) | Passport drive `cytox-local/width_sweep` | copied to `data/sweeps/width_3seed` (results.csv + run.log) |
| Shared Z100/Z200, CD14 Mono, 3 seeds | git | not found |
| Shared Z200, 14 cell types × 3 seeds (Vedika) | git | Vedika's laptop |
| Shared Z100/Z200, NK | Delta | Delta |
| Learned heads, CD14 Mono, 12 runs | git | not found (Ahmed) |
| Learned heads, NK, Z100/Z200 | Delta | Delta (means only, `.npz`) |
| Attention, 7 runs, CD14 Mono + NK held out together | git | Delta (`tliu16/cytoX/runs/next`) |
| Attention hybrid + cosine, CD14 Mono and NK held out separately, 3 seeds each | Delta | Delta (`nthakar/cytox-repo/data/attn_single`) |
| Anchored heads (none / mean / cosine anchor + hybrid head), CD14 Mono and NK, seeds 42–44 | Delta | Delta (`nthakar/cytox-repo/data/anchor_heads_*`, mean predictions .npz) |

## Things to know when filtering

- **Two separate scGen L2 H800 runs:** `scgen_runs_L2_H800_Z100` (git) and `scgen_runs_L2_H800_Z100_delta` are the same config run twice. For example, task 0 gives r_all 0.752 in one and 0.744 in the other. Treat them as two seeds.
- **`old_elbo` is not the report's L4 run.** Its numbers differ, and it has one broken pair: IL-32β × cDC, r_all −0.115.
- **L2 H1024 is missing task_003** (IFN-β × CD16 Mono). That run didn't finish.
- **Learned-heads `results.csv` files:** only the `learned_*` rows are kept. The other rows repeat numbers from other runs. In the NK Z100 file, the rows labelled `shared_scgen_Z200` are copies of the Z100 numbers.
- **`shared_CD16_Mono_Z200`** has no seed in its name. It's an extra run on top of seeds 0–2.
- **Comparing VAE and non-VAE models:** the report uses `decoded_pbs` for VAE models and `real_pbs` for naive and attention. Filter on `delta_vs` to match.

All numbers in the corrected CD14 Mono table and the pooled CD14 + NK table reproduce exactly from this file.
