# analysis/

Results tables, plots, and the audit of the team results table. Run everything from `cytoX/analysis/`
except the `.py` scripts, which run from `cytoX/`. The two notebooks need only the CSVs in this folder.

## Start here

| file | what it is |
|---|---|
| `metrics_audit.ipynb` | Why the team results table disagrees with our numbers: metric definitions, each mismatch reproduced from the CSVs, the Z100 vs Z200 seed check, Ahmed's reruns vs ours, and a summary table. |
| `results_plots.ipynb` | Every results figure (one section per figure: config cell + plot cell). Reads `master_table_ours.csv`; writes `figures/results/`. |

## Data

| file | rows | what it is |
|---|---|---|
| `results_all.csv` | one per run × task × model | Every run stacked in the `scgen_baseline` format: `run,task,cytokine,holdout,model,r_all,mse,r_top100`. Built by `build_results.py`. Includes the 84-task scGen grid (L2, L4), shared scGen Z100/Z200 (seed 0 = `scgen_shared_L2_H800_Z*`, seeds 1–2 = `..._seed1/2`), and the learned heads (`heads_Z{100,200}_E32_{srcval,fixed100}_seed{42,43,44}`). |
| `master_table_per_cytokine.csv` | one per model × cytokine | CD14 Mono values behind the master table, seeds averaged, including R² (which needs the saved predictions, so it can't be recomputed from `results_all.csv`). |
| `master_table_ours.csv` | one per model | Mean ± sd across the 6 CD14 Mono cytokines for r_all, r_top100, R², MSE. Input to `results_plots.ipynb`. |
| `master_table.csv` | 30 | Team-reported rows (corrected table) next to our recomputed duplicates, with `flag` / `note` columns (formatted strings, for reading). |
| `shared_seed_results.csv` | — | Shared scGen Z100/Z200 per seed (0, 1, 2) × cytokine. |
| `summary_all_runs_CD14Mono.csv`, `summary_scgen_84tasks.csv` | — | Per-run summaries; here ± is across **seeds**, not cytokines. |
| `results_L2_vs_L4_H800_Z100.csv` | — | Original 84-task scGen grid (input to `build_results.py`). |
| `external/reported_team_table.csv` | 8 | The team slide table as reported (r_Δ, R², MSE). |
| `external/team_table_corrected.csv` | 8 | Corrected team table (2026-12-04): r_all, r_top100, MSE. Only source for the width-sweep and attention rows (no results files); figure 1 marks them † (width) / ‡ (attention). |
| `external/team_shared_Z200_seed_summary.csv` | 252 | Team's shared Z200 seed summary (84 tasks × 3 models), the source of the reported Shared Z200 row. |
| `external/ahmed_summary.csv`, `external/ahmed_results_per_cytokine.csv` | — | Ahmed's independent CD14 Mono reruns (both controls). |

## Scripts (need `data/`, which is not in git)

| script | does |
|---|---|
| `build_results.py` | Converts each run's `results.csv` to the common format and stacks them into `results_all.csv`. |
| `master_table.py` | Builds `master_table_ours.csv` + `master_table_per_cytokine.csv`; computes R² from saved predictions (`data/shared_CD14_Mono*/*_pred.h5ad`, `data/nonlinear_shared_*/target_prediction_means.npz`). |
| `shared_seed_compare.py` | Z100 vs Z200 across seeds from the per-seed `data/shared_CD14_Mono*` folders. |
| `plot_cytokine_embeddings.py` | Learned cytokine-embedding similarity / PCA / dendrogram figures (`figures/cytokine_embeddings*`). |

Training: `scgen_shared.py --holdout "CD14 Mono" --n-latent {100,200} --seed {0,1,2}` (shared VAEs) and
`train_nonlinear_shared_scgen.py --vae-run <shared run dir>` (heads; `--vae-run` picks the frozen VAE, latent size
is read from it).

## Metrics (short version; full table in the audit notebook)

* **r_all** (= r_Δ): Pearson r of predicted vs true Δ (treated − control mean) over all 7,000 genes. Lead with this.
* **r_top100**: same over the 100 most-changed genes. **MSE**: of Δ.
* **R²**: scGen-paper R², squared r of predicted vs observed treated *mean expression*; ~0.9 for every model.
* Control: decoded PBS for model predictions (`scGen`, `learned_*`), real PBS for naive and `*_vs_real_ctrl`.
* Always state what ± is over: cytokines (master table), tasks (84-task grid) or seeds (summary files).
