#!/usr/bin/env bash
# runs shared scgen z200 on every held-out cell type, one after another
# skips any run that already has results.csv
SEED=${SEED:-0}
NZ=${NZ:-200}
HOLDOUTS=("B Intermediate/Memory" "B Naive" "CD14 Mono" "CD16 Mono" "CD4 Memory" "CD4 Naive"
          "CD8 Memory" "CD8 Naive" "MAIT" "NK" "NK CD56bright" "NKT" "Treg" "cDC")
mkdir -p logs
for HO in "${HOLDOUTS[@]}"; do
  TAG=${HO// /_}; TAG=${TAG//\//-}
  OUT=data/shared_${TAG}_Z${NZ}_s${SEED}
  if [[ -e "$OUT/results.csv" ]]; then echo "skip $HO (done)"; continue; fi
  echo "start $HO | $(date)"
  python -u scgen_shared.py --data ../data/hcd_subset.h5ad --holdout "$HO" \
    --epochs 100 --n-layers 2 --n-hidden 800 --n-latent $NZ --seed $SEED \
    --outdir "$OUT" > "logs/shared_${TAG}_Z${NZ}_s${SEED}.log" 2>&1 \
    || echo "FAILED $HO (see log)"
  echo "end $HO | $(date)"
done