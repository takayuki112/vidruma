#!/usr/bin/env bash
# For each source: train B1 on the other three, then score it on the source it never saw.
set -euo pipefail
cd "$(dirname "$0")/.."
for SID in 6447 8436 6625 4963; do
  OUT=outputs/train/b1_leave_out_$SID
  [ -f "$OUT/result.json" ] || uv run python -m vidruma.train.train_points --config configs/b1_leave_one_out.yaml --set leave_out=$SID out=$OUT
  systemd-run --user --scope --quiet -p MemoryMax=6G -p MemorySwapMax=1G \
    uv run python scripts/eval_points.py $SID --models "b1loo=$OUT/best" --tag leave_one_out_$SID
  echo "FOLD $SID DONE $(date +%T)"
done
echo "ALL FOLDS DONE $(date +%T)"
