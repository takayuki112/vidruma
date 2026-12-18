#!/usr/bin/env bash
# Label-count experiment: add N Kenya photos to the model trained without Kenya; score on the Kenya test areas.
set -euo pipefail
cd "$(dirname "$0")/.."
for N in 25 50 100 200 574; do
  OUT=outputs/train/b1_label_count_$N
  [ -f "$OUT/result.json" ] || uv run python -m vidruma.train.train_points --config configs/b1_label_count.yaml --set target_photos=$N out=$OUT
  systemd-run --user --scope --quiet -p MemoryMax=6G -p MemorySwapMax=1G \
    uv run python scripts/eval_points.py 4963 --models "b1n$N=$OUT/best" "b1n${N}last=$OUT/last" --regions "Watamu-Round Reef" "Shimoni-Wasini" --tag label_count
  echo "N=$N DONE $(date +%T)"
done
echo "ALL DONE $(date +%T)"
