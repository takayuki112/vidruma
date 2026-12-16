#!/usr/bin/env bash
# Balanced B1: train, score on the held-out areas/sources, then score Oman once its crawl is complete.
set -euo pipefail
cd "$(dirname "$0")/.."
BAL=b1balanced=outputs/train/b1_kenya_balanced/best
KEN=b1kenya=outputs/train/b1_kenya_points/best
capped() { systemd-run --user --scope --quiet -p MemoryMax=6G -p MemorySwapMax=1G "$@"; }
uv run python -m vidruma.train.train_points --config configs/b1_kenya_balanced.yaml
capped uv run python scripts/eval_points.py 4963 --models b1 "$KEN" "$BAL" --regions "Watamu-Round Reef" "Shimoni-Wasini" --tag kenya_test
capped uv run python scripts/eval_points.py 6447 8436 6712 --models b1 "$KEN" "$BAL" --tag other_sources
echo "BALANCED SCORED $(date +%T)"
until grep -q '\[6625\] done' data/coralnet/crawl.log; do sleep 30; done
uv run python scripts/fetch_annotated.py 6625
capped uv run python scripts/eval_points.py 6625 --models b1 b2 b5 "$KEN" "$BAL" --tag oman
echo "OMAN SCORED $(date +%T)"
