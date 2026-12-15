#!/usr/bin/env bash
# Train B1 on Kenya points, then score it on the untouched Kenya areas and on Chagos, Mauritius, Seychelles.
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT=outputs/train/b1_kenya_points/best
uv run python -m vidruma.train.train_points --config configs/b1_kenya_points.yaml
uv run python scripts/eval_points.py 4963 --models b1 "b1kenya=$CKPT" --regions "Watamu-Round Reef" "Shimoni-Wasini" --tag kenya_test
uv run python scripts/eval_points.py 6447 8436 6712 --models b1 "b1kenya=$CKPT" --tag other_sources
