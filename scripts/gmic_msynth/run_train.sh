#!/usr/bin/env bash
# purpose:     arm B training chain: main retrain, then the ld1.0 hold-out retrain, same epochs
# expectation: both finish within the ~3 GPU-h budget (timing probe: ~3 min/epoch); a crash resumes
#              from last.pt when this script is rerun
# created:     2026-10-03
set -euo pipefail
cd "$(dirname "$0")"
EPOCHS="${EPOCHS:-10}"
uv run python train.py --tag main --epochs "$EPOCHS"
uv run python train.py --tag holdout_ld1 --epochs "$EPOCHS" --holdout-ld1
