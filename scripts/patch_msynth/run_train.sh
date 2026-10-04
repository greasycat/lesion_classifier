#!/usr/bin/env bash
# purpose:     arm A training chain: centre-pixel net, Wu-label net, then the optional ld1.0 hold-out
#              centre-pixel net (last, dropped first if the budget runs out)
# expectation: each net takes ~11-15 min (timing probe 0.73 min/epoch x 15); a crash resumes from
#              last.pt when this script is rerun (finished nets skip straight to writing their history)
# created:     2026-10-03
set -euo pipefail
cd "$(dirname "$0")"
EPOCHS="${EPOCHS:-15}"
uv run python train.py --model centre --epochs "$EPOCHS"
uv run python train.py --model wu --epochs "$EPOCHS"
if [ "${SKIP_HOLDOUT:-0}" != "1" ]; then
  uv run python train.py --model centre --tag centre_holdout_ld1 --epochs "$EPOCHS" --holdout-ld1
fi
