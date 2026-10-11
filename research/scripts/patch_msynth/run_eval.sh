#!/usr/bin/env bash
# purpose:     arm A post-training chain: inference (main nets on M-SYNTH cal+test and the real CC sets;
#              hold-out net on M-SYNTH), FCN-vs-crop diagnostic, M-SYNTH ladder evaluation, real-data evaluation
# expectation: every step writes its canonical output under experiments/mammography-lesion-classification-r1A;
#              a failing step stops the chain (set -e) so no later number rests on a missing input
# created:     2026-10-03
set -euo pipefail
cd "$(dirname "$0")"
uv run python infer.py --tag main --sets msynth cbis_ddsm cmmd
if [ -f ../../experiments/mammography-lesion-classification-r1A/checkpoints/centre_holdout_ld1/best.pt ]; then
  uv run python infer.py --tag holdout_ld1 --sets msynth
fi
uv run python diag_fcn_crop.py
uv run python calib_eval.py --tag main
uv run python real_eval.py
