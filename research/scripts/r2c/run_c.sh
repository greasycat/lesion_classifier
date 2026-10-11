#!/usr/bin/env bash
# purpose:     round-2 Phase C chain: A2 manifests -> A2 training (C1b + C2) -> multi-scale inference of A1 and A2 on
#              M-SYNTH and the real test sets -> in-silico scoring (round-1 protocol, guard, C1 predictions, C1a rule) ->
#              real scoring (frozen Phase-0 protocol)
# expectation: every step writes its canonical output under experiments/mammography-lesion-classification-r2C; set -e
#              stops the chain at the first failure (including the reproduction checks), so no later number rests on a
#              missing or non-reproducing input; training resumes from checkpoints/a2/last.pt when rerun
# created:     2026-10-04
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f manifests/msynth/a2_train.csv ] || uv run python scripts/r2c/c_splits.py
uv run python scripts/r2c/c_train.py --tag a2
uv run python scripts/r2c/c_infer.py --sets msynth tcbis tcmmd
uv run python scripts/r2c/c_msynth_eval.py
uv run python scripts/r2c/c_real_eval.py
