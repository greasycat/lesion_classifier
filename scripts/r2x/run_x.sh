#!/usr/bin/env bash
# purpose:     round-2 extras (r2X) chain: Phase-2 freeze ladder F1/F2/F3 (A2 recipe) -> M-SYNTH + real + P-CBIS pool inference ->
#              in-silico guard and L5 fits -> hval selection of F* and the RM base + 4c fits on cal4c -> Phase-3b RM real-mask
#              fine-tune -> RM inference -> rescoring -> real scoring with the frozen Phase-0 protocol (Holm C1-C3, side by side)
# expectation: every step writes its canonical output under experiments/mammography-lesion-classification-r2X; set -e stops the
#              chain at the first failure (including the reproduction checks and the frozen-stage check), so no later number
#              rests on a missing or non-reproducing input; training resumes from checkpoints/<tag>/last.pt when rerun
# created:     2026-10-04
set -euo pipefail
cd "$(dirname "$0")/../.."
for v in F1 F2 F3; do uv run python scripts/r2x/x_train.py --variant $v; done
uv run python scripts/r2x/x_infer.py --nets F1 F2 F3 --stages msynth tcbis tcmmd
uv run python scripts/r2x/x_infer.py --nets A2 F1 F2 F3 --stages pool
uv run python scripts/r2x/x_msynth_eval.py
uv run python scripts/r2x/x_pool.py                      # declares F* and the RM base (selection.json), once
uv run python scripts/r2x/x_train.py --variant RM
uv run python scripts/r2x/x_infer.py --nets RM --stages msynth tcbis tcmmd pool
uv run python scripts/r2x/x_msynth_eval.py
uv run python scripts/r2x/x_pool.py                      # adds RM's hval PxAP and 4c fit; F* / RM base unchanged
uv run python scripts/r2x/x_real_eval.py
