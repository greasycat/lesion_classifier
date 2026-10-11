#!/usr/bin/env bash
# purpose:     round-2 arm A chain in the design's frozen stage order: noise model (risk-1 check) -> S0 stress test +
#              calcification probe on A2 -> H3 gamma on P-pools + sanity -> train DR-reg, DR-phys s0, DR-phys s1 ->
#              M-SYNTH + perturbed-cal + real inference -> in-silico scoring (L5, 4b, guard vs A2) -> real scoring (frozen
#              Phase-0 code path, Holm over C1-C4)
# expectation: every step writes its canonical output under experiments/mammography-lesion-classification-r2A; set -e stops
#              the chain at the first failure (including the reproduction checks against Phase C / Phase 0), so no later
#              number rests on a missing or non-reproducing input; training resumes from checkpoints/<tag>/last.pt
# created:     2026-10-04
# usage: scripts/r2a/run_a.sh [stage ...]   stages: noise s0 h3 train infer msynth real (default: all)
set -euo pipefail
cd "$(dirname "$0")/../.."
STAGES=${*:-"noise s0 h3 train infer msynth real"}
for s in $STAGES; do
  echo "=== stage $s $(date -Is)"
  case $s in
    noise)  [ -f experiments/mammography-lesion-classification-r2A/noise_model.json ] || uv run python scripts/r2a/a_noise.py ;;
    s0)     uv run python scripts/r2a/a_s0.py ;;
    h3)     uv run python scripts/r2a/a_h3.py ;;
    train)  uv run python scripts/r2a/a_train.py --aug reg  --seed 0 --tag drreg_s0
            uv run python scripts/r2a/a_train.py --aug phys --seed 0 --tag drphys_s0
            uv run python scripts/r2a/a_train.py --aug phys --seed 1 --tag drphys_s1 ;;
    infer)  uv run python scripts/r2a/a_infer.py ;;
    msynth) uv run python scripts/r2a/a_msynth_eval.py ;;
    real)   uv run python scripts/r2a/a_real_eval.py ;;
    *) echo "unknown stage $s"; exit 2 ;;
  esac
done
echo "=== done $(date -Is)"
