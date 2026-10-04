#!/usr/bin/env bash
# purpose:     round-2 arm B chain in the design's frozen stage order: pool splits + frame cache + gamma_site + lesion
#              templates (CPU) -> hybrid bank (CPU) -> realism audit -> train B3a seeds 0, 1, 2 -> M-SYNTH inference ->
#              in-silico scoring and guard (written before any real-test number) -> pool fits (AdaBN, Tent, EM / 4c) ->
#              stress rows -> real inference -> real scoring (frozen Phase-0 code path, Holm over C1, C3, C4)
# expectation: every step writes its canonical output under experiments/mammography-lesion-classification-r2B; set -e stops
#              the chain at the first failure (including the reproduction checks against Phase C / Phase 0), so no later
#              number rests on a missing or non-reproducing input; training resumes from checkpoints/b3a_s<seed>/last.pt
# created:     2026-10-04
# usage: scripts/r2b/run_b.sh [stage ...]   stages: prep bank audit train infer_ms msynth pool stress infer_real real
set -euo pipefail
cd "$(dirname "$0")/../.."
STAGES=${*:-"prep bank audit train infer_ms msynth pool stress infer_real real"}
for s in $STAGES; do
  echo "=== stage $s $(date -Is)"
  case $s in
    prep)       uv run python scripts/r2b/b_prep.py ;;
    bank)       uv run python scripts/r2b/b_bank.py ;;
    audit)      uv run python scripts/r2b/b_audit.py ;;
    train)      for k in 0 1 2; do uv run python scripts/r2b/b_train.py --seed $k; done ;;
    infer_ms)   uv run python scripts/r2b/b_infer.py --stages msynth ;;
    msynth)     uv run python scripts/r2b/b_msynth_eval.py ;;
    pool)       uv run python scripts/r2b/b_pool.py --stages adabn tent em4c ;;
    stress)     uv run python scripts/r2b/b_infer.py --stages stress && uv run python scripts/r2b/b_msynth_eval.py --stress ;;
    infer_real) uv run python scripts/r2b/b_infer.py --stages tcbis tcmmd ;;
    real)       uv run python scripts/r2b/b_real_eval.py ;;
    *) echo "unknown stage $s"; exit 2 ;;
  esac
done
echo "=== done $(date -Is)"
