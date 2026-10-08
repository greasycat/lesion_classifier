# Round 2, extras (r2X): Phase 2 freeze ladder and Phase 3b labeled real carve-out (CBIS Mass-Train)

Purpose: run the two round-2 plan phases that arms A and B did not cover.
- **Phase 2:** does a real-pretrained trunk (NYU GMIC local net) with frozen or low-LR early layers transfer better to
  real mammograms than A2's all-layer fine-tuning?
- **Phase 3b:** what does a user-approved labeled real carve-out buy? It has two parts: per-site affine recalibration
  (4c), and fine-tuning with real masks.

Expectation: pre-registered below. It was written on 2026-10-04, after the code smoke tests and before any r2X network was
trained or scored.
Created: 2026-10-04. Plan: `research/mammography-lesion-classification/round-2/plan.md` (Phase 2, Phase 3b, Phase 4c;
"User decisions (2026-10-03)" table). Frozen real-data protocol: Phase 0
(`experiments/mammography-lesion-classification-r2-phase0/protocol.toml` v1, `scripts/r2/p0_eval.py`).

**Status (2026-10-04): run and scored.**
- **Phase 2 is refuted.** The declared F\* (F3, layer-wise LR decay) is *below* A2 on T-CBIS CC PxAP:
  -0.033 [-0.067, -0.001], Holm p = 0.047 (C1). F1 is no better than A2, and F2 is worse. Following the plan, the NYU
  early layers are not the bottleneck. F3 does beat A2 on MLO and all views, as arm A's DR nets did.
- **Real-mask fine-tuning (RM, 3b-2) gives the largest real gain of round 2.** CC PxAP is 0.371 vs 0.270:
  +0.100 [0.058, 0.144], Holm p = 0.003 (C2, P2 holds). The gain is above the 0.074 seed bar. CPM goes from 0.480 to
  0.680, MLO PxAP from 0.107 to 0.363, and T-CMMD AUROC from 0.414 to 0.582.
  - **RM fails the in-silico guard** (W NLL 1.133x A2; the limit is 1.10x), so it cannot be a deliverable under the
    pre-registered rule.
  - RM is **not synthetic-only**: it trains on CBIS Mass-Train masks from the same dataset and digitizer as the test.
- **4c on RM is refuted (C3).** It *raises* RM's Bx NLL from 0.443 to 0.495 (+11.7%; Holm p = 0.003), although it moves
  the median area ratio into range (2.22 to 1.31). On A2 and F3, 4c cuts Bx NLL by 36-39%.
- C4 (T-CDD presence) is not run: the images are still absent.
- Every number below comes from `train_history_*.json`, `results_msynth.json`, `selection.json` or `results_real.json`.

## Base model and fixed decisions
- **Base = A2 = A2_L5**, the Phase-C map. The workflow task says "start from A2". F0 of the freeze ladder *is* A2: the
  same recipe, trained on all layers.
  - Phase C reported that A2_L5 fails the in-silico guard vs A1 on test_p10 PxAP (-0.039). This is flagged as in arms A
    and B. A1_L5 is reported next to every result.
- **Backbone:** the NYU/GMIC trunk only. No foundation backbone is used (user decision).
- **Endpoints:** T-CBIS CC PxAP and T-CDD CC presence AUROC are co-primary (user decision). The T-CDD images are still
  absent (the TCIA Faspex server is down), so every T-CDD contrast is reported as **not run**.
- **INbreast was not obtained** (by request only; nothing was requested or downloaded). Per the plan's fallback, 3b
  therefore uses a **patient-disjoint labeled CBIS Mass-Train slice**: arm B's P-CBIS split (`r2B/splits.json`, seed 0,
  patients disjoint from Mass-Test, asserted again here).
  - **bg** patients (415 patients; 694 images have complete masks) are the 3b-2 real-mask training set.
  - **hval** patients (69 patients; 118 complete images) select among variants (3b-1, "selection") and select RM
    checkpoints.
  - **cal4c** patients (207 patients; 351 complete images) fit the 4c per-site affine.
- **Real labels this arm touches** (approved by the user on 2026-10-03), all outside the test sets: CBIS Mass-Train
  masks. They are used to select variants (hval), to fit 4c (cal4c), and as **training targets for RM** (bg).
  - **F1-F3 never see a real label in training, so they are synthetic-only.** Their hval selection does use real labels.
  - **RM and every 4c map are not synthetic-only.**
- Round-1, Phase-0, Phase-C, arm-A and arm-B directories are only read. Real test sets are never fitted on.

## Variants
- **F0 = A2** (Phase C): all layers trained. This is the reference.
- **F1:** conv1, bn1 and layer1 are frozen at the NYU GMIC values, *including their BN running statistics*.
- **F2:** conv1 through layer2 are frozen in the same way.
- **F3:** nothing is frozen. The learning rate decays 0.3x per stage, top-down: head x1, layer4 x0.3, layer3 x0.09,
  layer2 x0.027, layer1 x0.0081, stem x0.00243.
- In every F net, only the trainable set differs from A2. The following are unchanged from A2: GMIC init, the sampler
  plans (seed 1000 + epoch), a head-only epoch 0, 3e-5 cosine for 15 epochs, AdamW, batch 64, AMP, jitter, and
  selection on A2's 4,096 train_val crops. Each F net is a single seed.
- **F\*** (the declared Phase-2 deliverable) is chosen **without the test set**. It is the F net with the highest PxAP
  on the P-CBIS hval slice, among those that pass the in-silico guard vs A2. The hval PxAP uses the L5 map, all views,
  pooled over breast pixels. If no F net passes the guard, the hval-best net is still tested, but it is flagged and
  cannot win.
- **RM** (3b-2, real-mask fine-tune). The base is F\* if F\* beat A2 on hval PxAP and passed the guard; otherwise the
  base is A2. Training:
  - Each step mixes M-SYNTH and real crops 50:50: 32 M-SYNTH crops from the same sampler, and 32 P-CBIS bg crops whose
    centre pixel is labelled by the Mass-Train mask. Both halves are 1:1 class-conditionally uniform, so the analytic
    prior shift stays valid.
  - Only the head and layer4 are trained. conv1 through layer3, and their BN statistics, stay frozen.
  - AdamW, lr 1e-5 cosine, 4 epochs x 1,050 steps.
  - The checkpoint with the lowest mean NLL over A2's train_val crops and 4,096 fixed hval real crops is kept.
- **Calibration:**
  - L5 is each net's own a2_cal full-view isotonic, shifted to prevalence 1. This is the Phase-C real rule.
  - 4c is arm B's rule: logit' = a·logit(p_L5) + b, fit by W NLL on the breast pixels of the cal4c images. It is
    applied to A2, F\* and RM.

## Pre-registration (frozen before any r2X result)
**Primary Holm family** (T-CBIS CC, alpha 0.05; paired patient bootstrap, 2,000 replicates, seed 0, `p0_eval.paired`)
- **C1** (Phase 2): F\* L5 vs A2 L5, PxAP.
- **C2** (3b-2): RM L5 vs A2 L5, PxAP.
- **C3** (4c): RM 4c vs RM L5, Bx NLL.
- **C4** (co-primary, blocked): RM vs A2 on T-CDD CC presence AUROC (DeLong). It is not run while the images are
  absent, and Holm then runs over C1-C3.

**Predictions**
- **P1 (C1):** F\* PxAP > A2 (CI above 0, Holm p < 0.05) and F\* passes the in-silico guard. This is the plan's Phase-2
  prediction, stated for one pre-declared variant rather than "the best of F1-F3 on test".
  - **R1:** the CI covers 0 or lies below it. Following the plan, "the backbone is not the bottleneck".
- **P2 (C2):** RM PxAP exceeds A2 by at least +0.05 (Holm p < 0.05). RM learns from same-dataset, same-digitizer
  labels, so this is expected to be the largest real gain of round 2. That is also why it says nothing about
  synthetic-to-real transfer.
  - **R2:** the CI covers 0, or the gain is under +0.05.
- **P3 (C3):** 4c lowers RM's Bx NLL by at least 30% and moves the median area ratio into [0.5, 2]. PxAP is unchanged,
  because the map is monotone.
  - This prediction is informed: arm B had already reported 4c on A2 at -36% (0.891 to 0.574).
  - **R3:** under 30%, or the area ratio stays outside [0.5, 2].
- **Guard** (in silico, test_p10, point estimates vs A2_L5): W NLL no more than 1.10x and PxAP no more than 0.02 lower.
  Expected: F1 and F3 pass; F2 may cost in-silico W NLL; RM passes, because half of every batch is M-SYNTH.
- **Seed rule:** every net is a single seed. A gain is called robust only if it exceeds 0.074, the s0-s1 PxAP spread of
  arm A's DR-phys recipe on T-CBIS CC, which is the only seed-spread estimate this round has. Below that, it is reported
  as single-seed.

**Secondary (not in Holm):**
- F1, F2 and F3 each vs A2 on CC, MLO and all views.
- Strata by radius, margin and density.
- T-CMMD mass vs calcification-only AUROC (DeLong vs A2). 4c is a CBIS-site fit, and the plan predicts that its gain
  does not carry to another site; that cannot be tested on CMMD, which has no masks.
- A2 4c, which should reproduce arm B's B0 4c: a 0.367, b -1.297, Bx NLL 0.574.
- Arm A's DR-phys s0 L5 is scored as a read-only map on identical images, to give a paired cross-arm contrast.
- An arm A / arm B / r2X side-by-side table, read from each arm's `results_real.json`.

## Files (canonical outputs; sidecars next to each)
- `train_history_{f1,f2,f3,rm}.json`; `checkpoints/` (git-ignored).
- `results_msynth.json`, `per_image_msynth.csv`, `iso_fits_r2x.json`: the in-silico guard and the L5 fits.
- `real_index_{bg,hval,cal4c}.csv`: P-CBIS images with complete Mass-Train masks and their framed lesion / background pixel counts (sampler weights).
- `selection.json`: hval PxAP of A2 / F1-F3, F\*, RM base, the 4c fits on cal4c, and the A2 4c reproduction of arm B.
- `infer_checks.json`, `preds/` (git-ignored).
- `results_real.json`, `per_image_tcbis.csv`, `per_image_tcmmd.csv`: real data, Holm and the side-by-side table.
- Code: `scripts/r2x/` (`xshared.py`, `x_train.py`, `x_infer.py`, `x_msynth_eval.py`, `x_pool.py`, `x_real_eval.py`,
  `run_x.sh`). Logs: `logs/mammography-lesion-classification-r2X_*.log`.

## Results

### Checks
- **The real scorer reproduces Phase 0, Phase C and arm B** (`results_real.json` `reproduction_tcbis_cc`).
  - A1_L5 on T-CBIS CC matches exactly: PxAP 0.2652, CPM 0.4918, Bx NLL 1.0138.
  - A2_L5 matches within 5.8e-7.
  - A2_4c equals arm B's B0_4c exactly (Bx NLL 0.5745). The cal4c fit is identical too: a 0.3671, b -1.2967
    (`selection.json`).
- **The in-silico scorer reproduces Phase C exactly** (relative difference 0.0). A2_L5 on test_p10 gives W NLL 0.003287
  and PxAP 0.645; A1_L5 gives 0.003141 and 0.684.
- **Inference.** The real breast masks show 0 mismatches vs Phase 0 on both sets. A2 re-inferred on 20 images per set
  matches r2C with a max abs difference of 0.0 (`infer_checks.json`).
- **Frozen stages are bit-identical** to their reference after training (max abs difference 0.0):
  - F1: 30 tensors, vs the NYU GMIC init.
  - F2: 60 tensors, vs the NYU GMIC init.
  - RM: 90 tensors (conv1 through layer3), vs the F3 checkpoint.
- **Data.** The P-CBIS slices with complete masks are bg 694 images / 393 patients, hval 118 / 64, and cal4c 351 / 197.
  Each is disjoint from Mass-Test (asserted).

### Training (`train_history_*.json`; selection on A2's 4,096 train_val crops)
| net | trainable params | best epoch | selection criterion | minutes |
|---|---|---|---|---|
| A2 (F0, Phase C) | 11.17 M | 4 | 0.0877 | 30.6 |
| F1 | 11.02 M | 1 | 0.0887 | 31.8 |
| F2 | 10.49 M | 1 | 0.1003 | 36.2 |
| F3 | 11.17 M (LLRD) | 7 | 0.1016 | 36.5 |
| RM (base F3) | 8.39 M | 3 | 0.1952 = mean(train_val 0.1247, real hval 0.2658) | 8.2 |

- F1 and F2 peak at epoch 1, after which their selection NLL rises (F1 ends at 0.223).
- RM's real-hval NLL falls from 1.591 (F3) to 0.266, so the real labels were learned.
- RM's M-SYNTH train_val NLL rises from 0.1016 to 0.1247 (+23%). That misses the x_train header's expectation of "within
  about 10%".

### In-silico guard vs A2_L5 (test_p10: 667 images / 67 lesion images / 172 phantoms; paired phantom bootstrap)
| map | W NLL | ratio to A2 [95% CI] | PxAP | PxAP - A2 [95% CI] | Bx NLL | median area ratio | guard |
|---|---|---|---|---|---|---|---|
| A2_L5 | 0.003287 | 1 | 0.645 | 0 | 0.264 | 0.716 | |
| A1_L5 (context) | 0.003141 | | 0.684 | | 0.256 | 0.718 | |
| F1_L5 | 0.003262 | 0.992 [0.907, 1.082] | 0.666 | +0.022 [-0.021, 0.069] | 0.265 | 0.741 | pass |
| F2_L5 | 0.003447 | 1.049 [0.931, 1.182] | 0.650 | +0.006 [-0.054, 0.066] | 0.286 | 0.686 | pass |
| F3_L5 | 0.003357 | 1.021 [0.917, 1.125] | 0.657 | +0.012 [-0.041, 0.065] | 0.270 | 0.821 | pass |
| RM_L5 | 0.003726 | **1.133** [0.985, 1.286] | 0.655 | +0.011 [-0.034, 0.060] | 0.320 | 0.706 | **fail (W NLL)** |

test_p50 (context), W NLL / PxAP: A2 0.01117 / 0.757, F1 0.01219 / 0.732, F2 0.01296 / 0.711, F3 0.01201 / 0.737,
RM 0.01345 / 0.697.

### Selection on the labeled hval slice (`selection.json`; 118 images / 64 patients; chance 0.011)
| net | hval PxAP, all views [95% CI] | hval PxAP, CC only | difference vs A2 [95% CI] |
|---|---|---|---|
| A2 | 0.146 [0.105, 0.205] | **0.287** | |
| F1 | 0.142 [0.096, 0.197] | 0.213 | [-0.048, 0.030] |
| F2 | 0.099 [0.063, 0.142] | 0.175 | [-0.096, -0.016] |
| F3 | **0.177** [0.127, 0.239] | 0.213 | [-0.004, 0.067] |
| RM (after declaration) | 0.387 [0.313, 0.467] | 0.433 | [0.183, 0.305] |

- **The declaration is F\* = F3** (all three F nets pass the guard). The **RM base is F3**, since F3 beat A2 on hval and
  passed the guard.
- The declared hval statistic pools all views. On hval CC alone, A2 ranks first. T-CBIS shows the same split (below):
  F3 beats A2 on MLO and loses on CC. A CC-only selection statistic would have kept A2. This is recorded as a lesson,
  not changed after the fact.
- 4c fits on cal4c (logit' = a logit + b):
  - A2: a 0.367, b -1.297.
  - F1: a 0.357, b -1.363.
  - F2: a 0.270, b -1.698.
  - F3: a 0.425, b -0.804.
  - RM: a 0.705, b -1.473 (binned W NLL 0.0486 to 0.0424).

### Real data, frozen Phase-0 protocol (T-CBIS CC primary: 163 images / 156 patients; chance 0.0130; approximate labels)
| map | PxAP [95% CI] | CPM | top-1 | Bx NLL [95% CI] | Bx mean p on lesion px (observed 0.185) | median area ratio |
|---|---|---|---|---|---|---|
| A1_L5 | 0.265 [0.206, 0.331] | 0.492 | 0.429 | 1.014 [0.871, 1.162] | 0.112 | 0.245 |
| A2_L5 (F0) | 0.270 [0.210, 0.341] | 0.480 | 0.417 | 0.891 [0.765, 1.023] | 0.167 | 0.483 |
| F1_L5 | 0.248 [0.194, 0.312] | 0.428 | 0.344 | 0.869 [0.750, 0.989] | 0.189 | 0.559 |
| F2_L5 | 0.192 [0.146, 0.249] | 0.339 | 0.350 | 1.085 [0.947, 1.222] | 0.171 | 0.484 |
| F3_L5 (F\*) | 0.237 [0.182, 0.305] | 0.475 | 0.417 | 0.936 [0.793, 1.079] | 0.139 | 0.396 |
| **RM_L5** | **0.371 [0.303, 0.443]** | **0.680** | **0.546** | 0.443 [0.362, 0.535] | 0.370 | 2.224 |
| A2_4c | 0.270 [0.210, 0.340] | 0.480 | 0.417 | 0.574 [0.510, 0.639] | 0.116 | 1.011 |
| F3_4c | 0.237 [0.182, 0.305] | 0.475 | 0.417 | 0.567 [0.496, 0.639] | 0.133 | 1.151 |
| RM_4c | 0.371 [0.303, 0.443] | 0.680 | 0.546 | 0.495 [0.409, 0.589] | 0.237 | 1.313 |
| arm A DR-phys s0 L5 (read only) | 0.306 [0.244, 0.374] | 0.482 | 0.436 | 0.931 | 0.169 | 0.335 |
| blob | 0.088 [0.062, 0.120] | 0.133 | 0.141 | | | |

**Pre-registered Holm family (T-CBIS CC; paired patient bootstrap, 2,000 replicates)**
| contrast | difference [95% CI] | p_boot | p_Holm | prediction | verdict |
|---|---|---|---|---|---|
| C1 F\* (F3) - A2, PxAP | -0.033 [-0.067, -0.001] | 0.047 | 0.047 | F\* > A2 | **P1 fails, R1**: significant in the *wrong* direction. "The backbone is not the bottleneck" (plan) |
| C2 RM - A2, PxAP | **+0.100 [0.058, 0.144]** | 0.001 | **0.003** | >= +0.05, Holm p < 0.05 | **P2 holds**; above the 0.074 seed bar; RM fails the in-silico guard |
| C3 RM 4c - RM L5, Bx NLL | +0.052 [0.038, 0.065] (0.443 to 0.495, +11.7%) | 0.001 | 0.003 | >= 30% lower, area ratio in [0.5, 2] | **P3 fails, R3**: Bx NLL rises; area ratio 2.22 to 1.31 (in range); PxAP unchanged |
| C4 RM - A2, T-CDD presence AUROC | | | | | not run (no images) |

**Secondary (not in Holm; paired patient bootstrap)**
- **Freeze ladder by view** (PxAP difference vs A2):

  | net | CC | MLO (185 images) | all views (348) |
  |---|---|---|---|
  | F1 | [-0.064, 0.015] | [-0.015, 0.026] | [-0.020, 0.028] |
  | F2 | [-0.131, -0.029] | [-0.057, -0.016] | [-0.073, -0.020] |
  | F3 | [-0.067, -0.001] | **[0.031, 0.093]** (0.167 vs 0.107) | **[0.012, 0.067]** |

  - Freezing more of the NYU trunk hurts more: F2 is the worst map on every view.
  - LLRD (F3) repeats arm A's pattern: it helps MLO and all views, but not CC.
  - CPM: F1 - A2 on CC is [-0.107, -0.001]; F3 - A2 is [0.072, 0.136] on MLO.
  - Every F net is below arm A's DR-phys s0 on CC (F3 - DR-phys [-0.106, -0.030]).
- **Strata (CC, PxAP).**
  - **<=7.5 mm (107 images).** F1 0.151 and F2 0.082, vs A2 0.248 (F1 [-0.145, -0.052]). RM 0.462, [0.151, 0.277].
  - **>10 mm (18 images).** A2 0.310, F3 0.248 ([-0.155, -0.003]), RM 0.267 ([-0.146, 0.019]). The blob floor is 0.382.
  - **Spiculated (41 images).** RM 0.521 vs A2 0.347, [0.096, 0.249].
  - **Other margins (122 images).** RM 0.313 vs 0.246, [0.019, 0.119].
  - **Density.** RM gains in density 2 ([0.061, 0.225]) and 3 ([0.023, 0.145]), but not in 4 (0.205 vs 0.192).
- **RM elsewhere.**
  - MLO 0.363 vs A2 0.107 ([0.208, 0.303]); all views 0.367 vs 0.160 ([0.168, 0.245]).
  - Vs its own base F3 on CC: [0.097, 0.174]. Vs arm A's DR-phys s0 on CC: [0.017, 0.116].
  - Bx NLL (L5) 0.443 vs A2 0.891 ([-0.527, -0.372]).
- **4c.**
  - On A2: Bx NLL 0.891 to 0.574 ([-0.388, -0.249]), area ratio 0.483 to 1.011.
  - On F3: 0.936 to 0.567 ([-0.444, -0.295]).
  - On RM it lowers test W NLL ([-0.008, -0.004]) but raises Bx NLL. 4c is fit by W NLL over all breast pixels, so it
    pulls RM's over-covering map down (mean p on lesion pixels 0.370 to 0.237) and pays for it inside the lesion box.
- **T-CMMD CC** (707 images: 576 mass / 131 calcification-only; top-N AUROC; DeLong vs A2 0.414):
  - F1 0.169, F2 0.220 and F3 0.261 are each lower than A2 (p < 1e-10).
  - **RM 0.582 [0.529, 0.634]** (+0.168, z = 5.8, p < 1e-8) is the first learned map above 0.5. The blob floor
    (0.638) is still higher.
  - Arm A's DR-phys is 0.364.

### Round-2 side by side (T-CBIS CC, identical images, patients and bootstrap weights; read from each arm's `results_real.json`, collected in `results_real.json` `side_by_side_tcbis_cc`)
| arm | map | real labels touched | PxAP [95% CI] | CPM | Bx NLL | area ratio | T-CMMD CC AUROC |
|---|---|---|---|---|---|---|---|
| base | A2_L5 | none | 0.270 [0.210, 0.341] | 0.480 | 0.891 | 0.483 | 0.414 |
| A | DR-reg L5 | none | 0.284 [0.224, 0.351] | 0.461 | 0.955 | 0.369 | 0.414 |
| A | **DR-phys s0 L5** (deliverable; C1 p_holm 0.045, not seed-robust) | none | 0.306 [0.244, 0.374] | 0.482 | 0.931 | 0.335 | 0.364 |
| A | DR-phys s1 L5 | none | 0.233 [0.179, 0.294] | 0.412 | 0.862 | 0.685 | 0.245 |
| A | DR-phys 4b | none | 0.307 [0.244, 0.374] | 0.485 | 0.910 | 0.380 | 0.364 |
| A | A2+H3 L5 | none | 0.276 [0.216, 0.346] | 0.486 | 0.882 | 0.489 | 0.456 |
| B | B1c-site L5 | none (unlabelled pool) | 0.151 [0.114, 0.196] | 0.389 | 0.433 | 6.05 | 0.531 |
| B | B3a L5 | Mass-Train masks (exclusion only) | 0.108 [0.080, 0.147] | 0.293 | 0.685 | 1.15 | 0.460 |
| B | **B\* L5** (deliverable; C1 -0.219) | Mass-Train masks (exclusion only) | 0.051 [0.039, 0.069] | 0.173 | 0.448 | 8.12 | 0.443 |
| B | B0_4c (= A2_4c) | Mass-Train masks (cal4c fit) | 0.270 [0.210, 0.340] | 0.480 | 0.574 | 1.01 | |
| X | F1 L5 | hval selection only | 0.248 [0.194, 0.312] | 0.428 | 0.869 | 0.559 | 0.169 |
| X | F2 L5 | hval selection only | 0.192 [0.146, 0.249] | 0.339 | 1.085 | 0.484 | 0.220 |
| X | **F3 L5 = F\*** (C1 -0.033) | hval selection only | 0.237 [0.182, 0.305] | 0.475 | 0.936 | 0.396 | 0.261 |
| X | **RM L5** (C2 +0.100; fails the guard) | Mass-Train masks as training targets | **0.371 [0.303, 0.443]** | **0.680** | 0.443 | 2.22 | **0.582** |
| X | RM 4c | + cal4c fit | 0.371 [0.303, 0.443] | 0.680 | 0.495 | 1.31 | |

### Reading (scope-honest)
1. **The real-pretrained early trunk is not what limits transfer.**
   - Freezing NYU layers (F1, F2) never helps CC, and F2 hurts everywhere.
   - Layer-wise LR decay (F3) helps MLO and all views but loses on CC.
   - The pre-declared contrast C1 is significant in the wrong direction. The plan's own reading applies.
2. **No synthetic-only round-2 variant reaches the gain that real labels give.**
   - Arm A's best synthetic-only map is +0.036 (single seed).
   - RM is +0.100 with labels from the same dataset and digitizer. It improves CC, MLO, small masses and both margin
     groups, and it is the only learned map above 0.5 on T-CMMD.
   - RM is not a sim-to-real result. It fails the in-silico guard (W NLL +13%) and touched real masks, so under the
     pre-registered rules it is not a deliverable.
3. **Per-site affine recalibration helps maps that under-cover and hurts one that over-covers (in Bx terms).**
   - 4c reproduces arm B on A2 (-36% Bx NLL) and does the same for F3.
   - On RM, whose L5 area ratio is already 2.2, the W-NLL fit raises Bx NLL by 12%. Pre-registered P3 fails.
4. **Single seed.** Every net is one seed. C2 exceeds the 0.074 seed bar; C1's -0.033 does not.
5. **Labels.** CBIS outlines are coarse, so the real labels are approximate. RM's training negatives include unannotated
   findings and pixels just outside coarse outlines. Nothing was fitted on T-CBIS or T-CMMD.

## Deviations (smallest possible, all listed)
1. **Smoke test before the declaration.** To check the real scorer end to end, `x_real_eval.py` was run once with F1
   standing in for F\* (`R2X_SMOKE_FSTAR`), after F1's inference and before F2/F3 had finished.
   - It printed T-CBIS numbers for A1, A2, F1, A2_4c and F1_4c to `logs/..._real_smoke.log`, and its outputs were
     deleted.
   - The F\* rule was mechanical (hval PxAP + guard, written above), and it was not changed afterwards.
2. **Probe-only overrides.** `x_train.py --probe` can take the RM base from `R2X_SMOKE_RMBASE`, before the declaration
   exists. That path was used only for a 30-step timing probe.
3. **Run order.** Each F net's inference ran while the next net trained. The arithmetic is identical; this only saves
   wall clock. `run_x.sh` gives the sequential equivalent.
4. **Seeding.** `torch.manual_seed(0)` was added (c_train.py had none). The F nets share A2's sampler plans but not its
   exact batch order.
5. **RM expectation missed.** The M-SYNTH train_val NLL rose 23%, not within about 10%. RM also fails the in-silico
   guard. Both are reported, and the contrast stays in Holm as pre-registered.

## Compute
- **Training:** F1 31.8 min, F2 36.2, F3 36.5, RM 8.2, for 112.7 min in total.
- **Inference:** about 8-10 min per net (F1 and F2 ran alongside the next training).
- **Scoring:** in-silico about 5 min x 3 runs; pool about 2 min x 3; real scoring about 20 min.
- **Smoke test:** the real-scorer smoke test took about 20 min.
- **GPU session:** 16:58 to 19:47, about 2.8 h, inside the about-3 GPU-h budget. The GPU was confirmed free of other
  training processes before starting. Only the desktop compositor and browser held it, under 1 GB.
