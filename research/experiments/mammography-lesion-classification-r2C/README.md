# Round 2, Phase C: A2 = the A1 recipe with the round-1 carry-over fixes

Purpose: build the round-2 base map A2 from the plan's Phase C (C1 9 mm under-coverage, C2 model selection, C3 guessed
parameters), and score it with the round-1 M-SYNTH protocol and the frozen Phase-0 real-data protocol.
Expectation: pre-registered below, written before any A2 output existed.
Created: 2026-10-04. Plan: `research/mammography-lesion-classification/round-2/plan.md` (Phase C; binding).

**Status (2026-10-04): run and scored. The A2 gate FAILS.**
- By the pre-registered rule, A2 = A2_L5. C1a stayed out because the train_val rule rejected it.
- A2_L5 fails the in-silico guard on PxAP: on test_p10 it is 0.645 vs A1 0.684, a difference of -0.039 [-0.076, -0.009],
  against the -0.02 limit. Its W NLL passes (ratio 1.047).
- A2MS_L5 passes the guard (W NLL ratio 0.962, PxAP +0.003). It was not selected, and choosing it now would mean choosing
  after the test sets were seen. Which base Phases 1-4 use is the user's call (see "Decision needed").
- The Results section below gives every number. All of them come from `results_msynth.json`, `results_real.json` and
  `train_history_a2.json`.

## Pre-registration (written 2026-10-04 while A2 was training; no A2 map had been computed)
**Maps**
- A1_L5: round-1 centre net, isotonic fit on the round-1 cal views.
- A1MS_L5 (C1a): the A1 net run at input scales {1, 0.75, 0.5}. Fusion is the per-pixel max of the analytic-shifted
  probabilities, followed by an isotonic refit on the round-1 cal views.
- A2_L5 (C1b + C2): new net. The isotonic is fit on the A2 cal pool (cal + r9 cal).
- A2MS_L5: A2 with the same multi-scale fusion as C1a.
- The plan's "max of shifted logits" equals the max of shifted probabilities, because the sigmoid is monotone.

**C1a inclusion rule.** This choice is made on train_val only, never on test or unseen sets. C1a enters A2 (A2 :=
A2MS_L5) iff, on the 40-phantom train_val slice with the full-view calibrator:
- A2MS_L5 Bx NLL < A2_L5 Bx NLL, and
- A2MS_L5 W NLL <= 1.05 x A2_L5 W NLL.

Otherwise A2 := A2_L5.

**In-silico guard (plan).** On M-SYNTH test_p10, the A2 primary map must have:
- W NLL <= 1.10 x A1_L5 W NLL, and
- PxAP >= A1_L5 PxAP - 0.02.

Both are point estimates. Paired phantom-bootstrap CIs are reported as well.

**C1 predictions (plan).** Scored for A1MS_L5, A2_L5 and A2MS_L5:
- U1 = unseen r9 test-phantom set, all 240 images, cal_p50 calibrator. Its median area ratio moves from A1's 0.45 into
  [0.7, 1.4].
- U1 Bx NLL is at least 30% lower than A1's (paired phantom bootstrap p < 0.05).
- Test r5 and r7 Bx NLL (test_p50, by radius) are no more than 10% worse than A1's.

The hypothesis is that under-coverage comes from the trained size range, not from contrast. It is refuted for an arm if
the area ratio stays below 0.7 while Bx NLL does not fall. If C1a alone fixes U1, the problem is scale and not training
data.

**C2.** A2 selects its checkpoint by NLL on 4,096 fixed balanced crops from train_val. The epoch curve is reported. If the
best epoch is again early (1-3) and the curve rises afterwards, round 1's early-best was not an artefact of selecting on
cal.

**Real data.** No real-data win is predicted. A2 is the Phase-0 baseline that Phases 1-4 are compared with. The
expectation is that A2_L5 T-CBIS CC PxAP stays inside A1's CI [0.206, 0.331], with any movement concentrated in the
>10 mm stratum (r9 and multi-scale). A1_L5 must reproduce Phase 0 exactly, otherwise the scorer stops.

## Method (declared choices)
- **train_val**: the 40 train phantoms of arm B's 5% hold-out rule (`split_train_val`, seed 0, stratified by breast
  density x lesion presence). The script checks that the set equals `r1B/train_val_split_main.csv`. It holds every r5,
  r7 and r9 image of those phantoms: 330 images, 230 lesion-present.
- **A2 train**: `train.csv` + `r9_train.csv` (C1b: r9, ld 1.0/1.06/1.1, dose 100, fatty/scattered), deduplicated on
  `pixel_sha1` (the 210 r9 lesion-absent twins drop out), minus the train_val phantoms. That gives 6,598 images, 4,598
  of them lesion-present (r5 2,800 / r7 1,200 / r9 598).
  - The sampler is unchanged: positive centres are uniform over all lesion pixels. The r9 lesions therefore make up a
    larger share of positive centres than of lesion images.
- **A2 calibration pool**: `cal.csv` + `r9_cal.csv`, deduplicated: 990 images, 690 lesion-present.
  - The p05/p10/p20/p50 views were rebuilt with the round-1 rule (`prevalence_view`, seed 0). r9 lesion images in them:
    p10 4/33, p50 35/300.
  - Full-view prevalence is 690/990.
- **Declared prior**: f_pix = 0.01554, A1's value (r1A cal masks), used for every map. The Phase-0 protocol freezes it for
  real data. The isotonic step absorbs any r9 effect on the M-SYNTH prior.
- **Recipe**: training recipe, sampler, augmentation, schedule (15 epochs, head-only epoch 0) and fp16 AMP are the
  round-1 centre-net code, imported unchanged (`scripts/patch_msynth/train.py`).
- **Multi-scale**: the image is resized by s (INTER_AREA) and the breast mask by INTER_AREA >= 0.5. The image is then
  breast-standardised and run through the FCN. L4 at that scale is bilinearly upsampled to the native frame, and the
  per-pixel max is taken over the scales.

## Files (canonical outputs)
- Manifests: `manifests/msynth/a2_train.csv`, `a2_train_val.csv`, `a2_cal{,_p05,_p10,_p20,_p50}.csv`.
- Index: `index_masks_a2.csv`. Split counts: `splits_summary.json`.
- Training: `train_history_a2.json`. Checkpoints: `checkpoints/a2/` (git-ignored).
- Inference: `preds/` (git-ignored) and `infer_checks.json`.
- In silico: `results_msynth.json`, `per_image_msynth.csv`, `iso_full_fits.json`.
- Real: `results_real.json`, `per_image_tcbis.csv`, `per_image_tcmmd.csv`.
- Code: `scripts/r2c/` (`c_splits.py`, `c_train.py`, `c_infer.py`, `c_msynth_eval.py`, `c_real_eval.py`, `run_c.sh`).
- Logs: `logs/mammography-lesion-classification-r2C_*.log`.

## Results

### Checks
- **Inference reproduces the saved logits.** A1 at scale 1 matches the saved logits exactly (max abs difference 0.0):
  r1A `preds/main.npz` (2,700 images), `unseen.npz` (960), and Phase-0 `A_centre` (T-CBIS 361, T-CMMD 1,414).
- **Breast masks.** The real breast masks equal the Phase-0 masks (0 mismatches) (`infer_checks.json`).
- **M-SYNTH scorer reproduces round 1.** Its A1_L5 matches the saved round-1 values exactly on test_p10 (W NLL 0.003141,
  Bx NLL 0.2560, PxAP 0.6839). On U1 it matches to within 0.1% of the rounded values (area ratio 0.4524, Bx NLL 0.2871,
  U1_p50 W NLL 0.01764) (`results_msynth.json` `reproduction_A1_L5`).
- **Real scorer reproduces Phase 0.** Its A1_L5 on T-CBIS CC matches Phase 0 exactly: PxAP 0.2652, CPM 0.4918, Bx NLL
  1.0138, top-1 0.429 (`results_real.json` `reproduction_A1_L5_tcbis_cc`).

### C2: checkpoint selection on train_val (`train_history_a2.json`)
Selection NLL on the 4,096 train_val crops, by epoch 0-14:

| epochs | 0-4 | 5-9 | 10-14 |
|---|---|---|---|
| NLL | 0.237, 0.093, 0.096, 0.124, **0.088** | 0.137, 0.116, 0.198, 0.156, 0.165 | 0.230, 0.202, 0.194, 0.173, 0.178 |

- The best epoch is 4 (NLL 0.0877, accuracy 0.962). The curve rises afterwards and is noisy at epochs 1-4.
- The early-best pattern of round 1 (epoch 2 on cal_p50 crops) persists with a selection set disjoint from cal. Round 1's
  early best was therefore not an artefact of selecting on cal.
- C2 and C1b were changed together, so their separate effects on A2 are not identified (no ablation was run).

### C1a inclusion rule (pre-registered; train_val, full-view calibrator)
| map | Bx NLL | W NLL |
|---|---|---|
| A2_L5 | 0.161 | 0.01398 |
| A2MS_L5 | 0.173 | 0.01430 |

A2MS has the higher Bx NLL, so **C1a was not included** and A2 = A2_L5.

### In-silico guard vs A1 (test_p10, 667 images / 67 lesion images; paired phantom bootstrap, 2,000 replicates)
| map | W NLL | ratio to A1 [95% CI] | PxAP [95% CI] | PxAP − A1 [95% CI] | Bx NLL | guard |
|---|---|---|---|---|---|---|
| A1_L5 | 0.003141 | 1 | 0.684 [0.577, 0.777] | 0 | 0.256 | (base) |
| **A2_L5 (A2)** | 0.003287 | 1.047 [0.986, 1.114] | 0.645 [0.530, 0.746] | **−0.039 [−0.076, −0.009]**, p = 0.013 | 0.264 | **FAIL (PxAP)** |
| A2MS_L5 | 0.003022 | 0.962 [0.883, 1.034] | 0.687 [0.575, 0.779] | +0.003 [−0.028, 0.035] | 0.261 | pass |
| A1MS_L5 | 0.003131 | 0.996 | 0.678 | −0.006 [−0.028, 0.015] | 0.264 | (not a candidate) |

Context, which does not change the verdict:
- On test_p50 (1,200 images / 600 lesion images), A2_L5 vs A1 PxAP is 0.757 vs 0.764, a difference of
  [−0.020, 0.007] (p = 0.33). W NLL is 0.01117 vs 0.01100.
- The test_p10 PxAP drop is therefore measured on 67 lesion images and is not seen at p50.
- Image AUROC (top-N) drops for A2: 0.905 vs 0.916 at p10 and 0.895 vs 0.912 at p50 (point values, no CI).

### C1 predictions (U1 = 240 r9 test-phantom images / 180 lesion images, cal_p50 calibrator)
| map | U1 median area ratio (A1 0.452) | U1 Bx NLL (A1 0.287) | ratio to A1 [95% CI] | test_p50 Bx NLL ratio to A1, r5 / r7 | C1 |
|---|---|---|---|---|---|
| A1MS_L5 (C1a) | 1.250 | 0.142 | 0.495 [0.450, 0.546] | 1.022 / **1.151** | fails (r7 > 1.10) |
| A2_L5 (C1b + C2) | 0.816 | 0.119 | 0.414 [0.389, 0.439] | 0.972 / 1.083 | **holds** |
| A2MS_L5 | 1.237 | 0.126 | 0.440 [0.405, 0.481] | 1.026 / **1.137** | fails (r7 > 1.10) |

All U1 Bx NLL reductions have p_boot = 0.001 (the bootstrap floor).
- **What U1 is for each net.** For A2, U1 is no longer an unseen *condition*: r9 was trained on, using other phantoms. It
  is a held-out-phantom test of a trained condition. For A1MS it is still an unseen condition.
- **Size, not contrast.** The under-coverage is fixed both by training on r9 (A2_L5, area ratio 0.82) and by
  multi-scale inference with no new data (A1MS_L5, 1.25). This supports "size range, not contrast" as the cause.
- **What multi-scale costs.** It overshoots on U1 (area ratio about 1.24-1.25) and raises r7 Bx NLL by 14-15% on
  test_p50. A2MS vs A2 on test_p50 Bx NLL: diff [0.006, 0.014], p = 0.001.
- **U2** (ld1.1 low dose, p10) is better for A2_L5 than A1: Bx NLL 0.197 vs 0.257 (diff [−0.102, −0.023], p = 0.004).
  W NLL is 0.00278 vs 0.00325 (p = 0.064).

### Real data, frozen Phase-0 protocol (T-CBIS CC primary: 163 images / 156 patients / 170 lesions; approximate labels)
| map | PxAP [95% CI] (chance 0.0130) | CPM [95% CI] | top-1 | Bx NLL [95% CI] | median area ratio | Bx mean p vs observed |
|---|---|---|---|---|---|---|
| A1_L5 (Phase 0) | 0.265 [0.206, 0.331] | 0.492 [0.425, 0.566] | 0.429 | 1.014 [0.871, 1.162] | 0.245 | 0.026 vs 0.185 |
| **A2_L5** | 0.270 [0.210, 0.341] | 0.480 [0.411, 0.555] | 0.417 | 0.891 [0.765, 1.023] | 0.483 | 0.040 vs 0.185 |
| A2_L4 | 0.269 [0.209, 0.339] | 0.476 | 0.423 | 1.053 | 0.207 | 0.023 |
| A2MS_L5 | 0.370 [0.293, 0.450] | 0.533 [0.461, 0.602] | 0.472 | 0.744 [0.637, 0.857] | 0.557 | 0.060 |
| A1MS_L5 | 0.360 [0.283, 0.441] | 0.514 [0.447, 0.588] | 0.454 | 0.848 [0.725, 0.966] | 0.350 | 0.043 |
| blob | 0.088 [0.062, 0.120] | 0.133 | 0.141 | | | |

Paired patient bootstrap, CC:

| contrast | PxAP diff [95% CI], p | other metrics |
|---|---|---|
| A2_L5 − A1_L5 | [−0.019, 0.032], p = 0.66 | CPM [−0.053, 0.024], p = 0.54; Bx NLL [−0.175, −0.076], p = 0.001 |
| A2MS_L5 − A1_L5 | [0.046, 0.159], p = 0.001 | Bx NLL [−0.355, −0.189], p = 0.001 |
| A1MS_L5 − A1_L5 | [0.048, 0.144], p = 0.001 | |
| A2_L5 − blob | [0.115, 0.252], p = 0.001 | |

- **The pre-registered expectation holds for A2_L5.** Its CC PxAP stays inside A1's CI, and its real lesion-pixel
  calibration improves: Bx NLL is lower and the area ratio goes from 0.245 to 0.483. It still under-predicts lesion
  pixels by about 4.6x inside Bx, and 0 of 9 low-p reliability bins fall inside the band.
- **Strata, CC PxAP** (A1_L5 / A2_L5 / A2MS_L5 / A1MS_L5):
  - <=7.5 mm (107 images): 0.244 / 0.248 / 0.210 / 0.226.
  - 7.5-10 mm (35 images): 0.399 / 0.376 / 0.437 / 0.441.
  - **>10 mm (18 images): 0.282 / 0.310 / 0.551 / 0.502.** A2_L5 − A1 there is [−0.026, 0.095]. A2MS − A1 is
    [0.164, 0.364] and A1MS − A1 is [0.105, 0.339], both p = 0.001. The blob floor is 0.382.
  - So r9 training alone does not move the large real masses; multi-scale inference does, as the plan anticipated ("if
    C1a fixes U1 alone ... matters for large real masses").
  - Spiculated (41) / other (122): 0.371 / 0.229 for A1, 0.347 / 0.246 for A2_L5, 0.466 / 0.334 for A2MS.
  - Density 3-4: A2MS 0.269 / 0.303 vs A1 0.180 / 0.161.
- **MLO and all views (secondary) go the other way.**
  - MLO PxAP (185 images): A1_L5 0.172, A2_L5 0.107, A2MS_L5 0.088, A1MS_L5 0.208.
  - All views: A2_L5 − A1 is [−0.077, −0.031] (p = 0.001), and CPM is [−0.115, −0.072].
  - A2's CC result does not carry to MLO. M-SYNTH is CC-only, and MLO images include the pectoral muscle; the mechanism
    is not tested here.
- **T-CMMD CC** (707 images, mass vs calcification-only, a preference rather than presence): top-N AUROC is 0.288
  [0.243, 0.336] for A1_L5, 0.414 [0.365, 0.464] for A2_L5 and 0.435 [0.388, 0.483] for A2MS_L5. DeLong A2_L5 vs A1:
  p = 2e-13. A2 still ranks calcification-only breasts above mass breasts, but less strongly. The blob floor is 0.638.
- **T-CDD (co-primary presence) is not run.** The CDD-CESM low-energy JPEGs are still absent.

These real-data contrasts are descriptive comparisons on the frozen test sets. None of them was used to choose a
variant, and none of them may be.

## C3: parameters that had to be guessed (documented, no new run)
| parameter | value used | status |
|---|---|---|
| GMIC beta (arm B, round 1) | 10^-4.5 | Not published for model 1. The GMIC paper (`01b1d59f506f`, Hyperparameter Tuning) searched 10^[-5.5,-3.5] and t in {1, 3, 5, 10, 20}% (plan C3; this step did not re-read the paper). B is not retrained in round 2 (user decision: B is a reference only), so this stays a documented assumption and no beta sweep was run |
| Round-1 "Wu window rule" (window positive iff it contains any lesion pixel) | as used by the round-1 L0-L3 Wu net | Not in the Wu 2019 main text (`fa1923861569`); it may be in the supplement or tech report, which the library does not hold. **Renamed "window-any-pixel" from round 2 on.** It feeds only the L2/L3 references, and nothing in Phase C uses it |
| GMIC/NYU local-net pixel spacing | none (A1/A2 trunk initialisation) | Not stated. GMIC resizes inputs to 2944x1920, so its local net has no fixed mm scale. **Limitation:** the NYU-pretrained trunk sees M-SYNTH at 0.085 mm and real images on the 0.085 mm frame, with no guarantee that this matches its pretraining scale. The multi-scale results above (large real masses gain at scales 0.75/0.5) are consistent with scale mattering, but they do not test the pretraining scale |
| CBIS pixel spacing | DDSM `.ics` digitizer spacing | Fixed in Phase 0 (0.042 / 0.0435 / 0.050 mm). The 0.05 mm legacy value is a sensitivity |
| A2 prior f_pix | 0.01554 (A1's) | Declared, not refit on the r9-augmented cal pool. The isotonic step absorbs the difference in silico; the real-data protocol freezes f_pix |

## Decision needed (for the user / orchestrator)
- The pre-registered A2 (A2_L5) **fails** the plan's gate: "A2 must pass the in-silico guard against A1". It fails on
  test_p10 PxAP (−0.039; the limit is −0.02).
- Options, none of which this step chose:
  1. Phases 1-4 run on **A1**, labelled "base = A1" (design B's risk 1 fallback).
  2. Accept **A2MS_L5**. It passes the guard and gives the best CC real numbers, but it fails the r7 part of C1 (Bx NLL
     +14%) and is worse on MLO. It was rejected by the pre-registered train_val rule, so adopting it now is a post-hoc
     choice that has to be declared as one.
  3. Rerun A2 with C1b and C2 separated, to see which change costs test_p10 PxAP.
- The co-primary T-CDD endpoint is still blocked.

## Compute
- Training: 30.6 min (15 epochs).
- Inference: about 10 min wall clock (M-SYNTH 4,110 images x 2 nets x 3 scales; T-CBIS 1 min; T-CMMD 1.6 min).
- Scoring: M-SYNTH 4.4 min; real about 19 min wall clock, mostly CPU.
- Total wall clock on the GPU about 1.1 h, against the plan's 0.8 GPU-h.
