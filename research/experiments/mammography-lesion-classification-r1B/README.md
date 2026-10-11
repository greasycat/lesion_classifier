# Round 1, arm B: GMIC retrained on M-SYNTH, then the smallest map calibration (B0 vs B1)

Design: `research/mammography-lesion-classification/round-1/designs/B.toml` (binding). Plan: `.../round-1/plan.md`.
Status: active (trained and scored). Validation and the claim audit are left to the orchestrator.

## Purpose / hypothesis
After retraining on M-SYNTH, a monotone recalibration of GMIC's saliency map (B0) looks calibrated at the dataset level
on test_p10 but fails image by image when p<0.1. B1 adds one calibrator input, GMIC's own image logit (+1 parameter).
The hypothesis says B1 cuts whole-breast pixel NLL by at least 10% (paired phantom bootstrap, p<0.01) and halves the
per-image area-ratio error.

## Method (what was run)
- **Stage 1 retrain** (`scripts/gmic_msynth/train.py`, chain `run_train.sh`): starts from NYU GMIC `sample_model_1.p`
  (top-1) with the architecture unchanged and every module trained. The loss is GMIC eq. 13 on the malignant channel
  (label = mass presence), and the benign channel gets weight 0. beta = 10^-4.5 and t = 0.02. Optimiser: Adam, lr 1e-5,
  batch 1, grad-accum 8, bf16 autocast. Input is native 0.085 mm: the image is rotated so the chest wall is on the left,
  background is set to 0, and the breast bounding box is placed in the 2944x1920 window, then standardised per image.
  Augmentation: vertical flip, a +-100 px window shift and ROI-patch rotation.
  The 50-iteration timing probe measured 0.029 s/image (3 min per epoch), so training ran for 10 epochs. The checkpoint
  with the lowest train_val fusion BCE was kept (40 phantoms held out from train):
  - main: epoch 4 (step 3000), train_val BCE 0.473, AUROC 0.864
  - ld1.0 hold-out: epoch 1 (step 450), train_val BCE 0.455, AUROC 0.883
- **Stage 2 image calibration**: temperature, temperature+bias and isotonic on the fusion logit, each fit on cal_pXX and
  scored on test_pXX. A prior-transfer check compares fitting on full cal plus a Saerens log-prior shift against fitting
  at the target prevalence.
- **Stage 3 map calibration** (`calib_eval.py`): the 46x30 saliency logit is upsampled bilinearly to the window and
  mapped back to the native grid, then clamped at s in [1e-7, 1-1e-7]. Four calibrators: B-raw, B0-aff (2 params),
  B0-iso and B1 (3 params). Each is fit by weighted pixel NLL on the breast pixels of the matching cal view, using all
  lesion pixels plus 1/64 of background pixels at weight 64. The breast mask is shared with arm A
  (`scripts/prep/msynth_breast_masks.py`: one dose-100 majority mask per phantom).
- **Metrics**: on W (whole breast) and Bx (lesion box dilated 8 mm). Bootstraps use 2,000 phantom-level replicates.
  `real_eval.py` scores real data (test only) with 2,000 patient-level bootstrap replicates and paired DeLong.
  `eval_end2end.py` runs Shen 2019 End2end on CPU in an isolated `uv run --no-project` environment.

## Results

### M-SYNTH image level (test_p10: 667 images, 67 lesions; calibrators fit on cal_p10)
Fusion AUROC 0.898 [0.850, 0.941], AUPRC 0.738.

| calibrator | NLL [95% CI] | Brier | ECE15 |
|---|---|---|---|
| uncalibrated (training prior 0.667) | 0.336 [0.297, 0.378] | 0.095 | 0.202 |
| temperature | 0.282 [0.206, 0.373] | 0.078 | 0.087 |
| temperature+bias | 0.190 [0.145, 0.242] | 0.052 | 0.049 |
| isotonic (8 steps; clipped to 1e-6) | 0.491 | 0.064 | 0.061 |
| full cal + prior shift (T) | 0.179 | 0.045 | 0.036 |
| full cal + prior shift (T+b) | 0.184 | 0.050 | 0.044 |

- T minus T+b: +0.092 NLL [0.047, 0.143], p=0.001.
- Prior shift (T+b) minus fit-at-target (T+b): -0.0056 [-0.0094, -0.0015], p=0.009. The analytic shift is slightly
  *better* than fitting at the target prevalence.

### M-SYNTH maps (test_p10, W = 681.7 M breast pixels, 875 k lesion pixels)

| | B-raw | B0-aff | B0-iso | B1 |
|---|---|---|---|---|
| NLL W | 0.1078 | 0.00635 | 0.00614 | 0.00597 |
| Brier W | 0.0207 | 0.00121 | 0.00118 | 0.00122 |
| NLL lesion px / background px | 0.70 / 0.107 | 3.99 / 0.0012 | 3.65 / 0.0015 | 3.46 / 0.0015 |
| aECE15 W (bootstrap SD) | 0.0407 | 0.00055 (0.00014) | 0.00033 (0.00012) | 0.00025 (0.00011) |
| NLL Bx | 3.95 | 0.549 | 0.508 | 0.501 |
| median abs(log area ratio) [IQR] | 2.39 | 1.97 [0.55, 2.85] | 1.00 [0.29, 2.01] | 1.20 [0.57, 2.23] |
| median area ratio | 10.9 | 0.14 | 0.46 | 0.30 |
| lesion-free false area, mm2 (mean lesion 94.4) | 234 | 4.4 | 5.3 | 5.7 |
| p<0.1 reliability bins inside bootstrap band | 0/20 | 2/20 | 7/8 (ties) | 15/20 |
| PxAP W | 0.120 | 0.120 | 0.112 | 0.137 |

Paired phantom bootstrap on test_p10. The better B0 by NLL is B0-iso.
- B1 vs B0-iso: NLL lower by 2.8% [-1.9, 8.1]%, p=0.28. Brier is 3.7% *worse* (p=0.011). The median abs(log area
  ratio) is 20% *worse*.
- B1 vs B0-aff: NLL lower by 6.1% [1.9, 9.9]%, p=0.004. The area error is cut by 39% [2, 50]%.

The same comparison in the other views (B1 vs the better B0):

| view | NLL reduction | p | area-error cut |
|---|---|---|---|
| p05 | 0.5% | 0.87 | -19% |
| p20 | 4.9% | 0.001 | 27% |
| p50 | 4.2% | 0.001 | -19% |
| full | 4.5% | 0.001 | -11% |

**Pre-registered predictions (test_p10)**
- **P1** fails narrowly if the noise floor is read as the bootstrap SD: B0-iso aECE 0.00033 is 2.7x its SD of 0.00012.
  The design does not define "noise floor" precisely.
- **P2**: the per-image area error holds (B0 median abs(log ratio) 1.0 to 2.0, above log 2). The lesion-free false
  area fails: 4.4 to 5.3 mm2 is 5 to 6% of the mean lesion area, under the 25% the prediction needed.
- **P3 fails, so R2 holds**: the gain is under 10%, not significant against B0-iso, and the area error is not halved.
  **The hypothesis is refuted.**
- **P4** holds in direction: B-raw is 17x worse in NLL. The mechanism is wrong, though: background pixels dominate
  B-raw's NLL, not lesion pixels.
- **P5** holds: T is worse than T+b, and the prior shift lands inside the fit-at-target CI (in fact slightly better).
- **P6, partly**:
  - The hardest stratum (5 mm, ld1.0, dense, 20% dose) has lesion p only 1.6x the B0-aff floor. B1 raises lesion p
    from 0.0053 to 0.011.
  - The FNR at 1 FP/image is 0.97 there, against 0.40 for the easiest stratum, but see Problems: the FNR is
    confounded by an offset in the saliency peak.
  - Hold-out (ld1.0 lesions; calibrators fit on full cal without ld1.0 lesions, which leaves ld1.06/1.10):

    | model | image AUROC (ld1.0 vs lesion-free) | B0-aff lesion p | floor | B1 lesion p | FNR at 1 FP |
    |---|---|---|---|---|---|
    | hold-out | 0.713 | 0.048 | 0.0020 | 0.078 | 0.65 |
    | main | 0.817 | 0.044 | 0.0016 | 0.087 | 0.68 |

### Real data (image level, CC, 2,000 patient-level bootstrap replicates)

| model | CBIS-DDSM Mass-Test CC (170 images / 162 patients) | CMMD mass CC (1149 / 1095) |
|---|---|---|
| retrained GMIC (main, native) | 0.513 [0.423, 0.604] | 0.600 [0.565, 0.635] |
| retrained, ld1.0 hold-out | 0.506 [0.414, 0.597] | 0.618 [0.584, 0.649] |
| GMIC zero-shot top-1 | 0.505 [0.415, 0.591] | 0.653 [0.620, 0.685] |
| GMIC zero-shot 5-ensemble | 0.522 [0.433, 0.611] | 0.662 [0.631, 0.693] |
| Shen 2019 End2end (DDSM ResNet50) | 0.696 [0.606, 0.777] | 0.516 [0.479, 0.550] |

Paired DeLong:

| comparison | set | difference | p |
|---|---|---|---|
| retrained vs zero-shot top-1 | CMMD | -0.052 | 0.003 |
| retrained vs zero-shot ensemble | CMMD | -0.062 | 0.0004 |
| retrained vs End2end | CMMD | +0.084 | 0.0003 |
| End2end vs retrained | CBIS | +0.183 | 0.004 |

- **P7** holds on CMMD.
- On CBIS, End2end separates from both GMICs. The Shen-test-patient restriction cannot be run: only 2 of the 170
  Mass-Test CC images belong to Shen's 188 test patients. This suggests End2end trained on most of these patients
  (leakage).
- The operating point fixed on M-SYNTH cal (raw fusion p >= 0.373) gives sens/spec 0.95/0.06 on CBIS and 0.93/0.09 on
  CMMD. Real images are scored almost all positive.

## Files
- `results/msynth_results_main.json`: all M-SYNTH numbers, fits, paired tests and the hold-out block.
- `results/real_results.json`: real-data results.
- Per-image tables: `results/image_level_predictions.csv`, `map_per_image_stats.csv`, `froc_candidates.csv`,
  `strata_full_test.csv`, `holdout_ld1_*_per_image_stats.csv`, `real_predictions_*.csv`.
- `results/reliability_lowp_*.png`.
- Predictions: `preds/{main,holdout_ld1,end2end}/`. Checkpoints: `checkpoints/`.
- Training history: `train_history_*.json`, `train_val_split_*.csv`, `timing_probe.json`.
- Logs: `logs/mammography-lesion-classification-r1B_*.log`.
- Every artifact has a `.meta.toml` sidecar, written before the run.
