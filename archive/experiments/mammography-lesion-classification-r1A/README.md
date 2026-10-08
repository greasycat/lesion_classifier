# Round 1, arm A: prior-corrected patch lesion maps (Wu-label vs centre-pixel nets, ladder L0-L5)

Design: `research/mammography-lesion-classification/round-1/designs/A.toml` (binding). Plan: `.../round-1/plan.md`.
Status: active (trained and scored). Validation and the claim audit are left to the orchestrator.

## Purpose / hypothesis
Low-tail miscalibration of a patch lesion map has two parts: (i) a constant label-shift log-odds offset that comes from
balanced training, and (ii) area inflation from a mismatch between window labels and pixel labels. The hypothesis says
a centre-pixel patch net with these three properties is calibrated on M-SYNTH test (p<=0.2) with no fitted calibrator
(L4):
- trained with class-conditionally uniform sampling;
- shifted by the analytic log-prior to the declared pixel prevalence;
- stitched bilinearly.

The Wu-label map is not calibrated, and both patch maps beat calibrated GMIC (arm B) on pixel NLL and Brier.

## Method (what was run)
- **Nets** (`scripts/patch_msynth/train.py`, chain `run_train.sh`): the trunk is the GMIC local-network ResNet-18
  (`sample_model_1.p` dn_resnet, all 120 tensors loaded, conv1 summed over its 3 identical input channels). The head is
  a 1x1 conv. Input is native 0.085 mm, 256 px crops. The image is standardised over its breast pixels, and non-breast
  pixels are set to raw 0.
  - Wu net: a window is positive iff it contains a lesion pixel. It outputs a GAP logit.
  - Centre net: the target pixel sits at (144,144), so it is the centre of output cell (4,4). The loss is read at that
    cell.
  - Sampling is 1:1 and class-conditionally uniform. Optimiser: AdamW. The first epoch trains the head only at lr 1e-4,
    then all layers train at 3e-5 with a cosine schedule. fp16, batch 64, 67,200 crops/epoch, 15 epochs.
  - The checkpoint is chosen by NLL on 4,096 fixed balanced cal_p50 crops. The best epoch was 2 for both main nets
    (centre 0.121, Wu 0.265) and 6 for the ld1.0 hold-out (0.042). Later epochs overfit in confidence.
- **Inference** (`infer.py`):
  - Centre net: fully convolutional, 47x94 cells, bilinear upsampling of the cell probabilities.
  - Wu net: 12x24 lattice of 256 windows at stride 128. Population = windows that contain any breast pixel.
- **Ladder and metrics** (`calib_eval.py`):
  - The ladder runs L0-L5, plus L3b, L4em and the p05 direct-fit comparators (`*_d`).
  - Every fit (isotonic on a 4,096-bin logit histogram, BCTS, EM) uses cal views only.
  - Declared priors come from cal masks: f_pix = 0.01554 and f_win = 0.1075. So pi_t_pix(p) = p*f_pix, which is 0.00155
    at p = 0.10.
  - Pixel sets: W = breast; Bx = lesion box dilated 8 mm, intersected with the breast; Edge = 0-2 mm band; All = whole
    image (p10 and full only).
  - Bootstraps use 2,000 phantom-level replicates.
- **Real data** (`real_eval.py`): the image score is the mean of the top-N map pixels, N = 10,871 (a 5 mm disc). It is
  scored at the 'full' declared prevalence, with isotonic maps fit on full M-SYNTH cal. Bootstraps use 2,000
  patient-level replicates, plus paired DeLong. Real data is scored only, never fitted.

## Results (M-SYNTH test, W = all breast pixels; calibrators fit on the matching cal view)

| test view | L0 | L1 | L2 | L3 | L3b | **L4 (0 fit)** | L4em | **L5** | B best (B1) |
|---|---|---|---|---|---|---|---|---|---|
| p05 W NLL | 0.388 | 0.0107 | 0.0114 | 0.00317 | 0.0106 | 0.00222 | 0.00194 | 0.00187 | 0.00353 |
| p10 W NLL | 0.397 | 0.0222 | 0.0243 | 0.00547 | 0.0230 | 0.00354 | 0.00309 | 0.00314 | 0.00597 |
| p20 W NLL | 0.415 | 0.0445 | 0.0495 | 0.0101 | 0.0465 | 0.00595 | 0.00518 | 0.00515 | 0.01128 |
| p10 Bx NLL | 2.10 | 0.704 | 0.918 | 0.476 | 1.015 | 0.333 | 0.258 | 0.256 | 0.501 |
| p10 median area ratio | 28.6 | 5.38 | 5.39 | 0.64 | 5.42 | 0.31 | 0.54 | 0.72 | (B: 0.30) |
| p10 PxAP (W) | 0.243 | 0.224 | 0.221 | 0.189 | 0.228 | 0.689 | 0.698 | 0.684 | 0.137 |

All numbers, including CIs, Brier, ACE, per-image reliability, lesion-free stats, FROC and image AUROC, are in
`results/msynth_results.json`.

**Pre-registered predictions**
- **P1** (offset is a prior shift):
  - Centre-net cells: the BCTS bias regressed on the analytic logit(pi_t) over cal_p50/p20/p10 has slope 0.98 (95%
    CI 0.73-1.43). The intercept is +1.25 (CI 0.08-3.30). T drifts 5.6% (0.91-0.96).
  - Wu windows: slope 1.23 (CI 0.97-1.60), intercept 0.55, T drift 12%.
  - EM recovers the cell prevalence within a factor 1.5 at p50, p20, p10 and full: em/true = 1.00, 0.89, 0.82 and 1.00.
    It fails at p05 (0.60).
  - So the slope sits in [0.8, 1.2] for the centre net (narrowly outside for Wu), but there is a constant offset of
    about +1.3 logits that the analytic shift does not include.
- **P2 fails; R2 holds at p05 and p20.** L4 has higher W NLL than L5 at every view: by 19.2% at p05, 12.8% at p10 and
  15.4% at p20 (paired phantom bootstrap p = 0.004, 0.027 and 0.001). In the p<0.1 reliability, L4 sits inside the band
  in only 0-2 of 9-10 bins (p05 1/9, p10 2/10, p20 0/10), and its median area ratio is 0.12-0.43, so it under-predicts. The zero-fit mechanism is not
  sufficient. The fitted calibrator does real work, though L4 lands within about 1.15-1.2x of L5.
  - Two diagnostics point at the same cause:
    - the intercept above;
    - the crop-vs-FCN check (`results/diag_fcn_vs_crop.json`): r = 0.985, but the FCN logits are shrunk toward 0
      (lesion cells -1.18 and background cells +0.59 logits, median).
  - The cause is a train/deploy context mismatch, not a failure of the prior shift. L4em (BCTS on cal_p50 + EM) matches
    L5 within CI (p10 -1.5%, p=0.58).
- **P3** holds in direction:
  - L3b Bx ACE is far above L3: 0.354 vs 0.056 at p10, p=0.001 at p10 and p20, and 0.002 at p05. Calibrating before
    smoothing leaves the map uncalibrated.
  - L3b's area ratio is 5.4, not within [0.8, 1.25]. Area is not preserved either, because a per-window label is not a
    pixel quantity.
- **P4** holds: L2's area ratio is 5.4-6.6 (>2) at p10/p20, and its Bx NLL is higher than L4's (p10: 0.918 vs 0.333,
  p=0.001; p05 p=0.02).
- **P5** holds:
  - L5 cuts W NLL against B's best calibrated map (B1) by 47%/47%/54% at p05/p10/p20, and Brier by 46%/49%/53%. On Bx
    the cuts are 46-57%.
  - Holm-adjusted p < 0.01 for all 12 L5-vs-B contrasts (normal approximation to the phantom bootstrap; the raw
    bootstrap p floor is 1/1001). PxAP is 0.68 vs B's 0.14.
- **P6** holds: test_p05 W NLL is 0.00187 with the cal_p20 calibrator shifted to p05, vs 0.00191 for the direct cal_p05
  fit. That is 2.5% better (CI -3.1% to +8.6%).
- **Expected failure:**
  - Hardest stratum (5 mm, ld1.0, dense, 20% dose, n=30): L5 has mean lesion-pixel p 0.037. Inside Bx the mean p is
    0.014 against an observed lesion fraction of 0.109, so the map under-predicts as expected. The FNR is 1.0 at the
    cal-chosen threshold.
  - Hold-out ld1.0 (dose 100, L4): mean lesion-pixel p is 0.43 against a background of 0.00018 (2,460x) for the
    hold-out net, and 0.42 against 0.00085 (499x) for the main net. Both keep at least 10x, as predicted. Held-out
    image AUROC is 0.923 vs 0.931 for the main net.
- **Other observations:**
  - Hann stitching (L2) is *worse* than uniform footprint averaging (L1) in W NLL at every view.
  - L5's All-pixel NLL (whole image, p10) is 0.0069, against 0.0031 on W. The breast-fit isotonic generalises poorly
    to non-breast pixels. L4's All-pixel NLL is 0.0016.

### Real data (image AUROC, 2,000 patient-level bootstrap replicates; malignancy, CC)

| model | CBIS-DDSM Mass-Test CC (170 / 162 pts) | CMMD mass CC (1,149 / 1,095 pts) |
|---|---|---|
| A L5 (primary) | 0.522 [0.428, 0.612] | 0.518 [0.482, 0.554] |
| A L4 | 0.516 [0.422, 0.605] | 0.518 [0.481, 0.554] |
| A L2 (Wu) | 0.602 [0.504, 0.693] | 0.543 [0.509, 0.578] |
| GMIC zero-shot 5-ens | 0.522 [0.433, 0.611] | 0.662 [0.631, 0.693] |
| GMIC zero-shot top-1 | 0.505 | 0.653 |
| Shen End2end | 0.696 | 0.516 |
| B retrained GMIC | 0.513 | 0.600 |

- The pre-registered real-data expectation holds: A L5 is below GMIC zero-shot on CMMD, by -0.144 against the ensemble
  (DeLong p=4e-11) and -0.135 against top-1 (p=5e-10).
- On CBIS, A L5's lower CI bound does not clear 0.5. L2's lower bound is 0.504, which only just clears it.

## Deviations from the design
- The breast mask is the shared arm-B mask (`scripts/prep/msynth_breast_masks.py`), not a fresh Otsu mask, so A and B
  pixel sets match exactly (0 pixel-count mismatches). Real images use a low fixed threshold, because Otsu split fatty
  from dense tissue on CMMD.
- Standardisation uses breast-pixel mean/std, not GMIC's whole-window statistics.
- The centre target is at crop pixel (144,144), not (128,128), so it sits at the centre of the stride-32 cell. Flips
  are applied at crop time.
- Model selection used 4,096 fixed balanced cal_p50 crops.
- CBIS-DDSM DICOMs carry no pixel spacing, so 0.05 mm was assumed.
- The All-pixel set was computed only for p10/full and for L2/L3/L4/L5. Wu maps use all lattice windows there.
- Holm used the normal approximation to the phantom-bootstrap difference, because a 2,000-replicate bootstrap cannot
  produce a Holm-adjusted p<0.01 over 36 tests. The bootstrap p values are also reported.
- The hold-out is scored with L4 only (zero fit).
- Not done: per-stratum b(p), and FROC beyond the NMS table.

## Files
- Results: `results/msynth_results.json`, `results/real_results.json`.
- Per-image and per-candidate tables: `map_per_image_stats.csv`, `image_scores_msynth.csv`, `froc_candidates.csv`,
  `strata_full_test.csv`, `real_predictions_*.csv`.
- Figures: `reliability_lowp_*.png`. Diagnostic: `diag_fcn_vs_crop.*`.
- Predictions: `preds/main.npz`, `holdout_ld1.npz`, `real_*.npz`. Checkpoints: `checkpoints/{centre,wu,centre_holdout_ld1}/`.
- Training: `index_masks.csv`, `train_history_*.json`, `timing_probe_*.json`.
- Logs: `logs/mammography-lesion-classification-r1A_*.log`.
- GPU time: about 2.6 h in total (training 1.6 h for 3 nets, inference about 0.3 h, evaluation about 0.6 h).
