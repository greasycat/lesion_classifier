# Per-image lesion detection of the behaviour-study map (A1 L5) on M-SYNTH

Question: as an aid that hands the final call to a human, does the map say *whether* an image has a lesion, with a
probability that can be trusted, and does its top spot point at the lesion?
Script: `scripts/behavior/image_detection_eval.py`. Round-1 files are only read; nothing is fitted on test or unseen sets.

## Method
- Each image is mapped at the view matching its set's prevalence (p05/p10/p20/p50), exactly as the heatmap tool does.
- Image score: `top_mean` = mean p of the top 5 mm disc of breast pixels (round-1 image score).
- **Image probability `P_platt`** (primary): logistic(a·logit(top_mean) + b), fit on the matching **cal** view.
  Secondary: `P_shift` (cal_p50 fit + analytic prior shift), `P_count` = 1 − exp(−Σp / mean lesion area), raw `max_p`.
- Localization: NMS peaks; a hit is within lesion radius + 32 px of the centre (round-1 FROC rule).
  LROC AUC = P(lesion image outranks a lesion-free one *and* its top peak is on the lesion).
- 95% CIs: 2,000 phantom-level bootstrap replicates.

## Results (`P_platt`)
| set | n / lesions | AUROC | AP | LROC | ECE | slope | top-1 on lesion | top-3 | lesions with P<0.1 | lesion-free with P≥0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| test_p05 | 632 / 32 | 0.878 [0.793, 0.947] | 0.691 [0.529, 0.831] | 0.791 | 0.013 | 1.08 | 0.84 | 0.94 | 0.34 | 0.003 |
| test_p10 | 667 / 67 | 0.916 [0.865, 0.958] | 0.794 [0.687, 0.886] | 0.793 | 0.018 | 1.14 | 0.82 | 0.90 | 0.21 | 0.003 |
| test_p20 | 750 / 150 | 0.924 [0.892, 0.951] | 0.850 [0.784, 0.904] | 0.804 | 0.033 | 1.22 | 0.84 | 0.93 | 0.08 | 0.010 |
| test_p50 | 1200 / 600 | 0.912 [0.884, 0.936] | 0.929 [0.899, 0.951] | 0.795 | 0.030 | 1.10 | 0.84 | 0.93 | 0.005 | 0.107 |
| unseen r9, p10 | 67 / 7 | 0.995 | 0.962 | 0.990 | 0.014 | 2.86 | 1.00 | 1.00 | 0 | 0.017 |
| unseen r9, p50 | 120 / 60 | 0.989 | 0.988 | 0.981 | 0.043 | 1.88 | 1.00 | 1.00 | 0 | 0.083 |
| unseen ld1.1 low dose, p10 | 267 / 27 | 0.920 | 0.795 | 0.821 | 0.020 | 1.22 | 0.85 | 1.00 | 0.22 | 0 |
| unseen ld1.1 low dose, p50 | 480 / 240 | 0.932 | 0.946 | 0.885 | 0.057 | 1.22 | 0.93 | 1.00 | 0 | 0.104 |

Precision / recall at P cut-offs (test):
| cut | p05 | p10 | p20 | p50 |
|---|---|---|---|---|
| 0.1 | 0.44 / 0.66 | 0.40 / 0.79 | 0.41 / 0.92 | 0.59 / 0.99 |
| 0.3 | 0.79 / 0.59 | 0.88 / 0.67 | 0.77 / 0.75 | 0.72 / 0.90 |
| 0.5 | 0.89 / 0.50 | 0.96 / 0.66 | 0.94 / 0.64 | 0.88 / 0.76 |
| sens 0.9 | 0.09 (P≥0.016) | 0.24 (P≥0.049) | 0.42 (P≥0.107) | 0.72 (P≥0.295) |

Strata (test_p50, AUROC / top-1): dense 0.73 / 0.64, hetero 0.81 / 0.75, scattered 0.98 / 0.95, fatty 1.00 / 1.00;
r5 0.88 / 0.78, r7 0.99 / 0.98; lesion density 1.0 0.87 / 0.76, 1.06 0.96 / 0.93, 1.1 0.99 / 0.98.

## Reading
- Image AUROC reproduces round 1 (p10 0.916, p50 0.912).
- `P_platt` is calibrated at every test view: mean P equals prevalence (0.052/0.106/0.209/0.501), ECE 0.013–0.033,
  slope 1.08–1.22 (slightly under-confident). `reliability.png`.
- Raw `max_p` over-ranges (slope 0.51–0.68); raw `top_mean` and `P_count` under-state P at p50 (mean 0.36 / 0.32).
  `P_shift` under-states P at low prevalence (p05 mean 0.018), so the image calibrator must be fit per view.
- Unseen 9 mm lesions are easier to *detect* (AUROC 0.99) but P is under-confident (slope 1.9–2.9).
- The weak cases are dense / heterogeneous breasts with 5 mm, density-1.0 lesions.

## Probability distributions (`scripts/behavior/p_histograms.py`, `p_hist.png`, `p_hist_summary.csv`)
Patch = 32 x 32 px (2.7 mm) block of the map; a lesion patch is >= 50 % lesion pixels.
| view | cut | background patches flagged | lesion patches flagged | patch precision | lesion-free images with any flag | flags per lesion-free image |
|---|---|---|---|---|---|---|
| p10 | 0.1 | 0.13 % | 73 % | 0.42 | 15 % | 0.69 |
| p10 | 0.3 | 0.026 % | 61 % | 0.75 | 1.7 % | 0.07 |
| p10 | 0.5 | 0.007 % | 54 % | 0.90 | 1.0 % | 0.04 |
| p50 | 0.1 | 0.71 % | 81 % | 0.42 | 44 % | 3.9 |
| p50 | 0.3 | 0.12 % | 69 % | 0.78 | 8.5 % | 0.35 |
| p50 | 0.5 | 0.04 % | 59 % | 0.90 | 2.0 % | 0.08 |
- Lesion images carry more "background" flags than lesion-free ones, but at test_p10 98-100 % of those touch the lesion
  (within 2 patches): the map spills over the lesion rim; it is not flagging elsewhere.

## Calibration within breast density (`scripts/behavior/density_calibration_check.py`, `density_calibration.{json,png}`)
The calibrators are density-blind (one curve per base rate), so pooled calibration need not hold per density.
O/E = observed lesion pixels / sum of p over breast pixels (1 = calibrated; < 1 = map says too much; > 1 = too little);
95 % CIs from 2,000 phantom bootstraps within density.

| view | density | lesion images | pixel O/E [95% CI] | O/E, p >= 0.01 | image mean P / observed | image ECE |
|---|---|---|---|---|---|---|
| p50 | all | 600 | 0.96 [0.89, 1.03] | 0.95 | 0.50 / 0.50 | 0.030 |
| p50 | fatty | 148 | **0.88 [0.84, 0.92]** | 0.89 | 0.51 / 0.50 | 0.019 |
| p50 | scattered | 155 | **0.82 [0.74, 0.89]** | 0.84 | **0.58 / 0.51** | 0.077 |
| p50 | hetero | 151 | 1.08 [0.89, 1.28] | 1.04 | 0.48 / 0.50 | 0.077 |
| p50 | dense | 146 | 1.15 [0.90, 1.38] | 1.12 | **0.44 / 0.49** | 0.082 |
| p10 | all | 67 | 0.92 [0.76, 1.09] | 0.89 | 0.106 / 0.100 | 0.018 |
| p10 | fatty | 13 | **0.78 [0.64, 0.89]** | 0.80 | 0.087 / 0.080 | 0.008 |
| p10 | scattered | 17 | **0.64 [0.46, 0.79]** | 0.70 | 0.149 / 0.102 | 0.053 |
| p10 | hetero | 18 | 1.34 [0.80, 2.02] | 1.13 | 0.089 / 0.107 | 0.061 |
| p10 | dense | 19 | 1.14 [0.71, 1.58] | 1.16 | 0.098 / 0.112 | 0.039 |

- Pooled calibration holds (O/E 0.92-0.96, CIs include 1), but it averages two opposite biases:
  fatty / scattered maps **over-state** p (significant at both views), hetero / dense **under-state** it (consistent
  direction, CIs include 1).
- The gap is largest for faint values (p 0.001-0.01): in fatty / scattered breasts such spots are almost never lesion
  (observed up to ~10x below p); in hetero / dense breasts they are lesion about as often as stated or more.
  Above p ~ 0.1 all densities sit near the diagonal.
- Image level shows the same split at p50: scattered P too high (0.58 vs 0.51), dense too low (0.44 vs 0.49).
- p10 has 13-19 lesion images per density, so its per-density slopes are unstable; p50 carries the evidence.

## With per-density calibration (`--calib density`, `density/`)
Same evaluation with the per-breast-density calibrators (`../behavior_heatmaps/README.md`). The pooled run was re-done
with the extended script and reproduces the numbers above exactly (p10 AUROC 0.916, PxAP 0.684).

| test view | calibration | image AUROC [95% CI] | AP | ECE | PxAP |
|---|---|---|---|---|---|
| p10 | pooled | 0.916 [0.865, 0.958] | 0.794 | 0.018 | 0.684 |
| p10 | **density** | **0.930** [0.884, 0.966] | 0.814 | 0.017 | **0.711** |
| p50 | pooled | 0.912 | 0.929 | 0.030 | 0.764 |
| p50 | **density** | 0.919 | 0.933 | 0.040 | 0.773 |

- At P >= 0.3 (p10): sensitivity (recall) 0.70, specificity 0.99, precision 0.87 (pooled 0.67 / 0.99 / 0.88);
  at 90 % sensitivity: specificity 0.73, precision 0.27 (pooled 0.68 / 0.24).
- Within-density AUROC is unchanged (dense 0.73, fatty 1.00): each density keeps one monotone curve. The gain comes from
  putting the densities on a common, honest scale.
- Top-k places (notebook rule, 600 distinct test lesion images): sensitivity (recall) top-1 0.835, top-3 0.933,
  top-5 0.960 for both calibrations; dense top-3 0.84.
- Image-level P at p50 has a slightly higher ECE with density maps (0.040 vs 0.030); p10 is unchanged (0.017).
