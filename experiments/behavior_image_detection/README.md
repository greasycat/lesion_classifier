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
