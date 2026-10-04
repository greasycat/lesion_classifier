# Round 1: validation on unseen M-SYNTH sets

Purpose: check how the trained round-1 models (arm A L5, arm B B1) hold up on two M-SYNTH conditions they never saw in training. No retraining, and no fitting on unseen data.
Expectation: the calibrators refit on the existing cal views reproduce the saved fits exactly, and the unseen lesion-absent images reproduce the saved test statistics of their pixel-identical twins. Both checks passed (see "Checks").
Created: 2026-10-03.

## Sets

| set | condition | images (dedup) | lesion-present | phantoms | p50 view (img / pos) | p10 view (img / pos) |
|---|---|---|---|---|---|---|
| U1 `unseen_r9` | lesion radius 9 mm (not in training); ld 1.0/1.06/1.1, dose 100, fatty + scattered | 240 (360 raw) | 180 | 120 | 120 / 60 | 67 / 7 (flagged: fewer than 30) |
| U2 `unseen_ld11_lowdose` | lesion density 1.1 at dose 20 and 60 (training's low-dose images were ld 1.0, r 5 mm only); r 5/7 mm, all breast densities | 720 (960 raw) | 480 | 240 | 480 / 240 | 267 / 27 (flagged: fewer than 30) |

- Every phantom belongs to the test split in `manifests/msynth/phantoms.csv`. The script stops if one does not.
- Lesion masks: `masks_binary` QC passed for all of them, including the 60 new 9 mm masks.
- **Negative overlap:** after deduplication per (phantom, dose), each set keeps one lesion-absent image per (phantom, dose). All of them are pixel-identical (same SHA-1) to images already in `test.csv`:
  - U1: 60 of 60, matching dose-100 test negatives.
  - U2: 240 of 240, matching dose-20/60 test negatives.

  The lesion-absent half of each set is therefore **not new data**. Lesion-free false area and specificity on these sets measure only the in-distribution test negatives, in a different mix. Only the lesion-present images (U1 180, U2 480) are unseen. The pairs are listed in `manifests/msynth/unseen_negative_overlap.csv`.
- Breast masks for the 960 new paths are copies of each phantom's existing dose-100 majority mask (`msynth_breast_masks.py` convention). The existing masks were not touched.
  - For the 9 mm dose-100 renders, the own-threshold mask area is 0.980 to 1.014 times the phantom mask, within the 3% tolerance.
  - One low-dose render (`ld1.1/dose20/r5mm/scattered/034`) has own-threshold IoU 0.53 (its own threshold leaks, 1.89x the area). It still uses the phantom mask, which is the reason for the convention.

## Method

- Inference used each arm's own code and checkpoints:
  - A: `scripts/patch_msynth/infer.py --tag main --pred-tag unseen --manifest ...`, giving centre FCN and Wu net outputs in `r1A/preds/unseen.npz`.
  - B: `scripts/gmic_msynth/infer.py --tag main --pred-tag unseen --manifest ...`, giving `r1B/preds/unseen/msynth.{npz,csv}`.
- Calibrators were refit **only on cal_p50 / cal_p10**, from the saved `main` cal predictions, with each arm's own `calib_eval` functions.
  - A: L4 = sigmoid(z + logit(p * f_pix) - logit 0.5), bilinear upsampling, then isotonic regression on the cal-view breast pixels.
  - B: B1 = sigmoid(a L + b z + c).
- Metrics use each arm's own conventions, imported from its `calib_eval.py`:
  - Fine logit bins: A 4,096, B 1,000.
  - p<0.1 reliability: A uses 10 equal-mass bins, B uses 20.
  - Image AUROC score: A uses the top-N (5 mm disc) mean of the map, B uses the fusion logit.
  - Phantom bootstrap: 2,000 replicates, seed 0.
- In-distribution numbers were re-read from `r1A/results/msynth_results.json` and `r1B/results/msynth_results_main.json`. A's test AUROC CI was computed from its saved `image_scores_msynth.csv`, because A's results JSON has no AUROC CI.

## Results: A L5 vs B B1

Column key: ACE = W ACE15, area ratio = median over lesion images of sum(p) / mask area, false area = mean over lesion-free images (mm²), rel = p<0.1 reliability bins inside the bootstrap band / effective bins.

**p50 views (calibrator cal_p50)**

| arm | data | n / pos | AUROC [95% CI] | W NLL | W Brier | Bx NLL | ACE | area ratio | false area | rel |
|---|---|---|---|---|---|---|---|---|---|---|
| A L5 | test_p50 | 1200 / 600 | 0.912 [0.884, 0.937] | 0.01100 | 0.00263 | 0.185 | 0.00070 | 0.955 | 15.50 | 5/5 |
| A L5 | U1 r9 | 120 / 60 | 0.989 [0.970, 1.000] | 0.01764 | 0.00537 | 0.296 | 0.01878 | **0.442** | 5.39 | **0/4** |
| A L5 | U2 ld1.1 low dose | 480 / 240 | 0.932 [0.903, 0.955] | 0.01069 | 0.00275 | 0.168 | 0.00073 | 0.955 | 15.45 | 4/6 |
| B B1 | test_p50 | 1200 / 600 | 0.869 [0.834, 0.899] | 0.02488 | 0.00589 | 0.430 | 0.00087 | 0.542 | 25.88 | 6/20 |
| B B1 | U1 r9 | 120 / 60 | 1.000 [1.000, 1.000] | 0.04017 | 0.01048 | 0.653 | 0.00564 | 0.398 | 25.21 | 7/20 |
| B B1 | U2 ld1.1 low dose | 480 / 240 | 0.895 [0.858, 0.929] | 0.02772 | 0.00691 | 0.450 | 0.00185 | 0.786 | 24.39 | 11/20 |

**p10 views (calibrator cal_p10). U1 has 7 positives and U2 has 27, so AUROC and per-lesion numbers here are imprecise.**

| arm | data | n / pos | AUROC [95% CI] | W NLL | W Brier | Bx NLL | ACE | area ratio | false area | rel |
|---|---|---|---|---|---|---|---|---|---|---|
| A L5 | test_p10 | 667 / 67 | 0.916 [0.864, 0.958] | 0.00314 | 0.000619 | 0.256 | 0.00029 | 0.718 | 3.91 | 1/5 |
| A L5 | U1 r9 | 67 / 7 | 0.995 [0.979, 1.000] | 0.00488 | 0.001384 | 0.383 | 0.00544 | 0.318 | 2.26 | 0/3 |
| A L5 | U2 ld1.1 low dose | 267 / 27 | 0.920 [0.852, 0.973] | 0.00325 | 0.000665 | 0.257 | 0.00019 | 0.739 | 3.75 | 5/5 |
| B B1 | test_p10 | 667 / 67 | 0.898 [0.851, 0.941] | 0.00597 | 0.001223 | 0.501 | 0.00025 | 0.303 | 5.71 | 15/20 |
| B B1 | U1 r9 | 67 / 7 | 1.000 [1.000, 1.000] | 0.00947 | 0.002224 | 0.738 | 0.00120 | 0.386 | 4.53 | 12/20 |
| B B1 | U2 ld1.1 low dose | 267 / 27 | 0.888 [0.800, 0.961] | 0.00680 | 0.001416 | 0.548 | 0.00045 | 0.318 | 5.42 | 13/20 |

The CIs for W NLL and Brier are in `results.json`. A L3 (Wu net + Hann + isotonic) is reported there as a secondary map.

Comparability:
- U1 contains only fatty and scattered breasts at dose 100. Its lesion-free false area (5.4 mm² for A) is lower than on test because that breast-density/dose mix is easy. The images themselves are test negatives.
- U1's W NLL also contains more lesion pixels per image (9 mm vs 5/7 mm).
- Use the matched comparison below to read degradation.

## Where A degrades (strata.csv; cal_p50 calibrator; unseen = all images of the set)

Each unseen cell is compared with the closest in-distribution test_p50 lesion images. Negatives are those of the same dose and breast densities.

| A L5 cell | n pos | AUROC | Bx NLL | mean lesion-pixel p | median area ratio |
|---|---|---|---|---|---|
| **U1 r9**, fatty+scattered, dose 100 | 180 | 0.992 | **0.287** | **0.418** | **0.452** |
| test r7, same breasts/dose | 84 | 1.000 | 0.064 | 0.848 | 1.016 |
| test r5, same breasts/dose | 98 | 0.990 | 0.100 | 0.842 | 1.246 |
| U2 ld1.1 r5 dose 20 | 120 | 0.876 | 0.190 | 0.544 | 1.069 |
| test ld1.0 r5 dose 20 (trained condition) | 66 | 0.772 | 0.302 | 0.298 | 0.343 |
| U2 ld1.1 r5 dose 60 | 120 | 0.972 | 0.128 | 0.696 | 1.286 |
| test ld1.0 r5 dose 60 | 63 | 0.865 | 0.245 | 0.475 | 0.784 |
| U2 ld1.1 r7 dose 20 | 120 | 0.935 | **0.232** | 0.496 | **0.686** |
| U2 ld1.1 r7 dose 60 | 120 | 0.998 | 0.094 | 0.760 | 0.989 |
| test ld1.1 r5 dose 100 | 63 | 0.981 | 0.113 | 0.754 | 1.274 |
| test ld1.1 r7 dose 100 | 62 | 1.000 | 0.080 | 0.798 | 0.995 |

- **A degrades most on the 9 mm lesion (U1).**
  - Detection is intact: AUROC 0.99.
  - The map covers less than half the lesion: median area ratio 0.45, against 1.02 for r7 in the same breasts.
  - Bx NLL is 4.5 times the r7 value (0.287 vs 0.064).
  - The p<0.1 reliability misses the band in every bin (0/4 at p50, 0/3 at p10), and ACE rises from 0.0007 to 0.019.
  - The degradation is uniform across lesion density (Bx NLL 0.279 / 0.288 / 0.294 for ld 1.0 / 1.06 / 1.1). This points to lesion size, not contrast.
  - The heatmaps show a high-p core centred on the lesion but smaller than its outline.
- **U2 (ld1.1 at low dose) is not harder than the trained condition.**
  - These lesions are more conspicuous than the ld1.0 lesions the low-dose training images contained.
  - A's numbers at U2 sit between test ld1.0 low dose and test ld1.1 dose 100.
  - The weakest U2 cell is r7 at dose 20: area ratio 0.69 and Bx NLL 0.232, against 0.995 and 0.080 for ld1.1 r7 at dose 100. Dose 20 costs A about 3 times the Bx NLL at fixed size and density.
  - Overall, U2 W NLL, ACE and reliability (4/6 at p50, 5/5 at p10) match in-distribution test.
- **B shows the same r9 pattern**: area ratio 0.40, Bx NLL 0.65 vs 0.40 for test r7. B's image AUROC on U1 is 1.000.

## Paired A L5 vs B B1 (same images and pixels; phantom bootstrap, 2,000 replicates)

The relative reduction is 1 - A/B. The bootstrap p has a floor of about 0.001.

| view | n img | W NLL A vs B | reduction [95% CI] | p_boot | W Brier A vs B | reduction [95% CI] | p_boot |
|---|---|---|---|---|---|---|---|
| test_p50 (saved) | 1200 | 0.01100 vs 0.02488 | 55.8% [51.4, 60.2] | 0.001 | 0.00263 vs 0.00589 | 55.4% [50.6, 60.1] | 0.001 |
| U1 r9 p50 | 120 | 0.01764 vs 0.04017 | 56.1% [49.8, 61.5] | 0.001 | 0.00537 vs 0.01048 | 48.7% [44.1, 53.0] | 0.001 |
| U2 p50 | 480 | 0.01069 vs 0.02772 | 61.4% [58.0, 64.9] | 0.001 | 0.00275 vs 0.00691 | 60.1% [55.1, 64.9] | 0.001 |
| test_p10 (saved) | 667 | 0.00314 vs 0.00597 | 47.4% [38.2, 56.5] | 0.001 | 0.000619 vs 0.001223 | 49.4% [39.0, 58.6] | 0.001 |
| U1 r9 p10 | 67 | 0.00488 vs 0.00947 | 48.5% [37.2, 57.5] | 0.002 | 0.00138 vs 0.00222 | 37.8% [23.3, 49.0] | 0.003 |
| U2 p10 | 267 | 0.00325 vs 0.00680 | 52.1% [39.8, 63.4] | 0.001 | 0.000665 vs 0.001416 | 53.1% [38.0, 66.5] | 0.001 |

- Pixel counts match on every image.
- Bx contrasts are in `results.json`. On U1 p50, A lowers Bx NLL by 54.7%.
- A's advantage over B on W NLL survives both shifts. On U1 Brier it shrinks, from 55% to 49% at p50 and from 49% to 38% at p10.

## Checks

- **A isotonic refit:** for L4 and L2 at p50 and p10, step counts, pixel counts and lesion-pixel counts are identical to the saved `isotonic` block.
- **B B1 refit:** a, b and c are identical to the saved `map_fits` (difference 0.0), with identical sample counts.
- **Negative twins:** the 300 unseen negatives reproduce the saved per-image W NLL and Brier of their test twins.
  - Max relative difference: A 5e-8; B 4e-6, which is the CSV rounding of the saved B table.
  - Pixel counts are equal.
  - This also confirms that inference is deterministic and that the new breast-mask files are correct.
- **A in-distribution AUROC:** recomputed from the saved scores, it equals the saved value.

## Files

- `results.json`: refit checks, overlap check, in-distribution re-read, unseen view metrics (A L5, B B1, A L3; p50, p10, and whole set under cal_p50), paired A vs B, matched strata.
- `per_image.csv`: one row per (arm, map, calibrator, image) with W/Bx sums (n, n_les, nll, brier, psum, psum_les, pmax), the image score, attributes and view membership flags.
- `strata.csv`: marginal strata (radius, lesion density, dose, breast density) for U1/U2 (all images, cal_p50) and test_p50 (saved per-image stats), plus `factor == matched` rows.
- `heatmaps/<set>/`: 6 figures per set, plus `index.csv` and `contact_sheet.png`.
  - Selection rule: the 5 lesion images at the 0/25/50/75/100% quantiles of A's mean lesion-pixel p, plus the first lesion-free image in sort order.
  - The maps use the saved 'full'-view cal fits (`scripts/viz/heatmaps.py --manifest`), not the p50/p10 fits.
- Code: `scripts/prep/msynth_unseen.py`, `scripts/unseen/eval_unseen.py`, and the `--manifest`/`--pred-tag` options in both `infer.py` scripts and `scripts/viz/heatmaps.py`.
- Logs: `logs/round1_unseen_{inferA,inferB,eval}.log`.
