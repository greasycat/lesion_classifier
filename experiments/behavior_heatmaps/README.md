# Behaviour-study heatmap calibrators (A1 L5)

| file | what | made by |
|---|---|---|
| `calibrators_A1.json` | **pooled**: one isotonic curve per view (p05, p10, p20, p50, full), refit from round 1; maps identical to round 1 | `msynth_heatmap.py fit` |
| `calibrators_A1_density.json` | **density**: one curve per view and breast density (fatty, scattered, hetero, dense), plus the density-blind control `all` | `msynth_heatmap.py fit --density` |
| `density_validation.{json,png}` | pooled vs control vs density on test p10 / p50 | `density_calibrators_validate.py` |

## Why density calibrators
The pooled curve is calibrated over all images but not within breast density (`../behavior_image_detection`, density
section): fatty / scattered maps over-state p, hetero / dense under-state it, mostly for faint values (p 0.001-0.01).

## Method
- Per density, arm A's isotonic fit (`calib_eval.cal_pass` + `iso_from_hist`) on that density's images of the **full cal
  split** (225 images: 150 lesion / 75 lesion-free). The per-view cal subsets hold only 3-8 lesions per density at p05/p10.
- Moved to each view by the post-fit log-prior shift `logit(pi_pix(view)) - logit(pi_pix(full))`, as arm A does for p05.
- Control `all`: the same recipe on all cal images. At view `full` it equals the pooled fit exactly.

## Validation (test; declared before running)
| view | mode | pixel NLL [95% CI] | O/E fatty | scattered | hetero | dense |
|---|---|---|---|---|---|---|
| p10 | pooled | 0.00314 [0.00217, 0.00427] | 0.78 | 0.64 | 1.34 | 1.14 |
| p10 | control | 0.00306 | 1.06 | 0.84 | 1.59 | 1.29 |
| p10 | **density** | **0.00296** [0.00204, 0.00409] | 1.13 | 0.97 | 1.41 | 0.97 |
| p50 | pooled | 0.01100 [0.00907, 0.01319] | 0.88 | 0.82 | 1.08 | 1.15 |
| p50 | control | 0.01092 | 0.92 | 0.85 | 1.12 | 1.19 |
| p50 | **density** | **0.01077** [0.00883, 0.01293] | 1.00 | 1.01 | 1.02 | 0.95 |

- Control vs pooled NLL ratio 0.976 / 0.992 (limit 1.05): the post-fit shift transfers the full-cal fit to other prevalences.
- Density vs pooled NLL ratio 0.944 / 0.978 (limit 1.02); O/E closer to 1 for 3 / 4 (p10) and 4 / 4 (p50) densities. All pass.
- p10 per-density O/E rests on 13-19 lesion images per density (e.g. hetero 1.41, 95 % CI 0.83-2.13); p50 is the stronger evidence.
- Ranking within an image is unchanged (each image uses one monotone curve); across densities, scores are re-scaled, so
  pooled AUROC-type metrics can shift slightly.

## Use
Density calibration is the default (2026-10-08): `HeatmapModel()` / CLI `render`, `topk` (output `A1d_<view>/`); the density
is read from the M-SYNTH manifests or passed to `map(..., density=)`. Round-1 maps: `HeatmapModel(calib_mode="pooled")` /
`--calib pooled` (output `A1_<view>/`).
