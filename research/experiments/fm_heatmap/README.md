# Calibrated Mammo-FM lesion heatmap (A1-style), two separate calibrators

Question: can frozen Mammo-FM give a calibrated per-pixel lesion map like A1's, on real mammograms? Go: user,
2026-10-14 ("do vindr and inbreast but separatedly"): two calibrators fitted, kept apart. Nothing else is trained:
the map is the CBIS-fitted mass-present probe of `../fm_r1/` (re-derived, C and validation AUROC match
`fm_probe.json`) applied at every Mammo-FM final-map cell; Mammo-FM stays frozen.

**Method** (`scripts/fm/fm_heatmap.py`). One Mammo-FM pass per breast frame (0.125 mm, `cbm_r1` frames); each of the
~29 x 48 cells (~3 x 2 mm) gets the probe logit of its 20 + 40 mm box-pooled embedding (dense map vs per-point probe on
DMID candidates: r 0.98, mean difference -0.01). Calibration as A1 (`msynth_heatmap`, `score_inbreast.py`): pixel p =
bilinear upsampling of sigmoid(logit) to a 1 mm grid, breast pixels; isotonic regression of the lesion label on logit
p; prevalence views p05-p50 by a logit post-shift (pi_pix = prevalence x lesion share of a mass image's breast); a
scored set is moved to its own mass-image share.

| Calibrator | Fitted on | Images (mass) | Lesion share of a mass breast |
|---|---|---|---|
| VinDr | VinDr-Mammo official training split (mass + normal records) | 1,706 (878) | 4.3 % (box ellipses) |
| INbreast | INbreast 'cal' half (mass + normal; patient split from `prep/inbreast.py`) | 87 (54) | 2.5 % (outlines) |

## Results

Pixel O/E = observed / expected lesion pixels (1 = calibrated, < 1 = map too hot); patient-bootstrap 95 % CI.

| Set (own mass share) | Uncalibrated O/E | VinDr calibrator O/E | INbreast calibrator O/E | Pixel AP | Mass vs normal (max p) |
|---|---|---|---|---|---|
| VinDr train (calibration, 0.51) | 0.36 | 0.95 [0.87, 1.05] | 1.95 | 0.33 | 0.77 |
| **VinDr test** (0.56) | 0.35 | **0.85 [0.69, 1.01]** | 1.73 [1.42, 2.07] | 0.34 | 0.75 |
| INbreast cal (calibration, 0.62) | 0.23 | 0.50 | 0.97 [0.58, 1.51] | 0.33 | 0.93 |
| **INbreast holdout** (0.60) | 0.32 | 0.68 [0.42, 1.03] | **1.27 [0.77, 1.91]** | 0.39 | 0.93 |
| TOMPEI clean (0.48) | 0.19 | 0.55 [0.51, 0.58] | **1.06 [0.98, 1.13]** | 0.20 | 0.69 |
| DMID clean (0.46) | 0.20 | 0.62 [0.50, 0.74] | 1.26 [1.01, 1.56] | 0.25 | 0.81 |
| CBIS Mass-Test (masses only, 1.0) | 0.15 | 0.24 | 0.46 | 0.30 | - |

Pixel AP and image AUROC do not depend on the calibrator (monotone). Reference, A1 on all INbreast mass + normal
images with its M-SYNTH calibration (`../inbreast_scoring/`): pixel O/E 24 (far too cold), pixel AP 0.27 at 0.085 mm,
mass vs normal 0.76 (different grid and image set; indicative only).

**Reading.**
- The uncalibrated probe map is 3-6x too hot everywhere (the probe was fitted at 20 % positives on candidate points).
  Both calibrators fix most of that.
- Each calibrator holds on its own site's unseen half (VinDr test 0.85, INbreast holdout 1.27, CIs include 1).
- Across sites they disagree by a factor of about 2, in a fixed direction: the VinDr calibrator runs hot on outline
  sites (0.55-0.68), the INbreast one runs cold on VinDr (1.73). The lesion label explains most of it: VinDr's
  box-inscribed ellipses mark ~1.7x more lesion pixels per mass than outlines do. On the outline sites the INbreast
  calibrator is close (TOMPEI 1.06, DMID 1.26) despite 87 calibration images.
- CBIS (masses only, digitised film) is off for both: the CBIS outlines are tighter than the map's ~3 mm cells.
- So: for maps scored against outlines, use the INbreast calibrator; against VinDr-style boxes, the VinDr one.
  Neither is a pooled answer, and the INbreast numbers are calibration-set numbers (INbreast is not a test set).

## Caveats
- 1 mm grid, ~3 x 2 mm cells: the map is blobby; it cannot outline a mass, only place and size it roughly.
- Image prevalences are each set's own; a screening deployment (prevalence < 1 %) would use the p05 view or lower,
  which is an extrapolation of the prior shift.
- INbreast: 87 images per half, wide CIs.

## Files
- `calibrators_mammofm_{vindr,inbreast}.json`: isotonic curve (logit p -> p), cal-set pixel prior, lesion share,
  prevalence views with post-shifts (aggregates only; no INbreast pixels).
- `results.json`: per set x {uncalibrated, VinDr, INbreast}: O/E with CI, ECE, reliability bins, pixel AP, image AUROC.
- `reliability.png`: reliability curves per calibrator. `examples.png`: calibrated p10 maps on one VinDr test, TOMPEI
  and DMID mass image each (no INbreast images).
- Probe weights `/data/1TB/breasts/cbis-ddsm/derived/fm_r1/mammofm/present_probe.npz`; cell maps
  `.../fm_r1/mammofm/heatmap/<split>.npz`, INbreast maps and frames under `/data/1TB/breasts/inbreast/derived/`.
