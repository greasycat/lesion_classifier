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

## Small-box variant (5 + 10 mm), 2026-10-14
User go "pool over small boxes": the 20 + 40 mm pooling averages a 20-40 mm area into every cell score, so the map was
one wide blob per lesion. Same pipeline with the probe refitted on 5 + 10 mm box embeddings (same rows, same C grid;
C 0.1, validation AUROC 0.961 vs 0.960), its own dense map and its own two calibrators (`--boxes 5,10 --tag _b5_10`).
Mammo-FM's feature grid (29 x 48 cells per breast, 1.8-8 mm per cell) is the floor; a 5 mm box is usually one cell.

Candidate AUROC (A1's top-20 on mass images) and image mass vs normal (max over candidates), point probes
(`probe_compare_b5_10.json`):

| set | cand. AUROC 20+40 | 5+10 | mass vs normal 20+40 | 5+10 |
|---|---|---|---|---|
| CBIS Mass-Test (in-site) | 0.950 | 0.947 | - | - |
| TOMPEI | 0.866 | 0.880 | 0.772 | 0.791 |
| DMID | 0.883 | 0.880 | 0.810 | 0.784 |
| VinDr | 0.906 | 0.898 | 0.750 | 0.750 |

Dense map, own-site calibrator (`results_b5_10.json`; pixel AP does not depend on the calibrator):

| set (calibrator) | O/E 20+40 | 5+10 | pixel AP 20+40 | 5+10 | mass vs normal (max q) 20+40 | 5+10 |
|---|---|---|---|---|---|---|
| VinDr test (VinDr) | 0.85 | 0.85 | 0.34 | 0.36 | 0.75 | 0.67 |
| INbreast holdout (INbreast) | 1.27 | 1.26 | 0.39 | 0.48 | 0.93 | 0.89 |
| TOMPEI (INbreast) | 1.06 | 1.46 | 0.20 | 0.22 | 0.69 | 0.72 |
| DMID (INbreast) | 1.26 | 1.37 | 0.25 | 0.30 | 0.81 | 0.76 |
| CBIS masses (INbreast) | 0.46 | 0.40 | 0.30 | 0.36 | - | - |

Reading: as a point scorer the box size hardly matters (+-0.015). As a map the small boxes localise better (pixel AP up
on every set, +0.09 on INbreast holdout) but the image maximum gets noisier (mass vs normal down on 3 of 4 sets). The
VinDr calibrator now transfers better to outline sites (O/E 0.75-0.84 vs 0.55-0.68); the INbreast one runs colder on
TOMPEI (1.46). The second-opinions viewer uses the small-box map by default and keeps the 20 + 40 mm one as an option.
Files: `calibrators_mammofm_{vindr,inbreast}_b5_10.json`, `results_b5_10.json`, `probe_compare_b5_10.json`,
`reliability_b5_10.png`, `examples_b5_10.png`; probe `.../fm_r1/mammofm/present_probe_b5_10.npz`, maps
`.../heatmap/<split>_b5_10.npz`, point embeddings `.../fm_r1/mammofm/<split>_b5_10.npz`.
