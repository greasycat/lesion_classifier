# A1 L5 scored on real INbreast FFDM (no fitting on INbreast)

Script: `scripts/behavior/score_inbreast.py`; data prep: `scripts/prep/inbreast.py`. Aggregates only here: per-image
tables and the frame cache stay on the data drive (`<inbreast>/derived/a1_scoring/`), as INbreast may not be redistributed.
Round-2 decision: INbreast is a calibration / selection set, not a test set; this is a measurement of the frozen map.

Setup: round-2 real frame (flip, crop, 0.07 -> 0.085 mm, chest wall on top); M-SYNTH calibration (one curve = density-blind
'full' fit; density = ACR 1-4 -> fatty..dense) moved to the declared prevalence 0.615 (107 mass / 67 normal images, all
views); image P = M-SYNTH p50 image calibrator moved to 0.615. Hit = place inside the mass mask dilated 2.7 mm.

| metric | one curve | per density | M-SYNTH test (density, for reference) |
|---|---|---|---|
| image AUROC, mass vs normal [95% CI] | **0.76** [0.67, 0.84] | 0.77 [0.67, 0.85] | 0.92-0.93 |
| image AUROC, mass vs non-mass finding | 0.69 | 0.70 | - |
| top-1 / 3 / 5 place sensitivity (recall) | 0.52 / **0.76** / 0.82 | same | 0.84 / 0.93 / 0.96 |
| top-3: CC / MLO | 0.83 / 0.68 | same | CC only |
| pixel average precision (all / CC) | 0.27 / 0.34 | 0.25 / 0.31 | 0.71 (p10) |
| pixel O/E (1 = calibrated) | **24** | 30 | 0.95-1.02 |
| image mean P vs observed mass rate | 0.24 vs 0.62 | 0.21 vs 0.62 | calibrated |

- **Ranking partly transfers; probabilities do not.** Mass images get higher P than normals (mean 0.32 vs 0.10), but
  every P is far too low: the map understates lesion pixels ~24x. About 2x of that is lesion size (real lesion pixel
  fraction 0.020 vs the declared 0.0096; median mass radius 8.2 mm vs 5-7 mm on M-SYNTH); the rest is the model being
  unsure on real lesions (median max p inside a mass 0.037).
- **Per-density calibration does not transfer** to real images (O/E 30 vs 24; AUROC unchanged within CIs).
- **MLO views are worse** (top-3 0.68 vs 0.83 CC): the model was trained on CC only (pectoral muscle, different geometry).
- **By ACR** (one curve): AUROC / top-3: ACR1 0.74 / 0.62, ACR2 0.85 / 0.89, ACR3 0.70 / 0.71, ACR4 0.88 / 1.00 (8 masses,
  2 normals). Unlike M-SYNTH, fatty breasts are not the easy case here.
- Pixel average precision (0.27) matches round 2 on CBIS-DDSM (0.27), so the sim-to-real gap is consistent across sites.
- Places with p >= cut (one curve): 0.1 -> sensitivity 0.36 at 0.13 false places / image; 0.01 -> 0.68 at 1.6.

## Baseline: released NYU GMIC, zero-shot (`scripts/behavior/score_inbreast_gmic.py`, `gmic_baseline.json`)
Same 107 mass / 67 normal images, same hit rule and place finder (peaks >= 10 mm apart on the map). Round-2 conventions:
image score = mean over the 5 models of max(benign, malignant output); map = mean over models of the max-class saliency,
brought into the same frame. 'fit' resizes the breast into GMIC's 2944 x 1920 window; 'native' does not (as upstream).
Paired differences: 2,000 patient bootstrap replicates.

| metric | A1 L5 (one curve) | GMIC native | GMIC fit |
|---|---|---|---|
| image AUROC, mass vs normal | 0.76 [0.67, 0.84] | **0.84** [0.75, 0.91] | 0.81 [0.71, 0.89] |
| A1 - GMIC AUROC [95% CI] | | **-0.08 [-0.16, -0.01]** | -0.05 [-0.12, 0.02] |
| image AUROC, mass vs non-mass finding | 0.69 | 0.73 | 0.76 |
| top-1 / 3 / 5 place sensitivity (recall) | 0.52 / 0.76 / 0.82 | 0.62 / 0.77 / 0.82 | 0.55 / 0.69 / 0.73 |
| A1 - GMIC top-3 [95% CI] | | -0.01 [-0.13, 0.10] | +0.07 [-0.03, 0.16] |
| top-3: CC / MLO | **0.83** / 0.68 | 0.70 / **0.83** | 0.63 / 0.75 |
| pixel average precision (all / CC) | **0.27 / 0.34** | 0.21 / 0.19 | 0.20 / 0.20 |
| calibrated pixel probabilities | on M-SYNTH only (real O/E 24) | no (saliency, not a probability) | no |

- **Whether there is a mass:** GMIC, trained on real screening FFDM, is better (native AUROC 0.84 vs 0.76; the paired CI
  excludes 0).
- **Where it is:** a tie on top-3 overall; A1 is better on CC (0.83 vs 0.70), the view it was trained on, and GMIC on
  MLO (0.83 vs 0.68). A1's map covers the mass pixels better (pixel AP 0.27 vs 0.21; CC 0.34 vs 0.19): GMIC's saliency is
  coarse (46 x 30 per window).
- Neither gives calibrated probabilities on real images; A1 does on M-SYNTH, which is what the behaviour study uses.
