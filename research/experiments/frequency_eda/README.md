# Frequency-domain EDA of A1 misses (INbreast, with M-SYNTH test as reference)

Scripts: `scripts/eda/frequency_misses.py` (features), `scripts/eda/frequency_misses_analyze.py` (comparisons, figures).
Nothing trained, fitted or run on a GPU: outcomes come from cached A1 cell logits. INbreast per-lesion rows stay on the
data drive (`<inbreast>/derived/frequency_eda/`); only aggregates are here. Exploratory: this ranks hypotheses, it tests none.

**Miss rule (both datasets):** breast cells ranked by A1 logit, peaks >= 10 mm apart; missed = no top-3 peak touches the
mass mask dilated 2.7 mm. Matches `score_inbreast` place_rank <= 3 on 96% of images (top-3 rate 0.78 vs 0.76).
**Features (on the standardised frame the model sees):** difference-of-Gaussian band contrast (lesion vs 1-6 mm ring,
/ ring SD) and texture energy (log variance ratio) at 8 scales, sigma 0.085-10.9 mm; 21.8 mm patch power spectra,
slope beta over 0.15-1.5 cyc/mm, power fraction above 2 cyc/mm.

| | INbreast | M-SYNTH test |
|---|---|---|
| lesions (images) | 115 (107) | 1,200 |
| missed (top-3) | 29 (25%) | 66 (5.5%) |

## Findings
1. **Real misses are small masses.** INbreast top-3 found rate by equivalent radius: <=5 mm 0.17 (n=24), 5-8 mm 0.71
   (28), 8-12 mm 1.00 (23), >12 mm 0.975 (40). Median radius missed 4.5 mm vs found 11.1 mm (AUC 0.92 for size alone).
   The suspected large-lesion failure (9 mm under-coverage on M-SYNTH) does not show up as misses; it shows up as
   coverage, which this rule does not score.
2. **Real small masses are missed even though they are as or more conspicuous than M-SYNTH masses the model finds.**
   INbreast masses <=5 mm: median max band contrast 4.0, raw contrast 2.3 ring SDs; M-SYNTH 5 mm (93% found): 1.9 and
   1.2. Yet the model's logit inside missed real masses is negative (median -3.7) vs +6.2 on found M-SYNTH 5 mm masses.
3. **Once size is held roughly fixed, no frequency feature separates missed from found real masses.** Within
   r <= 8 mm (24 found / 28 missed), band contrast, texture energy, spectral slope and high-frequency fraction all have
   AUC 0.35-0.68, none surviving any correction; size-adjusted logistic CIs all span 0 except the peak scale
   (+2.3 [0.6, 5.3] log-odds per SD in the all-view fit; not in CC only). Size nearly separates the classes, so these
   adjusted fits are unstable. Frequency features alone look predictive (Holm p < 0.001 for fine-scale share, peak
   scale, fine-band contrast) only because they encode size.
4. **M-SYNTH misses are a different failure: low contrast and noise.** M-SYNTH missed masses have band contrast near 0
   (median max 0.65 vs 2.2 found; AUC 0.86, size-adjusted CI excludes 0), negative texture energy, and twice the
   high-frequency background power (0.058 vs 0.030; low dose: found rate 0.83 at 20% dose vs 0.99 at 100%). That is a
   classic detectability limit, which is not what goes wrong on real images.
5. **The frequency gap is global, not per lesion.** Background spectral slope: M-SYNTH beta 3.6 (range 2.7-4.1),
   INbreast 2.7 (1.8-3.2); 95% of INbreast images are below the M-SYNTH 5th percentile, for found and missed alike.
   Above ~2 cyc/mm M-SYNTH flattens into a quantum-noise floor while INbreast keeps falling (vendor processing / MTF),
   but INbreast's high-frequency fraction (0.06) is what M-SYNTH has at 40% dose. Real backgrounds carry relatively
   more power at the 1-5 mm scales of small masses than any training image.

## What this suggests (hypotheses, untested)
- The real-data miss problem is "small real masses get no response at all", not "large masses are under-covered" and
  not a per-lesion frequency signature. A plausible mechanism is finding 5: in a background with a shallower spectrum,
  normal structure at 1-5 mm scales outranks small masses, and the model, trained on beta ~3.6 backgrounds, never saw
  that competition.
- Testable without training: (a) re-score INbreast after whitening each image's spectrum toward M-SYNTH's slope
  (a reverse FDA-style test-time transform, round-2 lit `gapfill-frequency-transformer` §4); if small-mass recall rises,
  the slope gap is causal. (b) False peaks that outrank missed small masses: are they at 1-5 mm scales?
- With training (on hold): slope / noise-floor randomisation of M-SYNTH backgrounds; smaller lesions in training.

Caveats: 29 real misses, one dataset (INbreast is a calibration/selection set, not a test set); masses < 3 mm may be
annotation edge cases; the top-3 rule scores detection, not coverage.

## Follow-up: test-time slope reshaping (`scripts/eda/slope_whitening_test.py`, `slope_test_results.json`)
Frozen A1, no fitting. Each INbreast image's spectrum was reshaped in the Fourier domain (0.15-1.5 cyc/mm) toward
M-SYNTH's slope ("toward", median beta 2.71 -> ~3.6) or by the same amount the other way ("away", -> 1.80); identity
reproduces the cached logits (max diff 0.016, fp16). 174 images (107 mass / 67 normal), 115 masses; paired differences
with 2,000 patient bootstrap replicates.

| top-3 recall | identity | toward | away | toward - identity [95% CI] | away - identity [95% CI] |
|---|---|---|---|---|---|
| all masses (115) | 0.75 | 0.81 | 0.41 | +0.06 [+0.01, +0.12] | -0.34 [-0.45, -0.24] |
| <= 8 mm (52) | 0.46 | 0.62 | 0.10 | **+0.15 [+0.05, +0.27]** | -0.37 [-0.53, -0.22] |
| > 8 mm (63) | 0.98 | 0.97 | 0.67 | -0.02 [-0.05, 0.00] | -0.32 [-0.45, -0.19] |
| image AUROC, max logit | 0.76 | 0.78 | 0.69 | +0.02 [-0.03, +0.07] | -0.07 [-0.16, +0.02] |

- Dose-response in the predicted direction: steepening the spectrum toward M-SYNTH recovers small masses (<= 8 mm:
  10 gained, 2 lost; 5-8 mm 0.71 -> 0.93; <= 5 mm 0.17 -> 0.25), flattening it destroys detection at every size.
  Median A1 logit inside small masses: -1.7 -> +0.9 (toward) / -3.7 (away). Both views move (CC 0.55 -> 0.66, MLO 0.35 -> 0.57).
- So the background slope is part of the cause, not all of it: masses <= 5 mm mostly stay missed, and image-level
  AUROC barely moves (false peaks rise along with the masses).
- Caveat: "toward" also boosts low frequencies, i.e. smooth blobs, which favours mass-sized structure in general; the
  "away" arm shows the model is very sensitive to slope, but neither arm isolates slope from blob enhancement.
  INbreast is a calibration/selection set; this is diagnostic, not a test-set result.

## Replication on T-CBIS (`slope_test_results_cbis.json`, `slope_test_{images,lesions}_cbis.csv`): does not replicate
Same script (`--dataset cbis`), Mass-Test all views, phase-0 frame and lesion table (mis-sized masks excluded): 348 images,
365 masses, no normals (no AUROC). CBIS backgrounds sit closer to M-SYNTH: median beta 3.04 (5-95%: 2.63-3.35), so
"toward" shifts beta by ~0.57 (INbreast ~0.9).

| top-3 recall | identity | toward | away | toward - identity [95% CI] | away - identity [95% CI] |
|---|---|---|---|---|---|
| all masses (365) | 0.53 | 0.47 | 0.45 | **-0.06 [-0.10, -0.03]** | -0.08 [-0.12, -0.04] |
| <= 8 mm (277) | 0.49 | 0.42 | 0.39 | **-0.07 [-0.11, -0.03]** | -0.10 [-0.15, -0.07] |
| > 8 mm (88) | 0.65 | 0.61 | 0.64 | -0.03 [-0.12, +0.04] | -0.01 [-0.11, +0.07] |
| CC (170) | 0.61 | 0.55 | 0.54 | -0.06 [-0.11, -0.01] | -0.07 [-0.13, -0.01] |

- Steepening hurts on CBIS (<= 8 mm: 6 gained, 26 lost), also in the images with the largest gap (beta < 3.0: 0.52 ->
  0.44). Any reshaping in either direction costs recall, i.e. the model prefers each dataset's own spectrum.
- What does replicate is the size pattern: masses <= 5 mm are found 19% of the time on CBIS (17% on INbreast).
- CBIS is worse than INbreast (0.53 vs 0.75) although its slope is closer to M-SYNTH, so the slope gap does not explain
  real-data misses in general. The INbreast gain is better read as dataset-specific (blob enhancement on FFDM, or a
  larger gap), not a general fix. Caveats: digitized film (grain and scanner MTF enter beta), loose CBIS ROI masks.
