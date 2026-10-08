---
sidebar_position: 6
title: How it works
---

# How it works

## From image to probability

1. **Classify.** The network scores every 2.7 mm cell of the image, judging it from the ~2.2 cm around it. It was trained
   on lesion and normal patches in equal numbers, so raw scores assume lesions are as common as normal tissue.
2. **Shift to the prevalence.** Bayes' rule replaces that 50/50 assumption with the real pixel-level rate implied by the
   declared prevalence.
3. **Correct.** A monotone curve, fitted on held-out images of the same breast density, makes "30 %" right about 30 % of
   the time.

Every step keeps the order of the cells, so the hottest spot and the top-k places never depend on the prevalence.

## Calibration modes

| `--calib` | |
|---|---|
| `density` (default) | one correction curve per breast density (fatty, scattered, heterogeneous, dense) |
| `pooled` | one curve for all; calibrated on average, but over-states p in fatty and under-states it in dense breasts |

## Performance on M-SYNTH test images

| | |
|---|---|
| lesion vs no lesion, per image (AUROC, 10 % prevalence) | 0.93 |
| lesion among the top 3 places (10 % prevalence) | 94 % |
| calibration: observed / predicted lesion pixels, per breast density (50 % prevalence) | 0.95–1.02 |

## Limits

- Calibrated for **M-SYNTH** CC views. On real mammograms (INbreast) the ranking partly carries over but the
  probabilities do not.
- Weakest on small, low-contrast lesions in dense breasts.
- GPU and CPU results differ by up to 0.001 in p (half precision on GPU); use one device for a stimulus set.
