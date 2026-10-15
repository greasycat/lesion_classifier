---
slug: /
sidebar_position: 1
title: Overview
---

# Lesion heatmaps on M-SYNTH

`msynth_heatmap` turns an M-SYNTH mammogram into a **calibrated lesion probability map**: every pixel gets
*p = P(this pixel is lesion)*, honest for a stimulus set with a declared lesion prevalence. It can also return the
**top-k places**: the most likely lesion spots, each with a probability and a bounding box.

![Heatmap of a dense breast at 10 % prevalence, with the true lesion outlined](/img/examples/render_figure.png)

- **Model:** a ResNet-18 patch classifier (GMIC trunk) trained on M-SYNTH, run over the whole image (one score per 2.7 mm cell).
- **Calibration:** scores are moved to the declared prevalence and corrected with a curve fitted on held-out images,
  separately for each breast density.
- **Outputs:** heatmap images for inspection or for participants, raw maps, and per-image tables.

[Quick start →](quick-start) · [Browse examples in the viewer](pathname:///lesion_classifier/viewer/index.html) · [A1 on real mammograms, with concept-model and Mammo-FM second opinions](pathname:///lesion_classifier/candidates/index.html)
