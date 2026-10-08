# Source of truth — round 2 (sim-to-real gap fill)

Read with `literature_matrix.md` and `synthesis.md` in this folder. Round-1 anchors live in
`../../round-1/lit/source_of_truth.md`; nothing here replaces them.

## Decision

**Keep the round-1 anchors. Add one method anchor for the sim-to-real arm. No paper qualifies as a
sim-to-real source of truth for mammography.**

| Role | Paper | Why |
|---|---|---|
| Image-level reference (unchanged) | Shen et al. 2019, Sci Rep (library `1994a4ab424b`) | Real-data protocol on CBIS-DDSM: AUROC, patient-level bootstrap CI, paired DeLong |
| Map-calibration reference (unchanged) | Mehrtash et al. 2020, IEEE TMI (library `e06ad87275ea`) | Pixel NLL/Brier/ECE on the whole image and on dilated lesion boxes |
| **New: sim-to-real method anchor** | Gao, Killeen, ... Unberath 2023, *Nature Machine Intelligence* 5:294 (doi 10.1038/s42256-023-00629-1; arXiv 2206.06127, "SyntheX") | The only reputable X-ray paper found that tests synthetic-only training against a **precisely matched** real-data control and ablates simulation realism, domain randomization (DR) and domain adaptation (DA) one at a time |
| Closest mammography evidence (not an anchor) | Cha et al. 2020, *J Med Imaging* 7(1):012703 (FDA, MC-GPU/VICTRE-type synthetic mammograms) | Same CBIS-DDSM mass test set as this project: 361 images, 378 masses. But it trains on real + synthetic mixtures, measures detection FROC, and its full text could not be fetched |

**Why there is no mammography sim-to-real source of truth.** The search (see `synthesis.md` §Search)
found no peer-reviewed paper that trains a mammography lesion classifier, detector or map on
VICTRE/M-SYNTH (or any physics simulation) alone and reports its performance on real mammograms.
- Cha 2020 only *augments* real training data with synthetic data.
- Van Camp 2025 (JMI) is the only synthetic-only → real result found. It covers contrast-enhanced
  mammography, uses lesions inserted into **real** backgrounds, and studies calcifications.
- M-SYNTH itself (Sizikova 2023, held) evaluates in silico only. Round 1 already flagged this.

So a round-2 real-data number from an M-SYNTH-trained model is new evidence, with no published
baseline to compare against. This is reported as a gap, not filled with the nearest paper.

## What SyntheX mandates (method anchor), verbatim where possible

- **Design.** "Precisely matched" synthetic and real datasets: the same specimens, the same C-arm
  poses, and the same annotations rendered in simulation. This separates the domain gap from data
  differences.
  - Project analogue: compare models with and without each mitigation **on the same real test images,
    with all else held fixed**. A matched real-trained control is not available for M-SYNTH.
- **Factors ablated.**
  - Simulation realism: naive vs heuristic vs realistic (DeepDRR).
  - DR: regular vs strong.
  - DA: CycleGAN (pixel level) vs ADDA (feature level).
- **Regular DR** (applied every iteration):
  - Gaussian noise, σ ∈ (0.005, 0.1) × intensity range.
  - Gamma, γ ∈ (0.7, 1.3).
  - 90% random crop.
- **Strong DR** (one or more per sample):
  - Inversion, max(x) − x.
  - Impulse, pepper or salt noise on 10% of pixels.
  - Random affine warp.
  - Linear, log or sigmoid contrast.
  - Gaussian blur (σ = 3.0) or average blur (kernel 2×2 to 7×7).
  - Box corruption.
  - Pixel dropout of 1–10%, or a rectangle covering 2–5% of the image.
  - Sharpening or embossing.
  - Average, max, min or median pooling.
- **Findings (quoted from the Discussion).**
  - "Physics-based, realistic simulation of training data ... results in models that generalize
    better to the real data domain compared to models trained on less realistic, i. e., naïve or
    heuristic simulation paradigms."
  - "Realistic simulation combined with strong domain randomization (SyntheX) performs on a par with
    both, the best domain adaptation method (CycleGAN with domain randomization) as well as real data
    training."
  - Scaled-up synthetic training beat the Real2Real baseline on hip landmarks: 6.29 ± 6.29 mm,
    p = 0.032. CycleGAN gave 6.59 ± 7.25 mm.
  - "ADDA with strong DR shows deteriorated performance than regular DR."
- **Metric and test.** Task metrics (landmark error in mm, Dice) on real images. Comparisons used
  paired tests per specimen (p = 0.032 above), with leave-one-specimen-out cross-validation.
- **Scope limits.**
  - The tasks are hip landmarks, robotic tool detection and COVID lesion segmentation. None is
    mammography.
  - Bone and metal contrast is far higher than the contrast of a soft-tissue mass. Whether
    "realistic + strong DR ≈ DA" holds for subtle masses is untested.

## Protocol the round-2 experiments must obey

1. **Baseline to beat (real data).** The round-1 arm A (calibrated centre-pixel patch map) and arm B
   (calibrated GMIC), trained on M-SYNTH and applied **without adaptation**. A mitigation counts as a
   win only if it beats this unadapted model on the same real images.
2. **Task must match the training label.** M-SYNTH teaches *mass presence*, not malignancy, so the
   round-1 real test (benign vs malignant) measured the wrong task. Round-2 real metrics:
   - (a) **Localization within lesion-bearing images:** pixel AUROC / PxAP and mass-mask hit rate on
     CBIS-DDSM Mass-Test ROI masks. This needs no normals.
   - (b) **Image-level presence AUROC:** needs real normal images. CBIS-DDSM Mass-Test and the CMMD mass
     subset contain **no normals**. Candidate sources of normals:
     - CDD-CESM low-energy images (751 normal images, masks for findings).
     - VinDr-Mammo BI-RADS 1 (held).
     - EMBED (access-controlled).
     - INbreast (dataset facts not verified here).
   - (c) **Map calibration on real images,** reported with a stated caveat. CBIS ROI outlines are coarse.
     13 CBIS masks have the wrong size (round-1 prep). Pixel-level calibration on CBIS is therefore
     approximate and must be labelled as such.
3. **Statistics.** Keep Shen's protocol for image-level comparisons:
   - AUROC with a 2,000-sample patient-level bootstrap CI.
   - Paired DeLong between mitigations on identical images.
   For pixel metrics, use a patient-level bootstrap of the paired difference, as in round-1 unseen
   validation.
4. **No test-set fitting.** Every adaptation statistic must come from a real split disjoint from the
   real test patients:
   - BN statistics.
   - CycleGAN target images.
   - Prevalence estimates (EM/BBSE).
   - Calibration temperatures.
   - Thresholds.
   For CBIS-DDSM this means splitting the official *training* set by patient into an unlabelled adapt
   pool. For CMMD, split by patient.
5. **Calibration claims on real data.** A map calibrated on M-SYNTH is *not* calibrated on real images
   until checked against real labels. Ovadia 2019: temperature-scaled ECE "increases significantly as
   the shift increases". Report real-data NLL/Brier/ECE alongside the in-silico numbers. Never
   substitute in-silico numbers for real-data numbers.
