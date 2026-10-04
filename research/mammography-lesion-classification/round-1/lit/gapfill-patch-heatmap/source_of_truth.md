# Source of truth: gap-fill on patch-classifier heatmaps, prior shift, map calibration, smoothing (round 1)

Survey date: 2026-10-02. Scope: work around the Wu et al. 2019 (IEEE TMI, 10.1109/tmi.2019.2945514,
library id fa1923861569) patch-classifier heatmap, for the user's planned design:

> patch/box probabilities -> prior-shift correction (training prior -> true lesion rate) -> calibration on
> held-out full images -> smoothing (center-weighted kernel) -> probability map with meaningful LOW
> probabilities, validated pixel/patch-wise against CBIS-DDSM ROI masks.

This is the second gap-fill. It sits on top of `../source_of_truth.md` (main dossier) and
`../gapfill-density-ssl/`. It does not repeat either.

## Designation

**Shen et al. 2019 (Sci Rep, 10.1038/s41598-019-48995-4) stays the source of truth** for any
image-level claim: AUROC, patient-level bootstrap CI, paired DeLong, Shen's CBIS-DDSM test patients.
Nothing here changes that.

**Proposed sub-anchor, for the map question only: Mehrtash et al. 2020, IEEE TMI
(10.1109/TMI.2020.3006437, arXiv 1911.13273, read in full).** This is an anchor for the *evaluation
protocol of a calibrated dense probability map*. It is not a mammography baseline to beat. Why:

1. No paper found produces a calibrated lesion-probability map for mammography and evaluates its
   calibration pixel-wise. The NYU lineage (Wu 2019, Wu 2020, GLAM 2021) reports AUC, Dice and PxAP
   only. Those are ranking or overlap metrics and say nothing about whether a value of 0.01 means 1%.
   So no mammography paper can hold this slot. Mehrtash is the strongest peer-reviewed paper (IEEE TMI)
   that defines how to measure calibration of a dense medical map, with a stated statistical test.
2. It handles the problem the user's design runs into: background pixels vastly outnumber lesion
   pixels, so a whole-image ECE is dominated by easy background. Mehrtash reports calibration on
   **two pixel sets**: the whole test image, and **dilated bounding boxes around the foreground**
   (verbatim: "Using bounding boxes removes most of the correct (certain) background predictions from
   the statistics and will lead to a better highlighting of the differences among models").
3. It states its test: "for statistical tests and calculating 95% confidence intervals (CI), we used
   bootstrapping (n=100). P-values of less than 0.01 were regarded as statistically significant."

**Baseline map to beat (mammography): Wu et al. 2019's heatmap recipe** reproduced on CBIS-DDSM:
4-class patch classifier, inverse-frequency class weights, 256 px window, stride ~70 px,
uniform footprint painting and overlap averaging, no calibration. (Spec in
`/home/rongfei/Documents/sypy-library/store/fa1923861569__*/methods.md`.) A second reference map is GLAM
(Liu et al. MIDL 2021) for localization ranking, but GLAM is weakly supervised (image labels) and its
weights are trained on private NYU data, so it is a reference, not a like-for-like baseline.

## Metrics (map level), with how they are computed

From Mehrtash 2020 (read):
- **NLL** and **Brier score**, per pixel, averaged.
- **ECE%**: pixels binned by confidence into M bins; ECE = sum_m |D_m|/N * |Acc(D_m) - P(D_m)|.
  Reported on (a) all pixels of the test images, (b) pixels inside foreground bounding boxes dilated
  by a fixed margin (8 mm in-plane in their MRI tasks).
- Reliability diagrams.

Needed additions, because the user's claim is specifically about LOW probabilities:
- **Adaptive (equal-mass) binning, class-conditional**: Nixon et al. 2019 (arXiv 1904.01685, read)
  show that evenly spaced bins put almost all mass in one or two bins ("only a few bins to contribute
  the most to ECE"), and recommend class-conditional, adaptive binning. For a lesion map whose mass is
  near 0, fixed 10-bin ECE cannot see errors in [0, 0.1]. Use adaptive bins, and report a
  reliability diagram on a log-probability axis restricted to p < 0.1.
- **Expected lesion area check**: Popordanoska et al. 2021 (MICCAI, LNCS 10.1007/978-3-030-87193-2_64,
  arXiv 2112.12560, read) prove that if the predictor is calibrated per image, the sum of pixel
  probabilities is an unbiased estimate of lesion area. So sum(p) vs mask area per image is a direct,
  cheap test of the low end: background mass that is too high inflates it.
- **Localization ranking (secondary, to compare with the NYU lineage)**: GLAM's soft Dice
  Dice = 2*S*G/(S^2+G^2) and PxAP (area under the pixel precision-recall curve), image-level and
  dataset-level (GLAM Appendix E, read).
- **Lesion-level FROC (optional)**: CAMELYON convention, sensitivity at 0.25, 0.5, 1, 2, 4, 8 FPs per
  image, candidate points from non-maximum suppression on the map (Liu et al. 2017, read).

## Validation protocol

- Mehrtash: bootstrap (n=100), p < 0.01, 95% CIs. The passage read does not state the resampling
  unit. **For this project, resample patients**, matching Shen's patient-level bootstrap, because
  pixels and images within a patient are not independent.
- Image-level claims stay with Shen: AUROC + patient-level bootstrap CI + paired DeLong.
- Every calibration or prior-shift parameter (temperature, Platt/BCTS bias, smoothing bandwidth,
  target prior) is fit on a **held-out validation split of patients**. None is fit on the test set.

## Model specification the designers need

**Prior-shift correction (Saerens et al. 2002; Menon et al. 2021).** If the classifier was trained under
effective class prior pi_s and the deployment prior is pi_t, the corrected posterior is
p_t(y|x) proportional to p_s(y|x) * pi_t(y) / pi_s(y), renormalised over all classes. In logit form this
adds log pi_t(y) - log pi_s(y) to each logit. Menon (read): weighting the loss by P(y)^-1 trains
the "balanced" posterior P_bal(y|x) proportional to P(y|x)/P(y), so a Wu-style inverse-frequency-
weighted model has **pi_s ~ uniform (1/4 per class)**. This is the correction the Wu digest derives.
- If pi_t is unknown: the EM procedure of Saerens et al. 2002 (as restated in Alexandari et al. 2020,
  read). Initialise q(y) = training prior. E-step: q(y=i|x_k) proportional to (q(y=i)/p(y=i)) p(y=i|x_k).
  M-step: q(y=i) = mean_k q(y=i|x_k). Iterate.
- **Calibrate before EM.** Alexandari et al. 2020 (ICML) show that EM on uncalibrated outputs fails,
  and that **bias-corrected temperature scaling (BCTS)**, i.e. temperature plus class-specific bias
  terms fit by NLL on held-out data, followed by EM is "hard to beat". The bias terms are exactly what
  absorbs a prior offset. Esuli, Molinari & Sebastiani 2020 (ACM TOIS) find that EM degrades when
  the classifier is not calibrated or when there are many classes.
- Lipton et al. 2018 (BBSE, ICML) estimate pi_t from the confusion matrix. It needs only an invertible
  confusion matrix, not calibration. Use it as the robustness check on the EM estimate.

**Smoothing.** Use a center-weighted window that sums to 1 under the chosen stride: Hann at stride
= half the window (Pielawski & Wählby 2020, read), or nnU-Net's Gaussian importance weighting at half-
patch overlap (Isensee et al. 2021, read). Wu's uniform footprint averaging is the box-window special case.

**Order of operations: a correction to the user's plan.** Popordanoska et al. 2021 prove that "convex
combinations of calibrated classifiers preserve volume estimation, but do not preserve calibration".
Overlap averaging and kernel smoothing are convex combinations. So calibration done *before*
smoothing is not guaranteed to survive smoothing. Sound order: prior-shift correct each window's
softmax, then stitch and smooth, then **fit the final calibration map on the smoothed output**
(held-out patients), then evaluate. Alternatively, keep calibrate-then-smooth but re-check calibration
after smoothing and report both.

## Data caveat that changes what "true lesion rate" means

CBIS-DDSM holds only images with an annotated abnormality; it has no normal screening images. So a
"true lesion rate" estimated on CBIS-DDSM is the **lesion-pixel fraction within lesion-bearing images**,
not screening prevalence. Wu's "negative" class (patches from exams with no biopsy) has no CBIS-DDSM
source. Designs must either (a) drop to 3 classes (malignant / benign / outside) and state that the map
is calibrated conditional on the image holding a lesion, or (b) bring normal images from another public
set and state the domain mix. Either way, pi_t must be written down and justified, not tuned.

Also: CBIS-DDSM ROI masks are coarse outlines. Pixel-wise calibration against them measures agreement
with the outline, not with tumour extent. Report the dilated-box metric (Mehrtash) next to the
whole-image one so readers can see how much depends on outline edges.
