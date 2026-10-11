# Source of truth: gap-fill 3, recent (2023-2026) work on lesion maps, dense calibration, prior shift, risk control

Survey date: 2026-10-02. Window: published or posted 2023-01-01 to 2026-10.
Extends `../gapfill-patch-heatmap/` (read that first). It does not repeat it or `../`, `../gapfill-density-ssl/`.

The design under test (unchanged):

> Wu-2019-style patch classifier -> prior-shift correction (calibrate, then EM, as a log-prior logit shift)
> -> centre-weighted (Gaussian/Hann) stitching -> calibrate the smoothed map -> lesion probability map
> whose LOW values mean something. Map evaluation: pixel NLL / Brier / ECE (whole image + dilated lesion
> boxes), adaptive bins, reliability for p < 0.1, per-image calibration, PxAP. Image level: AUROC +
> paired DeLong vs Shen 2019.

## Designation

**Shen et al. 2019 (Sci Rep) stays the source of truth** for every image-level claim. Nothing here
touches it.

**Mehrtash et al. 2020 (IEEE TMI) stays the sub-anchor for map calibration. Nothing in 2023-2026 displaces it.**
Reasons, from what was read:

1. **No 2023-2026 mammography or DBT paper calibrates a lesion map, or evaluates one pixel-wise for
   calibration.** The newest NYU work, Park et al. 2024 (IEEE TMI, 3D-GMIC, read in full), still scores
   its maps with DSC and PxAP only. A grep of the full text finds no "calibrat". Mammography XAI evaluations
   (Cerekci 2024 Eur J Radiol; Jiang 2024 Sci Rep; Camurdan 2025 Insights Imaging) use the
   Pointing Game, SIM/KLD or box-overlap ratio. None of them is a calibration metric. So no mammography paper can take the slot.
2. **The strongest recent dense-calibration paper, Barfoot et al. 2026 (IEEE TMI 45(7), read), supports
   Mehrtash's protocol and does not replace it.** It adds a training loss (mL1-ACE), per-image
   ("dataset reliability histograms") evaluation, and an explicit critique of ECE in background-dominated
   volumes. It is about training-time calibration of U-Nets on ACDC/AMOS/KiTS/BraTS. It also *excludes background*
   from reported metrics, which is the opposite of what the user needs for low probabilities. Use it as the
   **metric companion** to Mehrtash, not as a replacement.
3. **Metrics Reloaded (Maier-Hein et al. 2024, Nature Methods) and its pitfalls paper (Reinke et al. 2024,
   Nature Methods)** now set the field's metric guidance. Both were read. They do not define a dense-map calibration protocol. They
   (a) list BS, CWCE, ECE, ECE-KDE and KCE as calibration metrics, (b) warn that calibration-error
   estimators are biased at small sample size, and (c) record that some consortium members argued for
   assessing calibration "solely on proper scoring rules (such as the Brier Score)". Cite them for the
   *choice* of NLL/Brier as primary metrics and ECE as secondary.

**Proposed secondary anchor for the prior-shift step (new): Sun, Murphy, Ebrahimi & D'Amour 2023,
NeurIPS ("Beyond Invariance: Test-Time Label-Shift Adaptation", TTLSA; arXiv 2211.15646, read).**
At image level it is the same chain the user plans per window:
- train with **logit adjustment** to a balanced prior, "log(pb(m|x)) = log(ps(m|x)) - log(ps(m))", then
  recover the source posterior ps(y,z|x) proportional to pb(y,z|x) ps(y,z);
- **calibrate with BCTS** (Alexandari et al.), "ps(m|x) proportional to exp(l(x)_m / T + b_m)", fitted on a labelled source
  validation set ("we have found it important to perform an explicit calibration step");
- **EM** on unlabelled target data to estimate pt(y,z), then re-weight: "pt(y,z|x) proportional to
  ps(y,z|x)/ps(y,z) * pt(y,z)".
- It is evaluated on CheXpert, a medical dataset, and includes an ablation that removes calibration (Fig. 6, CheXpert).
This is a 2023 top-venue confirmation of "calibrate, then EM" in medical imaging. It is image-level only,
not dense.

**Clinical-imaging companion for prevalence: Godau et al. 2023 (MICCAI, LNCS 10.1007/978-3-031-43898-1_38;
arXiv 2303.12540, read).** Its workflow: (1) estimate the deployment prevalence from records or
epidemiology, then (2) run "affine scaling" f(phi(x)) = phi(x)/t + b, fitted with cross-entropy weights
w(k) = P_dep(k)/P_cal(k). Its first finding: "Prevalence shifts lead to miscalibration. A weight-adjusted
affine re-calibration based on estimated deployment prevalences compensates for this effect." It also
reports that plain temperature scaling "is not sufficient under prevalence shifts". Of the 53 papers it
audited (2020 to March 2023), "only one explicitly mentioned re-calibration". Image-level, 30 tasks, code public.

## What changes for the design (consumed by `/scaffold-experiment`)

- **Calibrator family.** The pre-EM calibrator must have a per-class bias (BCTS / affine scaling), not
  temperature alone. Two independent 2023 papers say this: Godau (MICCAI) and Sun (NeurIPS). It matches the earlier
  Alexandari 2020 finding.
- **Known vs estimated target prior.** Godau plugs in a *known* deployment prevalence through calibration
  weights. Sun/Alexandari *estimate* it by EM. CBIS-DDSM has no normal images (see the main dossier), so the
  target prior inside a CBIS image cannot be a screening prevalence. Report both: (a) EM-estimated per-window
  prior on held-out CBIS images, and (b) a stated-prevalence variant following Godau. Do not tune the
  stated prevalence on test.
- **Primary map metrics.** NLL and Brier are the primary metrics (proper scoring rules; Metrics Reloaded debate). ECE is
  secondary and reported with adaptive bins. Barfoot 2026 recommends ACE-style equal-weight-per-bin
  averaging and per-image reliability. Its own reports exclude background, so the user must report
  background-including and lesion-box subsets separately (Mehrtash protocol).
- **Detection-score calibration does not substitute for map calibration.** Detection calibration is defined
  over *predicted* boxes, with precision in place of accuracy (Popordanoska 2024 WACV; Kuzucu 2024 ECCV).
  A missed lesion has no box, so it enters only the accuracy term (LRP), never the calibration error. So box
  calibration cannot certify "no confident zero on a rare lesion". The pixel map can.
- **Optional risk-control layer.** Conformal risk control (Angelopoulos et al., ICLR 2024) controls the
  expected per-image FNR of the thresholded map, E[1 - |Y ∩ C_lambda|/|Y|] <= alpha. It assumes exchangeable
  calibration images. As written it is defined on lesion-containing images (|Y| > 0). It is a *marginal*
  guarantee over images, not per image or per lesion. Kandinsky (CVPR 2024) and AA-CRC (AISTATS 2025)
  move toward region- or covariate-conditional guarantees.

## Validation protocol (unchanged in source; the recent work adds two checks)

- Image level: Shen 2019's protocol, AUROC with patient-level bootstrap CI and paired DeLong (main dossier).
- Map level: Mehrtash 2020's protocol, NLL / Brier / ECE on whole image and dilated lesion boxes,
  bootstrap CIs (see `../gapfill-patch-heatmap/source_of_truth.md`).
- Added from the recent work:
  1. **Per-image calibration summary** (Barfoot 2026 "dataset reliability histograms": aggregate of
     per-image reliability diagrams). This makes the Jungo/Popordanoska per-subject point operational.
  2. **Calibrator ablation**: temperature-only vs bias-included (BCTS/affine) before EM, as in Sun 2023's
     no-calibration ablation and Godau 2023's TS-vs-affine comparison.

## Reported numbers a replication can lean on

- Park 2024 (3D-GMIC, NYU Combo v1 test, weakly supervised maps vs radiologist segmentations of biopsied
  lesions). Table V, mean ± sd of five best models: FFDM DSC(M) 0.193 ± 0.019, PxAP(M) 0.100 ± 0.016.
  Synthetic 2D DSC(M) 0.166, PxAP(M) 0.092. DBT max-projected DSC(M) 0.150, PxAP(M) 0.065. Image-level AUC
  for 3D-GMIC on DBT 0.831 (95% CI 0.769-0.887). The maps are private-data and weakly supervised, so these numbers
  show how low malignant PxAP is for GMIC-family maps. They are not a CBIS-DDSM baseline.
- Cerekci 2024 (abstract only): Pointing Game on cancer mammograms, Grad-CAM 0.41, Grad-CAM++ 0.30, Eigen-CAM 0.35.
- Barfoot 2024 MICCAI: mL1-ACE cut average and maximum calibration error by 45% and 55% on BraTS 2021 at
  Dice 87%.
- CRC (Angelopoulos, polyp segmentation, PraNet, n = 1000 calibration images, alpha = 0.1): mean realised FNR
  0.0987 ± 0.0114 over 1000 splits.
