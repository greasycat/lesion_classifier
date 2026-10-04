# Source of truth: gap-fill on density / semi-supervised / OOD / calibration (round 1)

Survey date: 2026-10-02. Scope: the user's idea of a classifier that "optimizes for an underlying
probability density, could be semi-supervised". This is a gap-fill on top of the main dossier in
`../` (`../source_of_truth.md`, `../literature_matrix.md`, `../synthesis.md`). It does not repeat that survey.

## Designation: the anchor does not change

**Shen et al. 2019 (Sci Rep, DOI 10.1038/s41598-019-48995-4) stays the source of truth.** The baseline,
the metric (AUROC with a patient-level bootstrap CI, paired DeLong) and the test set (Shen's CBIS-DDSM
test patients, then CMMD/INbreast as external tests) all stay as `../source_of_truth.md` defines them.

**Why no sub-anchor.** No paper in this survey meets all four conditions that would justify a separate
anchor: (1) semi-supervised or density-based, (2) benign vs malignant on public mammography,
(3) a patient-level split, (4) a comparison against a strong, tuned, fully-supervised baseline.
- The closest mammography SSL paper, Calderon-Ramirez et al. 2022 (MBEC; arXiv 2107.11696), tests on a
  private Costa Rican target set with **14 positive images from 4 patients**. Its metric is G-Mean, not AUROC.
- BRAIxDet (MedIA 2024) is semi-supervised **detection** (mAP, Recall@0.5 FPPI), not classification.
- Tang et al. 2026 (JIIM) reports INbreast AUC 0.872. Its full text is paywalled, so only the
  abstract was verified.
Promoting any of these to anchor would mean filling the slot with the nearest paper, which the
protocol does not allow.

## What the SSL/density arm must add to Shen's protocol

Shen's protocol fixes the metric and the test set. It does not say how to judge a semi-supervised
or density-based model fairly. That part comes from the **SSL evaluation protocol of Oliver et al.
2018** ("Realistic Evaluation of Deep Semi-Supervised Learning Algorithms", NeurIPS 2018, arXiv
1804.09170, read in full). Any SSL or density arm in this project must meet these requirements,
quoted from Section 3:

- **P.1 Shared implementation**: compare SSL methods using the same underlying model.
- **P.2 High-quality supervised baseline**: "A natural baseline to compare against is the same
  underlying model (with modified hyperparameters) trained in a fully-supervised manner using only
  D" (D = the labeled set). Give it the same tuning budget (Oliver used 1000 trials per method). Oliver's own finding: "We find the gap between the
  fully-supervised baseline and those obtained with SSL is smaller in our study than what is
  generally reported in the literature" (CIFAR-10 at 4000 labels: Π-model 20.26% → 16.37% error in
  their study, against a reported 34.85% → 12.36%).
- **P.3 Comparison to transfer learning**: Oliver found ImageNet-pretrained fine-tuning reached
  12.09% error, "a lower error rate than any SSL technique achieved using this network". For this
  project, the transfer comparators are the ImageNet-initialised Shen pipeline and the mammography
  foundation models already in the library (Mammo-CLIP, MaMA, Mammo-FM, VersaMammo).
- **P.4 Class-distribution mismatch**: "adding unlabeled data from a mismatched set of classes can
  actually hurt performance compared to not using any unlabeled data at all". In mammography, the
  unlabeled pool (screening normals from VinDr, CMMD or EMBED) has a different class mix and comes
  from different scanners than CBIS-DDSM ROIs.
- **P.5 Vary the amount of labeled and unlabeled data.**
- **P.6 Realistically small validation sets**: hyperparameters must be tuned on a validation set
  no larger than the labeled set.

So the comparison for any new density/SSL model is:

| Arm | What it is |
|---|---|
| A0 | Shen End2end (released weights), as in `../source_of_truth.md` |
| A1 | Same backbone, fully supervised on the same labeled subset, tuned to the same budget (P.2) |
| A2 | Same backbone initialised from a mammography foundation model, fine-tuned on the labeled subset (P.3) |
| A3 | The SSL/density model, with unlabeled data whose source and class mix are reported (P.4) |

Metric: AUROC with a patient-level bootstrap 95% CI, plus paired DeLong A3 vs A1 and A3 vs A2 on
the same test patients. Report label fractions (P.5).

## Secondary metrics this arm needs, with their sources

- **Calibration**: Expected Calibration Error (ECE) and reliability diagrams, with temperature
  scaling as the reference post-hoc fix. Guo et al. 2017 (ICML; arXiv 1706.04599, read): ECE is
  defined in their Eq. 3, and "temperature scaling – a single-parameter variant of Platt Scaling – is
  surprisingly effective at calibrating predictions". Any density-based model that claims better
  calibration has to beat **temperature-scaled** A1, not raw A1. JEM's calibration claim
  (Grathwohl et al. 2020) is made against an uncalibrated baseline, and the paper names Platt
  scaling (Guo 2017) only as an alternative.
- **Threshold transfer under scanner/software shift**: de Vries et al. 2023 (Radiology: AI, DOI
  10.1148/ryai.220146, read). A commercial AI with a prespecified threshold recalled 48.3% of women
  on a new site's Hologic data. Site-specific threshold calibration brought this to 13.0%. A
  mammography software upgrade then raised recall rates about threefold, "requiring per–software
  version thresholds". When a claim concerns external tests, report sensitivity at a fixed
  specificity using a threshold set on the source data, as well as AUROC.
- **OOD detection, if claimed**: AUROC of ID vs OOD. The test must include a near-OOD set (another
  scanner or site), not only far-OOD sets such as natural images or implants. Nalisnick et al. 2019
  (ICLR, read) is the mandatory negative control. Flows, VAEs and PixelCNNs trained on CIFAR-10
  "assign a higher likelihood" to SVHN. Raw pixel likelihood therefore cannot be assumed to flag
  shifted mammograms.

## Data-split caveat

The orchestrator's note says "official CBIS-DDSM patient-level split". The main dossier
(`../source_of_truth.md`) records that **Shen used his own stratified 85/15 patient-level split, not
the official CBIS-DDSM train/test split**. The meta-repository reuses Shen's test patients. The
round needs one split, stated explicitly. If the SSL arm uses the official split, A0 has to be
re-scored on it, and the numbers cannot then be compared with Shen's published 0.88/0.91.
