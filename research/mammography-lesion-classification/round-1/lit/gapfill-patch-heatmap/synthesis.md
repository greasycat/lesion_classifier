# Synthesis: patch heatmaps, prior shift, map calibration, smoothing (gap-fill 2, round 1)

Read with `source_of_truth.md` (anchor and protocol) and `literature_matrix.md` (one row per paper).

## Scope (Step 1)

- **Under survey**: turning a patch/box classifier into a pixel probability map whose low values mean
  something. The chain is prior-shift correction, then calibration, then smoothing, validated against
  CBIS-DDSM ROI masks.
- **Baseline**: Wu 2019's heatmap. Uniform 4-class prior through inverse-frequency weights, box-window
  averaging, no calibration.
- **Decisive result**: on held-out CBIS-DDSM patients, the new map has lower NLL, Brier and adaptive
  ECE than Wu's map, both on whole images and on dilated lesion boxes, with patient-level bootstrap CIs.
  It also keeps localization ranking (PxAP, soft Dice) no worse, and per-image sum(p) tracks mask area.

## Convergence streams

1. **Patch-map pipelines are one recipe with three free choices**: how patches are sampled (the class
   prior), how overlapping outputs are combined, and how the map is reduced to a score. Wu 2019
   (NYU, 4 classes, inverse-frequency weights), Wang 2016 (tumour/normal plus hard-negative mining),
   and Liu 2017 (50/50 class sampling, centre-region labels, max-pooled slide score) all train under an
   **enriched or balanced prior** and none corrects it back. Their maps are judged only by ranking:
   AUC, FROC, Dice and PxAP. Kamnitsas 2017 names the consequence: equal per-class sampling "biases the
   classifier towards rare classes and may result in over-segmentation". That is exactly the
   inflated background the user wants to remove.
2. **The prior correction is settled theory; the practice point is calibrate first.** Saerens 2002
   gives the posterior re-weighting and EM. Menon 2021 shows that inverse-frequency loss weighting
   trains P_bal(y|x) proportional to P(y|x)/P(y), so Wu's effective training prior is uniform.
   Alexandari 2020 and Esuli/Molinari/Sebastiani 2020 agree from opposite directions that EM works
   only on calibrated outputs. BCTS, whose class-bias terms soak up prior offsets, is the recommended
   pre-step. BBSE (Lipton 2018) is the check that does not need calibration.
3. **Dense-map calibration needs metrics that do not drown in background.** Mehrtash 2020 (bounding-box
   subsets), Nixon 2019 (adaptive, class-conditional bins), Jungo 2019 (per-subject vs dataset-level),
   and Popordanoska 2021 (per-image area check) all say the same thing in different ways: a global ECE
   over all pixels says little about the rare class or the low end.
4. **Centre-weighted stitching is standard and better than box averaging for quality**: nnU-Net (Gaussian
   weighting, half-patch overlap) and Pielawski 2020 (Hann at half-window stride). Wu's uniform
   footprint averaging is the box-window case these papers improve on.

## Disclosed contradictions

- **Smoothing vs calibration (direct consequence for the user's order).** nnU-Net and Pielawski show
  weighted averaging improves segmentation quality. Popordanoska proves averaging calibrated
  predictors does **not** preserve calibration, though it does preserve expected area. Moderating
  variable: *where calibration is fit*. Fit it after smoothing, on the smoothed map, or re-verify after
  smoothing. The user's plan (calibrate, then smooth) is exposed here.
- **Connected components vs NMS for lesion candidates.** Wang 2016 thresholds at 0.90 and takes
  connected components. Liu 2017 uses NMS and reports that connected components give 1-5% FROC gain
  only when FROC < 80%, and are threshold-sensitive. Moderating variable: detector strength.
- **EM is "hard to beat" (Alexandari) vs EM "degrades" (Esuli et al.).** These are consistent once
  calibration and number of classes are taken into account. Alexandari calibrates with BCTS first.
  Esuli et al. find failure with uncalibrated learners and many classes. With 3-4 classes and BCTS,
  the Alexandari regime applies.
- **Dataset-level vs subject-level calibration (Jungo).** A map can pass global ECE and fail per image.
  Popordanoska's unbiased-area guarantee needs *per-image* calibration. Report both.

## Protocol flags in the surveyed work

- **Test-set threshold selection**: Wang 2016's heatmap threshold of 0.90 has no stated selection
  procedure in the text read. Ribli 2018 sets example thresholds "at sensitivity = 0.9" on INbreast
  test for illustration figures only. Its AUC and FROC are threshold-free. GLAM and Wu 2020 select on
  validation, which is sound.
- **Split unit**: Agarwal 2019 (patch CNN, CBIS -> INbreast, 5-fold CV) could not be audited, as only
  the abstract was available. INbreast has several images per patient, so check whether folds are
  patient-exclusive before citing its numbers. The general flaw for CBIS-DDSM patch work is
  image-level or patch-level random splits that put patches from the same breast or patient in
  train and test. No paper documenting it surfaced in the MCP searches (see gaps). This dossier gives
  no number for its size.
- **Private data**: Wu 2019, Wu 2020 and GLAM are all on the NYU private dataset. None reports on
  CBIS-DDSM or INbreast masks, so there is no published CBIS-DDSM number for a Wu-style heatmap.
  The project has to reproduce the baseline itself.
- **Dataset fact that changes the design**: CBIS-DDSM has no normal images (curated DDSM subset with
  abnormalities). Wu's "negative" class and any screening-prevalence prior cannot be estimated there.
  See `source_of_truth.md`, Data caveat.

## Novelty: does anything already make a "calibrated patch probability map with meaningful low values"?

**Not in what this survey found.** The pieces exist separately:
- Patch-classifier maps in mammography (Wu 2019; Wu 2020; Agarwal 2019; Kooi 2017) and pathology
  (Wang 2016; Liu 2017). None corrects prior or calibrates; all are evaluated by ranking metrics.
- Weakly supervised mammography maps (GMIC, already held; GLAM). These are saliency, scored by Dice
  and PxAP, not calibrated.
- Calibration of dense maps (Mehrtash; Ding LTS; Jungo; Popordanoska). These cover segmentation
  networks on MRI, not patch classifiers, and not mammography.
- Prior-shift correction (Saerens; Lipton; Alexandari; Menon). These are image-level classifiers;
  none applies the correction per window before stitching.

The combination is: per-window prior correction from an enriched training prior to a stated target
prior, then centre-weighted stitching, then calibration of the stitched map, then pixel-wise
calibration evaluated against public lesion masks with adaptive binning and the area check. It
appears unreported, at least for mammography. This is a modest, method-assembly novelty, not a
new algorithm. The defensible contribution claim is *"the first calibrated, prior-corrected lesion
probability map for mammography, with a calibration evaluation of the low-probability region"*. Before
that claim goes outward it needs `/audit-claims` PRIOR-ART checks, because (i) the semantic-scholar
searches for "calibrated heatmap mammography" were rate-limited and returned nothing, and (ii) the
search did not cover detection-calibration work (e.g., calibrated object-detector scores in medical
imaging), which is the closest unexplored neighbour.

## Gap map

| Searched for | Found? | Matters? |
|---|---|---|
| Calibrated lesion probability map, mammography | No (openalex, arXiv, Europe PMC; Semantic Scholar returned empty, likely rate-limited) | Yes. It is the novelty claim; re-check before publishing |
| Paper documenting patient-level leakage in CBIS-DDSM patch classification | No (arXiv query; Semantic Scholar empty) | Medium. The flaw is well known in practice but uncited here; do not assert a magnitude |
| Wu-style heatmap evaluated on CBIS-DDSM / INbreast pixel masks | No | Yes. The baseline must be reproduced by the project |
| Calibration of detector (box) scores in medical imaging | Not searched | Medium. The user's design allows "box probabilities"; next gap-fill if boxes are used |
| CRF post-processing on mammography maps | Not found; Kamnitsas covers CRF in MRI | Low |
| Kooi 2017 full text | Paywalled | Low. The abstract supports its row |

## Search record (reproducibility)

- Library first: `sypy find` on patch heatmap mammography, label shift, prior shift, calibration
  segmentation, camelyon, metastases gigapixel, sliding window, GLAM, Ribli, Kooi, temperature
  scaling, BBSE, Saerens, probability map, Shen globally, weakly supervised localization mammography.
  Only Guo 2017 (3bbd2b636711), Wu 2019, Lotter and GMIC were hits, all already held.
- Internet (paper-search MCP only): arXiv, Semantic Scholar (several empty responses), Crossref,
  OpenAlex, Europe PMC, PubMed, CORE, CiteSeerX, BASE. Queries: GLAM / globally-aware MIL; weakly
  supervised high-res segmentation mammography; Ribli lesions mammograms; CAMELYON metastatic;
  gigapixel metastases; BBSE; bias-corrected calibration label shift; Saerens adjusting outputs;
  logit adjustment; segmentation calibration Mehrtash; local temperature scaling; reliability of
  uncertainty segmentation; calibrated predictors volume; measuring calibration; nnU-Net; Hann windows
  patch segmentation; DeepMedic CRF; Agarwal mass detection; Kooi large-scale CAD; reducing
  false-positive biopsies; calibration lesion probability heatmap mammography; CBIS-DDSM leakage;
  label shift medical prevalence.
- Inclusion: peer-reviewed or canonical/highly cited, with a method or evaluation that transfers to
  the patch-map pipeline. Exclusion: low-citation application papers, anything already in the library.
- Unpaywall and Sci-Hub were not used. No email was sent to any service.
