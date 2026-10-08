# Synthesis: gap-fill 3, recent work (2023-2026)

Read with `source_of_truth.md` and `literature_matrix.md` in this folder, and with `../gapfill-patch-heatmap/`.
That earlier survey stopped at 2021. This one covers 2023-01 to 2026-10 only.

## Scope (Step 1)

- **Under survey**: whether 2023-2026 work already does, or changes how to do, the user's chain: patch
  classifier -> prior correction (calibrate, then EM) -> centre-weighted stitching -> calibrate the smoothed map
  -> a lesion map with meaningful low values.
- **Baseline**: unchanged. Wu-2019 heatmap reproduced on CBIS-DDSM (map), Shen 2019 (image).
- **Decisive result**: unchanged. Lower NLL/Brier/adaptive ECE than the Wu map on whole images and dilated
  lesion boxes, with no loss of PxAP, and with image AUROC not worse than Shen by paired DeLong.

## Convergence streams

1. **Mammography maps are still judged on ranking and overlap, never on calibration.** NYU's newest map work,
   3D-GMIC (Park 2024, IEEE TMI), reports DSC and PxAP. Its malignant PxAP is only 0.065-0.100, which shows
   how far these saliency maps are from being probability maps. Independent mammography XAI audits report
   Pointing Game (Cerekci 2024: Grad-CAM 0.41 on cancers), SIM/KLD against readers (Jiang 2024), or box-overlap
   ratio (Camurdan 2025). Every one of them frames the map as an *explanation*, not an estimate of
   P(lesion | pixel). None reports NLL, Brier or ECE of the map.
2. **Dense-calibration research has moved to train-time losses and to per-image views, and it keeps finding
   that ECE fails in background-dominated outputs.** Barfoot 2024/2026 (MICCAI, TMI) add a per-image mL1-ACE
   loss and per-image "dataset reliability histograms". They say ECE "tends to be insensitive to the few but
   clinically relevant errors", in volumes "with most of it belonging to the background class". NACL (MedIA 2025)
   adds neighbourhood-proportion constraints, which is spatial calibration at train time. Metrics Reloaded and
   the pitfalls paper (Nature Methods 2024) push proper scoring rules (Brier) and warn that ECE-type estimators
   are biased at small n. All of these agree with the user's choices: NLL/Brier first, adaptive bins,
   per-image calibration. But all of them calibrate *segmentation networks trained on masks*, not stitched
   patch-classifier maps. All of them also report foreground classes or exclude background, so none
   evaluates the low end of a lesion map.
3. **Prior-shift correction: "calibrate with a bias term, then EM / re-weight" is now the 2023 consensus,
   including in medical imaging.** Sun et al. 2023 (NeurIPS) chain logit-adjusted balanced training, BCTS and
   EM on unlabelled target data, and test on CheXpert. Godau et al. 2023 (MICCAI) show that temperature scaling
   alone fails under prevalence shift and that affine scaling weighted by the prevalence ratio fixes it, across
   30 medical classification tasks. RLSbench (ICML 2023) gives the same two-step answer (balance, then
   re-weight with an estimated target prior) under mild covariate shift. All three are image-level. None
   applies the correction per window before stitching a map.
4. **Risk control gives a different kind of "low value means something" guarantee.** Conformal risk control
   (ICLR 2024) bounds the *expected fraction of lesion pixels missed* at a chosen threshold. Kandinsky (CVPR 2024),
   morphological sets (2025) and AA-CRC (AISTATS 2025) refine it toward region- or input-conditional
   guarantees. This is complementary to calibration: a calibrated map says what p = 0.02 means on average; CRC
   says where to threshold so that, on average over images, at most alpha of lesion area falls below the threshold.

## Disclosed contradictions

- **Post-hoc vs train-time calibration.** Barfoot 2026 and NACL 2025 promote train-time losses (they compare
  with temperature scaling and beat it). Kuzucu 2024 (ECCV), for detectors, finds the opposite: "once designed
  and evaluated properly, post-hoc calibrators ... are much more powerful and effective than the recent
  train-time calibration methods". Moderating variable: **the strength of the post-hoc family and how
  the evaluation thresholds are chosen**. Barfoot's post-hoc baseline is temperature scaling only. Kuzucu uses
  isotonic and Platt per class, fitted with a validation-chosen threshold. For the user's pipeline, which
  is post-hoc by design, Kuzucu's result says a flexible post-hoc map calibrator (isotonic or binned, fitted on
  the smoothed map) is a defensible choice. Barfoot's says temperature-only post-hoc is a weak baseline.
- **Known vs estimated deployment prior.** Godau 2023 plugs in a prevalence "based on medical records,
  epidemiological research, or a data-driven approach". Sun 2023 and RLSbench estimate it from unlabelled
  target data (EM, BBSE/MLLS). Moderating variable: **whether the deployment prevalence is knowable**. For
  CBIS-DDSM it is not a screening prevalence (no normal images), so EM-on-held-out-CBIS is the only data-driven
  option, and a stated-prevalence variant is a sensitivity analysis, not the main result.
- **Background in or out of calibration metrics.** Barfoot reports "excluding background". Mehrtash (sub-anchor)
  reports whole-image and dilated-box subsets. The user's claim is about low probabilities, which live
  mainly in background, so excluding background would hide exactly the quantity under test. Keep the Mehrtash
  subsets. Add per-image reliability (Barfoot), restricted to p < 0.1.

## Protocol flags in the surveyed work

- **Park 2024 (3D-GMIC)**: split is patient-level and chronological (80/10/10). Models were selected on validation.
  Lesion segmentations were used for test evaluation only. This is sound. Specificity and MCC are reported "at 90%
  sensitivity", with the threshold set on the test set. This is a common reporting convention, but the
  operating point is fitted to test, so those two numbers are optimistic. AUC, DSC and PxAP are unaffected.
- **Cerekci 2024**: development/test split is by woman (75/25), per the abstract. The full text is paywalled and was
  not audited for threshold or checkpoint selection.
- **Jiang 2024, Camurdan 2025**: abstract only. Splits and selection were not audited. Camurdan reports mean ± sd over
  10 repeats, which is good practice, but its external set has no stated threshold source.
- **CRC's FNR guarantee** is marginal over exchangeable images. As defined, it uses images with lesions
  (|Y| > 0 in the denominator). In a CBIS-DDSM-only calibration set every image has a lesion, so the
  guarantee would not transfer to screening images without lesions or to a different prevalence. This is a scope
  limit, not a flaw.
- **CBIS-DDSM patch leakage**: none of the 2023+ papers read here trains patch classifiers on CBIS-DDSM.
  No 2023+ paper documenting image-level vs patient-level leakage on CBIS-DDSM patches was found (see gaps).
  Do not assert a magnitude.

## Novelty update (2023+ work considered)

The earlier dossier called the design "a modest, method-assembly novelty". After this survey:

- **Still unreported, as far as these searches reach**: a prior-corrected, calibrated, *dense* lesion
  probability map for mammography or DBT, evaluated for calibration pixel-wise (NLL/Brier/ECE, whole image
  and lesion boxes, low-p reliability). No 2023-2026 mammography paper calibrates its map. The NYU lineage
  (3D-GMIC) and the XAI audits all treat maps as saliency.
- **Weaker than before, and must be cited as prior art**: the prior-correction step itself. "Logit-adjusted or
  balanced training -> BCTS -> EM to the target prior" is published at image level in a medical setting
  (Sun 2023 NeurIPS on CheXpert), and prevalence-aware affine recalibration is published for 30 medical tasks
  (Godau 2023 MICCAI). The user's contribution there is applying it **per window before stitching** and
  checking that the stitched map stays calibrated. It is not the correction recipe.
- **New angle worth adding** (optional, cheap): a conformal FNR-controlled threshold on the final map (CRC),
  with Kandinsky-style region pooling if calibration images are few. It directly addresses "don't output a confident zero on a
  rare lesion" with a finite-sample guarantee, and no mammography paper found does it.
- **Defensible claim wording** (for `/audit-claims`): "To our knowledge, the first lesion probability map for
  mammography whose calibration, including the low-probability region, is evaluated pixel-wise. Prior-shift
  correction follows Alexandari 2020 / Sun 2023 and is applied per window." Re-check PRIOR-ART before publishing. Semantic
  Scholar returned nothing for both of its queries (rate-limited or empty), so its coverage is unverified.

## Gap map

| Searched for | Found (2023+)? | Matters? |
|---|---|---|
| Calibrated lesion probability map, mammography/DBT | No (arXiv, PubMed, Europe PMC, OpenAlex, Crossref, Google Scholar; Semantic Scholar empty) | Yes. It is the novelty claim |
| Newer NYU map work after GLAM | Yes: 3D-GMIC (TMI 2024). DSC/PxAP only | Medium. Reference numbers, private data |
| Foundation-model dense lesion maps in mammography (excluding held papers) | Nothing reputable beyond the held Mammo-CLIP / Mammo-FM / VersaMammo. A 2025 LNCS "MedMask" was seen in a Google Scholar listing only and not verified | Low |
| Saliency vs pixel masks on public sets (CBIS/INbreast/VinDr/CMMD/EMBED/RSNA) | Only low-tier (MDPI/Frontiers/Bioengineering) or private-data studies. Cerekci 2024 and Jiang 2024 use private data | Medium. No public-mask benchmark of map calibration exists, so the project must build one |
| Calibration of detection scores in *medical* lesion detection | No reputable 2023+ paper. General CV: Kuzucu ECCV 2024, Popordanoska WACV 2024 | Medium. It also matters that detection calibration ignores misses (see source_of_truth) |
| Prior/label-shift correction applied to segmentation or patch-stitched maps | No paper found | Yes. It is the per-window part of the user's novelty |
| Conformal FNR control on mammography maps | No | Optional novelty |
| 2023+ paper documenting CBIS-DDSM patch split leakage | No (arXiv / Google Scholar queries) | Medium. Keep the patient-level split; do not cite a size |

## Search record (reproducibility)

- Library first (`sypy find`): conformal; calibration segmentation; label shift; risk control; weakly supervised
  mammography; heatmap; test-time adaptation; detection calibration; saliency mammography; GLAM; INbreast
  segmentation; VinDr. Hits were all pre-2023 or already-held papers. "Advancing AI Interpretability in Medical
  Imaging ... Pixel-Level" (2025, id 894a1f6f88ad) is already held, so it is excluded.
- Internet (paper-search MCP only): arXiv, OpenAlex, Europe PMC, PubMed, Crossref (with from-pub-date:2023
  filter), CORE, DBLP (returned empty for all three queries), DOAJ, Google Scholar. Semantic Scholar was
  retried once with year=2023-2026 and returned empty. Queries: mammography weakly supervised lesion
  localization heatmap; conformal risk control segmentation FNR medical; calibration medical image
  segmentation pixel-wise benchmark; mammogram saliency evaluation vs lesion annotations; label shift test-time
  prior medical; prevalence shifts deployment; Kandinsky conformal; average calibration error loss; margin-based
  label smoothing segmentation; calibration of object detectors pitfalls; 3D-GMIC; mammography calibration
  uncertainty; neighbor-aware calibration; Metrics Reloaded; detection calibration medical FROC; Mossina
  conformal segmentation; K-RCPS; prior shift EM segmentation; calibration class imbalance foreground background;
  foundation model mammography dense localization; saliency vs radiologist annotations mammography.
- Inclusion: 2023-01 to 2026-10. Top venue (TMI, MedIA, MICCAI, Nature Methods, NeurIPS/ICML/ICLR/CVPR/ICCV/ECCV,
  AISTATS, WACV), or a radiology journal with a directly relevant mammography-map evaluation. Full text read
  where OA. Excluded: MDPI/Frontiers application papers that report >0.97 AUC on CBIS-DDSM without patient-level
  leakage controls, theses, preprints without a venue (e.g. Conformal Lesion Segmentation arXiv 2510.17897,
  "We care each pixel" arXiv 2503.05107), and everything already held.
- Read but excluded as off-target: Teneggi et al. 2023 ICML (K-RCPS). It does pixel-wise risk control for
  *image-regression intervals* from diffusion models, not for lesion probability maps.
- No Unpaywall call was made and no email was sent anywhere. Sci-Hub was not used. Downloads went through `download_arxiv` and
  `download_doaj` only. The two DOAJ downloads returned JSON rather than PDF and were deleted.
