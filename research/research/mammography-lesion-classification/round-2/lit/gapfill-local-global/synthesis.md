# Synthesis — round 2, local vs global gap fill

Read with `source_of_truth.md` and `literature_matrix.md` in this folder. This file is for designers
who will not open the papers. It builds on `../source_of_truth.md` and `../synthesis.md` (sim-to-real)
and on the round-1 lits (GMIC, GLAM, Shen 2019, Wu 2019 are held and are not re-surveyed here).

## Scope (Step 1)

- **Under survey:** what local evidence (a patch, or a receptive field that ends at a fixed size) and
  global evidence (whole breast, context around the lesion, the other breast, the prior exam) each
  contribute to mass detection and localization. Asked for models and for human readers, because the
  behaviour study shows these maps to people.
- **Baseline it bears on:** round-1 arm A, a centre-pixel patch net. Its crop is 256×256 px at about
  0.085 mm/px, so about 22 mm on a side (round-1 `designs/A.toml`). It is purely local and beat arm B
  (GMIC, global saliency + local patches) on M-SYNTH map metrics. It covers less than half of a 9 mm
  radius lesion (U1 median area ratio 0.45).
- **Decisive result in this area:** an ablation that holds the local model fixed, adds a global
  channel, and measures **localization** (not only image AUC), stratified by lesion size, with a
  paired test. For humans: a brief-presentation (gist) vs free-viewing comparison, reported per reader
  as AUC or d′, with localization recorded separately from detection.

## Convergence streams

**A. In models, global context adds a little to image-level accuracy. It helps most by deciding
where the local net looks, or by cutting false positives.**
- GMIC (held) ablation, image AUC for malignant cases:
  - global module only 0.892, local patches only 0.897, learned fusion 0.913.
  - The local module fed **random** patches instead of saliency-chosen ones drops to 0.629.
  - So global and local are each nearly sufficient at image level. The global map's real job is
    patch selection.
- Wu 2020 (held), lesion-level benign vs malignant:
  - local patch 0.778, global saliency alone 0.695 ("global context alone was not highly"
    informative), patch + saliency + location 0.799.
- Kooi & Karssemeijer 2017: adding the contralateral patch to a 5 cm patch CNN raised AUC from 0.87
  to 0.895.
  - The gain was significant only at high specificity (p = 0.02 on FPR [0, 0.2]), not on the full AUC
    (p = 0.14).
  - Prior-exam patches helped consistently but not significantly.
- AGN (TPAMI 2022), DDSM recall at 0.5 FP/image:
  - single view 84.0, + bilateral 85.6, + ipsilateral 86.2, both 87.6.
  - Each extra view is worth 1.5–3.5 points, mostly at low FP rates. No CI or test is given.
- Wei 2011 (pre-DL four-view CAD): sensitivity at 0.5 FP/image went from 58% to 76% (JAFROC
  p < 0.0001), driven by FP reduction.
- **Takeaway.** The global/multi-view signal acts mainly as a **false-positive filter and a
  where-to-look prior**. It is not a replacement for local evidence about the lesion itself.

**B. Localization quality is where purely global (saliency) maps are weak and local maps are
strong.**
- GMIC's saliency-map Dice is low (0.228 malignant at best pooling; held, Table 4).
- DisAsymNet's best weakly supervised localization on DDSM reaches a mean TIoU of only 19.2%. It did
  improve on a single-view baseline (7.9%) by modelling bilateral asymmetry.
- This matches the round-1 result: arm A (local) PxAP 0.68 vs GMIC 0.14 on M-SYNTH.
- No paper found reports a pixel-level localization metric for "local + global vs local alone" with a
  test. See the gap map.

**C. Local evidence is limited by an effective receptive field smaller than the nominal one. That is
a plausible mechanism for the 9 mm under-coverage.**
- Luo 2016: the effective receptive field is Gaussian and "only occupies a fraction of the full
  theoretical receptive field".
- BagNet (ICLR 2019): ImageNet-level accuracy comes from patches of 17–33 px with no spatial ordering.
  VGG-16 shows "few interactions between image parts spaced by more than 30 pixels".
- Inference for this project (not a finding of any paper):
  - Arm A's crop is about 22 mm across. A 9 mm radius lesion is 18 mm across.
  - For a centre pixel deep inside such a lesion, the effective field sees lesion interior and almost
    no boundary or surrounding parenchyma.
  - Interior texture alone looks like dense tissue, so the map could fall off toward the centre of
    large masses.
  - Kooi's patches were 5 cm for comparison, more than twice the largest M-SYNTH lesion diameter.
  - This is testable. Plot coverage as a function of distance from the lesion edge for U1: does the
    hole sit in the interior or at the rim? The planned C1a multi-scale inference also tests it,
    because downscaling by 0.5 doubles the context in mm.

**D. CNNs lean on local, high-frequency texture. For soft-tissue lesions in mammograms, radiologists
do not.**
- Geirhos 2019: ImageNet CNNs are texture-biased.
- Hermann 2020: the bias comes mostly from data and augmentation. Random crops increase it;
  colour/blur/noise augmentation and gentler crops reduce it and improve OOD accuracy.
- Burgert 2025 (NeurIPS) reframes it: ImageNet CNNs rely on **local shape** (patch-shuffle sensitive)
  more than on texture. In medical datasets (MedMNIST) reliance "varies substantially across
  datasets".
- Mammography-specific and decisive (Makino 2022, Sci Rep, NYU):
  - Radiologists are invariant to Gaussian low-pass filtering for soft-tissue lesions; DNNs are
    sensitive.
  - The high-frequency features the DNNs use lie outside the regions radiologists found most
    suspicious.
  - This appears only when microcalcifications and soft-tissue lesions are analysed separately.
- Oh 2024 (Sci Rep, chest/skin): CNNs use higher frequencies; ViTs use more shape and lower
  frequencies and degrade less under occlusion.
- Implication for sim-to-real (links to `../synthesis.md` stream A): high-frequency texture is
  exactly what differs between M-SYNTH (raw, simulated noise) and CBIS/CMMD (film / vendor
  processed). A local texture model is the most exposed to that gap. Low-pass and augmentation tests
  can measure the exposure (see the protocol in `source_of_truth.md`).

**E. Human experts extract a global, non-localized signal first, then localize.**
- Evans 2013: radiologists detect abnormality after 250–2,000 ms (d′ ≈ 1) but localize at chance.
- Evans 2016 (PNAS): the signal is:
  - stronger in **high** spatial frequencies;
  - present in the contralateral normal breast;
  - independent of left–right symmetry;
  - not a density judgment.
- Brennan 2018 (23 radiologists): median per-reader AUC above chance for:
  - cancer (0.81), contralateral normal (0.65), prior with visible signs (0.64), prior without
    visible signs (0.56);
  - the strength of the gist is unrelated to density, lesion type, **lesion size** or position.
- Evans 2019: a gist signal is detectable 3 years before visible cancer, but tiny (d′ ≈ 0.21,
  AUC ≈ 0.54).
- Holistic processing is learned: experienced readers show an inversion effect for mammograms;
  residents do not (Chin 2018).
- Global-to-local: Kundel 2007 found that time to first fixation on a cancer (median 1.13 s) predicts
  reader detectability (r² = 0.81). Park 2023 modelled expert advantage as global at 500 ms and
  local at the second viewing.
- Siviengphanom 2024: global radiomic statistics (skewness, kurtosis, SD, cluster shade) predict which
  images give a strong gist.

**F. Human gist and local-patch DL carry different evidence. Machine maps change where readers look.**
- Gandomkar 2021: combining 53 radiologists' gist with the **Shen 2019 patch-based model** (the
  round-1 image-level source of truth) by SVM:
  - average-reader AUC 0.88 vs 0.79 for the model alone and 0.76 for gist alone;
  - gist was essentially uncorrelated with detailed reading on cancers (rm-corr 0.012).
- Raat 2023: the Wu 2019 DNN separated visible cancers from normals but dropped "considerably" on
  global-signal (contralateral or prior) images, where trained humans improved.
- Rodríguez-Ruiz 2019: an AI giving **local** region scores raised reader AUC from 0.87 to 0.89 with
  no added reading time.
- Gommers 2025 (eye tracking): AI region scores raised AUC from 0.93 to 0.97. Readers covered less of
  the breast (11.1% → 9.5%) and dwelled longer on the lesion. Time to first lesion fixation did not
  change.
- Takeaway: localized AI evidence acts on the **focal/scrutiny** stage of reading, not the initial
  global orienting stage.

## Disclosed contradictions

- **Does global context matter much?** Not by GMIC, Wu 2020 or Kooi's full-AUC numbers; it does by
  Wei 2011's FROC.
  - *Moderators:* the operating point and the error type. Gains concentrate at high specificity / low
    FP rates (Kooi p = 0.02 only on FPR ≤ 0.2; Wei's gain is FP reduction).
  - A map evaluated by PxAP or NLL over all pixels mixes both regimes. Report a low-FP FROC point
    (0.125–0.5 FP/image) when testing any global add-on.
- **What is the human gist made of?** Evans 2016: high spatial frequencies, widely distributed.
  Makino 2022: radiologists ignore high frequencies for soft-tissue lesions.
  - *Moderator:* task. Evans measured the **global, lesion-free** signal at a 500 ms glimpse; Makino
    measured **lesion** decisions with free viewing.
  - These are not the same signal. Do not cite either as "what radiologists use" without stating
    which stage.
- **Texture bias or local-shape bias?** Geirhos (texture) vs Burgert (local shape).
  - *Moderators:* the probe (cue-conflict forced choice vs graded suppression) and the training
    recipe.
  - For mammography only Makino's frequency probe exists. Neither cue-conflict nor suppression has
    been run on mass maps.
- **Is the gist a reliable signal?** Brennan, Evans and Gandomkar 2021 say yes (above chance, adds to
  DL). Gandomkar 2023 says it is unreliable within and between readers (inter-reader ICC 0.31), and
  Evans 2019 finds the prior-only signal tiny (AUC 0.54).
  - *Moderator:* averaging. The average-reader gist is useful; a single reader's gist on a single
    image is not.
- **Holistic first glimpse:** supported by Kundel, Evans and Chin. Sheridan & Reingold flag
  Litchfield & Donovan 2016 as finding no benefit of an initial glimpse (not read here; cited only
  as reported in the review).

## What this means for the round-2 designs (pre-emptive, not a finding)

1. **Arm A's locality explains its strengths and predicts its failure.** Local maps localize; global
   maps do not (stream B). The 9 mm under-coverage is consistent with a field that is small relative
   to the lesion (stream C).
   - Diagnose before fixing: coverage vs distance-to-edge on U1.
   - Planned C1a (multi-scale) and C1b (add r9) cover the two explanations.
   - A third candidate is a larger crop or dilated context for the same centre-pixel target. This
     follows Kooi's 5 cm patch.
2. **Any global add-on should be judged at low FP rates and on localization, stratified by mask
   size.** The literature predicts small full-AUC gains (stream A).
3. **The sim-to-real gap likely lives in the high frequencies the local net uses** (stream D).
   - A cheap diagnostic, with no training: apply Makino-style Gaussian low-pass to real test images
     and record the map's response. Report soft-tissue/mass cases only.
4. **Behaviour study.** Readers' first global orienting does not appear to be changed by local AI
   marks (Gommers: time to first lesion fixation unchanged); scrutiny is. So a local heatmap should
   help most on:
   - the *localize* response, and
   - cases where the gist is weak (small or subtle lesions).
   The literature does not test whether a map's local vs global character changes reader performance
   (gap map). If the study records a brief-glimpse rating, Brennan's protocol (500 ms, 0–100 rating,
   per-reader AUC, Wilcoxon vs 0.5) is the field's standard.

## Protocol flags

- **AGN, MommiNet-v2:** DDSM random 8:1:1 split by images or cases in some comparisons. AGN Table 9
  gives no CIs. MommiNet-v2 is abstract-only.
- **DisAsymNet:** INbreast test sets are tiny (wide CIs: 0.670–0.937). Localization is weakly
  supervised. Its tumour-pasting "Synthesis" is relevant to the round-2 insertion arm but was
  trained with INbreast. **INbreast data never goes into git** (project rule).
- **Kooi 2017:** candidate-level AUC on a private Dutch screening set. Not image-level or map-level.
- **Makino 2022:** the DNNs are NYU classifiers, not localization maps. The reader study used a
  subset of the NYU reader set.
- **Gist studies:** stimuli are typically CC-only and enriched (40 per category). Brennan's p-values in
  Table 4 are uncorrected (stated by the authors).
- **Evans 2016, Kundel 2007, Rodríguez-Ruiz 2019, Gommers 2025, Park 2023, Gandomkar 2023,
  Siviengphanom 2024, MommiNet-v2, Wei 2011:** abstract only. Use only the numbers quoted in the
  matrix.

## Gap map

| Searched for | Found? | Matters? |
|---|---|---|
| Ablation of global context on **pixel-level** mass localization (PxAP, Dice, FROC) with a paired test, local model held fixed | **No.** GMIC, Wu 2020 and Kooi ablate at image or lesion-classification level; AGN uses FROC recall without CIs | **Yes.** A round-2 global add-on to arm A would be new evidence; there is no published effect size to power against |
| Lesion-size-stratified effect of patch size / receptive field on mass-map coverage | **No** (mammography or other modalities, reputable venue) | **Yes.** It is exactly the 9 mm failure. Round 2 must measure it itself |
| Texture/shape cue-conflict or suppression probes on **mammography** models | Only Makino's low-pass probe (classification, NYU data) | Yes. A cheap diagnostic with no training |
| Global/bilateral context in a model trained on **synthetic** mammograms | No | Moderate. M-SYNTH is single-view CC with no contralateral breast, so bilateral context cannot be learned from it at all |
| Reader studies that compare **local vs global** AI maps (e.g. patch map vs saliency map) on reader accuracy, localization or gaze | **No.** Rodríguez-Ruiz and Gommers test local region scores vs no AI; Raat compares a DNN with and without heatmaps on model AUC, not human use | **Yes, for the behaviour study.** That comparison would be new |
| Gist responses to **synthetic** (VICTRE/M-SYNTH) mammograms | No | Moderate. Whether a gist exists for in-silico images is unknown, so the global human signal may be absent from the study's stimuli |
| Transformer vs CNN on mammography **mass localization** at a reputable venue with a local/global analysis | No (only low-tier application papers; held MV-Swin-T and Chen 2022 are classification) | Low to moderate |

## Search record (reproducibility)

- **Library (`sypy find`):** global context; gist; texture bias; shape bias; Evans; Wolfe;
  multi-scale; bilateral; contralateral; asymmetry; prior mammogram; temporal; transformer; feature
  pyramid; receptive field; GMIC; eye tracking; visual search; radiologist; saliency; Kundel; context.
  - Hits used: GMIC `01b1d59f506f`, Wu 2020 `beb0a13bca99`, GLAM `84e57e5ae2b7`, 3D-GMIC
    `1110f6f1d13f`, Adamo letter `4f01b65f4004` (not citable).
  - Also held, not re-used: Guided Search 6.0, satisfaction-of-search papers, Yu 2024 AI-assistance
    heterogeneity.
  - Empty: texture bias, shape bias, Evans, bilateral, contralateral, asymmetry, prior mammogram,
    feature pyramid, Kundel.
- **Internet (paper-search MCP only):**
  - `search_papers` with sources semantic+arxiv+pubmed / pubmed+openalex+europepmc+crossref /
    arxiv+openalex. Queries:
    - global and local information mammography lesion detection;
    - gist of the abnormal mammogram half-second glimpse;
    - ImageNet CNN texture bias;
    - bilateral contralateral mass detection asymmetry;
    - human vs machine perception in medical diagnosis;
    - symmetrical differences and temporal change;
    - bag-of-local-features;
    - holistic component gaze tracking;
    - texture/shape bias medical images;
    - MommiNet-v2;
    - context / patch size mass detection;
    - contrasted bilateral network;
    - effective receptive field;
    - AI support system reader study;
    - origins of texture bias;
    - mass detection by lesion size / FPN;
    - one-stage detector masses.
  - `search_openalex`: texture bias medical; AI heatmap reader study mammography; ViT vs CNN
    mammography.
  - `search_europepmc`: "texture bias" AND medical/radiology/mammogram.
  - `search_arxiv` with field-tagged Boolean (abs:texture AND abs:shape AND abs:bias AND medical) →
    0 results (not evidence of absence).
  - Semantic Scholar search returned 0 for the first query. As in the sim-to-real survey, that source
    returned nothing; it is not evidence of absence.
  - `search_crossref` / `get_crossref_paper_by_doi` resolved AGN's TPAMI DOI and the abstract-only
    DOIs.
- **Inclusion:** mammography model papers that ablate or add context, bilateral or temporal
  information; canonical top-venue papers on local features, texture/shape bias and receptive fields;
  peer-reviewed human-perception papers on gist and global/local reading in mammography; reader
  studies of localized AI support.
- **Exclusion:** MDPI, IEEE Access and low-tier application papers; non-mammography human studies
  unless canonical; DBT-only; papers with no obtainable abstract or text; anything held (listed in
  matrix §0 instead).
- **Fetch:**
  - Tools used: `download_arxiv` and `download_semantic` (publisher OA links) only.
  - PMC-hosted links returned HTTP 403 (Evans 2016, Park 2023, Wu 2020 DBT), and so did some
    publisher OA links (Rodríguez-Ruiz 2019, BJR 2024). Three downloads returned HTML instead of a
    PDF and were discarded (Park 2023, Gommers 2025, Gandomkar 2023). All are recorded as
    `none — fetch failed`.
  - `download_with_fallback` was not used (it can fall through to Unpaywall or Sci-Hub). No Sci-Hub,
    and no e-mail was sent to any service.
