# Source of truth: mammography lesion / whole-image classification (round 1)

Survey date: 2026-10-02. Project: `classifiers`. Direction: SOTA deep-learning models for benign vs
malignant classification on mammography (FFDM and digitized screen-film), at ROI/patch level and at
whole-image / breast / exam level, on public benchmarks.

## Designation

**Primary source of truth: Shen L., Margolies L.R., Rothstein J.H., Fluder E., McBride R., Sieh W.
"Deep Learning to Improve Breast Cancer Detection on Screening Mammography." Scientific Reports 9
(2019). DOI 10.1038/s41598-019-48995-4; arXiv 1708.09427 (v5 read in full).**
Code and weights: https://github.com/lishen/end2end-all-conv

**Protocol companion (adopted for the statistics Shen did not report): Stadnick B., Witowski J.,
Rajiv V., Chłędowski J., Shamout F.E., Cho K., Geras K.J. "Meta-repository of screening mammography
classifiers." arXiv 2108.04800 (v3 read in full; a short version is indexed as SHTI 2025,
DOI 10.3233/shti251263, which this survey did not read).** Code: https://github.com/nyukat/mammography_metarepository

Why this pair:
- Shen 2019 is the only highly cited paper (Sci Rep, around 1k citations) that covers **both
  levels the user asks about** (a 5-class ROI patch classifier and a whole-image classifier built
  from it) on **public data** (CBIS-DDSM, then INbreast), with **released code and weights** and a
  **patient-level split** spelled out in the paper.
- The meta-repository re-runs Shen's End2end model (and DMV-CNN, GMIC, GLAM, Faster R-CNN) on
  **Shen's own CBIS-DDSM test patients** (patient IDs listed in its Supp. Table S1), adds 95% bootstrap
  CIs, and adds **external tests** (CMMD, OPTIMAM, CSAW-CC). That makes it the reproducible
  scoreboard any new model has to be placed on.
- Not chosen: McKinney 2020 (Nature) and Lotter 2021 (Nat Med) are stronger papers, but both use
  private data and no public code or weights turned up in this survey. Wu 2019 (TMI) and GMIC
  (MedIA 2021) are trained and tested on private NYU data; their released weights are kept as
  **baselines**, not as the protocol source. Mirai (Yala 2021) predicts **future risk**, which is a
  different task from detecting or classifying a lesion that is present now.

## The task Shen defines (verbatim where quoted)

- Data: CBIS-DDSM, "2478 mammography images from 1249 women", CC and MLO views, "Each view was
  treated as a separate image". Label: "malignant vs. benign (or normal) status of each image".
- Split: "We performed an 85-15 split on the patient-level data to create independent training and
  test sets. In the training set, we further isolated 10% of the patients to create an independent
  validation set. The splits were done in a stratified fashion". Images: train 1903 / val 199 /
  test 376.
  - **This is NOT the official CBIS-DDSM train/test split.** Petrini & Kim (arXiv 2503.19945) note
    that the original split is about 79/21 and that results on different splits "are not directly
    comparable". The meta-repository uses Shen's test patients (188 exams) "to enable comparisons to
    that study".
- Preprocessing: PNG, downsized to **1152 × 896**; mean grey value of the training set subtracted;
  "No other preprocessing was applied."
- ROI/patch task: 224 × 224 patches, **5 classes**: background, malignant mass, benign mass,
  malignant calcification, benign calcification. Patch set S10 = "10 sampled patches around each
  ROI with a minimum overlapping ratio of 0.9 and the same number of background patches"; S1 = one
  ROI-centred patch plus one background patch.
- Whole-image task: a per-image binary score (malignant vs benign-or-normal).

## Model specification (End2end all-convolutional)

1. Patch classifier f: ImageNet-pretrained ResNet50 (or VGG16, with its FC layers replaced by global
   average pooling), 5-way softmax on 224 × 224 patches.
   Training: Adam, batch 32, class-balanced sample weights, 3 stages: lr 1e-3 last layer 3 epochs →
   lr 1e-4 top layers (46 for ResNet50, 11 for VGG16) 10 epochs → lr 1e-5 all layers 37 epochs
   (50 total; 200 for S1).
2. Whole-image classifier h(M) = g(f(M)): the patch network is applied fully convolutionally to the
   whole image, the heatmap is **removed**, then two ResNet or VGG blocks, global average pooling
   and a 2-way output are added on top. Best top blocks: ResNet `[512-512-1024]×2` (or
   `[512-512-2048]×1`), VGG `256×1 + 128×1`; hybrids are also allowed.
   Training: lr 1e-4, wd 1e-3, top layers 30 epochs → lr 1e-5, wd 1e-2, all layers 20 epochs
   (resumed for up to 200 more if not converged); batch 2.
   Augmentation: h/v flip, rotation ±25°, shear ±0.2 rad, zoom 0.8–1.2, channel shift ±20.
3. Inference: "augmented prediction" (average over 4 flips), then a 4-model ensemble
   (Resnet-Resnet, VGG-VGG, Resnet-VGG, VGG-Resnet).

Free parameters reported: the learning-rate and epoch schedule above, top-block widths and depths,
and the patch-sampling overlap (0.9). No other tuned hyperparameters are reported.

## Reported numbers a replication must hit

| Level | Setting | Shen 2019 reported | Re-evaluation (meta-repo, breast-level, 95% bootstrap CI) |
|---|---|---|---|
| ROI patch, 5-class | ResNet50 pretrained, S10 test patches | accuracy **0.89** (VGG16 0.84; S1 0.99) | n/a |
| Whole image, CBIS-DDSM (Shen split) | best single model | per-image AUC **0.87**, with 4-flip TTA **0.88** | End2end ResNet50 (DDSM): AUROC **0.904 (0.864–0.939)** |
| Whole image, CBIS-DDSM | 4-model ensemble | AUC **0.91** (sens 86.1%, spec 80.1%) | n/a |
| Whole image, INbreast (70/30 patient split, BI-RADS 1–2 neg / 4–6 pos, BI-RADS 3 excluded) | each fine-tuned model | AUC **0.95** each; ensemble **0.98** (sens 86.7%, spec 96.1%) | End2end VGG16 (INbreast): **0.977 (0.931–1.000)** on 31 exams |
| External, CMMD (never trained on) | n/a | n/a | End2end **0.534 (0.512–0.557)**; GMIC **0.825 (0.809–0.841)**; Faster R-CNN 0.806; GLAM 0.785 |

Note: INbreast labels in Shen are **BI-RADS proxies, not pathology** ("the database lacks reliable
pathological confirmation of malignancy").

## Baseline a new model must beat

- **Whole-image / breast level, public (Shen split, meta-repo protocol):** End2end AUROC 0.904
  (CBIS-DDSM test, 188 exams). On external CMMD the bar is **GMIC 0.825**, the strongest released
  model there.
- **Whole-image, official CBIS-DDSM split:** Petrini & Kim 2025, EfficientNet-B3 single view
  0.8343 ± 0.0170 (TTA) and two-view **0.8658 ± 0.0239**. This is the strongest
  official-split number with released models that this survey found.
- **ROI patch level:** Shen's ResNet50 5-class accuracy of 0.89 on S10 is the only number from the
  source of truth. No strong-venue paper reporting a patient-level-split ROI-crop benign vs malignant
  AUC with CI on CBIS-DDSM was found (see GAPS in synthesis.md).
- **Foundation-model init (2024–26):** on CBIS-DDSM pathology classification, VersaMammo's
  head-to-head (Supp. Table 15, bootstrap 95% CI) has MaMA 83.88% (81.41–86.07), Mammo-CLIP-B5
  83.36%, VersaMammo 81.25% macro-AUC, and **the differences are not significant** (p = 0.354
  between the top two). A new model should be compared against the strongest of these under the
  same split.

## Comparison metric (mandated)

- **Primary: AUROC**, non-parametric (empirical) estimate, reported **with a 95% bootstrap CI,
  N = 2,000 replicates** (meta-repo: "We also calculate and report 95% bootstrap confidence
  intervals (N=2,000 bootstrap replicates)").
- **Secondary: AUPRC** with the same bootstrap, which the meta-repo reports for low-prevalence sets.
  Report sensitivity and specificity at a stated operating point as Shen does.
- **Level must be stated and matched.** Image-level (Shen) and breast-level (meta-repo: average of
  per-view predictions per breast) are different metrics. Never compare across levels.
- Resample at the **patient/exam level**, not the image level, so that correlated views stay together.
  This is a project requirement added here; the meta-repo does not state its resampling unit.

## Validation protocol

- **The authors' own test (Shen 2019): none.** It is a single held-out test set with a point
  estimate of per-image AUC, plus TTA and ensembling. No CI and no significance test are reported in
  the arXiv v5 text.
- **The protocol adopted for this project, in order:**
  1. Fixed, published, **patient-level** splits. Either (a) Shen's split (meta-repo Supp. Table S1
     patient IDs) for comparison with End2end/GMIC/DMV-CNN, or (b) the **official CBIS-DDSM split**
     for comparison with Petrini & Kim and the FM papers. Report both if possible. Never use a
     random image-level split.
  2. AUROC (+ AUPRC) with a 2,000-replicate bootstrap 95% CI, as in the meta-repo.
  3. **Paired DeLong test** against the baseline on the same test cases. Petrini & Kim use this on
     CBIS-DDSM (e.g., two-view vs mean-of-views p = 0.0280). This is the field's standard paired
     test for AUROC.
  4. At least one **external** dataset never used in training (CMMD or INbreast for a CBIS-trained
     model), following the meta-repo finding that "models that are reported to perform well on the
     DDSM or INbreast data sets struggle with the NYU data set and vice versa."

## What is untested / open

- Whether 2024–26 mammography foundation models beat a well-tuned ImageNet EfficientNet/ConvNeXt
  at ROI and whole-image benign vs malignant classification on CBIS-DDSM under the official split
  with a paired test. The evidence is mixed (synthesis.md, Contradictions).
- ROI-level (crop) results are not comparable with whole-image results. The source of truth gives
  only a 5-class patch accuracy, not a binary ROI AUC.
