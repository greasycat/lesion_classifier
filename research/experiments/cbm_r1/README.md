# Concept-bottleneck region model on A1's candidates (CBIS, trained on Mass-Training, tested on Mass-Test)

Option 1 after multimodal experiment 1 (`../multimodal_r1/`), where an off-the-shelf VLM passed A1's scores through
and its descriptions were below chance. Here the text is generated from concepts that a trained model predicts, and
the decision is a fixed linear function of those concepts, so the report is the computation.

Scripts: `scripts/cbm/prep_cbm.py` (frames, A1 candidates), `train_cbm.py`, `eval_cbm.py`.
- **A1 stays frozen.** It only supplies candidate regions and hard negatives.
- **Trained:** two ResNet-50 region models (ImageNet init) on CBIS Mass-Training. Training go given by the user on 2026-10-11.
- **Checkpoints:** in `/data/1TB/breasts/artifacts/classifiers/cbm_r1/` (`SHA256SUMS`), not in git. INbreast not used.

**Data.**
- Train: 1,163 Mass-Training images, 1,250 masses. Images with a missing or mis-sized mask were dropped.
- Validation: 15 % of training patients held out for checkpoint selection, 185 masses.
- Test: the same 348 Mass-Test images and 365 masses as multimodal_r1. Train and test are patient-disjoint.

**Model.**
- Input: a 40 mm crop at 0.125 mm (320 px).
- `cbm` predicts the concepts:
  - mass present;
  - shape, 7 multi-label (round, oval, lobulated, irregular, architectural distortion, lymph node, asymmetry);
  - margin, 5 multi-label (circumscribed, microlobulated, obscured, ill-defined, spiculated);
  - log radius.
- Malignancy = logistic regression on the 13 concept values, fitted on the **true** concepts of the training patients
  ("independent" CBM). It is applied unchanged to predicted concepts, so no task signal leaks through the concepts.
- `bb` is the black-box twin: same backbone and data, predicts mass present and malignancy directly.
- Checkpoints: `cbm` epoch 8 of 25, `bb` epoch 11, each picked by validation present AUROC + concept (or malignancy) AUROC.

## Results (Mass-Test)

**1. Concepts are learned well.** All figures are on lesion-centred crops.
- Shape AUROC: irregular 0.87, architectural distortion 0.90, lobulated 0.77, oval 0.71, round 0.65.
- Margin AUROC: spiculated 0.89, circumscribed 0.85, obscured 0.78, ill-defined 0.71, microlobulated 0.61.
- Radius: r = 0.77 (log scale).
- Top-1 accuracy on the 335 single-mass images, scored with the same rule as the VLM:
  - shape **0.50** (VLM 0.26, always-irregular 0.35);
  - margin **0.52** (VLM 0.27, always-ill-defined 0.33).

**2. The bottleneck costs nothing on malignancy** (lesion level, 365 masses, patient bootstrap CIs).

| | AUROC |
|---|---|
| CBM, independent (predicted concepts -> head fitted on true concepts) | **0.826** [0.771, 0.873] |
| CBM, sequential (head fitted on predicted concepts of validation) | 0.808 [0.751, 0.858] |
| Black box, same backbone | 0.819 [0.761, 0.868] |
| True concepts through the same head ("full intervention") | 0.826 [0.770, 0.878] |
| ...true shape only / true margin only / true size only | 0.841 / 0.823 / 0.827 |
| reference: A1 max logit / VLM (image level, multimodal_r1) | 0.55 / 0.48-0.51 |

- Black box minus CBM: -0.006 [-0.043, +0.031].
- The predicted concepts carry as much malignancy information as the radiologist labels do through this head
  (true minus predicted +0.000 [-0.041, +0.041]). Swapping in true shape helps a little (+0.015).
- So the ceiling here is the 13-concept linear head, not concept accuracy.
- Head weights, in log-odds per unit concept probability:
  - toward malignant: spiculated margin +2.75, microlobulated +1.48, ill-defined +1.39, irregular shape +0.84, log radius +0.69;
  - toward benign: lymph node -1.14, circumscribed -1.09, obscured -0.81.
- These match the BI-RADS lexicon's direction for every descriptor.

**3. The mass-present head fixes A1's ranking but not its misses.** It re-ranks A1's top-5 candidates.
- Top-1 image hit, against A1's 0.376 and the VLM + A1's 0.284:
  - present score alone: **0.511** (+0.135 [+0.087, +0.185] vs A1);
  - black-box present: 0.514;
  - A1 + present combined: 0.503 (CBM) / 0.523 (black box).
- The weight chosen on validation (alpha = 20, the top of the grid) effectively ignores A1's score.
- Ceiling: the mass is in A1's top 5 in 0.609 of images. A1 + this verifier gets 0.51 of that.
- By size, share of masses found (A1 -> re-ranked / top-5 ceiling):
  - <= 5 mm: 0.13 -> 0.19 / 0.23;
  - 5-8 mm: 0.41 -> 0.55 / 0.69;
  - > 8 mm: 0.46 -> 0.58 / 0.76.
- Small masses stay capped by A1: most never reach its top 5.

**4. End to end** (A1 top 5 -> re-rank -> concepts on the chosen region -> report), image level.
- Top-1 hit 0.503. Malignancy AUROC 0.73 over all images, and 0.85 when the chosen region is the mass.
- Example report (from `per_image.csv`):
  > Region 1 of A1's top 5 (A1 score 3.24); mass-present probability 0.99. Shape: irregular (0.61), then round (0.09).
  > Margin: spiculated (0.79), then ill-defined (0.21). Radius about 6.9 mm. Malignancy 0.87 = sigmoid(-2.34
  > +2.18 [spiculated margin] +1.32 [size] +0.51 [irregular shape] +0.22 [other])
- **Faithfulness by construction:** the printed terms reproduce the printed probability exactly (max error 2e-16 over
  348 reports). Changing a concept changes the output by its printed weight, so the intervention test is exact rather than
  statistical. What can still be wrong is the concept itself: (1) gives its accuracy.

## What this says
- A trained region model with a concept bottleneck does what the off-the-shelf VLM could not.
  - Its descriptions are about twice as accurate (0.50-0.52 vs 0.26-0.27 top-1).
  - Its malignancy ranking is useful (0.83), at no cost against a black box.
  - Its text is an exact account of its own decision.
  - As a verifier on A1's candidates it lifts top-1 localization from 0.38 to 0.51.
- It does not touch the small-mass failure. That sits in A1's candidate generation: only 0.23 of masses <= 5 mm reach
  A1's top 5. Any text or verification layer on A1 inherits it.

## Option 1: an LLM writes the report from the concepts (`scripts/cbm/verbalize.py`, no training)

**Setup.**
- A text-only LLM gets the CBM's structured output for the region it chose: listed shapes and margins with probabilities,
  radius, malignancy probability, and the top-3 contributions. It sees no image.
- It writes Findings + Impression (at most 120 words) under fixed rules:
  - most likely shape and margin first, with probabilities;
  - malignancy exactly as given, plus the features that moved it most;
  - impression word fixed by probability bin: likely benign < 0.30 <= indeterminate <= 0.70 < suspicious;
  - nothing outside the input (no BI-RADS category, recommendation, calcifications, density, history, diagnosis).
- Greedy decoding, vLLM.
- Writers:
  - main: Qwen3-30B-A3B-Instruct-2507 (AWQ 4-bit);
  - second: Qwen3-VL-8B-Instruct, used as text-only.

**Checks (rule-based, so the checker is not another LLM).**
- *Grounding:* first-named shape and margin = the input's top; the malignancy number and radius appear; the impression
  uses the right bin; the top contributing feature is named; no descriptor outside the input; no forbidden term.
- *Counterfactual sensitivity:* each image is re-written three times with perturbed concepts. Malignancy is recomputed
  with the same head, so every input stays self-consistent:
  - swap the top-2 margins;
  - swap the top-2 shapes;
  - flip the case benign-looking <-> suspicious.
- The text must follow the change.
- One checker fix after the first run: shapes are now listed by probability, so architectural distortion can be the
  top shape. Before the fix, 9 correct reports were scored as failures.

| | Qwen3-30B-A3B | Qwen3-VL-8B (text) |
|---|---|---|
| reports passing every check (348) | **0.977** | 0.796 |
| shape named first correctly | 0.989 | 0.894 |
| margin named first correctly | 1.000 | 0.971 |
| malignancy number / radius stated correctly | 1.000 / 1.000 | 1.000 / 1.000 |
| impression bin correct | 0.989 | 0.922 |
| any unsupported descriptor or forbidden term | 0 | 1 (one "circumscribed") |
| median words | 58 | 38 |
| text follows margin swap / shape swap / flip | 0.994 / 0.982 / 1.000 | 0.991 / 0.933 / 1.000 |
| perturbed report passes every check | 0.957 / 0.972 / 1.000 | 0.829 / 0.869 / 1.000 |
| unchanged text after a change in input | 0 | 0 |

**Results.**
- **Fluent text and the guarantee can coexist, given a strong enough writer and a checker.**
  - The 30B writer never invented a finding, category or recommendation.
  - It stated every number correctly.
  - It moved with every perturbation.
- **Its 8 failures are the two places where wording needs judgement.**
  - 4 reports called probabilities of 0.305-0.334 "likely benign" (the boundary is 0.30).
  - 4 led with the second-listed shape when architectural distortion was the top one.
- **The 8B writer fails 20 % of reports.**
  - It often names the second shape first.
  - It calls 0.60-0.64 "suspicious".
- So the writer must be checked per report, not assumed faithful. The template stays the fallback when a check fails.
- **The LLM only rewrites; it adds no information.** Faithfulness comes from the bottleneck plus the check; the LLM is
  there for readability. Faithful text plus fluency costs one 30B forward pass per report and a regex checker.

Example (30B, image 0):
> Findings: A mass is identified with a most likely shape of round (48% probability) and a second option of irregular
> (18% probability). The margin is most likely ill-defined (55% probability), with a secondary possibility of obscured
> (33% probability). The estimated radius is 8.4 mm.
> Impression: Indeterminate (malignancy probability 0.42). The likelihood was increased by size and ill-defined
> margin, and decreased by obscured margin.

Files: `verbalize_<model>.json` (aggregates), `verbalize_<model>.csv` (every report, original and perturbed, with its checks).

## External validation: CDD-CESM low-energy (digital) mammograms (`scripts/cbm/eval_external.py`)

**Data.**
- CDD-CESM low-energy images (TCIA, CC BY 4.0), Cairo; GE Senographe Essential and Hologic. Never used in training.
- TCIA's Aspera package still fails (HTTP 500), so the 1,003 JPEGs came from a Kaggle mirror (`hanaraafatt/cdd-cesm`).
  All 1,003 match the MD5s in the package's own `CDD-CESM.sums`, and the names match TCIA's annotation file exactly.
  Provenance: `<cdd>/images/low_energy.meta.toml`.
- Spacing is inferred from the machine code:
  - code 1: 0.1 mm (largest frame 2394 x 3062, the GE Essential native size);
  - code 2: 0.065 mm (Hologic, up to 4096 rows);
  - most images are cropped, not resized.
- Hand-drawn regions carry no class, so regions of equivalent radius 2-30 mm count as masses.
- Labels are per image (BI-RADS 2013 shape and margin, pathology or follow-up).
- Images:
  - **all**: 287 mass images, 148 patients; a hit on any region counts;
  - **clean**: 104 images labelled "single mass" with exactly one region. Only here does a label belong to one region.
- **Everything is fixed on CBIS:** models, task head, re-rank weight and scales. Nothing is tuned on CDD.

**Results.**

| | CDD all (287) | CDD clean (104) | CBIS Mass-Test (348) |
|---|---|---|---|
| A1 top-1 hit | 0.596 | 0.500 | 0.376 |
| re-ranked by mass-present | **0.679** (+0.084 [+0.030, +0.137]) | **0.596** (+0.096 [+0.019, +0.184]) | 0.511 (+0.135) |
| ceiling (mass in A1 top 5) | 0.822 | 0.702 | 0.609 |

Concepts on the clean subset (lesion-centred):
- Shape AUROC: irregular 0.86, oval 0.69, round 0.60.
- Margin AUROC: spiculated **0.93**, circumscribed **0.90**, obscured 0.70, microlobulated 0.68, ill-defined (CDD "indistinct") 0.58.
- Top-1 shape:
  - among the 4 CBIS shapes it is 0.17, because the model answers "lobulated" for 66 % of masses and CDD (BI-RADS 2013) has no lobulated class;
  - among round/oval/irregular it is 0.52 (always-irregular 0.375).
- Top-1 margin: 0.44 (always-circumscribed 0.35).
- Size: r = 0.61. The predicted radius is about 0.67 x the hand-drawn region, which is often a loose ellipse.

Malignancy, lesion-centred, clean subset (104 masses, 44 malignant):

| | AUROC |
|---|---|
| CBM (head fitted on CBIS true concepts) | **0.866** [0.764, 0.943] |
| black box | 0.804 [0.692, 0.901] |
| CDD's true descriptors swapped in (same CBIS head) | 0.960 [0.909, 0.991] |

- Black box minus CBM: -0.063 [-0.142, +0.010].
- End to end on all 287 images (region chosen by re-rank, then concepts, then head): AUROC 0.650 [0.571, 0.724]. It is
  0.723 when the chosen region is a labelled region. Labels are per image, and 112 images hold several masses with one label.

**What this says.**
- **The parts that matter transfer to digital mammograms from another country and scanner.**
  - The mass-present re-rank still beats A1 by about 0.08-0.10.
  - Spiculated and circumscribed margins and irregular shape keep AUROC 0.86-0.93.
  - Malignancy from concepts holds: 0.87, against 0.83 on CBIS.
- **The bottleneck held up better than the black box out of domain** (0.87 vs 0.80; the CI just includes 0). On CBIS
  the two were level. This is the robustness argument for concept bottlenecks, but one dataset of 104 masses is not enough to claim it.
- **Vocabulary drift is the main concept failure, not vision.** The model's "lobulated" answers are wrong by definition
  under BI-RADS 2013. Any external use needs a mapping to the target lexicon (lobulated -> oval is the usual 2013 mapping).
- **Swapping in the readers' descriptors gives 0.96.** The concept head is not the bottleneck on CDD; concept accuracy
  is. This is also a warning: CDD descriptors were assigned by readers who may have known the outcome, so this ceiling is optimistic.
- **End to end is weaker (0.65)** because of per-image labels on multi-mass images, not only the model. The clean-subset
  numbers are the fair ones.

**Caveats.**
- The spacing is inferred, not read from DICOM.
- Low-energy CESM images are close to, but not the same as, standard FFDM.
- Some benign labels come from follow-up, not biopsy.
- Region classes are inferred from size, and size truth comes from loose hand-drawn outlines.
- The clean subset is small (104 images, 61 patients), and its CIs are wide.

Files: `external_cdd.json`, `external_cdd_per_image.csv`.

## External validation 2: TOMPEI-CMMD (CMMD full-field digital, MLO) (`prep_tompei.py`, `eval_external.py --dataset tompei`)

**Data.**
- TOMPEI-CMMD (TCIA analysis result v1, 2025, CC BY 4.0) on the local CMMD DICOMs: GE Senographe DS, China, 0.094 mm.
- Downloaded: the 4.8 MB annotation zip (1,385 JSON polygon files, MLO only) and the clinical sheet, into `/data/1TB/breasts/tompei-cmmd/`.
- **Matching annotations to local images.** TOMPEI drew on its own re-release of CMMD, with some left/right corrections.
  - Default: the local MLO image of the stated side, as-is, if 95 % of the polygon pixels fall inside the breast.
    This holds for 1,367 / 1,385 files.
  - 4 needed the other side or a mirror. 14 were dropped.
  - Four overlays checked by eye sit on visible masses.
  - Picking the best-scoring of all placements does not work: MLO masses usually lie where both the image and its mirror are breast.
- **Labels are per breast.** Shape irregular / round-oval / lobular / polygonal; polygonal has no CBIS term and is unscored.
  Margin indistinct (= ill-defined), microlobulated, spiculated, circumscribed, obscured. Pathology from CMMD biopsy.
- Images:
  - 997 lesion images with a mass-like polygon (mass, fibroadenoma, lipoma) of 2-30 mm radius;
  - **clean** 951: one polygon and no second mass in the sheet;
  - plus 1,051 normal breasts.
- Heavily malignant: 832 of 951 clean masses.
- Everything fixed on CBIS, as for CDD.

**Results, next to CDD and CBIS.**

| | TOMPEI clean (951) | CDD clean (104) | CBIS Mass-Test |
|---|---|---|---|
| A1 top-1 hit | 0.452 | 0.500 | 0.376 |
| re-ranked by mass-present | **0.521** (+0.068 [+0.033, +0.103]) | 0.596 (+0.096) | 0.511 (+0.135) |
| ceiling (mass in A1 top 5) | 0.868 | 0.702 | 0.609 |
| shape AUROC: irregular / oval / round / lobulated | 0.63 / 0.68 / 0.63 / 0.63 | 0.86 / 0.69 / 0.60 / - | 0.87 / 0.71 / 0.65 / 0.77 |
| margin AUROC: spiculated / circumscribed / ill-defined / microlobulated | 0.80 / 0.76 / 0.64 / 0.59 | 0.93 / 0.90 / 0.58 / 0.68 | 0.89 / 0.85 / 0.71 / 0.61 |
| shape top-1 (majority) | 0.29 (0.45) | 0.17 (0.38) | 0.50 (0.35) |
| margin top-1 (majority) | **0.33 (0.55)** | 0.44 (0.35) | 0.52 (0.33) |
| size r (log) | 0.39 | 0.61 | 0.77 |
| malignancy AUROC, CBM | **0.755** [0.705, 0.804] | 0.866 | 0.826 |
| malignancy AUROC, black box | 0.739 [0.685, 0.788] | 0.804 | 0.819 |
| readers' descriptors through the same head | 0.859 | 0.960 | 0.826 |

- Black box minus CBM: -0.017 [-0.056, +0.022].
- End to end over all 997 lesion images: AUROC 0.636 [0.593, 0.680], and 0.815 when the chosen region is the lesion.
- Mass vs normal breast (997 vs 1,051, image score = best candidate):
  - A1 0.670 [0.648, 0.693];
  - CBM re-rank score 0.675;
  - difference +0.005 [-0.022, +0.033], i.e. no gain.

**What this says.**
- **What transfers to a third, genuinely FFDM dataset:**
  - the mass-present re-rank (+0.07 over A1, CI clear of 0);
  - spiculated and circumscribed AUROC (0.80 / 0.76);
  - malignancy from concepts, at or above the black box.
- The CBM >= black box ordering now holds on all three test sets (CBIS +0.006, CDD +0.063, TOMPEI +0.017). Each external
  CI includes 0, so this is a consistent tendency, not a shown effect.
- **What does not transfer: the concept decisions.**
  - The model answers "lobulated" for 77 % and "circumscribed" for 50 % of TOMPEI masses.
  - So top-1 shape and margin fall *below* always guessing the commonest answer (margin 0.33 vs 0.55).
  - The ranking information is partly kept (AUROCs 0.59-0.80), but the probabilities are miscalibrated under the domain shift.
  - The template and LLM reports print these top-1 words, so on this dataset **the text would be confidently wrong about
    descriptors** even while the malignancy ranking stays useful.
  - Faithful-to-the-model is not correct-about-the-image. A deployment needs per-site concept recalibration (threshold or
    prior shift fitted on a small labelled target set), and the report should carry the concept probabilities, not only the top word.
- **Readers differ.** TOMPEI calls 55 % of masses "indistinct", CBIS 32 %, CDD 14 %. Part of the "error" is lexicon
  use, not vision. That is also why the readers' descriptors through the CBIS head give 0.86 here, not 0.96.
- **Detection of mass vs normal does not improve.** Both are near 0.67. The re-rank picks the right place among candidates
  but cannot say whether a breast has a mass. It was never trained against normal breasts: its negatives are A1 false
  positives in mass-bearing CBIS images.

**Caveats.**
- Descriptors are per breast and MLO only.
- 140 "invisible" malignant breasts are excluded by TOMPEI.
- The malignancy AUROC rests on 119 benign masses.
- Alignment assumes TOMPEI reused CMMD pixels for the as-is files (supported by the overlays and by A1 hitting the
  polygons as often as on CDD, not proven per file).
- Spacing is the CMMD paper value; the DICOMs carry no PixelSpacing.

Files: `external_tompei.json`, `external_tompei_per_image.csv`; matching table `<tompei>/derived_match.csv`.

## Per-site concept recalibration (`scripts/cbm/recal_external.py`, no network training)
Question: can a small labelled sample from a new site fix the top shape and margin words the report prints?

**Setup.**
- The network and the CBIS malignancy head stay frozen. Only small logistic maps on the concept logits are fitted, on
  half of the site's patients, and scored on the other half. This is repeated over 50 random patient halvings.
- Maps:
  - **intercept**: one logit offset per concept (prior shift).
  - **Platt**: slope and offset per concept.
  - **multinomial**: all 12 shape and margin logits feed one classifier per group, which predicts the site's labels.
    It can learn lexicon mappings (e.g. CBIS "lobulated" to TOMPEI "round/oval").
- **Baseline**: always answer the commonest label in the calibration half.
- **"Both"**: shape and margin both right, i.e. both descriptor words in the report are correct.
- **Brackets**: 2.5-97.5 percentiles over the 50 halvings. The halvings overlap, so these show split-to-split
  spread, not a formal CI.
- **Inputs**: lesion-centred crops of the clean subset. A second input is the region the re-rank picks, scored only
  where that region is on the lesion (what an end-to-end report describes).

**TOMPEI, lesion-centred (951 images; about 470 calibration patients per halving).**

| Map | Shape top-1 | Margin top-1 | Both right | Concept ECE (shape / margin) | Malignancy AUROC (CBIS head) |
|---|---|---|---|---|---|
| none (CBIS as-is) | 0.29 | 0.33 | 0.12 | 0.28 / 0.20 | 0.753 |
| intercept | 0.51 | 0.61 | 0.33 | 0.10 / 0.07 | 0.751 |
| Platt | 0.53 | 0.61 | 0.34 | 0.06 / 0.04 | 0.754 |
| multinomial | **0.59** | **0.63** | **0.39** | - | - |
| always commonest | 0.45 | 0.55 | 0.31 | - | - |

- Multinomial minus commonest: shape +0.14 [0.10, 0.18], margin +0.08 [0.05, 0.11], both +0.08 [0.04, 0.11].
- Platt "both" is only +0.03 [-0.02, +0.08] over the baseline.
- Recalibration does not just collapse onto one label. Under Platt, the most frequent prediction covers 55 % of shape
  answers and 84 % of margin answers; under multinomial, 57 % and 73 %.
- On the re-ranked region (495 images where it hits the lesion), the gains over the baseline are larger:
  - "Both" goes from 0.17 uncalibrated to 0.31 (Platt) and 0.33 (multinomial), against 0.18 for the baseline.
  - The multinomial gain is +0.14 [0.05, 0.23].

**Learning curve (TOMPEI, multinomial or Platt vs commonest label; same test halves).**
- With **10 patients**, the maps already lift top-1 from below the baseline to about it (intercept: shape 0.46,
  margin 0.55), but vary widely between draws.
- With **50 patients**, intercept and Platt add about +0.07 shape and +0.05 margin over the baseline. The bracket
  touches 0, and the multinomial is not yet better.
- With **200 patients**, the multinomial leads: shape +0.13 [0.07, 0.19], margin +0.06 [0.02, 0.10].
- So a prior-shift fix needs only tens of cases. Learning the site's vocabulary needs a few hundred.

**CDD, lesion-centred (104 images, 61 patients; about 30 calibration patients per halving, so wide brackets).**
- Shape top-1 rises from 0.18 to 0.57 (intercept); the baseline is 0.30.
- Margin top-1 rises from 0.46 to 0.54-0.56; the baseline is 0.32.
- "Both" rises from 0.13 to 0.34, against 0.07 for the baseline.
- Malignancy through the CBIS head goes from 0.871 to 0.89 (within the bracket).
- The multinomial is weakest here (30 patients is too few for it), consistent with the TOMPEI curve.

**What this says.**
- The concept failure on new sites is mostly **miscalibration, and it is cheap to fix**. A per-concept offset fitted
  on tens of labelled patients turns below-chance report words into above-baseline ones. Malignancy is untouched, as
  expected: the maps are monotone per concept, and the head reads probabilities.
- The ceiling is still low. Even recalibrated, both TOMPEI descriptor words are right for only about 0.34-0.39 of
  masses (the baseline is 0.31). Above-majority, but not reader-level.
- This is evidence for **printing probabilities, not only top words**: after Platt, concept ECE is 0.04-0.06, so the
  numbers in the report mean what they say on the new site.
- Fitting maps on target labels is site adaptation, not external validation. The fixed-from-CBIS numbers in the
  two sections above remain the external result.

Files: `recal_tompei.json`, `recal_cdd.json`.

## Site-recalibrated reports (`prep_site_reports.py`, `verbalize.py --dataset tompei|cdd`, no training)
Question: do the reports get the descriptors right once the concepts are recalibrated, and does the LLM stay faithful?

**Setup.**
- One patient halving per site (seed 0). Platt maps are fitted on the lesion-centred crops of the calibration half.
- Reports are written for the test half's clean images, from the region the CBIS re-rank picks. Each image gets two
  arms with the same region:
  - **cbis**: concepts as-is.
  - **site**: Platt-mapped shape and margin probabilities.
- Malignancy in both arms = the fixed CBIS head on that arm's concepts, so each report input is self-consistent.
- Writer: Qwen3-30B-A3B-AWQ, same prompt and checks as option 1, plus the three counterfactuals.
- Correctness against the readers is scored only where the region is on the lesion:
  - **first word**: is the first shape (margin) word in the report among the readers' labels?
  - **stated-probability ECE**: does the probability printed for that word match how often it is right?
- Differences are paired over images; CIs are 2,000 patient-bootstrap replicates.

**TOMPEI (477 test images; 238 with the region on the lesion, 181 with both labels scorable; LLM first word).**

| | cbis | site | site - cbis |
|---|---|---|---|
| Shape word right | 0.38 | 0.51 | +0.14 [0.03, 0.24] |
| Margin word right | 0.40 | 0.51 | +0.11 [0.03, 0.18] |
| Both words right | 0.17 | **0.30** | +0.13 [0.04, 0.20] |
| Stated-probability ECE, shape / margin | 0.25 / 0.24 | **0.06 / 0.13** | |
| All grounding checks pass | 0.973 | 0.975 | |
| Text follows margin / shape / flip counterfactual | 0.99 / 1.00 / 1.00 | 1.00 / 0.99 / 1.00 | |

**CDD (57 test images; 35 with the region on the lesion; about 30 calibration patients).**

| | cbis | site | site - cbis |
|---|---|---|---|
| Shape word right | 0.09 | 0.49 | +0.40 [0.24, 0.56] |
| Margin word right | 0.40 | 0.49 | +0.09 [-0.03, 0.21] |
| Both words right | 0.09 | **0.40** | +0.31 [0.14, 0.50] |
| Stated-probability ECE, shape / margin | 0.59 / 0.27 | 0.16 / 0.21 | |
| All grounding checks pass | 0.947 | 0.947 | |

**Other checks.**
- **Grounding is unchanged by recalibration.**
  - There are no unsupported descriptors and no forbidden content in either arm on either site.
  - The LLM's first word equals the input's top word in all but 1-3 reports, so correctness is set by the concepts,
    not the writer.
  - The remaining check failures are the impression word at bin edges (7-11 of 477 on TOMPEI).
- **Example (TOMPEI; readers: irregular, spiculated).**
  - cbis: "lobulated shape (0.57) and spiculated margin (0.54)".
  - site: "most likely irregular (0.51) and has ill-defined margins (0.63), with a secondary possibility of spiculated (0.53)".
  - The shape is fixed, but the margin prior shift towards TOMPEI's common "indistinct" demotes a correct
    "spiculated". The probabilities are honest about the closeness; the top word alone is not.
- **The malignancy probability is the next problem.** The CBIS head's impression bins are badly calibrated off-site:
  - TOMPEI: 88 % of the test masses are malignant. Masses the report calls "likely benign" are 85 % malignant in the
    cbis arm and 82 % in the site arm.
  - Recalibrating the concepts moves 179 images out of "likely benign" (307 to 128), but it does not fix the bins.
    The head's intercept encodes CBIS prevalence (about 40 % malignant).
  - CDD (46 % malignant) is closer: "likely benign" is 41 % malignant (cbis) and 34 % (site).
  - So the impression word needs its own per-site calibration (e.g. an intercept on the malignancy logit), and on a
    high-prevalence population "likely benign" should not be printed from a CBIS-calibrated number.
  - End-to-end malignancy AUROC over the test half is 0.60 (cbis) and 0.61 (site) on TOMPEI; 0.64 and 0.74 on CDD
    (57 images).

**What this says.**
- With a per-site calibration fitted on tens to hundreds of patients, the descriptor words in the reports become right
  about 1.7× (TOMPEI) to 4× (CDD) as often, and the printed probabilities become honest for shape (ECE 0.06 on TOMPEI).
- The LLM writer adds no error of its own: grounding and counterfactual-following are the same in both arms.
- Still, both words are right in under a third of TOMPEI reports. Recalibration fixes miscalibration, not
  discrimination. The next lever is the concepts themselves, or the impression word's own calibration.

Files: `site_reports_<dataset>_input.csv` (both arms' concepts per image), `verbalize_qwen30b_<dataset>.json` / `.csv`.

## Split by what A1 did with the mass (`scripts/cbm/strata_a1.py`)
Strata per mass: **caught** = A1's top-1 peak is on it; **top 2-5** = in A1's top 5 but not first; **missed** = not
in A1's top 5. Lesion-centred crops; everything fixed on CBIS. Malignancy CIs: patient bootstrap.

| | CBIS caught | CBIS top 2-5 | CBIS missed | TOMPEI caught | TOMPEI top 2-5 | TOMPEI missed |
|---|---|---|---|---|---|---|
| Masses | 131 | 90 | 144 | 430 | 395 | 126 |
| Median radius (mm) | 6.9 | 7.3 | 5.3 | 10.8 | 10.9 | 7.4 |
| CBIS subtlety (1-5, 5 = obvious) | 4.15 | 3.69 | 3.44 | - | - | - |
| Malignant share | 0.45 | 0.42 | 0.35 | 0.87 | 0.87 | 0.89 |
| Mean concept AUROC | 0.78 | 0.77 | 0.74 | 0.69 | 0.66 | 0.60 |
| Shape / margin top-1 | 0.55 / 0.61 | 0.46 / 0.48 | 0.44 / 0.52 | 0.33 / 0.36 | 0.27 / 0.29 | 0.20 / 0.33 |
| Both right | **0.40** | 0.24 | 0.24 | 0.12 | 0.14 | 0.09 |
| Size r (log) | 0.73 | 0.72 | 0.74 | 0.38 | 0.34 | 0.30 |
| Malignancy, CBM | 0.84 [0.76, 0.92] | 0.78 [0.67, 0.88] | 0.82 [0.74, 0.89] | 0.78 [0.71, 0.85] | 0.74 [0.66, 0.81] | 0.70 [0.55, 0.83] |
| Malignancy, black box | 0.89 | 0.78 | 0.78 | 0.78 | 0.74 | 0.59 |
| Malignancy, readers' descriptors | 0.85 | 0.77 | 0.84 | 0.87 | 0.85 | 0.84 |

Re-rank, by image stratum (share of images whose re-ranked top-1 is on a mass):

| | CBIS | TOMPEI |
|---|---|---|
| A1 caught: kept | 0.90 (131) | **0.74** (430) |
| A1 top 2-5: rescued | 0.70 (81) | 0.44 (395) |
| A1 missed | 0 (136) | 0 (126) |
| Overall A1 -> re-rank | 0.38 -> 0.50 | 0.45 -> 0.52 |

- **The masses A1 misses are smaller and subtler**: 5.3 vs 6.9 mm and subtlety 3.4 vs 4.2 on CBIS; 7.4 vs 10.8 mm on TOMPEI.
  The concept model does worse on them too: concept AUROC 0.74 vs 0.78 on CBIS and 0.60 vs 0.69 on TOMPEI; on CBIS
  "both right" is 0.24 vs 0.40. So the two models find the same masses hard.
- **Malignancy degrades less than the concepts.** The CBM stays at 0.82 on CBIS-missed masses and 0.70 on TOMPEI-missed.
  The black box falls further on the hard strata (CBIS 0.89 -> 0.78; TOMPEI 0.78 -> 0.59). The strata CIs overlap, so
  this is a hint, not a result.
- **On TOMPEI the re-rank throws away a quarter of A1's correct top picks** (keeps 0.74, vs 0.90 on CBIS).
  - The net +0.07 is 175 rescues minus 110 losses.
  - The re-rank weight (alpha = 20, set on CBIS) all but ignores A1's score. On a digital site where A1 is better
    (top-1 0.45 vs 0.38), that discards information.
  - Giving A1's score more weight is the obvious fix. Choosing that weight on TOMPEI would be site tuning, not
    external validation.
- The missed stratum (39 % of CBIS masses, 13 % of TOMPEI) is lost before the concept model sees it. Its concept
  and malignancy numbers here are oracle-localized: they apply only if some other detector found these masses.

Files: `strata_a1.json`.

## Keep all 5 candidates instead of the re-rank pick (`scripts/cbm/all5.py`)
Every one of A1's 5 candidates gets concepts and a malignancy estimate; none is chosen. Settings fixed on CBIS.

| | CBIS (348 images) | TOMPEI (997 mass images, 1051 normals) |
|---|---|---|
| Mass caught: A1 top-1 / re-rank pick / any of 5 | 0.38 / 0.50 / **0.61** | 0.46 / 0.52 / **0.87** |
| False regions per mass image, all 5 kept | 4.2 | 3.3 (5.0 per normal) |
| Keep only mass-present >= 0.5: caught | 0.51 | 0.41 |
| ... false regions per mass image / per normal image | 0.43 / - | 0.46 / 0.42 |
| Keep only mass-present >= 0.9: caught | 0.41 | 0.17 |
| ... false regions per mass image / per normal image | 0.12 / - | 0.27 / 0.22 |
| Region with the highest malignancy is a false region | 0.73 | 0.68 |
| Image malignancy AUROC: re-rank pick | 0.73 | 0.64 |
| ... max over the 5 | 0.72 | 0.61 |
| ... mean weighted by mass-present | **0.74** | **0.70** |

- **Keeping all 5 catches more masses** (TOMPEI 0.52 to 0.87), but with 3-4 false regions per image. Each would get
  its own concepts and malignancy, i.e. a report about a mass that is not there.
- **On CBIS a mass-present threshold works like the ranker.** At 0.5 it catches 0.51 with 1.07 regions per image.
- **On TOMPEI it does not transfer.**
  - At 0.5 it catches only 0.41, and normal breasts get almost as many flagged regions (0.42 per image) as mass
    images (0.46).
  - The present probability ranks candidates within an image (the pick works) but is not calibrated across
    images or sites. Same pattern as mass-vs-normal 0.67.
- **Pooling malignancy needs the present weighting.** The highest-malignancy region is usually a false one, so max
  pooling is worst. Weighting by mass-present gives the best image score: on TOMPEI 0.70 vs 0.64 for the pick, since
  it does not bet on one region.

Files: `all5.json`.

## Human in the loop: show A1's top k, the expert picks the mass (`scripts/cbm/hitl_topk.py`)
Use case: an expert sees all k candidates and picks the one on the mass. The concept model describes that candidate,
cropped at A1's point (not the true centre). The measure is performance given that the mass is caught in the top k.
If several candidates hit, the expert's pick is the highest-ranked one. Settings fixed on CBIS.

| | CBIS k=1 | k=3 | k=5 | TOMPEI k=1 | k=3 | k=5 |
|---|---|---|---|---|---|---|
| Masses caught in top k | 0.36 (131) | 0.53 (193) | **0.61** (221) | 0.45 (430) | 0.78 (743) | **0.87** (825) |
| Mean concept AUROC | 0.79 | 0.78 | 0.78 | 0.67 | 0.67 | 0.66 |
| Shape / margin top-1 | 0.56 / 0.61 | 0.53 / 0.57 | 0.52 / 0.56 | 0.33 / 0.37 | 0.32 / 0.34 | 0.31 / 0.33 |
| Both right | 0.39 | 0.36 | 0.33 | 0.13 | 0.13 | 0.12 |
| Size r (log) | 0.66 | 0.65 | 0.64 | **0.08** | 0.07 | 0.07 |
| Malignancy AUROC, CBM | 0.84 [0.76, 0.91] | 0.82 | 0.81 [0.75, 0.87] | 0.76 [0.69, 0.84] | 0.75 | 0.74 [0.68, 0.80] |
| Same masses, true-centre crop: CBM malignancy | 0.84 | 0.83 | 0.83 | 0.78 | 0.77 | 0.76 |
| Readers' descriptors through the head | 0.85 | 0.83 | 0.82 | 0.87 | 0.87 | 0.87 |

For comparison, all masses at the true centre: CBIS 0.826 malignancy / both 0.30; TOMPEI 0.755 / 0.12.

- **Going from k=1 to k=5 adds coverage at little cost in quality.**
  - CBIS catches 0.61 of masses instead of 0.36, with malignancy 0.81 vs 0.84 and both-right 0.33 vs 0.39.
  - TOMPEI catches 0.87 instead of 0.45, with malignancy 0.74 vs 0.76.
  - The masses added at ranks 2-5 are a little harder, but not much.
- **A1's off-centre point costs little for concepts and malignancy.** At A1's candidate vs the true centre on the same
  masses: concept AUROC within 0.01-0.02, malignancy within 0.01-0.02.
- **Size breaks on TOMPEI at A1's point** (r 0.07 vs 0.36 centred).
  - A1's peak sits a median 6.9 mm from the mass centre on TOMPEI (90th percentile 16.7 mm), against 3.1 mm on CBIS.
  - TOMPEI masses are larger (radius about 11 mm), and A1 peaks on a part of them. The size head was trained on crops
    within 4 mm of the centre.
  - Fixes with no training: let the expert click the centre, or re-centre the crop on the concept model's
    mass-present peak around A1's point.
- **The ceiling here is the concept model, not localization.** Given the right candidate, performance is what the
  model does at the true centre: CBIS good, TOMPEI concept words weak until calibrated (previous sections).

Files: `hitl_topk.json`.

### Sweep to k = 20 (`prep_cbm.py --cands 20`, `hitl_topk.py`, chance baseline `random_topk.py`)
A1's top 20 per image were extracted once more (its first 5 match the stored candidates exactly). The chance baseline
uses k random breast points >= 10 mm apart, with the same hit rule.

| k | CBIS caught | random | <= 5 mm | 5-8 mm | > 8 mm | malignancy (CBM) | both right | TOMPEI caught | random | <= 5 mm | 5-8 mm | > 8 mm | malignancy (CBM) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.36 | 0.03 | 0.13 | 0.41 | 0.45 | 0.84 | 0.39 | 0.45 | 0.08 | 0.08 | 0.45 | 0.48 | 0.76 |
| 3 | 0.53 | 0.08 | 0.19 | 0.62 | 0.64 | 0.82 | 0.35 | 0.78 | 0.22 | 0.28 | 0.71 | 0.84 | 0.75 |
| 5 | 0.61 | 0.13 | 0.23 | 0.69 | 0.76 | 0.81 | 0.32 | 0.87 | 0.32 | 0.36 | 0.80 | 0.93 | 0.74 |
| 8 | 0.66 | 0.20 | 0.29 | 0.72 | 0.84 | 0.80 | 0.31 | 0.92 | 0.45 | 0.44 | 0.85 | 0.98 | 0.74 |
| 10 | 0.69 | 0.25 | 0.32 | 0.74 | 0.90 | 0.79 | 0.32 | 0.94 | 0.51 | 0.54 | 0.88 | 0.98 | 0.74 |
| 15 | 0.72 | 0.36 | 0.37 | 0.78 | 0.91 | 0.80 | 0.30 | 0.96 | 0.65 | 0.62 | 0.93 | 0.99 | 0.74 |
| 20 | **0.75** | 0.45 | 0.39 | 0.80 | 0.93 | 0.80 | 0.30 | **0.97** | 0.75 | 0.70 | 0.95 | 0.99 | 0.74 |

Masses per size bin: CBIS 79 / 198 / 88; TOMPEI 50 / 216 / 685. Malignancy and both-right are on the caught masses,
cropped at A1's candidate. TOMPEI both-right stays 0.12-0.13 (uncalibrated), and its size r stays about 0.1.

- **Coverage keeps rising with k, and quality given caught barely moves.**
  - CBIS: k 5 to 20 adds 51 masses (0.61 to 0.75). Malignancy on the caught set goes from 0.81 to 0.80; both-right
    from 0.32 to 0.30.
  - TOMPEI: k 5 to 20 goes from 0.87 to 0.97 of masses, with malignancy flat at 0.74.
  - So the masses A1 ranks 6-20 are described about as well as the first five.
- **Small masses are where k helps most, and they stay the gap.**
  - CBIS masses <= 5 mm: 0.23 at k=5, 0.39 at k=20.
  - TOMPEI masses <= 5 mm: 0.36 to 0.70.
  - Masses > 8 mm are nearly all caught by k=10 (CBIS 0.90, TOMPEI 0.98).
- **Part of the gain at large k is coverage, not A1.**
  - 20 random points catch 0.45 (CBIS) and 0.75 (TOMPEI). The 4 mm hit zone around a mask covers a median 2.4 % of
    the breast on CBIS and 6.2 % on TOMPEI, whose masses are larger.
  - A1 stays far above chance: CBIS 0.75 vs 0.45 at k=20, and 0.61 vs 0.13 at k=5.
  - The marginal value per extra candidate falls. On CBIS, k 10 to 20 adds +0.06 for A1 vs +0.19 for random points.
- **Choosing k is a reader-workload question.**
  - k=10 is a natural knee on both: CBIS 0.69 and TOMPEI 0.94 of masses, with large masses nearly complete.
  - Beyond that, each candidate mostly buys small CBIS masses at near-chance efficiency.

### A1's own detection (`scripts/cbm/a1_detection.py`)
From A1's top 20 per image, with no concept model involved.

| | CBIS (348 images, 365 masses, no normals) | TOMPEI (951 mass + 1051 normal images) |
|---|---|---|
| Candidate AUROC (A1 score: on a mass vs not, mass images) | 0.76 | 0.68 |
| Hit rate of the rank-1 / 2 / 3 / 5 / 10 / 20 candidate | 0.38 / 0.20 / 0.09 / 0.08 / 0.03 / 0.01 | 0.45 / 0.37 / 0.30 / 0.24 / 0.18 / 0.09 |
| FROC sensitivity at 0.5 / 1 / 2 / 4 false regions per image | 0.33 / 0.43 / 0.53 / 0.61 | 0.40 / 0.57 / 0.73 / 0.85 |
| Image mass vs normal AUROC (max A1 score) | - | 0.66 |

- The FROC thresholds A1's score across images. Recall at k (previous table) takes the top k of each image instead,
  which is fairer to A1, whose score is not comparable across images.
- At 4 false regions per image the FROC gives about recall at k=5 (CBIS 0.61 / 0.61; TOMPEI 0.85 / 0.87).
- In the human-in-the-loop setup, **recall at k is the ceiling on coverage**: a mass outside the top k is never
  described. The concept model's malignancy AUROC on caught masses (0.80 / 0.74) is a different quantity, about
  benign vs malignant among found masses, so it is not bounded by A1's candidate or image AUROC.

## Caveats
- One seed and one backbone. Checkpoints were chosen on validation and evaluated once on test.
  - The black box peaked early (epoch 3, val malignancy 0.81) and its selection metric mixes in present AUROC.
- The re-rank weight hit the top of its grid, i.e. "present score only". The combined and present-only rows are
  essentially the same model.
- Concepts are CBIS's own labels: multi-label, single reader, noisy. Microlobulated (prevalence 0.08) and round (0.11) are the weakest.
- Every image contains a mass and there are no normals, so mass-present is only tested as a ranker among candidates.
- Lesion-centred results (1, 2) use the true lesion centre (oracle localization). The end-to-end numbers (4) do not.
- Digitized film. Nothing here is tested on digital mammograms (INbreast is reserved for calibration/selection).

## Files
- `results.json`: all numbers above.
- `per_lesion.csv`: lesion-centred predictions, concepts, and intervention probabilities.
- `per_image.csv`: end-to-end choice, hit, malignancy, and report text.
