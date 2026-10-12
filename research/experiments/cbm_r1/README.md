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
