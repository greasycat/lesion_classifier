# Source of truth — round 2, local vs global gap fill

Read with `literature_matrix.md` and `synthesis.md` in this folder. The round-1 anchors
(`../../../round-1/lit/source_of_truth.md`) and the round-2 sim-to-real anchors (`../source_of_truth.md`)
stay in force. Nothing here replaces them.

## Decision

**No paper qualifies as a source of truth for the model-side question.** The question is whether
adding global information to a local mass map improves *localization*. Two papers are designated as
**protocol anchors**: one for the human-perception side and one for the human–model combination.
One paper is designated as the **method anchor** for testing a context add-on to a patch detector.

| Role | Paper | Why |
|---|---|---|
| Model side, local vs global for pixel-level mass localization | **None qualifies** | Every ablation found is at image level (GMIC, held), lesion-classification level (Wu 2020, held) or candidate level (Kooi 2017). AGN uses FROC recall but reports no CI or test. None stratifies by lesion size. None measures a map. Promoting the nearest one would import an image-level metric into a map question |
| Method anchor, context add-on to a patch detector | Kooi & Karssemeijer 2017, *J Med Imaging* 4(4):044501 (doi 10.1117/1.JMI.4.4.044501) | The only mammography paper found that adds one extra context source to a fixed patch CNN, compares on the same candidates, and tests the difference over the full ROC and at high specificity separately |
| Human protocol anchor, global gist | Brennan et al. 2018, *Sci Rep* 8:8717 (doi 10.1038/s41598-018-26100-5) | Full text read. Fully specified, replicable brief-presentation protocol with per-reader AUC and a stated test. Builds on Evans 2013/2016 (same group) |
| Human–model combination anchor | Gandomkar et al. 2021, *Sci Rep* 11 (doi 10.1038/s41598-021-99582-5) | Combines human global evidence with the **Shen 2019 patch-based model**, the round-1 image-level source of truth (`1994a4ab424b`), under a stated CV scheme and CI. It is the only paper found that measures what human global evidence adds to local-patch DL |

**Held papers that stay the references they already were:**
- GMIC (`01b1d59f506f`) remains the global+local architecture and the arm-B reference. Its ablation
  numbers are now quoted in the matrix (§0).
- GLAM (`84e57e5ae2b7`) remains the PxAP convention.

## Method anchor: Kooi & Karssemeijer 2017 (full text read)

- **Model.**
  - Candidate detector → 250×250 px patches (5 cm at 200 µm) → CNN.
  - Context source: a patch at the linearly mapped location in the contralateral (symmetry) or prior
    (temporal) image.
  - Variant 1: two-stream fusion CNN, both patches seen in training and test.
  - Variant 2: CNN feature extractor + gradient-boosted trees on concatenated features.
  - Missing priors are handled by imputation (same image, or a black image).
- **Data.** Private Dutch screening data. Soft-tissue (mass) candidates, malignant vs not.
- **Metric.** Candidate-level ROC AUC with bootstrap confidence intervals; partial-AUC comparison on
  FPR [0, 0.2].
- **Reported numbers.**
  - Baseline 0.87 [0.853, 0.893].
  - Symmetry, fusion: 0.895 [0.877, 0.913]: "significant difference at high specificity on the
    interval [0, 0.2], p = 0.02 between the first architecture and the baseline, but no significant
    difference on the full AUC (p = 0.14)".
  - Symmetry, feature + GBT: 0.88 [0.859, 0.90].
  - Temporal: 0.884 [0.866, 0.902] and 0.879 [0.858, 0.898]. "improvements were consistent, they
    were not found to be significant".
- **What a design takes from it.** Add **one** context source at a time to a **fixed** local model,
  score on the **same** units, and test both the full curve and the low-FP / high-specificity region
  separately.

## Human protocol anchor: Brennan et al. 2018 (full text read)

- **Readers.** 23 radiologists / breast physicians (BreastScreen readers).
- **Stimuli.**
  - 200 unilateral CC mammograms, 40 per category: Cancer, Contra (normal breast contralateral to
    cancer), Prior-Vis, Prior-Invis, Normal.
- **Procedure.**
  - Each image is shown for 500 ms in the centre of the screen.
  - Then a white breast-shaped mask is shown for 500 ms.
  - The reader rates "would you recall" on 0 (confident normal) to 100 (confident abnormal).
  - MATLAB presentation.
- **Analysis.**
  - Per reader, four pairwise ROC analyses: each category vs Normal, 80 images each.
  - Per-reader AUC. Wilcoxon signed-rank test of the reader AUCs against 0.5.
  - Kruskal–Wallis for density, lesion type, size and position effects on the gist score.
    Uncorrected, as stated.
- **Reported numbers.**
  - Median AUC − 0.5: Cancer 0.313, Contra 0.148, Prior-Vis 0.142, Prior-Invis 0.055. All above
    chance.
  - No association of gist strength with density, mass vs non-mass, lesion size (split at median
    10 mm²) or distance to centre.
- **Origin of the effect** (Evans 2013, full text; Evans 2016, abstract):
  - d′ ≈ 1 at 250–2,000 ms with localization at chance.
  - The signal is stronger in high spatial frequencies and present in the contralateral breast.

## Human–model combination anchor: Gandomkar et al. 2021 (full text read)

- **Experiment 1.**
  - 19 radiologists read 60 cases (19 cancer, 41 normal) twice: at 500 ms (gist) and in normal
    viewing.
  - Repeated-measures correlation: cancers rm-corr 0.012 (p = 0.82, CI −0.09 to 0.12); normals
    0.238 (p < 0.001).
- **Experiment 2.**
  - 53 radiologists' 500 ms gist scores, combined with the abnormality score of the Shen 2019 patch →
    whole-image model by an SVM.
  - Leave-one-out cross-validation, per reader and for the average reader.
- **Metric.** AUC with 95% CI.
- **Reported numbers (average reader).**
  - Gist 0.76 (0.62–0.86), DL 0.79 (0.63–0.89), SVM 0.88 (0.79–0.94).
  - For every reader whose gist AUC beat chance, the SVM beat DL alone.
- **What a design takes from it.**
  - Human global evidence and local-patch DL evidence are close to independent.
  - The fair test of "does adding X help" is a cross-validated combination evaluated on the same
    cases, reported with a CI.

## Protocol the round-2 experiments and the behaviour study should obey (where this scope applies)

1. **Baseline (model).** The arm-A local map (A1/A2 as defined in `../../plan.md`), unchanged. A
   global or context add-on (larger crop, multi-scale input, dilated context, saliency prior) counts
   as a win only against that map, on the same images, with the add-on as the only change (Kooi).
2. **Metrics (model).**
   - Keep the round-2 map metrics: PxAP, Bx/W NLL, FROC (Mehrtash, GLAM, round-2 plan).
   - Add, for any global add-on:
     - (a) FROC sensitivity at **0.125–0.5 FP/image** as a pre-registered secondary endpoint, since
       context gains concentrate there (Kooi p only on FPR ≤ 0.2; Wei 2011; AGN at R@0.5);
     - (b) every localization metric **stratified by mask equivalent radius** (round-2 strata ≤7.5 /
       7.5–10 / >10 mm);
     - (c) for the 9 mm question, **coverage as a function of distance from the lesion edge**
       (interior vs rim). This is a new diagnostic, so its acceptance threshold must be declared
       before running.
3. **Statistics (model).**
   - Unchanged from round 2: paired patient-level bootstrap of the difference, 2,000 replicates.
   - Holm correction within each phase.
   - Report the full-curve and the low-FP comparisons separately, as Kooi did. Do not let a
     significant low-FP result stand in for a full-curve claim.
4. **Texture-reliance diagnostic (optional, CPU or inference only).**
   - Makino-style Gaussian low-pass at increasing severity on real test images.
   - Mass (soft-tissue) cases only, never pooled with calcifications (Makino's Simpson's-paradox
     point).
   - Record the change in map evidence at lesion pixels vs background.
   - No paper has done this for maps, so report it as descriptive.
5. **Behaviour study (if a brief-glimpse condition is added).**
   - Follow Brennan:
     - fixed 500 ms exposure, then a breast-shaped mask;
     - 0–100 rating;
     - per-participant AUC vs a normal category;
     - Wilcoxon signed-rank against 0.5;
     - record localization separately from detection (Evans 2013).
   - To claim that a heatmap adds to the participant's own evidence, use a Gandomkar-style
     cross-validated combination with a CI, or a within-participant with/without-map MRMC
     comparison of AUC, as in Rodríguez-Ruiz 2019 and Gommers 2025.
   - Whether a *local* map vs a *global* map changes reader accuracy, localization or gaze is
     **untested in the literature**. That comparison would be new and must be pre-registered, not
     inferred from these papers.
6. **Stimulus caveat.**
   - No study has measured a gist response to in-silico (VICTRE/M-SYNTH) mammograms.
   - M-SYNTH is CC-only and unilateral, so contralateral and prior global cues do not exist in its
     stimuli. Any "global" claim in the behaviour study is limited to within-breast context.
