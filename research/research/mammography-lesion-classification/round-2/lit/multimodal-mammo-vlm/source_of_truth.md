# Source of truth — round 2, multimodal / vision-language models for mammography (scope A)

Read with `literature_matrix.md` and `synthesis.md` in this folder. These stay in force and nothing
here replaces them:
- the round-1 anchors (`../../../round-1/lit/source_of_truth.md`): Shen 2019 image-level protocol,
  Mehrtash 2020 map calibration;
- the round-2 sim-to-real anchor (`../source_of_truth.md`): SyntheX;
- the local/global and frequency anchors (`../gapfill-local-global/`,
  `../gapfill-frequency-transformer/`), including Isensee 2024's rule that a new block must be
  isolated from confounding boosters.

Scope B (sibling survey) may designate its own anchors for the reasoning and agent side. This file
covers scope A only.

## Decision

**No paper is a source of truth for the actual design question.** The question is: does text
reasoning added on top of a frozen, M-SYNTH-trained patch heatmap (A1) give correct, grounded
statements about real mammograms, especially for small masses?
- No paper adds a language model on top of an existing lesion heatmap and tests the pair.
- No mammography VLM is trained on synthetic images or on captions built from simulation
  parameters.
- No VLM paper stratifies its results by lesion size.

Promoting the nearest paper to fill that slot would import a closed-set VQA or report-similarity
metric into a grounding question.

What the field does have is one peer-reviewed **benchmark** that defines the mammography text task,
its baseline and its metric. That paper is designated the **benchmark source of truth**. Three
anchors cover the parts it does not.

| Role | Paper | Why |
|---|---|---|
| **Benchmark source of truth** (baseline + metric) | Zhu J., Huang F., Luo Q., Chen H. 2025, *A Benchmark for Breast Cancer Screening and Diagnosis in Mammogram Visual Question Answering* (**MammoVQA**), *Nature Communications*, doi 10.1038/s41467-025-66507-z. Preprint doi 10.21203/rs.3.rs-6543886/v1 (library `ef808f9a1c41`) | The only peer-reviewed, public, multi-dataset benchmark of VLMs on mammograms. It includes CBIS-DDSM and INbreast, it has a released fine-tuned baseline (LLaVA-Mammo), and it shows that every general and medical VLM is at chance. Read in full from the preprint. The published version is larger (see below) |
| **Protocol anchor**: grounding and counterfactual evaluation | Qu B. et al. 2026, *Accuracy Overstates Evidence Grounding and Abstention Reliability in Mammography Vision-Language Models*, medRxiv, doi 10.64898/2026.09.10.26361944 (library `f3ee1d343c08`) | Full text read. The only mammography VLM evaluation that requires the stated answer to be backed by a box on the lesion and to change when the lesion is removed. It uses patient-grouped bootstrap CIs on paired differences. That is the claim a heatmap-backed text model would make |
| **Method anchor**: high-resolution VLM with a built-in heatmap | Jeon Y.S. et al. 2026, *Solving the Needle-in-a-Haystack Problem in Mammography Vision–Language Model with Differentiable Subset Sampling* (**TopKSigLIP**), arXiv 2609.03085 (library `795726e3231b`) | Full text read. Its architecture is "a low-res patch-importance map selects K high-res patches, which feed the language-aligned encoder". That is structurally what A1's calibrated cell map + top-k places would do. It ablates resolution and ROI supervision, and it scores the map with pixel AP and Pointing Game |
| **Report-generation anchor** (held) | Ghosh S. et al. 2025/26, *Mammo-FM*, arXiv 2512.00198 (held `c3af74ea65a3`), its Mammo-GRG component | Read for this scope. Its report generator ends with "a final grounding stage" that fuses the draft with the vision model's zero-shot findings, and it scores reports with a mammography-adapted GREEN metric instead of BLEU. This is the closest published precedent for "image model findings constrain the text" |

## Benchmark source of truth: MammoVQA (full text of preprint read)

**Versions.**
- **Preprint (read):** 11 public datasets → 104,914 images with 337,730 QA pairs (image level)
  plus 72,518 exams (475,971 images) with 144,169 QA pairs (exam level). 9 zero-shot LVLMs.
- **Published Nature Communications version (abstract only):** "unifies 15 public datasets,
  comprising 131,847 images (421K question-answering pairs) ... 72,518 exams (476K images, 144K
  question-answering pairs)". 12 LVLMs (6 general, 6 medical). LLaVA-Mammo "+19.66% weighted
  accuracy gains over the best recent high-performance model in internal validation, with average
  +21.21% ... in external validation".
- A replication should use the released GitHub split (`github.com/PiggyJerry/MammoVQA`) and quote
  the published numbers, with the preprint numbers as the read reference.

**Task (data).**
- Classification labels from public datasets are turned into multiple-choice questions.
- Sub-datasets in the preprint: BMCD, CBIS-DDSM, CDD-CESM, DMID, INbreast, MIAS, CSAW-M,
  KAU-BCMD, VinDr-Mammo, RSNA, EMBED (exam level).
- Image-level datasets are split into "breast" (whole image) and "finding" (crops cut from the
  bounding boxes). For finding datasets that only contain abnormal crops, "random crops of the
  same size as the findings are taken from the original images to create normal cases".
- Nine question topics: background tissue, masking potential, density, BI-RADS, laterality, view,
  subtlety, pathology (breast / finding), abnormality (breast / finding).
- GPT-4o writes four question phrasings per topic and one is drawn at random. Options are shuffled.
- Split 7:1:2 (train : validation : benchmark), proportional per sub-dataset. The preprint does
  **not** state a patient-level split.
- External validation: DBT, LAMIS, MM, NLBS.

**Baseline a new model must beat.**
- **LLaVA-Mammo**: LLaVA-NeXT, Vicuna-7B, LoRA on the LLM only (lora_alpha = lora_r = 8, dropout
  0.05). 1 epoch, batch 16, lr 2 × 10⁻⁵, about 10 days on 4 × NVIDIA L20. Vision tower frozen.
- **Closed-set reference:** ViLT-Mammo and ViLT-Mammo-Expert (DINOv2 vision backbone,
  classification heads).
- **Zero-shot floor:** general and medical VLMs at chance. Preprint: MiniGPT-4, BLIP-2,
  InstructBLIP, LLaVA-NeXT-Interleave, LLaVA-Med, RadFM, Med-Flamingo, MedVInT-TD, MedDr.

**Comparison metric (verbatim definitions).**
- Absolute Accuracy = (1/N) Σᵢ scoreᵢ.
- Weighted Accuracy = Σᵢ wᵢ·scoreᵢ / Σᵢ wᵢ with wᵢ = 1/|Cᵢ|, "where ... |Cᵢ| is the number of
  samples in the i-th sample's category". This is balanced accuracy over the answer classes.
- Reported per question topic and per sub-dataset, with CIs in the figures.
- Answer parsing for single-choice questions: difflib similarity to each option, then fuzzywuzzy
  for ties; if still tied, "make no choice", counted wrong.
- Answer parsing for multiple-choice questions: keyword matching; correct only if all correct
  answers appear.

**Reported numbers a replication must hit (preprint, image level).**

| Quantity | Value |
|---|---|
| LLaVA-Mammo average weighted accuracy | 48.97% (+21.00 over best LVLM, MedDr) |
| LLaVA-Mammo average absolute accuracy | 72.56% (+42.42 over LLaVA-NeXT-Interleave) |
| Weighted accuracy: background tissue / masking / density | 54.46 / 27.02 / 66.85 |
| Weighted accuracy: BI-RADS (breast) | 32.31 |
| Weighted accuracy: laterality | 85.06 |
| Weighted accuracy: **abnormality (finding)** | **13.61** |
| Weighted accuracy: subtlety / pathology (breast) / pathology (finding) / view / abnormality (breast) | 37.23 / 46.34 / 70.60 / 98.45 / 6.72 |
| Exam level: density (exam) weighted accuracy | 65.91 |
| Exam level: BI-RADS (exam) | only +2.41 over RadFM (+0.85 over random guess) |

**Validation protocol (the authors' own).**
- Held-out benchmark split plus four external datasets.
- CIs on absolute and weighted accuracy.
- Comparison against the random-guess accuracy for each topic (number of answer categories).
- The "statistically equivalent to random guessing" claim rests on CIs overlapping the
  random-guess line. **No named hypothesis test** appears in the preprint.
- This protocol is too weak for this project's claims. Use it for the benchmark numbers and add
  the Qu 2026 protocol below.

**Authors' own diagnosis that matters here (quoted).**
- LLaVA-Mammo "performs very well in tasks such as view and laterality that only require
  macro-information for prediction, but performs poorly in problems such as identifying
  abnormalities in breast images that require detailed information. This shows that LLaVA-Mammo
  has a poor ability to capture detailed information".
- Fig. 3e: "the overall performance of the finding dataset is significantly higher than that of
  the breast dataset. This result reflects LLaVA-Mammo's limitations in extracting detailed
  information from breast images."

**Flags for using MammoVQA in this project.**
- **INbreast and CBIS-DDSM are inside MammoVQA's train/benchmark pool**, and the split is not
  stated to be by patient.
  - Any MammoVQA-trained component would have seen INbreast/CBIS images, and the project's
    INbreast is a calibration/selection set, not a test set.
  - So MammoVQA-trained weights cannot be scored on INbreast or CBIS as if they were unseen.
- The task is closed-set and label-derived. No answer is ever checked against a location.
- The benchmark has no lesion-size stratification.

## Protocol anchor: Qu et al. 2026 (full text read)

**Data.**
- 1,650 original image–task instances from 1,005 mammograms: CBIS-DDSM 1,250 instances
  (622 pathology + 628 abnormality), MIAS 46, VinDr-Mammo 354 (abnormality only).
- Pathology subset: 377 benign / 268 malignant.
- Abnormality labels include calcification (375), mass (580), architectural distortion (22) and
  asymmetry (80).

**Image conditions (each instance is a triplet).**
1. **Original.**
2. **Lesion removal.** Every annotated lesion box needed by the question (expanded 10% per side)
   is replaced with reconstructed tissue: a robust low-frequency fit, plus a high-frequency
   residual from a donor patch with similar texture, plus boundary correction, with smooth blending
   αᵢ(p) = tᵢ(p)²(3 − 2tᵢ(p)). The image is then "evidence-insufficient".
3. **Random-removal control.** The same operator is applied to a lesion-free region matched one to
   one in width and height.

**Metrics (verbatim or close).**
- Pathology classification: macro-F1. Abnormality identification: Exact Match and macro-F1.
- Abstaining on an answerable original counts as wrong.
- **Grounded Answer Success:** a correct complete answer **and** a valid one-to-one label–box
  correspondence **and** gᵢ(ℓ) = max IoU(b̂ᵢ(ℓ), b) ≥ τg for every label.
  - τg = 0.30, "a permissive but meaningful criterion". 0.40 and 0.50 are sensitivity analyses.
- **Counterfactual Specificity:** abstains (evidence insufficient) on the lesion-removal image.
- **Joint Reliability:** correct + grounded on the original, abstains on lesion removal, and keeps
  the answer on random removal, all within the same triplet.
- Also: Coverage, Selective Accuracy, tie-aware AURC, 10-bin ECE, structured-output validity.
- **Box filter:** "Predicted boxes are rejected if their normalized area ratio is at most 0.0005 or
  at least 0.25, or if they are edge-degenerate."

**Statistics.**
- "95% confidence intervals obtained from 1,000 grouped nonparametric bootstrap resamples". The
  patient/study groups are resampled, and every task and view from one group stays together.
- Model differences use paired intervals: the metric difference is computed within each resample.

**Reported numbers.**

| Quantity | Best model | Value |
|---|---|---|
| Pathology macro-F1 | InternVL3.5-8B | 53.75% |
| Abnormality Exact Match | Huatuo Vision-34B | 52.44% |
| Grounded Answer Success | GPT-5.6 Sol | 21.99% (21.86% on pathology) |
| Counterfactual Specificity | Lingshu-7B | 35.19% |
| **Joint Reliability** | GPT-5.6 Sol | **6.47%** |

- Open-weight best Joint Reliability: Qwen3-VL-32B, 2.98%.
- MedGemma-4B grounded success: 0.62 (pathology) / 0.40 (abnormality).
- LLaVA-Med-7B grounded success: 0.00; its structured-output validity was 6.91%.

**Flag: the box filter penalizes the project's target lesions (my arithmetic, not the paper's).**
- On a 24 × 30 cm field (72,000 mm²), a box tight on a 5 mm mass covers 25 mm², a ratio of
  ≈ 0.00035. That is **below the 0.0005 floor**, so the box would be rejected.
- A 7 mm mass gives ≈ 0.00068, which passes.
- A replication on small masses must report the floor it uses, or move to a physical-size floor.

## Method anchor: TopKSigLIP (full text read)

**Model specification.**
- Input view resized to 1536 × 768 after background removal.
- Low-res copy x_low (×3 down, 512 × 512) → encoder f_vg → non-negative patch-importance scores
  w over a 16 × 16 grid (N = 256 patches, 181 × 181 px, 50% overlap).
- **Gumbel-top-K** sampling with an annealed relaxation (temperature τ 1 → 2/3) picks K = 15
  patches during training. K = 15/30/45 are tested at inference.
- Patch encoder f_vl: ConvNeXt-Tiny (28.6M params). Image embedding z_v = mean of the K patch
  embeddings.
- Text tower: LLM-preprocessed EMBED reports, context length 170.
- **Sup-sigmoid loss:** SigLIP sigmoid loss with soft labels derived from structured data, with
  learnable temperature γ (init 10). It replaces the contrastive loss, "which falsely repels
  semantically similar pairs". 75% of EMBED exams are BI-RADS 1.
- Optional ROI supervision on w (Dice, λ_dice = 5) for the ~4% of exams with ROIs.
- Training: AdamW lr 1 × 10⁻⁵, weight decay 0.05, batch 32, 100k iterations, one RTX PRO 6000.

**Data and splits.**
- Train: EMBED cohorts 1–2. Validation: cohort 8. Internal test: EMBED.
- External: VinDr (official split) and RSNA (80/20).

**Metrics.**
- Zero-shot and linear-probe AUC for findings (mass, calcification, AD, asymmetry), cancer,
  BI-RADS 1–5 and density A–D.
- **Localization:** pixel-level average precision and Pointing Game between the heatmap (w itself)
  and ground-truth ROIs.
- Baselines get Oracle Grad-CAM, driven by the ground-truth prompt.

**Reported numbers.**
- Zero-shot finding/cancer gains of +29.2 (VinDr) and +17.8 (EMBED) AUC over the prior best.
- Localization AP/PG, zero-shot:

| Model | EMBED | VinDr |
|---|---|---|
| TopKSigLIP | 14.7/42.1 | 28.8/61.8 |
| Mammo-CLIP-B5 | 7.4/18.8 | 18.8/47.2 |
| MaMA | 3.1/2.8 | 4.4/6.3 |

- **Ablation on EMBED** (findings AUC / cancer / BI-RADS / density / AP):

| Variant | Findings AUC | Cancer | BI-RADS | Density | AP |
|---|---|---|---|---|---|
| Full image 256² | 64.3 | 81.3 | 79.2 | 93.4 | 8.0 |
| Full image 512² | 68.2 | 82.7 | 80.3 | 92.6 | 7.6 |
| Full image 1024² | 69.7 | 82.9 | 82.6 | 94.1 | 6.1 |
| Full image 1536² | 71.5 | 86.5 | 82.3 | 93.1 | 12.8 (OOM at batch 32) |
| TopK, ROI supervision | 73.1 | 85.0 | 80.2 | 94.6 | 14.7 |
| TopK, **no ROI supervision** | 68.8 | 78.8 | 71.9 | 94.5 | 8.9 |

**Validation protocol.** Point estimates only. **No CIs, no statistical test, no lesion-size
stratification.** That is a weakness to fix, not a protocol to copy.

**What it implies.**
- The working mammography VLM recipe already has a heatmap in front of the language model.
- The heatmap is useful only when it is supervised with ROIs. Without ROI supervision, AP falls to
  8.9 and findings AUC to 68.8.
- A1 is an ROI-supervised map that already exists. This is the main structural argument for
  "heatmap first, text second" instead of a new end-to-end VLM.

## Report-generation anchor: Mammo-GRG in Mammo-FM (held, read for this scope)

**Architecture.**
- Four parallel Mammo-FM image encoders, one per view, at full resolution, plus Llama-3.1-8B.
- Stage 1 aligns the frozen encoders with the LLM on 19,811 study–report pairs.
- Stage 2 instruction-tunes on 359,746 mammography QA pairs.
- A **final grounding stage** "fuses this text with zero-shot Mammo-FM findings to ensure factual
  consistency".

**Metric.**
- BLEU-1 and ROUGE-L, plus a mammography-adapted **GREEN**: an LLM judge (GPT-4o-mini) counts
  clinically significant error categories.
- "Standard NLP metrics (e.g., BLEU) fail to capture clinically critical errors such as incorrect
  laterality or BI-RADS scores."

**Reported numbers.**
- UPMC GREEN 0.42 ± 0.35, "a 62% improvement over MedGemma".
- The text also states ">55% higher GREEN scores than the fine-tuned generalist model MedGemma".

**Limit.** Private UPMC reports. A GREEN judge is itself an LLM, so its own error must be audited.

## Protocol the round-2 multimodal experiments should obey (where this scope applies)

1. **Score text against the location, not only the label.**
   - For every finding the text asserts, report Qu-style Grounded Answer Success.
   - Use A1's map or top-k cell as the evidence and an IoU, or pointing-game, threshold fixed in
     advance.
   - Report the original, lesion-removed and size-matched control conditions.
   - **M-SYNTH supplies exact lesion-present / lesion-absent pairs** for the same phantom, so the
     counterfactual does not need inpainting in silico.
   - On real data, use Qu's reconstruction or report only the original condition.
2. **Stratify by lesion size and keep the small-box floor physical.**
   - The ≤ 5 mm stratum is the known failure mode: A1 found about 17–19% of these on INbreast and
     CBIS.
   - Qu's 0.0005 area floor would discard correct 5 mm boxes.
3. **Use the benchmark metric for the label part.**
   - MammoVQA weighted (balanced) accuracy per topic, with LLaVA-Mammo as the external baseline,
     only on data **outside** MammoVQA's pool.
   - INbreast and CBIS-DDSM are inside that pool, and INbreast is a calibration set here anyway.
4. **For free text, use a clinical-error metric**: a GREEN-style or label-extraction F1, not BLEU or
   ROUGE alone. Report the decomposition "image → findings" vs "findings → text" separately, as in
   Jiang 2024.
5. **Statistics.** Patient-grouped bootstrap (1,000+) CIs on paired differences, as in Qu 2026. Keep
   the round-1 rules for image-level AUROC (paired DeLong) and map calibration (Mehrtash).
6. **Isolate the text component** (Isensee R1).
   - The comparison is A1 alone vs A1 + text module, with the same frozen A1.
   - No new encoder, no extra real training data, no change of resolution in the same arm.
