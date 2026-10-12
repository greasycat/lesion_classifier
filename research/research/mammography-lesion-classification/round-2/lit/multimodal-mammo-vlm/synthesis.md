# Synthesis — round 2, multimodal / vision-language models for mammography (scope A)

Read with `source_of_truth.md` and `literature_matrix.md` in this folder. This file is for
designers who will not open the papers.
- It builds on the round-1 foundation-model rows (Mammo-CLIP, MaMA, Mammo-FM, VersaMammo, the FM
  OOD benchmark), which are not repeated.
- Scope B (sibling survey) covers the rest of the "text reasoning" direction.

## Scope (Step 1)

- **Under survey:**
  1. mammography and breast VLMs, MLLMs and report generators;
  2. general medical VLMs on mammograms;
  3. data with paired text or structured descriptors, and captions synthesized from labels;
  4. whether language supervision helps or hurts localization of small findings, and how VLMs
     handle 4k mammograms with 224–896 px encoders.
- **What it bears on:** the production model A1.
  - A GMIC-style ResNet-18 local trunk, output stride 32: one calibrated lesion probability per
    32 × 32 px cell (2.7 mm), with top-k places.
  - Trained only on M-SYNTH (5 and 7 mm spiculated masses, density, dose).
  - Tested on INbreast (a calibration/selection set) and CBIS-DDSM.
  - Real misses are dominated by small masses: about 17–19% of ≤ 5 mm masses found. Spectral slope
    matching did not generalize.
- **Baseline to beat:** A1 alone, for localization. For any text claim: a fine-tuned mammography
  MLLM (LLaVA-Mammo) and general/medical VLMs, which sit at chance.
- **Decisive result:** with the same frozen A1 map, a text module that
  - states findings that are both correct **and** located on the lesion;
  - abstains or changes when the lesion is removed;
  - is scored by lesion-size stratum on real images, with patient-grouped paired CIs;
  - is scored separately for "image → findings" and "findings → words".

## Convergence streams

**A. Off-the-shelf VLMs cannot read mammograms. Every positive result needs domain fine-tuning,
and fine-tuning fixes global attributes far more than findings.**
- MammoVQA (Nat Commun 2025, 9–12 LVLMs zero-shot):
  - general and medical VLMs are "statistically indistinguishable from random guessing";
  - for abnormal images they "tend to predict the most common 'mass' category".
- Independent confirmations:
  - Pesapane 2025 (GPT-4): sensitivity 50.0%, specificity 37.5%, projection right in 53.3%;
  - MammoWise (VinDr BI-RADS ≈ 0.3 before fine-tuning);
  - Molina-Román 2025: BiomedCLIP zero-shot density accuracy 0.47 vs fine-tuned ConvNeXt 0.73;
  - de Moura 2024 (ISBI): fine-tuning needed for CLIP / BiomedCLIP / PubMedCLIP / ALIGN.
- After fine-tuning, the gains concentrate on **global** labels:
  - LLaVA-Mammo weighted accuracy: view 98.45, laterality 85.06, density 66.85;
  - but abnormality (finding) only 13.61, abnormality (breast) 6.72, BI-RADS (breast) 32.31;
  - MammoWise QLoRA MedGemma: density 0.884, calcification 0.934, BI-RADS 0.7545;
  - AMRG on DMID: BI-RADS 0.558.
- MammoVQA's authors attribute this directly to resolution: the model "has a poor ability to
  capture detailed information", and it is better on finding crops than on whole breasts.
- **Implication:** the language side is not where mammography competence currently comes from.
  The image side has to supply the finding. This is the gap a calibrated lesion map could fill.

**B. Text-similarity metrics overstate competence. Grounded evaluation collapses it.**
- Report generators on DMID report ROUGE-L 0.57–0.87 (AMRG 0.569; Esen 2026 0.671; DB-ATRG 0.865,
  medRxiv). MammoWise BERTScores are ~0.86–0.90. Their BI-RADS accuracy is 0.56–0.75.
- DMID reports are short and templated, so lexical overlap rewards style. MammoWise: "Report
  generation is consistently strong ... Classification is feasible but sensitive to model and
  dataset choice".
- Mammo-FM's authors abandon BLEU for a mammography GREEN score because BLEU misses "incorrect
  laterality or BI-RADS scores".
- Qu 2026 (16 VLMs incl. MedGemma, GPT-5.6, Gemini 3.5):
  - best pathology macro-F1 is 53.75%;
  - the best **Grounded Answer Success** (correct + box IoU ≥ 0.3) is 21.99%;
  - the best **Joint Reliability** (also abstains when the lesion is removed, keeps the answer
    under a size-matched control edit) is **6.47%**.
- Jiang 2024 (CXR): GPT-4V's predicted label distribution "remain[s] constant regardless of which
  groundtruth conditions are present". That is the same failure seen on mammograms.
- **Implication:** a text module on A1 must be scored on grounding and counterfactual behaviour,
  or it will look good for the wrong reason.

**C. Where a mammography VLM localizes at all, it is because a spatial module with box/ROI
supervision sits in front of the language alignment.**
- TopKSigLIP:
  - a low-res importance map picks 15 high-res patches (10% of the image);
  - it beats full-image encoding at every feasible resolution (findings AUC 73.1 vs 69.7 at 1024²);
  - its map localizes best (AP 14.7 EMBED / 28.8 VinDr vs Mammo-CLIP 7.4 / 18.8 and MaMA 3.1 / 4.4).
- Without ROI supervision TopKSigLIP loses most of this: AP 8.9, findings 68.8, BI-RADS 71.9.
- Region-grounded VL (2026):
  - aligns ROI features to "shape {shape} and margin {margin}" templates;
  - an auxiliary detection head is necessary (removing it: CBIS mass AUC 85.5 → 82.1).
- Mammo-FM's Mammo-GRG ends with a grounding stage that injects the image model's zero-shot
  findings into the report.
- CARE-MVLM separates answer, evidence box and abstention into modules and gets the best joint
  reliability.
- Global CLIP-style models localize poorly. TopKSigLIP finds MaMA "attends broadly across breast
  tissue", which it conjectures lets it "exploit shortcut features".
- General domain (ICLR 2025): MLLM accuracy is causally "sensitive to the size of the visual
  subject". Cropping where the model attends recovers it, and the models "know where to look, even
  when they provide the wrong answer".
- **Implication:** the direction "keep A1 as the evidence module, add a text module that reads A1's
  map/top-k crops" matches what the stronger papers built. It is not an exotic choice.

**D. Labels can be turned into text cheaply, and the field already does it. Synthetic text helps
data efficiency, not accuracy ceilings.**
- Template captions from structured labels are standard:
  - Mammo-CLIP synthesizes VinDr reports from attributes;
  - MaMA builds "structured captions from tabular data";
  - TopKSigLIP's Sup-sigmoid uses soft labels from structured data;
  - region-grounded VL uses "shape/margin" templates;
  - MedCBR has an LVLM rewrite CBIS-DDSM descriptors into "guideline-conformant" BI-RADS text;
  - MammoVQA turns 11–15 datasets' labels into QA with GPT-4o phrasings.
- Gains attributed to text:
  - MAM-CLIP: +14% F1 with 1K labels, +1% with 40K;
  - MedCBR: +1.3 AUROC from guideline text on CBIS-DDSM;
  - Esen 2026 (abstract): synthetic reports "reduce real data requirements by approximately 2×"
    and hallucination falls 73.1% → 21.2%;
  - Khan 2026 (abstract): frozen domain-VLM encoders beat supervised ViT/CNN with 5% of the data.
- **Implication:** M-SYNTH's ground-truth attributes can be written into exact captions at zero
  annotation cost. The literature predicts this buys label efficiency and wording, not
  sim-to-real transfer. No paper tests the sim-to-real part.

## Disclosed contradictions

1. **Does language supervision help or hurt fine-grained mammography tasks?**
   - Helps:
     - MAM-CLIP (low-label regime);
     - region-grounded VL (zero-shot CBIS→VinDr mass AUC 68.5 vs 56.1 for Mammo-CLIP);
     - TopKSigLIP (zero-shot finding detection);
     - Khan 2026 (frozen VLM encoders beat CNNs at 5% data).
   - Hurts or adds nothing:
     - Molina-Román 2025 (fine-tuned ConvNeXt beats BiomedCLIP linear probe on density);
     - Gabbualoy 2026, held (ResNet-50 beats Mammo-CLIP-B5 and Mammo-FM in-distribution);
     - TopKSigLIP's own linear-probe table (baselines with larger encoders catch up after
       fine-tuning).
   - Moderating variables: label budget, and whether the comparison is zero-shot or linear probe
     vs full fine-tune. Text helps most when labels are scarce and the test is zero-shot. A fully
     fine-tuned image model usually matches or beats it. A1 is already a fully supervised map, so
     the expected gain from text *for detection* is small.
2. **Does text grounding fix domain shift for detection?**
   - Region-grounded VL improves cross-dataset *classification*.
   - Its CBIS→VinDr *mass detection* mAP50 is 20.5, identical to Mammo-CLIP's, against 58.1
     in-domain.
   - Moderator: classification can borrow semantic priors, detection still depends on visual
     features. Do not expect text to fix A1's small-mass sim-to-real misses.
3. **High resolution: needed, or enough with crops?**
   - TopKSigLIP: findings AUC rises with resolution (64.3 at 256² → 71.5 at 1536²), and sparse
     high-res patches beat all full-image variants.
   - Region-grounded VL: 1520 × 912 vs 512² changes CBIS mass AUC by only 0.2 (85.7 vs 85.5).
     That model, however, classifies already-detected ROIs.
   - Moderator: once a detector or map has chosen the region, global resolution matters less;
     without one, it matters a lot. This again favours A1 → crop → text.
4. **MammoVQA preprint vs published version.** 11 → 15 datasets and 9 → 12 baselines. The headline
   gain moves from +21.00 to +19.66 weighted accuracy. Quote the published numbers, and treat the
   preprint per-topic table as indicative.

## What this means for the round-2 multimodal designs (pre-emptive, not a finding)

- **The cheapest design consistent with the evidence:**
  - A1 frozen supplies the calibrated map and top-k cells.
  - High-res crops around those cells, plus the map values, go to a text module.
  - The text module states findings only when it can point at an A1 cell.
  - This is the TopKSigLIP / CARE-MVLM / Mammo-GRG pattern with A1 as the evidence module.
- **Training text for that module can come from M-SYNTH ground truth.** Templates: "spiculated
  mass, 5 mm, at …; density …; dose …". On real data the text can come from CBIS-DDSM descriptors
  (shape, margin, pathology), VinDr attributes or DMID reports. That is Mammo-CLIP/MaMA/MedCBR
  practice.
- **Expect the text layer to inherit A1's misses.** A ≤ 5 mm mass A1 does not flag cannot be
  described faithfully.
  - Stream A (VLMs see global attributes, not findings) and contradiction 2 (text does not rescue
    cross-domain detection) say the text layer will not recover them.
  - The measurable value is faithfulness and abstention, not sensitivity.
- **The evaluation can be stronger than anything published**, because M-SYNTH gives exact
  lesion-absent twins. Qu's counterfactual specificity can then be computed without inpainting
  artifacts, and stratified by size (5 vs 7 mm) and density.

## Protocol flags

- **Contamination.** MammoVQA, BreastGPT and MammoBLIP train on pools that contain INbreast and
  CBIS-DDSM.
  - EMBED is the pretraining set of MaMA, CLEFT, GLAM, TopKSigLIP and Mammo-FM.
  - VinDr is in Mammo-CLIP's pretraining.
  - Any of these used as a component makes INbreast/CBIS (and VinDr/EMBED) non-independent.
- **Splits.**
  - MammoVQA: 7:1:2 per sub-dataset, patient grouping not stated.
  - MammoWise: DMID split at image level.
  - AMRG / Esen: DMID test n = 52.
  - Region-grounded VL and TopKSigLIP: no CIs.
  - Only Qu 2026 uses patient-grouped bootstrap.
- **Resolution in the pipelines:**
  - AMRG crops the breast and resizes it to 512 × 512;
  - MedGemma runs at 896 × 896 (MedSigLIP at 448);
  - TopKSigLIP uses 1536 × 768 with 181-px patches;
  - region-grounded VL defaults to 512².
  - At 512 px across a ~24 cm breast a pixel is ~0.5 mm, so a 5 mm mass is ~10 px (my arithmetic).
  - A1 works at ~0.085 mm/px (round-1 arm A crops, ≈ 22 mm across for 256 px).
- **Small-box floor.** Qu 2026 rejects predicted boxes with area ratio ≤ 0.0005. A tight 5 mm box on
  a 24 × 30 cm field is ≈ 0.00035 (my arithmetic), so a replication must change this floor for the
  ≤ 5 mm stratum.
- **LLM judges.** GREEN (Mammo-FM) uses GPT-4o-mini. Qu and CARE-MVLM use strict parsers. Judge error
  must be audited on a sample.
- **Name collisions.** "Mammo-CLIP" (Ghosh, MICCAI 2024) vs Chen 2026 (Med Phys) multi-view adapters.
  "MAM-CLIP" (Gulluk 2026) vs "MaMA". Cite by DOI or arXiv id.

## Gap map

| Searched for | Found? | Does the absence matter? |
|---|---|---|
| Text / LLM module added on top of an existing lesion heatmap or detector, with the image model frozen | Partly: Mammo-GRG's grounding stage (findings → report), CARE-MVLM's evidence module, MammoClaw's ROI tools (no reliable gain). None freezes a separately trained heatmap model and tests the pair | **Yes.** This is the design question itself. No baseline exists, so a result here is new evidence |
| Captions or rationales generated from **simulation parameters** (M-SYNTH, VICTRE) | No. Synthetic text only from real-image labels (Esen 2026, Mammo-CLIP, MaMA, MedCBR) | **Yes.** It is novel and cheap. Expect label-efficiency gains, not transfer gains |
| VLM results **stratified by lesion size**, or a small-mass subgroup | No. TopKSigLIP and region-grounded VL argue that lesions are "small (<5% of the image)" but report no size strata | **Yes.** The project's failure is ≤ 5 mm masses. Size strata must be built here |
| VLM trained on synthetic mammograms and tested on real | No | Yes. It reinforces the round-2 sim-to-real gap (`../source_of_truth.md`) |
| A public FFDM report corpus of useful size | No. DMID has 510 cases with short reports. CDD-CESM has reports for CESM. EMBED (tables, not free text, in the open cohorts), VinDr, CBIS, INbreast and CMMD have labels only | Yes. Real free-text training is only possible at small n. Templated text from labels is the realistic route |
| GPT-4V / Gemini / MedGemma quantitative results on mammograms with a protocol | Yes: Qu 2026 (16 models, grounded), MammoVQA (zero-shot), MammoWise, Pesapane (abstract) | No |
| CheXagent, MedCLIP, Med-Flamingo on mammography beyond MammoVQA's zero-shot table | No | Low. They are CXR- or PMC-trained, and MammoVQA already places Med-Flamingo at chance |
| Concept supervision vs spurious correlations in mammography VLMs | Corbetta et al., MICCAI 2026 (EMBED BI-RADS lexicon annotations) exists, but no abstract or full text was retrievable | Medium. Worth fetching by the librarian, because it is the closest to "does lexicon text reduce shortcuts" |
| MammoVLM (Inf Fusion 2025) content | Not retrievable (no abstract, paywalled) | Low. It is a generative mammography assistant, covered in kind by LLaVA-Mammo and Mammo-GRG |

## Coverage-gap pass (Step 5)

- **Cherry-picking toward "heatmap first"?** Contrary evidence was searched for and kept:
  - zero-shot text gains (MAM-CLIP, Khan 2026, TopKSigLIP zero-shot) favour end-to-end VLMs in
    low-label settings;
  - MaMA's and Mammo-FM's OOD strength (held, round 1) is real.
  - The "heatmap first" reading rests on localization and grounding evidence. That is what this
    project measures.
- **Sources that returned little:**
  - arXiv keyword search through the MCP server behaved like an OR over terms and returned mostly
    off-topic results;
  - Semantic Scholar returned nothing (likely rate-limited);
  - coverage came from Europe PMC, PubMed and OpenAlex, which index arXiv/medRxiv.
  - A per-source zero is not evidence of absence. The arXiv-only MICCAI/ISBI preprints may be
    under-covered for 2024–2025 (e.g. other Mammo-CLIP variants).
- **Under-weighted contradicting result:** Gabbualoy 2026 (ResNet-50 beats FMs in-distribution) is
  held from round 1 and is used here only in contradiction 1. It deserves weight, because A1 is
  in-distribution on M-SYNTH.
- **What this pass changed:**
  - added the box-floor flag (Qu 2026) after reading its protocol;
  - downgraded MammoVQA's protocol to "benchmark numbers only" after finding no named test;
  - added contradiction 2 after reading the region-grounded VL detection table.

## Search record (reproducibility)

- **Library first** (`sypy find`): Mammo-CLIP, MaMA mammography, Mammo-FM, VersaMammo, VinDr-Mammo,
  EMBED mammography, vision-language, LLaVA, CLIP, report generation, foundation model mammography,
  CBIS-DDSM, INbreast, BI-RADS, M-SYNTH, MedGemma, grounding, CMMD.
  - Hits reused: `2009972d6066` Mammo-CLIP, `aad1e08f157a` MaMA, `c3af74ea65a3` Mammo-FM,
    `a8ff5f17e54b` VersaMammo, `cd068bdaf98f` FM OOD benchmark, `1669e4404b05` Gabbualoy,
    `4e08c78cfb89` VinDr, `d47ee75f018f` CBIS-DDSM, `e12e827ad3b1` INbreast, `5b8c8efd0f08` M-SYNTH.
  - LLaVA, MedGemma, grounding, CMMD and EMBED (as a dataset paper) were **not held**.
- **Internet**, all via the paper-search MCP server, 2026-10-11:
  - arXiv: "mammography vision-language model"; "mammography report generation vision language";
    "mammography large multimodal model LLaVA BI-RADS"; "GPT-4V Gemini mammography evaluation
    breast imaging"; "mammography visual question answering benchmark multimodal"; "mammogram
    vision-language foundation model zero-shot"; "MammoVQA …"; "mammography reasoning reinforcement
    learning multimodal LLM chain-of-thought BI-RADS". Mostly noise, see above.
  - Semantic Scholar: "mammography vision language model report generation BI-RADS" (2023–),
    0 results.
  - PubMed:
    - `(mammography OR mammogram) AND ("vision-language" OR "large language model" OR
      "multimodal large language" OR GPT-4V OR "GPT-4o" OR Gemini)`;
    - a `[tiab]` variant with "report generation", "visual question answering", "image-text";
    - one query with "CLIP" was polluted by biopsy-clip papers and discarded.
  - Europe PMC:
    - `TITLE:(mammography OR mammogram OR mammographic) AND (TITLE:"vision-language" OR …)`;
    - `(mammography OR mammogram OR "breast cancer screening") AND ("LLaVA-Med" OR "MedGemma" OR
      "RadFM" OR "BiomedCLIP" OR "Med-Flamingo" OR "CheXagent" OR "MedCLIP" OR "GPT-4V" OR "GPT-4o"
      OR "Gemini")`;
    - a datasets-with-reports query.
  - OpenAlex: "mammography vision-language model" (40); "text-guided lesion localization grounding
    mammography language"; "multimodal large language models small visual details perception image
    resolution know where to look"; title look-ups for CMMD, EMBED, CDD-CESM, MammoVLM, CLEFT,
    Corbetta 2026, "MLLMs know where to look".
- **Inclusion:**
  - mammography or breast VLM/MLLM/report generation with a quantitative evaluation;
  - general medical VLMs only where benchmarked on mammograms, or as named background;
  - datasets with text or structured descriptors;
  - one general-domain paper on small-detail perception.
- **Exclusion:** text-only report NLP (BI-RADS extraction, translation, patient letters); MDPI-only
  CNN papers; BLEU/ROUGE-only report generators with image-level splits once a stronger row
  covered the point.
- **Downloads:** arXiv via `download_arxiv`; medRxiv and the Research Square preprint via
  `download_with_fallback` (Sci-Hub disabled). PMC/Europe PMC renders returned 403 for GLAM,
  Pesapane, DMID and MammoVQA-published; the CMMD/CDD-CESM downloads were HTML error pages and were
  deleted. Unpaywall is not configured in the server.
