# Synthesis — new direction, multimodal text reasoning (scope B: grounded, faithful, evaluable)

Read with `source_of_truth.md` and `literature_matrix.md` in this folder. This file is for designers who
will not open the papers. Scope A (sibling) covers which mammography VLMs and paired-text datasets
exist. This file covers how to make text reasoning on top of the existing heatmap **grounded**,
**faithful** and **measurable**.

## Scope (Step 1)

- **Under survey:**
  - region-grounded text generation and specialist-model + LLM pipelines;
  - concept bottlenecks;
  - RL / chain-of-thought reasoning in medical VLMs;
  - faithfulness / hallucination tests and report metrics;
  - synthetic-to-real for multimodal models.
- **Baseline it bears on:**
  - The frozen A1 patch-level mass heatmap (M-SYNTH-trained) and its own detection numbers on INbreast /
    CBIS-DDSM.
  - Any text layer is an addition to A1. It is not a replacement for it.
  - Real misses are dominated by small masses.
- **Decisive result in this area:** a text layer whose claims are
  - (i) correct against a reference: sentence-level precision / recall;
  - (ii) placed at the right region: spatial precision;
  - (iii) **causally dependent on the evidence it cites**: the claim changes when that evidence is
    removed or moved;
  - shown with A1's detection unchanged or improved, on real images, stratified by lesion size, with a
    paired test against "A1 alone", "LLM without A1", and a text-only floor.

## Convergence streams

**A. Grounding is now a text-format problem with a solved interface and an unsolved accuracy problem
for abnormalities.**
- Kosmos-2 (location tokens in Markdown links) and Shikra (plain-number coordinates) make
  "sentence + box" a standard output format. MAIRA-2 and RadVLM use it for CXR.
- But VLM localization of **abnormalities** is weak, even with dedicated training:
  - RadVLM abnormality-grounding mAP@0.5 is 34.6 (MAIRA-2 11.3, CheXagent 26.0), against 85.8 for
    anatomy.
  - MAIRA-2's spatial precision is 33.5–37.1%, while its grounding precision is 68.8–80.2%.
  - MMedAgent had to fine-tune a separate Grounding DINO because no grounding tool was good enough.
  - MedRegA, the one region-centric MLLM with a mammography row, scores multi-label F1 9.99 on
    VinDr-Mammo.
- **Implication:** the VLM should **not** be the localizer. A1's map should supply the regions, and the
  text layer should cite them. All the evidence points to dedicated detectors localizing better than
  VLMs.

**B. "Specialist + LLM" works, but the LLM mostly relays the specialist. The format of the hand-off
matters.**
- VILA-M3 (CVPR 2025) is the only paper with the full three-way comparison:
  - ChestX-ray14 F1: VLM without expert 48.4, with expert 51.3, **expert alone 50.0**;
  - report GREEN unchanged (39.4 vs 39.1).
- MedRAX (GPT-4o + CXR tools) gains on a GPT-4o-generated benchmark (63.1 vs 56.4). The authors say it
  "struggles with resolving contradictory tool outputs" and that "neither full reliance nor complete
  absence [of tools] yielded best results".
- ChatCAD: with raw classifier probabilities in the prompt, the LLM tends to repeat all the numbers.
  Graded words ("No sign / Small possibility / Likely / Definitely") produced acceptable reports.
- RaDialog puts predicted findings into the prompt as text but has **no ablation** isolating them.
- Visual prompting with a heatmap (Attention Prompting on Image, ECCV 2024): multiplying the image by a
  heatmap gave small consistent gains (LLaVA-1.5 MM-Vet +3.8). Mask, box and set-of-mark overlays
  often **hurt** (e.g. TextVQA −9 to −30 points).
- **Implication:** pass A1's evidence to the language model as **structured text** (location, size,
  peak score in graded words), optionally plus a soft heatmap multiplication of the image. Hard
  overlays are risky.
- Expect the text layer to add explanation, not accuracy. Always compare with A1 alone.

**C. Concept bottlenecks give the only built-in faithfulness lever (intervention), at a small and
dataset-dependent accuracy cost.**
- Koh 2020:
  - CBM accuracy comparable to standard (OAI RMSE 0.418 vs 0.441; CUB error 0.199 vs 0.175);
  - test-time intervention fixes errors (OAI RMSE > 0.4 → ≈ 0.3 with 2 concepts);
  - CBMs were more robust to a background shift (0.482 vs 0.627).
- KnoBo (NeurIPS 2024): knowledge-derived concepts give large **OOD** gains on confounded CXR / skin
  splits (+41.8 / +22.9 points), at −0.7 in-domain on X-ray.
- Label-free CBM and LaBo (CLIP + LLM concepts): small costs vs dense models (ImageNet 71.95 vs 76.13),
  and gains at low data (LaBo +11.7 at 1-shot).
- Post-hoc CBM on a **frozen** backbone (the A1 situation): the text says it matches, but the table
  shows **ISIC AUROC 0.821 → 0.736**. The cost is real where the concept bank is weak.
- **Mammography** (IAIA-BL): margin prototypes keep AUROC (0.951 vs black box 0.947). Their activation
  precision is 0.94, vs 0.45–0.53 for Grad-CAM-type maps.
- M-SYNTH supplies exact lesion parameters, a concept set for free in simulation.

**D. RL "reasoning" improves medical VQA accuracy and OOD transfer, but the gain does not come from
the reasoning text.**
- Med-R1 (IEEE TMI): GRPO **without** thinking ≥ with thinking on OmniMedVQA (72.49 vs 69.91; 72.57 vs
  71.14). The authors: "challenges the common assumption that more reasoning always helps".
- MedVLM-R1 (MICCAI 2025): RL beats SFT out of distribution (MRI → X-ray 69.00 vs 34.00). The authors
  report rationales that are vacuous or "can lead to another answer".
- Yue 2025: RLVR improves pass@1 but narrows pass@k at large k, i.e. it **reweights** what the base
  model already does.
- SFT Memorizes, RL Generalizes: outcome-reward RL transfers OOD (including visual variants); SFT
  memorizes but stabilizes the output format.
- Mind Your Step: CoT reduced accuracy in all six VLMs on a visual task that language describes
  poorly. Subtle small-mass texture is plausibly such a task (extrapolation, untested).
- Attention Prompting: "step by step" prompting cut CogVLM by 25–36 points on two benchmarks.

**E. Correct-looking rationales are frequently unfaithful. Correctness metrics cannot detect this.
Faithfulness needs interventions.**
- Turpin (NeurIPS 2023): biasing features shift answers by up to 36% while explanations omit them.
- Lanham 2023: dependence on the CoT varies by task; it falls as models get larger.
- Chen 2025: reasoning models reveal used hints < 20% of the time; outcome RL plateaus on faithfulness.
- Medical, image side:
  - Zafar 2026 (preprint): RLVR raises accuracy while lowering image sensitivity (IS 48.2% → 39.8%).
    38–43% of visual claims are ungrounded (HVRR). Text-only RLVR keeps 81% of its VQA-RAD
    performance on **blank** images.
  - Sadanandan 2026 (preprint): a LoRA CXR VLM is 98.5% "consistent but not image-reliant".
  - ProbMed: both-correct accuracy on adversarial pairs falls 20–40 points (LLaVA-Med-v1 52.26 →
    17.90).
- Heatmaps themselves need sanity checks:
  - Adebayo: some saliency methods are model-independent.
  - Saporta (abstract): saliency is worst for **small**, complex pathologies.
  - IAIA-BL: post-hoc Grad-CAM gives "no guarantee" of matching the decision.
- The one positive model for "text written from a frozen model's own evidence" is Wojciechowski 2024
  (EMNLP Findings). Masking the neurons the explanation names gave 5× larger probability drops and 3×
  more class flips than baselines: a **causal** faithfulness check.

**F. Report metrics are LLM-judged or entity-based, validated on CXR, and measure correctness, not
faithfulness.**
- Kendall τ against radiologist error counts (ReXVal):
  - RadFact logical F1 0.59;
  - GREEN 0.63 (error counts 0.79);
  - RadCliQ-v1 0.61; RadGraph-F1 0.57; BLEU 0.35.
- RaTEScore: τ 0.527 vs RadGraph 0.515 on a multi-modality benchmark.
- None is validated on mammography reports. All score a generation against a **reference text**. None
  asks whether the text depends on the image or the map.

## Disclosed contradictions

1. **Does reasoning help?**
   - *Med-R1:* reasoning does not help accuracy (NoThink ≥ Think).
   - *MedRegA:* "Regional CoT" (localize, then classify) raised VinDr-SpineXR F1 by about 31 points.
   - *Moderating variable:* the kind of reasoning. Free-text thinking adds no new evidence. Regional
     CoT adds an explicit localization step, i.e. **new grounded evidence**. MedRegA's comparison is
     its own model with and without the step, on one dataset, with no CI.
   - For the project: reasoning that routes through A1's regions is the variant with positive
     evidence. Free-form CoT is not.
2. **Does the expert help the VLM?**
   - VILA-M3: yes over the VLM alone (+2.9 F1), but not over the expert alone (+1.3).
   - MedRAX: "neither full reliance nor complete absence" of tools is best.
   - *Moderating variable:* how good the expert is relative to the VLM on that task. For mammography
     masses the VLM is far weaker (MedRegA F1 9.99), so expect "with A1" ≈ "A1".
3. **Accuracy cost of concept bottlenecks.**
   - Koh, LF-CBM, CEM, IAIA-BL: comparable to black box.
   - PCBM on ISIC: −0.085 AUROC. KnoBo: weaker on skin "due to the lack of large-scale pretraining
     data for accurate concept grounding".
   - *Moderating variable:* concept supervision quality. Supervised or expert concepts cost little;
     projected (CLIP / CAV) concepts on a domain the projector does not know cost more. Mammography is
     such a domain for CLIP, and M-SYNTH ground-truth concepts are the supervised case.
4. **Synthetic data for VLMs.**
   - Liu 2025 (ACL Findings): synthetic-only MedVLP beats real-only (+3.8 AUC).
   - The synthetic CXRs came from RoentGen, a diffusion model **trained on real MIMIC-CXR**. So this is
     not evidence about simulator-generated (M-SYNTH-style) images with a physics sim-to-real gap. The
     round-2 sim-to-real lit still governs that.

## Gap map

| Gap | Searched for | Found | Does it matter? |
|---|---|---|---|
| Text layer on a **frozen detector heatmap**, with a faithfulness test against the heatmap | arXiv, OpenAlex: grounded report / specialist + LLM / visual prompt / faithfulness | Pieces only: VILA-M3 (expert in, no faithfulness test), ChatCAD (scores in, no test), Wojciechowski 2024 (frozen classifier, neuron masking, natural images) | **Yes, central.** This is the contribution space. The test protocol must be assembled (source_of_truth.md) |
| Grounded / reasoned text for **mammography masses** with a grounding metric | arXiv, PubMed (empty), OpenAlex | MedRegA mammography classification row only (F1 9.99); IAIA-BL (prototypes, no text) | Yes. Mammography VLM inventory is scope A; no grounding-metric result exists here |
| **BI-RADS-descriptor concept bottleneck** on mammograms | arXiv field query (empty), PubMed (empty), arXiv free text | IAIA-BL (margin only); ICADx (2018, SPIE, abstract only); MT-BI-RADS (ultrasound, abstract only) | Yes. A concept layer with M-SYNTH parameters + BI-RADS shape / margin is untested on mammography |
| Simulated images + **programmatically generated rationales**, transfer to real | arXiv / OpenAlex: synthetic rationale, sim-to-real VLM | Liu 2025 (diffusion-synthetic CXR + LLM reports); MedTrinity-25M (expert-model ROIs + generated text, real images); LLaVA-Med (GPT-4 text from captions) | **Yes.** M-SYNTH lets rationales be generated **from known lesion parameters**, so they are true by construction, which none of these have. No paper tests whether such text supervision transfers to real images |
| Faithfulness tests **for medical VLMs** in peer-reviewed venues | arXiv / OpenAlex | Two 2026 preprints (Zafar, Sadanandan); ProbMed (preprint) is robustness, not faithfulness | Moderate. The protocol is clear from Lanham / Turpin. The medical evidence is preprint-grade |
| Report metric validated on **mammography** | — | None (RadFact, GREEN, RadCliQ, RadGraph on CXR; RaTEScore multi-modality) | Yes for real-image text scoring. In silico, a parameter-based reference avoids the problem |
| Size-stratified faithfulness / hallucination | — | Saporta (abstract): saliency worst for small pathologies | Yes. The EDA says small masses dominate misses; no text-faithfulness paper stratifies by size |

## Coverage-gap pass (Step 5)

- **Cherry-picking check.**
  - The survey leans toward sceptical results on reasoning (Med-R1 NoThink, Mind Your Step, Turpin,
    Lanham, Chen).
  - The positive side was looked for and is included: MedVLM-R1 OOD gains, SFT-vs-RL generalization,
    MedRegA Regional CoT, VILA-M3, MedRAX, Attention Prompting gains.
  - Net: the sceptical result is about **free-text reasoning for accuracy**. The positive results are
    about **RL for OOD** and **grounded intermediate steps**. Both are reported.
- **Sub-areas that returned little:**
  - BI-RADS concept bottlenecks on mammograms: the arXiv field query and PubMed returned zero. A
    PubMed zero was also seen on a broad query, so the source may be failing, not the literature
    empty. **Handed to scope A** with ICADx, MT-BI-RADS and MAM-CLIP as leads.
  - Semantic Scholar returned zero for exact titles OpenAlex resolved, so it was rate-limited. Its
    zeros are not evidence.
- **Under-weighted contradiction:** RL's OOD advantage (MedVLM-R1, Chu 2025) could matter for M-SYNTH
  → real if a text layer were trained with outcome rewards on M-SYNTH. No medical paper tests RL across
  a **sim-to-real** gap. Recorded as an open question, not a recommendation.
- **What this pass changed:**
  - It added the PCBM ISIC table number. The paper's text says "match"; the table shows a 0.085 drop.
  - It corrected the RaDialog row: no ablation isolates the structured findings.
  - It recorded that Liu 2025's "synthetic" images are diffusion-generated from real data.

## Search strategy (reproducibility)

- **Library first** (`sypy find`): vision language, concept bottleneck, report generation, chain of
  thought, hallucination, grounding, multimodal, reasoning, CLIP, explainable, saliency,
  interpretable, BI-RADS, prototype, counterfactual, synthetic. Plus a title SQL scan for language /
  concept / reason / ground / faithful / LLM / agent / caption.
  - Hits were all scope A (Mammo-CLIP, MaMA, Mammo-FM, foundation-model benchmark) or already-used
    round-1/2 papers.
  - **Nothing on scope B was held.**
- **Internet, all through the paper-search MCP server.**
  - `search_papers` (arxiv + semantic): "grounded radiology report generation large multimodal model".
  - `search_arxiv`:
    - RadVLM; VILA-M3; ChatCAD; MedRAX; MMedAgent;
    - "visual prompt heatmap ... medical VLM";
    - "concept bottleneck mammography BI-RADS";
    - "does reasoning help medical VLM CoT";
    - "grounded reasoning RL medical bounding box GRPO";
    - "synthetic images programmatically generated rationales ... transfer real";
    - "text-only RL medical VQA";
    - "SFT memorizes RL generalizes";
    - field queries `ti:"concept bottleneck" AND abs:mammography`, `ti:faithful AND ...` (0 results),
      and the exact titles of RadCliQ and Saporta (0 on arXiv).
  - `search_semantic`: three exact titles (all 0, rate-limited).
  - `search_openalex`:
    - synthetic MedVLP; Saporta; RadCliQ; KnoBo / knowledge priors;
    - "faithfulness ... medical VLM rationale counterfactual";
    - "CoT SFT vs RL OOD VLM".
  - `search_pubmed`: "concept bottleneck mammography interpretable BI-RADS", "explainable mammography
    mass BI-RADS descriptors" (both 0).
- **Existence:** arXiv API by identifier for all 43 arXiv rows (title gate passed). OpenAlex for the two
  DOI-only rows and for venue confirmation.
- **Inclusion:** medical imaging or the general-domain method that medical work copies (grounding
  format, CBM, CoT faithfulness, GRPO). Full text available. A result relevant to grounded, faithful or
  evaluable text.
- **Exclusion:** mammography-VLM inventories (scope A), lay-language / fairness / privacy benchmarks,
  abstract-only medical concept papers superseded by full-text ones.
- **Downloads:** `download_arxiv` for 43 papers into the scratchpad, copied into the watched inbox
  `/home/rongfei/Downloads` as `.part` and renamed `lit-mgr_arxiv-<id>.pdf`. Saporta and RadCliQ: the
  `download_with_fallback` OA chain failed (Unpaywall not configured, Sci-Hub disabled).
