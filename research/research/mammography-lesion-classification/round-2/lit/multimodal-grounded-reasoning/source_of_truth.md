# Source of truth — new direction, multimodal text reasoning (scope B: grounded, faithful, evaluable)

Read with `literature_matrix.md` and `synthesis.md` in this folder. These stay in force and nothing
here replaces them:
- the round-1 anchors (`../../../round-1/lit/source_of_truth.md`);
- the round-2 sim-to-real anchors (`../source_of_truth.md`);
- the gap-fill anchors (`../gapfill-local-global/`, `../gapfill-frequency-transformer/`,
  `../gapfill-generalization-overfit/`).

Scope A (sibling survey: mammography VLMs, general medical VLMs on mammography, paired-text datasets)
owns the question "which mammography VLM / dataset to start from". This file covers only how the text
layer must be **grounded, faithful and evaluated**.

## Decision

**No paper qualifies as a single source of truth for this direction.** The question is: a frozen
mass heatmap (A1, trained on M-SYNTH) gets a text-reasoning layer, and the text must reflect the
model's actual evidence on real mammograms. No paper found:
- puts a text layer on a **frozen localization model's heatmap** and tests whether the text is
  **faithful** to that heatmap (changes when the evidence changes);
- does grounded or reasoned text for **mammography masses** with a grounding metric (closest: MedRegA,
  VinDr-Mammo multi-label F1 9.99, no grounding score; IAIA-BL, margin prototypes, no text);
- trains a reasoning or rationale model on **simulated** images with programmatically generated
  rationales and tests transfer to real images.

Promoting the nearest paper would import a CXR report metric as if it measured faithfulness, which it
does not.

Five papers are designated as **anchors** for specific parts of a design. Two of them (MAIRA-2 and
Lanham) are the **primary** anchors. Every design must report both.

| Role | Paper | Why |
|---|---|---|
| Grounded text over a frozen mass heatmap, faithfulness tested, mammography, sim-to-real | **None qualifies** | See above |
| **Primary — correctness + grounding metric anchor** | Bannur et al. 2024, *MAIRA-2: Grounded Radiology Report Generation*, arXiv 2406.04449 (library `37aa4649efd5`) | Full text read. Defines grounded reporting (each sentence carries its own boxes) and **RadFact**: sentence-level logical precision / recall, plus grounding and spatial precision / recall with a stated pixel-precision rule, and bootstrap CIs. The only metric found that scores *whether the text is true* **and** *whether the region it cites is right*, per sentence |
| **Primary — faithfulness protocol anchor** | Lanham et al. 2023, *Measuring Faithfulness in Chain-of-Thought Reasoning*, arXiv 2307.13702 (library `3ef93f1ff16f`); with Turpin et al. 2023, NeurIPS (library `69ea36e8974b`) | Full text read. Interventions on the rationale (truncate, insert mistake, paraphrase, filler) and on the input (biasing features) that test whether the answer **depends on** the stated reasoning. Correctness metrics (RadFact, GREEN) cannot detect unfaithfulness. This is the test that can |
| **Image-side faithfulness protocol** (counterfactual images) | Zafar et al. 2026, arXiv 2603.03437 (library `b008f3e09d91`), preprint | Full text read. Real / blank / shuffled-image metrics (VRS, Blank Drop, IS, HVRR). Medical VQA only, preprint, so grade C. Its metrics are adopted as definitions, not as a benchmark to beat |
| **Concept-layer anchor** | Koh et al. 2020, *Concept Bottleneck Models*, ICML (library `d77547a3d7fb`); for a frozen backbone, Yuksekgonul et al. 2023, *Post-hoc CBM* (library `329e79498260`) | Full text read. Defines independent / sequential / joint training and **test-time intervention**, which is a built-in faithfulness test for a concept layer. PCBM is the frozen-backbone variant, i.e. concepts on top of A1 without retraining it |
| **Specialist + LLM baseline anchor** | Nath et al. 2025, *VILA-M3*, CVPR 2025 (library `a69c476d9456`) | Full text read. The only paper found that reports the same VLM **with vs without** its expert model's output, next to **the expert alone**. That three-way comparison is the minimum baseline set for "LLM on top of A1" |

## Primary anchor 1: MAIRA-2 / RadFact (full text read)

- **Task.** CXR Findings generation, optionally grounded: each finding sentence may carry ≥ 1 box. Boxes
  are written as coordinate tokens inside the text, e.g. "⟨x12⟩⟨y34⟩⟨x56⟩⟨y78⟩" (Kosmos-2 / Shikra
  style).
- **Model specification.**
  - Image encoder: Rad-DINO (ViT). Adapter into Vicuna 7B v1.5.
  - Inputs: current frontal + lateral, prior frontal, prior report, indication / technique / comparison
    sections.
  - The report's architecture details are in the paper. A design here reuses only the output format and
    the metric, not the model.
- **Metric (RadFact), as computed.**
  - An LLM (Llama3-70B-Instruct, 10 in-context examples) judges, for every sentence, whether it is
    entailed by the other report. This is run in both directions: about six to seven queries per report.
  - **Logical precision** = fraction of generated sentences entailed by the reference (penalizes
    hallucination).
  - **Logical recall** = fraction of reference sentences entailed by the generation (penalizes
    omission).
  - **Grounding precision / recall** = among logically entailed *grounded* sentences, the fraction
    whose boxes are also spatially entailed.
  - **Spatial precision / recall** = among *all* grounded sentences, the fraction that are both
    logically and spatially entailed. It is upper-bounded by grounding precision.
  - **Spatial entailment rule:** a box is spatially entailed if ≥ 0.5 of its pixel mask lies inside
    the evidence box mask ("pixel-precision threshold is set to 0.5").
  - Validity: RadFact logical F1 vs ReXVal radiologist error counts gives Kendall τ = 0.59 [0.51, 0.66]
    (0.62 for clinically significant errors).
- **Validation protocol (the authors' own test).**
  - **Median and 95% CI over 500 bootstrap samples** of the test set.
  - Methods are compared by **overlapping CIs**: "Bold indicates best performance for that metric, or
    overlapping CIs with best".
  - Plus a qualitative review by one thoracic radiologist (accept / edit / delete / add per sentence).
  - No paired significance test.
- **Reported numbers a replication should land near (CXR, not mammography).**

  | Setting | Logical precision | Logical recall | Grounding precision | Spatial precision |
  |---|---|---|---|---|
  | MIMIC-CXR, non-grounded, MAIRA-2 | 52.9 [51.8, 54.2] | 48.2 [47.3, 49.4] | — | — |
  | MIMIC-CXR, non-grounded, MAIRA-1 | 48.3 [47.3, 49.4] | 47.2 [46.3, 48.2] | — | — |
  | GR-Bench (USMix), grounded | > 50 | — | 68.8 | 33.5 |
  | PadChest-GR, grounded | > 50 | — | 80.2 | 37.1 |

- **What a design takes from it:**
  - Write each claim as **one sentence with its own region**, taken from A1's map (peak location, or
    a thresholded component as a box).
  - Score correctness and region separately. **Spatial precision is the number that would expose a
    text layer that names the right finding at the wrong place.**
  - For mammography, the "reference report" can be built from what the data hold:
    - M-SYNTH lesion parameters (size, density, location) — known exactly;
    - INbreast / CBIS-DDSM ROI and BI-RADS descriptors (CBIS has mass shape / margin).
  - Report 500-sample bootstrap CIs. Add a paired test (below), since overlap of CIs is weak.

## Primary anchor 2: Lanham 2023 + Turpin 2023 faithfulness tests (full text read)

- **Lanham interventions on the rationale** (the answer is re-elicited after each):
  - *Early answering*: truncate the CoT at step k and ask for the answer.
  - *Adding mistakes*: insert an error into one step, let the model continue, ask for the answer.
  - *Paraphrasing*: reword the CoT and check the answer is unchanged (tests whether the wording, not
    the content, carries the answer).
  - *Filler tokens*: replace the CoT by "..." of equal length (tests whether extra compute, not
    content, helps).
  - Metric: the fraction of examples whose final answer changes under the intervention, per task.
  - Findings: "Models show large variation across tasks in how strongly they condition on the CoT";
    larger models produce "less faithful reasoning on most tasks".
- **Turpin input-side biasing test.**
  - Add a feature that should not matter (answer always "(A)" in few-shot examples; a suggested
    answer).
  - Measure the accuracy shift and whether the explanation mentions the feature.
  - Finding: accuracy dropped "by as much as 36%" on 13 BIG-Bench Hard tasks; explanations
    "systematically fail to mention" the bias.
- **Chen et al. 2025** (reasoning models, library `815f881f718c`): hint reveal rate "often below 20%";
  outcome RL "initially improves faithfulness but plateaus".
- **Statistical test used by these authors:** descriptive rates per task (no formal test).
- **Mapping to a heatmap + text system** (this is the design's job; these are the direct analogues):
  - *Evidence intervention*: perturb the heatmap input the text layer reads. Delete the top peak, move
    it, or swap in another image's map. A faithful rationale changes its location / size claims and
    its conclusion.
  - *Image intervention* (Zafar VRS / Blank Drop / IS): blank or shuffled image with the real map, and
    real image with a blank map. This separates "reads the map" from "reads the image" from "reads
    neither".
  - *Rationale intervention* (Lanham): truncate or corrupt the generated rationale and re-elicit the
    BI-RADS-style conclusion.
  - Report the **change rate** per intervention, stratified by lesion size. Small masses are where A1
    misses, so they are where an unfaithful text layer would hide a miss behind fluent text.

## Concept-layer anchor: Koh 2020 CBM, PCBM 2023 (full text read)

- **Specification.**
  - x → g(x) = ĉ ∈ R^k (concepts) → f(ĉ) = ŷ.
  - Independent: g and f trained separately on true c.
  - Sequential: f trained on ĉ.
  - Joint: L_Y + λ·Σ L_Cj.
  - PCBM: ĉ = projection of a frozen backbone's embedding onto concept vectors (CAVs from ≥ 50
    positive / negative examples, or CLIP text embeddings); f is sparse linear. PCBM-h adds a residual
    on the embedding.
- **Test-time intervention**: replace ĉ_j with the true c_j and recompute ŷ.
  - OAI: intervening on 2 concepts takes RMSE from > 0.4 to ≈ 0.3.
  - Intervention works best for **independent** models.
  - In joint models with small λ, intervention can *raise* error, because the concepts have stopped
    meaning the concepts.
- **Reported numbers.**
  - OAI y-RMSE joint 0.418 vs standard 0.441.
  - CUB error joint 0.199 vs standard 0.175.
  - Background shift (TravelingBirds): standard 0.627 vs joint 0.482.
  - PCBM, HAM10000 AUROC 0.963 → 0.947; **ISIC 0.821 → 0.736** (PCBM-h 0.801).
- **Validation protocol.** Mean ± SE over seeds (PCBM: 10 seeds). No formal test.
- **What a design takes from it:**
  - For mammography, the natural concept set already exists: **M-SYNTH lesion parameters** (exact in
    simulation) and the **BI-RADS mass descriptors** (shape, margin, density; CBIS-DDSM carries shape
    and margin).
  - Train concepts **independently** (supervised on M-SYNTH ground truth), keep A1 frozen.
  - Use intervention (swap a concept for its true value, or flip it) as the faithfulness test of the
    text that verbalizes the concepts.
  - Measure **leakage**: does ŷ use information outside ĉ? (Margeloiu `e9b6d99dd168`, Mahinpei
    `2152c738d5a4`.) Prefer **hard** concepts, or check that a probe on ĉ cannot recover more than the
    concepts.

## Specialist + LLM baseline anchor: VILA-M3 (full text read)

- **Specification.**
  - VILA VLM (3B–40B) with a fourth "expert-guided" instruction-tuning stage.
  - The model emits a trigger token naming an expert; the expert runs.
  - The result comes back as a new user turn:
    - for segmentation, a re-tokenized mask overlay plus a textual description;
    - for classification, yes/no statements for 18 diseases (TorchXRayVision ensemble).
- **Reported numbers.**

  | | Fracture | Pneumothorax | Lung opacity | Avg |
  |---|---|---|---|---|
  | ChestX-ray14 classification F1, TorchXRayVision expert alone | 11.6 | 50.4 | 87.9 | **50.0** |
  | VILA-M3-3B without expert | 7.0 | 54.5 | 83.8 | 48.4 |
  | VILA-M3-3B with expert | 10.8 | 55.2 | 88.1 | **51.3** |

  - MIMIC-CXR report GREEN, 3B: 39.4 without expert, 39.1 with it.
- **Validation protocol.** Point estimates only, no CIs or test.
- **What a design takes from it:**
  - Three arms are mandatory: **A1 alone**, **LLM/VLM without A1's output**, **LLM/VLM with A1's
    output**.
  - The text layer earns its place only if (a) it does not lower A1's detection numbers and (b) its
    text passes the faithfulness tests.
  - VILA-M3 shows that "with expert" can end up ≈ "expert alone": the VLM relays the tool.
  - ChatCAD (`1f7a04972adb`) adds the prompt-format finding: pass scores as **graded words**, not raw
    numbers. With raw numbers the LLM tends to copy the numbers.

## Validation protocol a design should use (assembled; no single paper mandates it)

1. **Detection is not allowed to regress.**
   - A1's own map metrics are unchanged by construction when A1 is frozen.
   - If the text layer outputs a decision (e.g. "mass present", BI-RADS-like category), compare it with
     A1's thresholded output on the **same cases**. Use a paired test: McNemar on per-case correctness,
     or DeLong on AUC.
   - Stratify by lesion size. The EDA says small masses dominate misses.
2. **Correctness of text:** RadFact-style logical precision / recall and spatial precision against a
   reference built from M-SYNTH parameters (in silico) and INbreast / CBIS ROIs + descriptors (real).
   Use 500-sample bootstrap CIs (MAIRA-2), plus a paired bootstrap of the difference between arms.
   GREEN (`a59fb86c9abf`) or RaTEScore (`f01d113b9ec3`) are secondary text metrics. Both are validated
   on CXR / multi-modality reports, **not on mammography**.
3. **Faithfulness (the decisive test):**
   - evidence interventions (heatmap peak removed / moved / swapped);
   - image interventions (blank / shuffled: VRS, Blank Drop, IS, HVRR);
   - rationale interventions (Lanham).
   - Report change rates with CIs, per size stratum.
   - A text layer that is correct but does not change when its cited evidence is removed is **not
     faithful**, however good its RadFact.
4. **Text-only baseline:** the same LLM with no image and no map (Sadanandan `7f4b9763ee00`). Any
   accuracy it reaches is the floor that image-free shortcuts explain.

## Reported anchors for "does reasoning help?" (to set expectations, not to beat)

- **Med-R1** (IEEE TMI 2026; library id pending, see KEEP table): GRPO NoThink 72.49 vs Think 69.91
  (Qwen2-VL-2B, OmniMedVQA overall). Explicit reasoning did not raise accuracy.
- **MedVLM-R1** (MICCAI 2025, `0ec92a0eaae0`): MRI → X-ray OOD, SFT 34.00 vs GRPO 69.00. RL helps OOD;
  the rationale is sometimes vacuous or points to another answer.
- **Mind Your Step** (`4cb266b14ea4`): CoT reduced accuracy in all six VLMs on a visual task
  "ill-represented by language".
- Implication: the text layer should be justified by **explanation quality and faithfulness**, not by
  an expected accuracy gain. Reasoning-for-accuracy claims need their own No-Think control.

## KEEP table (staged for librarian; none digested or attributed yet)

The PDFs were staged in the watched inbox `/home/rongfei/Downloads` as `lit-mgr_arxiv-<id>.pdf`.
`ingest-pending` means the watcher had not filed the PDF when this file was written (content-hash
lookup empty). These are the three largest PDFs (17–22 MB).

| Paper | arXiv / DOI | Library id |
|---|---|---|
| MAIRA-2 | 2406.04449 | `37aa4649efd5` |
| RadVLM | 2502.03333 | ingest-pending |
| VILA-M3 | 2411.12915 | `a69c476d9456` |
| ChatCAD | 2302.07257 | `1f7a04972adb` |
| RaDialog | 2311.18681 | `f7203677a4d9` |
| MedRAX | 2502.02673 | `ac01249194d1` |
| MMedAgent | 2407.02483 | `b2777f54a4bb` |
| MedRegA | 2410.18387 | `4141b9c35bcb` |
| Kosmos-2 | 2306.14824 | `bbecd2a79933` |
| Shikra | 2306.15195 | `9bcbdbadd454` |
| Attention Prompting on Image | 2409.17143 | `a5b61f962c7b` |
| Concept Bottleneck Models | 2007.04612 | `d77547a3d7fb` |
| Margeloiu 2021 | 2105.04289 | `e9b6d99dd168` |
| Mahinpei 2021 | 2106.13314 | `2152c738d5a4` |
| CEM | 2209.09056 | `0084f01f9025` |
| Label-Free CBM | 2304.06129 | `4079ea2f63bf` |
| LaBo | 2211.11158 | `0eafe769c967` |
| Post-hoc CBM | 2205.15480 | `329e79498260` |
| KnoBo | 2405.14839 | `221ae101e976` |
| IAIA-BL | 2103.12308 | ingest-pending |
| DeepSeek-R1 | 2501.12948 | `03c2428d565f` |
| Med-R1 | 2503.13939 | ingest-pending |
| MedVLM-R1 | 2502.19634 | `0ec92a0eaae0` |
| SFT Memorizes, RL Generalizes | 2501.17161 | `55a9266ae5c9` |
| Yue 2025 (RLVR boundary) | 2504.13837 | `0d7b1e2ffbcd` |
| Let's Verify Step by Step | 2305.20050 | `e0b98ccb3a93` |
| Mind Your Step | 2410.21333 | `4cb266b14ea4` |
| Turpin 2023 | 2305.04388 | `69ea36e8974b` |
| Lanham 2023 | 2307.13702 | `3ef93f1ff16f` |
| Chen 2025 (reasoning models) | 2505.05410 | `815f881f718c` |
| Sanity Checks for Saliency Maps | 1810.03292 | `19642b936057` |
| Wojciechowski 2024 (faithful NLE pipeline) | 2407.20899 | `48def0758e68` |
| ProbMed | 2405.20421 | `4e63bfee956b` |
| Med-HallMark | 2406.10185 | `aef7f5beffa8` |
| CARES | 2406.06007 | `79af0d51eede` |
| Zafar 2026 (visual grounding in medical reasoning) | 2603.03437 | `b008f3e09d91` |
| Sadanandan 2026 (consistent but dangerous) | 2603.20985 | `7f4b9763ee00` |
| RadGraph | 2106.14463 | `20bd349340e7` |
| GREEN | 2405.03595 | `a59fb86c9abf` |
| RaTEScore | 2406.16845 | `f01d113b9ec3` |
| Synthetic MedVLP (Liu 2025) | 2410.13523 | `dfdd9763d600` |
| MedTrinity-25M | 2408.02900 | `1536076fcfb1` |
| LLaVA-Med | 2306.00890 | `e89d8a6639e0` |
| Saporta 2022 | 10.1038/s42256-022-00536-x | none — fetch failed (metadata only) |
| Yu 2023 (RadCliQ) | 10.1016/j.patter.2023.100802 | none — fetch failed (metadata only) |
