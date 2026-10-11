# Synthesis: SOTA deep learning for mammographic lesion classification (round 1)

Read with `source_of_truth.md` (baseline, metric, protocol) and `literature_matrix.md` (one row per
paper). This file covers how the papers fit together, a ranked shortlist, contradictions, pitfalls,
gaps and the search record.

## 1. Scope (Step 1)

- **Under survey:** deep models that classify mammographic findings as benign vs malignant (and
  optionally BI-RADS or pathology) at ROI level and at image / breast / exam level, on FFDM and
  digitized film.
- **Baseline to beat:** Shen 2019 End2end (public CBIS-DDSM, patient split), as re-scored by the
  NYU meta-repository with bootstrap CIs. On the official CBIS-DDSM split, the bar is
  Petrini & Kim's EfficientNet-B3 (0.834 single view, 0.866 two-view).
- **A decisive result looks like:** a paired DeLong win on a fixed, patient-level public test split,
  with a 2,000-bootstrap CI, **plus** a non-collapsing result on a never-seen external set (CMMD or
  INbreast).

## 2. Convergence streams

**Stream A: two-stage or local-global designs win at full resolution.** Lesions are tiny relative
to the image. Shen notes "a FFDM image is typically 4000 × 3000 pixels while a cancerous region of
interest (ROI) can be as small as 100 × 100 pixels". Independent groups converge on the same remedy:
learn local lesion evidence first, then aggregate.
- Shen 2019: patch classifier → all-conv whole-image classifier.
- Wu 2019: patch-level heatmaps feed a multi-view breast classifier, giving AUC 0.895 vs 0.840
  without heatmaps.
- GMIC 2021: a global saliency network picks ROIs, a local network reads them, and a fusion module
  combines the two; trained with image labels only.
- Lotter 2021: patch → detector → MIL.
- Petrini & Kim 2025 revisit this on the official CBIS-DDSM split. A patch-pretrained
  EfficientNet-B3 (0.8325) and a direct ImageNet classifier (0.8313) are about equal on low-quality
  film. On higher-quality VinDr, the patch-based ConvNeXt is better (DeLong p = 0.0013). So the
  benefit of patch pretraining depends on **image quality** (the moderator).

**Stream B: multi-view fusion helps, but by a few AUC points, not tens.**
- Wu 2019: multi-view CNN.
- Chen 2022: a 4-view transformer at 0.818 vs a multi-view CNN at 0.784 (p = 0.009) on 949 private
  cases.
- Petrini & Kim: two-view beats averaging the two views by +0.02 AUC on CBIS-DDSM (DeLong
  p ≈ 0.028) and gains +0.049 on VinDr.
- MaMA and GLAM bring multi-view structure into pretraining.
- No public-benchmark paper shows a transformer fusion model clearly beating a strong two-view CNN
  under a shared split. MV-Swin-T's CBIS-DDSM mass AUC is 0.714, below Petrini's CNN two-view 0.866,
  but on different subsets.

**Stream C: mammography foundation models (2024–26) give data efficiency and OOD robustness more
than in-distribution AUC gains.**
- Mammo-CLIP (MICCAI 2024), MaMA (LNCS 2025), Mammo-FM (2025) and VersaMammo (2025) all release
  weights.
- Their strongest, best-supported advantage is **out-of-distribution / linear-probe** robustness.
  The 15-backbone benchmark (Nguyen 2026) puts Mammo-FM and MaMA first on mean OOD AUROC.
- In-distribution, after full fine-tuning on CBIS-DDSM pathology, the four FMs are statistically
  tied (VersaMammo Supp. Table 15: 81.3–83.9 macro-AUC, top-two p = 0.354). One study reports a
  plain ResNet-50 beating them (Gabbualoy 2026, abstract only).

**Stream D: reported numbers depend on the split.** The meta-repository shows a sharp split
between in-distribution and external results: End2end scores 0.904 on DDSM but 0.454 on the NYU
reader set, and the NYU models score about 0.78–0.86 there. The authors conclude that "To use only
one data set for comparison purposes can be misleading."

## 3. Ranked shortlist for a practitioner (4–6 to adopt)

Ranked on reputation, released code and weights, public-benchmark evidence, and external
robustness. All metrics are as reported by the cited paper; they are **not comparable across
rows** unless the dataset, split and level match.

| Rank | Model | Venue / status | Code + weights | Best evidence (dataset, level, metric) | Use it for |
|---|---|---|---|---|---|
| 1 | **GMIC** (Shen Y. 2021) | MedIA 2021; around 1k-citation group line | Yes, 5 pretrained instances (nyukat/GMIC) | NYU test malignant AUC 0.930 (ensemble). **External, no retraining (meta-repo):** CMMD 0.825 (0.809–0.841), OPTIMAM 0.813 (0.804–0.820), CSAW-CC 0.933 (0.921–0.944), all best among released models | Whole-image / breast-level baseline with saliency maps; strongest zero-retraining external transfer |
| 2 | **Mammo-FM** (Ghosh 2025) | arXiv preprint (not yet peer-reviewed) | Yes (batmanlab/Mammo-FM) | VinDr OOD cancer AUROC 0.93 (0.92–0.94), with BI-RADS 4–5 vs 1–2 as the label proxy; top mean OOD in the 15-FM benchmark | Backbone init / frozen features when generalisation matters |
| 3 | **MaMA** (Du 2024/25) | Springer LNCS 2025 | Yes (XYPB/MaMA) | CBIS-DDSM pathology macro-AUC 83.88% (81.41–86.07), best in VersaMammo's head-to-head (n.s.); RSNA cancer LP AUC 73.99; joint-best OOD (Nguyen 2026) | ViT-based FM init for image-level pathology classification |
| 4 | **EfficientNet-B3 / ConvNeXt two-view** (Petrini & Kim 2025) | arXiv preprint; same group's prior IEEE Access work cited as [6] there | Yes, inference code + trained models (dpetrini/multiple-view) | **Official CBIS-DDSM split:** single view 0.8343 ± 0.0170, two-view 0.8658 ± 0.0239; VinDr two-view 0.8511 ± 0.0177; DeLong tests | Strong, honest supervised baseline; the right "ImageNet backbone" control |
| 5 | **Mammo-CLIP** (Ghosh 2024) | MICCAI 2024 | Yes (GitHub + HF) | VinDr finding-presence FT AUC: calc 0.98, mass 0.88; CBIS-DDSM pathology macro-AUC 83.36% in VersaMammo's comparison | Lightweight EfficientNet-B5 mammography init |
| 6 | **DMV-CNN** (Wu 2019) | IEEE TMI 2019, 694 OpenAlex citations | Yes (nyukat/breast_cancer_classifier) | NYU screening population malignant AUC 0.895; reader study 0.876 vs radiologists' mean 0.778; external (meta-repo, single-view instance) CMMD 0.740 (0.720–0.759), OPTIMAM 0.767 (0.758–0.776) | Canonical 4-view exam-level baseline |

Also covered, but not recommended for adoption:
- **VersaMammo**: code and weights released, broadest benchmark, but not best on CBIS-DDSM
  pathology (81.25).
- **Shen End2end**: the source-of-truth baseline. Weak external transfer (CMMD 0.534).
- **McKinney 2020 / Lotter 2021**: strongest clinical evidence, but no public code or weights
  identified, so they cannot be adopted.
- **Mirai**: a 1–5-year **risk** model. Its C-index and time-dependent AUC answer "will cancer
  appear", not "is this lesion malignant". Mammo-FM uses Mirai's 1-year risk only as a proxy, and
  says so.

## 4. Disclosed contradictions

1. **Mammo-CLIP on RSNA: 0.91 vs 0.71 vs 0.66.**
   - Mammo-CLIP's own paper reports RSNA malignancy fine-tune AUC 0.91 (EN-B5, random
     0.7/0.2/0.1 split).
   - MaMA re-runs Mammo-CLIP-B5 with official weights and fine-tuning settings on an 85/15 RSNA
     split and gets FT AUC 70.94.
   - VersaMammo's table gives 65.67 macro-AUC.
   - Likely moderators: split construction and test prevalence, image vs exam level, and input
     resolution. None of the three papers reports the same test set.
   - Evidence quality: all B. This is unresolved, and it is why the protocol fixes the split.
2. **Do mammography FMs beat ImageNet backbones?**
   - Yes: Mammo-FM claims consistent wins (OOD, with CIs and P-values).
   - Mixed: Nguyen 2026 finds DINOv3 competitive and that mammography-adapted SSL "does not
     consistently improve generalization".
   - Mixed: VersaMammo's CBIS-DDSM pathology results show no significant FM differences.
   - No, in-distribution: Gabbualoy 2026 (abstract only) finds ResNet-50 better than four FMs on
     CBIS-DDSM.
   - Moderator: **evaluation regime**. FMs win under frozen / linear-probe and OOD; full
     fine-tuning on in-distribution CBIS-DDSM erases the gap.
3. **VinDr AUCs of 0.96 vs 0.85.** MV-Swin-T reports 96.08% on VinDr with BI-RADS 1–3 as negative
   and 4–6 as positive. Petrini & Kim report 0.8511 and note that a different grouping of BI-RADS
   "yields a different class balance". VinDr has **no pathology labels** ("no presence of BI-RADS
   6"). Its "cancer" AUCs are agreement with radiologists, not malignancy prediction.
4. **CBIS-DDSM split dependence.** Petrini & Kim survey prior work and find that one method gets
   0.8313 on the official split but 0.9427 "when employing a fixed random train/test split; these
   results are not directly comparable." Shen's 0.88–0.91 uses its own 85/15 patient split, not
   the official one.
5. **Benchmark generalisation is asymmetric.** End2end is excellent on DDSM (0.904) and poor on NYU
   (0.454), while GMIC transfers well. Models tuned on DDSM/INbreast should be assumed to
   over-estimate real-world performance until tested externally (meta-repo).

## 5. Pitfalls (flagged prominently)

- **CBIS-DDSM split leakage and non-comparability.**
  - The official split is defined per abnormality type (separate mass and calcification
    train/test lists, stratified "based on the BI-RADS category"), not per patient overall.
  - Any custom split must be **patient-level** (Shen, Oyekanmi do this). Random image-level splits
    put CC/MLO views of the same breast on both sides and inflate AUC (0.94 vs 0.83 above).
  - **Check for this project:** verify that no patient ID appears in both a mass-train and a
    calc-test list, or the reverse, when the mass and calc subsets are merged. This survey did not
    find a peer-reviewed paper quantifying that overlap (see Gaps), so treat it as a check to run,
    not a cited fact.
- **ROI vs whole-image results are not comparable.**
  - Shen's patch accuracy of 0.89 is a 5-class patch task on S10 crops.
  - Whole-image AUC (0.88) and breast-level AUC (meta-repo 0.904) are different estimands.
  - ROI-crop benign vs malignant AUCs (often 0.95–0.99 in low-tier journals) assume the lesion is
    already found.
- **Label proxies.** INbreast (Shen) and VinDr (Mammo-FM, MV-Swin-T) use BI-RADS as the
  malignancy label. CMMD, CBIS-DDSM, OPTIMAM and NYU use pathology. Never pool them as one
  "cancer" metric.
- **Evaluation level.** Image, breast and exam AUCs differ. The meta-repo averages views to get a
  breast score; Nguyen 2026 max-pools to the exam.
- **Pretraining contamination.** Mammo-FM and MaMA pretrain on EMBED, and Mammo-CLIP optionally on
  VinDr. A downstream "OOD" claim is only OOD for datasets outside the pretraining set, so check
  each FM's pretraining list before reusing a dataset as external.
- **Implausible accuracies.** The search returned several 2025–26 journal papers claiming about
  99% accuracy on CBIS-DDSM benign vs malignant (e.g., Sci Rep 10.1038/s41598-026-37969-y and
  10.1038/s41598-026-61594-4, both using GAN augmentation). These were **not kept or read**. Their
  numbers are far outside every patient-split result in this corpus (0.71–0.91), which is a leakage
  red flag.

## 6. Gap map

| Searched for | Found? | Does the absence matter? |
|---|---|---|
| Peer-reviewed strong-venue paper quantifying CBIS-DDSM patient overlap / leakage | No (arXiv + OpenAlex query "CBIS-DDSM data leakage patient-level split") | **Yes.** The project must run the check itself. |
| Strong-venue ROI-crop benign vs malignant benchmark on CBIS-DDSM with patient split + CI | Only Oyekanmi 2026 (IEEE Access, abstract-only, AUC 0.78) | **Yes.** The ROI-level baseline is weak; the source of truth gives only 5-class accuracy. |
| 2022–26 multi-view transformer in a strong venue on public data | No (Chen 2022: private, venue unverified; MV-Swin-T: small) | Moderate. Transformer fusion remains an open frontier. |
| INbreast dataset paper (Moreira 2012), CMMD dataset paper (Cui 2021), OPTIMAM paper (Halling-Brown 2021) | Found in search (OPTIMAM PubMed 33937853; CMMD via meta-repo refs), not fetched | Low. Dataset facts used here come from verified papers. |
| McKinney 2020 and Mirai full text | Paywalled | Low. Abstract claims only; neither has adoptable public code identified. |
| RSNA 2022 screening challenge paper | Not searched separately | Low-moderate. RSNA splits differ across every FM paper. |
| GLAM (Du 2025, arXiv 2509.10344) geometry-guided multi-view VLP | Found, not read | Low. A successor of MaMA; check in round 2 if FM init is chosen. |
| Name collision: a second "Mammo-CLIP" (Chen X. et al., arXiv 2404.15946, multi-view CLIP adapters, private data) | Found, not kept | Cite the Ghosh MICCAI 2024 paper by DOI to avoid confusion. |

## 7. Coverage-gap pass (Step 5)

- **Cherry-picking risk.** The source of truth (Shen) is a 2019 CNN paper. It was chosen for
  protocol reproducibility, not because it is SOTA. The ranked shortlist is where SOTA lives. The
  FM-sceptical evidence (Gabbualoy, Nguyen, VersaMammo's n.s. table) is given equal weight to
  FM-positive evidence.
- **Under-weighted.** Lotter and McKinney are the strongest clinical papers but cannot be
  reproduced. This is stated rather than hidden.
- **Changed by this pass.** The "Implausible accuracies" pitfall and the "Name collision" gap row
  were added, and Mirai was moved out of the shortlist (wrong task).

## 8. Search record (reproducibility)

- **Library:** `sypy categories`; `sypy find "mammography"`, `"breast"`,
  `"deep learning mammogram classification"`. Only reader-perception papers were held (e.g.,
  022b9e598e05, 3da021169820); none are on DL lesion classification.
- **Internet (paper-search MCP only):**
  - `search_papers` with arxiv, semantic, pubmed, openalex, crossref sources. Queries: "deep
    learning mammography breast lesion classification"; "Mammo-CLIP vision language foundation
    model mammography"; exact titles for Wu 2019, GMIC, Shen 2019, McKinney 2020, Lotter 2021,
    meta-repository, CBIS-DDSM, VinDr-Mammo, EMBED, Mirai; "multi-view multi-scale alignment
    contrastive language-image pre-training mammography"; "mammography foundation model pretrained
    large-scale screening mammograms downstream classification" (2024–2026); "mammography
    foundation model diverse tasks generalist self-supervised DINOv2 mammograms"; "Mammo-FM
    breast-specific foundation model"; "Benchmarking robustness of foundation models for
    mammography under domain shift"; "vision transformer Swin ConvNeXt EfficientNet benchmark
    CBIS-DDSM mass calcification patch benign malignant"; "CBIS-DDSM data leakage patient-level
    split mammography classification pitfalls".
  - `search_arxiv`: "mammography foundation model self-supervised pretraining"; "multi-view
    mammogram transformer breast cancer classification".
  - `search_semantic` returned empty results for all title queries this session. That means the
    source returned nothing, not that the papers do not exist; each was confirmed in arXiv,
    OpenAlex and/or PubMed.
- **Inclusion:** mammography (DM/FFDM/film), DL classification or a direct benchmark of it,
  strong venue or high citation or released weights, or a public dataset used by the kept papers.
  **Exclusion:** CESM-only, ultrasound, MRI, histopathology, DBT-only, and low-tier papers with
  implausible metrics.
- **Fetch:** arXiv PDFs via `download_arxiv`; CBIS-DDSM via `download_with_fallback`
  (semantic → Nature OA); no Sci-Hub.
