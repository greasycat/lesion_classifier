# Model comparison: mammography benign-vs-malignant / cancer classification (round 1)

Built 2026-10-02 from the round-1 dossier (`lit/source_of_truth.md`, `lit/literature_matrix.md`,
`lit/synthesis.md`) and the sypy library digests and PDFs (read-only; no library record touched).
Every number below is copied from a cited table or section. "not reported" means I looked for it
in the sources listed and did not find it. **Own** = the model's own paper; **Indep.** = a re-run
by a different group.

Source keys used throughout:

| Key | Paper | Library id | Peer review |
|---|---|---|---|
| Shen19 | Shen L. et al., Sci Rep 2019 (arXiv 1708.09427v5 read) | 1994a4ab424b | Peer-reviewed |
| Meta21 | Stadnick et al., Meta-repository, arXiv 2108.04800v3 (short version SHTI 2025, not read) | 4b437c60e599 | Preprint (full version) |
| Wu19 | Wu N. et al., IEEE TMI 2019 (DMV-CNN). **Not filed**; numbers from dossier `literature_matrix.md` row 3 | n/a | Peer-reviewed |
| GMIC21 | Shen Y. et al., MedIA 2021 (GMIC). **Not filed**; numbers from dossier `literature_matrix.md` row 4 | n/a | Peer-reviewed |
| McK20 | McKinney et al., Nature 2020 (accepted manuscript read) | 6c37e94932ad | Peer-reviewed |
| Lot21 | Lotter et al., Nat Med 2021 (arXiv 1912.11027v2 preprint read, not the version of record) | ab40a04217f0 | Peer-reviewed (VoR) |
| Chen22 | Chen X. et al., arXiv 2206.10096 (digest: published as Diagnostics 12(7):1549) | 3202d20b4e49 | Peer-reviewed per digest |
| Sark24 | Sarker et al., MV-Swin-T, arXiv 2402.16298v1 | df446215dc38 | Preprint; venue not verified in sources |
| Petr25 | Petrini & Kim, arXiv 2503.19945 | 398ce2afcbdc | Preprint |
| Ghosh24 | Ghosh et al., Mammo-CLIP, MICCAI 2024 (arXiv 2405.12255v2) | 2009972d6066 | Peer-reviewed |
| Du25 | Du et al., MaMA, IPMI 2025 / LNCS (arXiv 2409.18119v2) | aad1e08f157a | Peer-reviewed |
| Ghosh25 | Ghosh et al., Mammo-FM, arXiv 2512.00198 | c3af74ea65a3 | Preprint |
| Huang25 | Huang et al., VersaMammo, arXiv 2509.20271v2 | a8ff5f17e54b | Preprint |
| Nguy26 | Nguyen G. et al., FM OOD benchmark, arXiv 2607.10358 | cd068bdaf98f | Preprint |
| Gabb26 | Gabbualoy et al., Sensors 26(12):3911, 2026 | 1669e4404b05 | Peer-reviewed (MDPI) |
| Oyek26 | Oyekanmi et al., IEEE Access 2026 | 6c342ae025dd | Peer-reviewed |
| Lee17 | Lee et al., CBIS-DDSM, Sci Data 2017 | d47ee75f018f | Dataset paper |
| VinDr23 | Nguyen H.T. et al., VinDr-Mammo, Sci Data 2023 | 4e08c78cfb89 | Dataset paper |

Corrections to the dossier found while building this file:
- `synthesis.md` Stream C says the VersaMammo CBIS-DDSM pathology table (81.3–83.9) is "after full
  fine-tuning". It is not. Huang25 Supp. S1.2: "the pre-trained weights of all FMs were kept fixed,
  and only task-specific heads were trained." It is a **frozen-backbone** result, on VersaMammo's own
  7:1:2 split, at 512×512.
- The dossier lists Gabb26 as abstract-only. The digest and PDF give the full text, used here.
- The task list calls Oyek26 "lesion-crop". The paper uses **full images**, not ROI crops (Oyek26
  §V.D limitations: "full images rather than ROI crops").
- Gabb26 §2.2 says Mammo-CLIP "on a CBIS held-out evaluation ... reported an AUC near 0.91". Ghosh24
  never mentions CBIS-DDSM. Its 0.91 is the **RSNA** fine-tune AUC (Ghosh24 Table 2). This is a
  mis-citation in Gabb26.

---

## 1. Model cards

Level legend: ROI = patch/crop; IMG = one view; BR = breast; EX = exam. SV / MV = single / multi-view.

| Model | Architecture / input level | Pretraining / training data | Code + weights (license) | Compute / resolution | Venue, review status |
|---|---|---|---|---|---|
| **End2end** (Shen19) | ResNet50 or VGG16 5-class patch classifier, converted to an all-conv whole-image classifier. ROI (patch) + IMG; SV ("each view was treated as a separate image") | ImageNet, then CBIS-DDSM (Shen's 85/15 patient split); INbreast fine-tune for the INbreast instance | Code + weights: github.com/lishen/end2end-all-conv (Shen19). Weights Dockerised in Meta21. License not stated | 1152×896, to fit an 8 GB GPU (Shen19 discussion); patches 224×224 | Sci Rep 2019, peer-reviewed |
| **GMIC** (GMIC21) | Global saliency net, then ROI patches, a local net, and fusion. IMG/BR, trained with image labels only | NYU BCSD (private) | Code + 5 pretrained instances: github.com/nyukat/GMIC (dossier; Meta21 usage notes). License not stated | Resolution not reported in sources read. "4.1× faster, 78.4% less GPU memory than ResNet-34" (dossier row 4) | MedIA 2021, peer-reviewed |
| **DMV-CNN** (Wu19) | ResNet-22 per view, 4-view fusion, patch-heatmap two-stage training. BR/EX, MV. Meta21 runs the **single-view** instance `nyu_model_single` | NYU BCSD, 229,426 exams (private), BI-RADS pretraining (dossier row 3) | Code + weights: github.com/nyukat/breast_cancer_classifier (dossier). License not stated | not reported in sources read | IEEE TMI 2019, peer-reviewed |
| **McKinney (Google)** (McK20) | Ensemble of lesion-, breast- and case-level models, mean score. EX (4 views + age) | UK OPTIMAM (3 NHSBSP sites) + US Northwestern (private) | Training code **not released** ("internal tooling dependencies"); no weights (McK20 Methods, Code availability) | Architecture details in Supplementary Methods, not in the PDF read | Nature 2020, peer-reviewed |
| **Lotter (DeepHealth)** (Lot21) | ResNet-50 patch → RetinaNet → max-over-boxes MIL. Breast = mean of views, exam = max of breasts. EX, DM + DBT | DDSM, OMI-DB, US Sites A–C (mostly private) | None identified (dossier: commercial) | Patches 275×275 at 1750 px image height (Lot21 Methods) | Nat Med 2021, peer-reviewed |
| **Chen multi-view transformer** (Chen22) | DeiT-tiny/small, 2 local + 10 global blocks across 4 views. EX, MV | ImageNet DeiT; 949 private OU cases (Hologic) | Not stated | 224×224, one RTX 2080 Ti, 500 epochs (Chen22 §2.2.3) | Diagnostics 2022 per digest; peer-reviewed |
| **MV-Swin-T** (Sark24) | Swin-T with cross-view dynamic attention. EX (2-view ipsilateral CC+MLO), trained from scratch | No pretraining; CBIS-DDSM, VinDr | Code: github.com/prithuls/MV-Swin-T. Weights not stated. License not stated | 384² best; 29M params (Sark24 Table 1) | arXiv preprint; venue not verified in sources |
| **EfficientNet-B3 / ConvNeXt two-view** (Petr25) | Single-view direct classifier (DC) or patch-based classifier (PBC), plus a two-view CC+MLO feature-concatenation head. IMG + EX (2-view) | ImageNet (timm); CBIS-DDSM official split; VinDr | Inference code + trained models: github.com/dpetrini/multiple-view (Petr25 abstract). License not stated | 1152×896; ConvNeXt-Base-22k PBC about 24 h for 3 runs on one A100-40GB (Petr25 §3.6.2) | arXiv preprint |
| **ResNet-50 (Sensors)** (Gabb26) | torchvision IN1k_V2 + 2-layer head, end-to-end fine-tune. IMG, SV | ImageNet; CBIS-DDSM (patient-disjoint split) | Code, weights, scripts: github.com/sommossgl/paper-03-density-aware-mammography, **MIT** (Gabb26 Data Availability: "will be released ... upon publication") | 518×518; RTX 5070 Ti, bf16, 10 epochs, 3 seeds (Gabb26 §3.4) | Sensors 2026, peer-reviewed |
| **Mammo-CLIP** (Ghosh24) | EfficientNet-B2/B5 + BioClinicalBERT CLIP. IMG | UPMC 25,355 screening images / 13,829 report pairs (private, BI-RADS 0–2) ± VinDr synthetic reports | Code: github.com/batmanlab/Mammo-CLIP; weights public (MaMA uses "official pre-trained weights", Du25 §4.2). License not stated | 1520×912 (Ghosh24 §3.2) | MICCAI 2024, peer-reviewed |
| **MaMA** (Du25) | DINOv2 ViT-B + BioMedLM-LoRA. Multi-view, multi-scale CLIP. IMG | EMBED, 364,564 images | Code: github.com/XYPB/MaMA (Du25 abstract). Weights: used by Huang25 and Nguy26, so public. License not stated | 518×518, 4×A5000, 40k steps (Du25 §4.1) | IPMI 2025 (LNCS), peer-reviewed |
| **Mammo-FM** (Ghosh25) | EfficientNet-B5 (~30M) + ModernBERT. IMG/BR | 821,326 mammograms / 140,677 patients: Mayo, UPMC, BU, EMBED (BI-RADS 0–2 screening) | github.com/batmanlab/Mammo-FM, "non-commercial academic use" (Ghosh25 Code availability) | 1520×912 (Ghosh25 §2.1) | arXiv preprint |
| **VersaMammo** (Huang25) | ViT-B DINOv2-style teacher → EfficientNet-B5 student (distillation + BI-RADS/composition supervision). IMG | 389,100 pretraining images from 21 sources incl. the EMBED, RSNA and VinDr train splits | Code + weights: github.com/fuxianghuang1/VersaMammo. License not stated | Eval at 512×512 (518 for MaMA) and 224×224; 720 H800 GPU-h (Stage 1) + 2,592 RTX3090 GPU-h (Stage 2) (Huang25 Supp. S2) | arXiv preprint |
| **DINOv2 / DINOv3 / Rad-DINO** | Generic or chest-X-ray SSL ViTs, used only as baselines (Nguy26, Gabb26, Ghosh25, Du25) | Natural images (DINOv2/v3); chest X-ray (Rad-DINO) | Public | Nguy26 1024×768; Gabb26 518×518; Ghosh25 DINOv3 at 512×512 | n/a |

---

## 2. Results, grouped by comparable setting

Rule: numbers share a table only if dataset, split, label definition, evaluation level and
adaptation regime all match. When a "group" has only one paper per split, each split gets its own
table.

### (a) CBIS-DDSM, pathology labels, fine-tuned

**(a1) Official CBIS-DDSM split** (Lee17 split; Petr25 Table 1: train 2,212 / val 246 / test 645 images). Image-level unless marked. Full fine-tune. ± is the **Hanley–McNeil SE** of the single "Best Test" run, not a CI.

| Model | AUC | n (test) | Source | Own / Indep. |
|---|---|---|---|---|
| EfficientNet-B3 DC, single view | 0.8313 ± 0.0172; TTA 0.8358 ± 0.0170 | 645 images | Petr25 Table 2 | Own |
| EfficientNet-B3 PBC (patch-pretrained), single view | 0.8325 ± 0.0171; TTA 0.8343 ± 0.0170 | 645 images | Petr25 Table 2 | Own |
| EfficientNet-B0 (Petrini 2022, ref [6]) | 0.8033 ± 0.0183; TTA 0.8153 ± 0.0178 | 645 images | Petr25 Table 2 | Own group, earlier paper |
| ResNet-50 FRC (downscaled to 576×448) | 0.8167 ± 0.0178 | 645 images | Petr25 §3.3.1 | Own |
| EfficientNet-B3 DC **two-view** (exam-level, CC+MLO) | Best test 0.8643 ± 0.0241; TTA **0.8658 ± 0.0239**; 3-run mean 0.8605 ± 0.0028 | not reported (exam count) | Petr25 Table 4 | Own |
| Same model, mean / max of per-view outputs | 0.8420 ± 0.0257 / 0.8426 ± 0.0257 (two-view vs mean: one-tailed DeLong p = 0.0280) | not reported | Petr25 Table 5, §3.4.2 | Own |
| End2end (Shen) re-run by Wei et al. on the official split | 0.75 | not reported | Petr25 §2.2 (secondary citation of Wei et al. [21]; primary not read) | Indep. |
| Wei et al. morphing, 4-model ensemble + TTA | 0.8313 (0.9427 on a random split) | not reported | Petr25 §2.2 (secondary) | Indep. (reported by Petr25) |

**(a2) Shen's own 85/15 patient-level split, image-level, fine-tuned** (test 376 images).

| Model | AUC | n | Source | Own / Indep. |
|---|---|---|---|---|
| End2end best single (ResNet50 + VGG top blocks) | 0.87; 4-flip TTA 0.88 | 376 images | Shen19 §3.1.4 | Own |
| End2end 4-model ensemble | 0.91 (sens 86.1%, spec 80.1%) | 376 images | Shen19 §3.1.4 | Own |
| End2end patch classifier, 5-class (S10 patches), **accuracy** | 0.89 (VGG16 0.84) | S10 test patches | Shen19 §3.1.3 | Own |

No CI is reported (Shen19).

**(a3) Shen's split, breast-level, no retraining** (Meta21 DDSM row; 188 exams: 89 malignant-only, 96 benign-only, 3 both; Meta21 Table 1). 95% CI from a 2,000-replicate bootstrap. End2end is in-distribution here; the NYU models (DMV-CNN, GMIC, GLAM) are evaluated **out of distribution**.

| Model | AUROC (95% CI) | AUPRC (95% CI) | Source | Own / Indep. |
|---|---|---|---|---|
| End2end ResNet50 (DDSM) | **0.904 (0.864–0.939)** | 0.891 (0.836–0.933) | Meta21 Table 2 | Indep. |
| End2end VGG16 (INbreast-fine-tuned) | 0.708 (0.632–0.782) | 0.697 (0.598–0.789) | Meta21 Table 2 | Indep. |
| DMV-CNN (single-view instance) | 0.532 (0.456–0.611) | 0.461 (0.373–0.569) | Meta21 Table 2 | Indep. |
| GMIC top-1 | 0.604 (0.522–0.684) | 0.541 (0.436–0.647) | Meta21 Table 2 | Indep. |
| GMIC top-5 ensemble | 0.610 (0.529–0.690) | 0.569 (0.470–0.670) | Meta21 Table 2 | Indep. |
| GLAM | 0.516 (0.432–0.596) | 0.501 (0.403–0.603) | Meta21 Table 2 | Indep. |
| Faster R-CNN | N/A (trained on full DDSM) | N/A | Meta21 Table 2 footnote | n/a |

**(a4) Gabb26 patient-disjoint CBIS-DDSM split, image-level, full fine-tune, 518×518** (val/test partition n = 714 images, 40% positive; Gabb26 Table 1). Mean ± SD over 3 seeds; patient-cluster bootstrap 95% CI (5,000 iterations). **The reported partition is also the one used to select checkpoints** (see §4).

| Model | AUC mean ± SD | Bootstrap 95% CI | Sens@95%Spec | Source | Own / Indep. |
|---|---|---|---|---|---|
| ResNet-50 (IN1k) | **0.867 ± 0.006** | 0.842–0.889 | 0.465 | Gabb26 Table 2 | Own |
| Mammo-CLIP B5 | 0.847 ± 0.007 | 0.817–0.868 | 0.413 | Gabb26 Table 2 | Indep. |
| Mammo-FM | 0.846 ± 0.006 | 0.815–0.865 | 0.414 | Gabb26 Table 2 | Indep. |
| DINOv2-B14 (lr 1e-5) | 0.813 ± 0.028 | 0.775–0.830 | 0.310 | Gabb26 Table 2 | Indep. |
| Rad-DINO | 0.703 ± 0.047 | 0.671–0.727 | 0.140 | Gabb26 Table 2 | Indep. |

Paired DeLong vs ResNet-50 (stacked seeds, n = 2,142, BH-FDR): Mammo-CLIP Δ −0.023, p_adj 0.047; Mammo-FM Δ −0.025, p_adj 0.031 (Gabb26 Table 3). Gabb26 calls these p-values "upper bounds".

**(a5) Oyek26 patient-level 70/15/15 split (seed 42), full images 384×384, image-level, full fine-tune** (test n = 417 images: 230 mass, 187 calc).

| Model | AUC | n | Source | Own / Indep. |
|---|---|---|---|---|
| Unified ensemble (ResNet50, DenseNet121, EfficientNet-B0, ConvNeXt-Tiny) | 0.783 | 417 | Oyek26 abstract, Table 6 | Own |
| Hybrid ensemble (α = 0.4) | 0.782 (vs unified ΔAUC −0.001, CI −0.021 to 0.020, n.s.) | 417 | Oyek26 §IV.C | Own |
| Lesion-specific ensemble | 0.756 | 417 | Oyek26 §IV.C | Own |
| Best single: EfficientNet-B0 (unified) | 0.760 (95% CI 0.710–0.806) | 417 | Oyek26 §IV.A text | Own |
| Mass-specific mean / calc-specific mean | 0.754 ± 0.018 (n = 230) / 0.711 ± 0.029 (n = 187) | subsets | Oyek26 §IV.B (digest) | Own |

**(a6) Sark24 CBIS-DDSM, mass only, two-view, from scratch** (509 train / 151 test patients with both views; whether this is the official split is not stated). No CI.

| Model | AUC | Source | Own / Indep. |
|---|---|---|---|
| MV-Swin-T (stage-2 fusion, 384²) | 71.37% | Sark24 Table 1 | Own |
| Single-view Swin-T (384²) | 60.26% | Sark24 Table 2 | Own |
| MV-Swin-T, mass + calc (1,062 / 253 images) | 66.43% | Sark24 Table 1 | Own |

### (b) CBIS-DDSM pathology, frozen backbone + trained head (Huang25 Supp. Table 15)

VersaMammo's own 7:1:2 patient-level split (CBIS-DDSM test 576 images; Huang25 Supp. Table 35). Image-level, 512×512 (MaMA 518). Backbones frozen, heads trained from scratch. Macro-AUC with 1,000-bootstrap 95% CI. All rows are **independent re-runs except VersaMammo's own row**.

| Model | CBIS-DDSM macro-AUC | CMMD (internal) | RSNA-Mammo (internal) | DMID (internal) |
|---|---|---|---|---|
| MAMA (ViT-B) | **83.88% (81.41–86.07)** | 76.12% (72.48–79.74) | 71.79% (68.46–74.94) | 78.46% (66.87–88.13) |
| Mammo-CLIP (Enb5) | 83.36% (80.87–85.61) | 73.50% (69.30–77.22) | 65.67% (62.35–69.21) | 83.22% (73.43–90.44) |
| Mammo-CLIP (Enb2) | 82.23% (79.78–84.73) | 73.40% (69.49–77.07) | 67.42% (63.74–70.50) | 81.87% (72.59–90.42) |
| VersaMammo (own) | 81.25% (78.69–83.76) | 76.04% (72.53–79.13) | **77.30% (74.18–80.25)** | **85.50% (76.99–93.15)** |
| LVM-Med (ViT-B) | 80.41% (77.66–83.05) | 69.64% | 64.42% | 81.35% |
| MedSAM (ViT-B) | 75.05% (72.33–77.86) | 68.36% | 63.35% | 83.63% |
| top-1 vs top-2 p | 0.354 | 0.172 | <0.001 | <0.001 |

Source: Huang25 Supp. Table 15. On RSNA, several frozen models have BACC 50.00%, meaning they collapse to one class (same table).

### (c) External transfer, no retraining on the target

**(c1) Meta21, breast-level, models used as released** (2,000-bootstrap 95% CI; Meta21 Table 2). n = studies (Meta21 Table 1). All rows are **independent re-runs**. CMMD, OPTIMAM and CSAW-CC were unseen by every model. NYU sets are in-distribution for DMV-CNN, GMIC and GLAM.

| Model | CMMD AUROC (n = 1,775) | OPTIMAM (n = 11,633) | CSAW-CC (n = 23,395) | INbreast (n = 31) | NYU Reader Study (n = 720) | NYU Test (n = 14,148) |
|---|---|---|---|---|---|---|
| End2end (DDSM) | 0.534 (0.512–0.557) | 0.592 (0.581–0.602) | 0.595 (0.568–0.620) | 0.676 (0.469–0.853) | 0.454 (0.377–0.536) | 0.475 (0.403–0.547) |
| End2end (INbreast) | 0.449 (0.428–0.473) | 0.711 (0.701–0.720) | 0.811 (0.789–0.831) | 0.977 (0.931–1.000)* | 0.586 (0.506–0.669) | 0.608 (0.523–0.691) |
| Faster R-CNN | 0.806 (0.789–0.823) | 0.730 (0.720–0.740) | 0.909 (0.896–0.922) | 0.969 (0.917–1.000) | 0.714 (0.643–0.784) | 0.749 (0.683–0.810) |
| DMV-CNN (single-view) | 0.740 (0.720–0.759) | 0.767 (0.758–0.776) | 0.872 (0.855–0.888) | 0.802 (0.648–0.934) | 0.779 (0.719–0.838)† | 0.824 (0.769–0.877)† |
| GMIC top-1 | **0.825 (0.809–0.841)** | **0.813 (0.804–0.820)** | **0.933 (0.921–0.944)** | 0.926 (0.806–1.000) | 0.857 (0.802–0.902)† | 0.901 (0.857–0.939)† |
| GMIC top-5 ensemble | 0.831 (0.815–0.846) | 0.832 (0.825–0.840) | 0.943 (0.931–0.954) | 0.980 (0.940–1.000) | 0.881 (0.836–0.920)† | 0.918 (0.883–0.948)† |
| GLAM | 0.785 (0.767–0.803) | 0.759 (0.750–0.768) | 0.904 (0.890–0.918) | 0.612 (0.425–0.789) | 0.853 (0.809–0.894)† | 0.887 (0.848–0.919)† |
| Radiologists (14 readers) | n/a | n/a | n/a | n/a | 0.705–0.860 (mean 0.778) | n/a |

\* in-distribution for that instance. † in-distribution for NYU-trained models. Bold = best
single-instance model on that external set. AUPRC for every cell is in Meta21 Table 2 (for example, CSAW-CC
GMIC top-1 0.422, top-5 0.495; NYU Reader GMIC top-5 0.401 vs reader mean 0.364). One CMMD study
(#D1-0951) was excluded for GMIC because its preprocessing failed (Meta21 Table 2 footnote).

**(c2) Gabb26: trained on CBIS-DDSM (fine-tuned), tested on unseen cohorts, image-level.** Mean ± SD over 3 seeds, patient-cluster bootstrap 95% CI. Not comparable with (c1): different training data, level and model instances.

| Model | CMMD (n = 1,032, 70% pos, biopsy) | DMID (n = 509, 23% pos, radiology report) | MIAS (n = 322, 16% pos, radiology report) | Source |
|---|---|---|---|---|
| ResNet-50 | 0.568 ± 0.020 (0.532–0.590) | 0.547 ± 0.029 (0.487–0.601) | 0.630 ± 0.019 (0.542–0.701) | Gabb26 Table 5a (Own) |
| Mammo-CLIP B5 | **0.612 ± 0.024 (0.579–0.642)** | **0.644 ± 0.059 (0.583–0.679)** | 0.669 ± 0.036 (0.586–0.736) | Gabb26 Table 5a (Indep.) |
| Mammo-FM | 0.561 ± 0.034 (0.527–0.591) | 0.612 ± 0.048 (0.559–0.664) | **0.681 ± 0.020 (0.605–0.755)** | Gabb26 Table 5a (Indep.) |
| DINOv2-B14 | 0.504 ± 0.019 (0.467–0.528) | 0.565 ± 0.092 (0.515–0.611) | 0.618 ± 0.071 (0.536–0.669) | Gabb26 Table 5a (Indep.) |

Per-seed Stouffer test (Gabb26 Table 5c, the primary inference): Mammo-CLIP beats ResNet-50 on CMMD
(p_adj 0.019) and DMID (p_adj 0.001); Mammo-FM beats it on DMID (p_adj 0.019). All MIAS comparisons
are n.s.

### (d) OOD foundation-model benchmark: frozen backbone + linear probe

**(d1) Nguy26 Table 3, mean OOD AUROC ± 95% CI half-width across external datasets.** Exam-level
cancer (head trained on RSNA-site2; tested on up to 11 external sets, including CBIS-DDSM with 752 cancer
/ 814 non-cancer exams, Nguy26 Table 1). 1024×768. All rows are **independent re-runs** (VersaMammo =
**stage-1 ViT backbone only**, not the released EfficientNet-B5 student). Cancer labels differ across
the OOD sets (Nguy26 §3.1), so the mean mixes label definitions.

| Model | Cancer (mean OOD) | BI-RADS (mean OOD, source VinDr) |
|---|---|---|
| MaMA | **0.718 ± 0.014** | 0.646 ± 0.017 |
| Mammo-FM | 0.714 ± 0.015 | **0.688 ± 0.016** |
| DINOv3 | 0.677 ± 0.015 | 0.635 ± 0.017 |
| MedSigLIP | 0.659 ± 0.015 | 0.604 ± 0.017 |
| Mammo-CLIP | 0.638 ± 0.015 | 0.628 ± 0.020 |
| DINOv3-EMBED | 0.626 ± 0.015 | 0.601 ± 0.017 |
| BioMedCLIP | 0.625 ± 0.016 | 0.609 ± 0.018 |
| DINOv2-EMBED | 0.620 ± 0.016 | 0.612 ± 0.018 |
| DINOv2 | 0.618 ± 0.016 | 0.614 ± 0.017 |
| GLAM | 0.610 ± 0.016 | 0.581 ± 0.018 |
| RayDINO | 0.597 ± 0.016 | 0.609 ± 0.017 |
| UniMedCLIP | 0.594 ± 0.017 | 0.612 ± 0.016 |
| VersaMammo (stage-1) | 0.581 ± 0.016 | 0.559 ± 0.018 |
| RAD-DINO | 0.565 ± 0.016 | 0.588 ± 0.018 |
| MAE-EMBED | 0.526 ± 0.016 | 0.523 ± 0.021 |

Per-dataset AUROCs (including CBIS-DDSM alone) and ID AUROCs are shown only in figures (Nguy26 Figs 2–3): **not reported** as numbers.

**(d2) Huang25 Supp. Table 16, external pathology, frozen backbone, head trained on the pretraining datasets.** Macro-AUC (95% CI).

| Model | CMMD | DMID | MIAS | CDD-CESM |
|---|---|---|---|---|
| VersaMammo (own) | **74.16% (73.89–74.43)** | 65.32% (62.21–68.01) | **85.00% (77.86–91.43)** | **74.22% (72.74–75.66)** |
| MAMA | 69.85% (69.56–70.13) | 53.22% (50.53–56.08) | 68.57% (60.00–76.43) | 61.15% (59.45–62.69) |
| Mammo-CLIP (Enb2) | 65.40% (65.08–65.68) | 56.32% (53.46–59.18) | 72.14% (63.64–80.00) | 55.65% (53.96–57.33) |
| Mammo-CLIP (Enb5) | 64.11% (63.78–64.40) | 44.85% (41.99–47.86) | 52.86% (42.65–62.86) | 46.47% (44.89–48.17) |
| LVM-Med (R50) | 52.74% | **66.32% (63.68–68.77)** | 56.43% | 38.53% |

### (e) VinDr-Mammo, BI-RADS proxy labels (NOT pathology)

VinDr has "no presence of BI-RADS 6" and no biopsy results (VinDr23 Usage Notes). **Every row below
uses a different label definition, split or regime, so the rows are not comparable with each other.**

| Model | Label definition | Regime / level | AUC | Source | Own / Indep. |
|---|---|---|---|---|---|
| MV-Swin-T | BI-RADS 1–3 neg vs 4–6 pos; 8,000 / 2,000 images | From scratch, 2-view | 96.08% | Sark24 Table 1 | Own |
| ConvNeXt-Base-22k PBC two-view | BI-RADS 1–2 vs 3–5 (~10% pos); official 4,000/1,000 exams | Fine-tune, 2-view | 0.8511 ± 0.0177 (HM SE) | Petr25 Table 8 | Own |
| ConvNeXt-Base-22k PBC single view | same | Fine-tune, IMG; 4,000 test images | 0.8510 ± 0.0163 | Petr25 §3.6.2 | Own |
| Mammo-FM | BI-RADS 1–2 vs 4–5 (3 excluded); official split | Full fine-tune | 0.93 (0.92–0.94) | Ghosh25 §3.2 | Own |
| Mammo-FM | same | Zero-shot, whole VinDr | 0.83 (0.80–0.84) | Ghosh25 §3.2 | Own |
| MedSigLIP / Mammo-FM-UPMC | same | Full fine-tune | 0.79 (0.78–0.81) / 0.69 (0.68–0.70) | Ghosh25 §3.2 | Indep. (run by Ghosh25) |
| Mammo-CLIP EN-B5 (UPMC+VinDr) | **finding presence** (mass; calcification), not malignancy | Fine-tune 100% | mass 0.88; calc 0.98 | Ghosh24 Table 1 | Own |

### (f) Private-data results: reference only (no public test set, no public weights)

| Model | Setting | AUC (CI) | Source | Own / Indep. |
|---|---|---|---|---|
| McKinney | UK screening, 39-mo follow-up, exam level, n = 25,856 | 0.889 (0.871–0.907) | McK20 Fig. 2a | Own |
| McKinney | US screening (enriched), 27-mo, n = 3,097 | 0.8107 (0.791–0.831); UK-only-trained 0.757 (0.732–0.780) | McK20 Fig. 2b | Own |
| McKinney | US reader study, 465 cases | 0.740 (0.696–0.794) vs mean reader 0.625 | McK20 Results | Own |
| Lotter | Reader-study index set (external MA site, 285 exams) | 0.945 (0.919–0.968) | Lot21 Ext. Data Table 1 | Own |
| Wu 2019 (DMV-CNN) on Lotter's reader set | same set | 0.841 (0.792–0.887) | Lot21 Ext. Data Table 1 | **Indep.** |
| DREAM winner / Yala 2019 on Lotter's set | same set | 0.895 (0.855–0.931) / 0.858 (0.812–0.900) | Lot21 Ext. Data Table 1 | Indep. |
| Lotter | Site D China (diagnostic DM) | 0.971 ± 0.005; size-resampled 0.956 ± 0.020 | Lot21 Table 1 | Own |
| Lotter | OMI-DB held-out | 0.954 ± 0.003 (text figure) vs 0.959 ± 0.003 (Table 1) | Lot21 | Own |
| DMV-CNN | NYU screening population, image+heatmap ensemble | 0.895; reader-study 0.876 vs readers 0.705–0.860 | dossier `literature_matrix.md` row 3 (Wu19 not filed) | Own |
| GMIC | NYU test, top-5 ResNet18 ensemble | 0.930 | dossier `literature_matrix.md` row 4 (GMIC21 not filed) | Own |
| Chen multi-view transformer | 949 private cases, 5-fold CV, exam level | DeiT-small 0.818 ± 0.039; DeiT-tiny 0.814 ± 0.026; CNN concat 0.784 ± 0.016 (p = 0.009 vs small) | Chen22 Table 2 | Own |

Also related: RSNA-Mammo cancer. Every paper used a different split; see §3, item 1.

---

## 3. Disagreements: same model, different numbers

1. **Mammo-CLIP-B5 on RSNA: 0.91 vs 70.94 vs 65.67.**
   - The paper's own fine-tune (100%): 0.91 (LP 0.79), random 0.7/0.2/0.1 split, 1520×912 (Ghosh24 Table 2).
   - MaMA's re-run with official weights and fine-tuning settings, 85/15 split: FT 70.94, LP 67.19 (Du25 Table 3).
   - VersaMammo: **frozen** backbone, 512×512, 7:1:2 split: 65.67% (62.35–69.21), BACC 50.00% (one-class collapse) (Huang25 Supp. Table 15).
   - Reasons: adaptation regime (FT vs frozen), resolution (1520×912 vs 512²), split and test prevalence. Level is not stated in Ghosh24. No two papers share a test set. **Unresolved.**
2. **GMIC: top-1 vs top-5 ensemble, and own vs meta-repo.**
   - Meta21's usage notes say Table 2 reports "the top 1 model only", but the table has both a "GMIC (single)" and a "top-5 ensemble" column (Meta21 Table 2; digest caveat).
   - The ensemble is higher on every set, for example CMMD 0.831 vs 0.825 and OPTIMAM 0.832 vs 0.813.
   - GMIC's own NYU-test number is 0.930 for the top-5 ensemble (dossier row 4). Meta21's re-run of the same ensemble on the NYU Test Set is 0.918 (0.883–0.948).
   - The 0.012 gap is inside the CI. Neither source reports what causes it (level or exact test definition).
   - Cite the top-1 number when the comparison is one model against one model.
3. **DMV-CNN: 0.895 (own) vs 0.824 / 0.779 (meta-repo) vs 0.841 (Lotter).**
   - Wu19's own number is the 4-view image+heatmap ensemble on the NYU screening population (dossier row 3).
   - Meta21 runs the **single-view** `nyu_model_single` instance, "because no set has all four views per exam" (Meta21 usage notes).
   - Lot21 runs Wu 2019 on its own reader set (Lot21 Ext. Data Table 1).
   - Different instance and different test set, so the numbers are not a contradiction in the model itself.
4. **End2end: 0.88/0.91 (own) vs 0.904 (meta-repo) vs 0.75 (official split).**
   - The own numbers are image-level on Shen's split (Shen19 §3.1.4).
   - Meta21 is breast-level on the same patients with a single ResNet50 instance (Meta21 Table 2).
   - The 0.75 is Wei et al.'s re-run on the official split, cited secondhand by Petr25 §2.2.
   - INbreast: own 0.95 single / 0.98 ensemble on a 107-image *validation* set (Shen19 §3.2.2), vs Meta21 0.977 (0.931–1.000) on 31 exams.
   - Reasons: split (custom vs official), level (image vs breast), and the INbreast numbers have very wide CIs.
5. **Mammo-CLIP / Mammo-FM vs ImageNet on CBIS-DDSM.**
   - Matched full fine-tune (Gabb26 Table 2): ResNet-50 0.867 > Mammo-CLIP 0.847 ≈ Mammo-FM 0.846.
   - Frozen (Huang25 Supp. Table 15): Mammo-CLIP-B5 83.36%. No ImageNet frozen row exists there; the VersaMammo ablation says ImageNet-only init loses ~31–34 AUC points on RSNA/PDS1 (Huang25 §2.3).
   - Reason: the regime. Under frozen features, mammography pretraining matters a lot. Under full fine-tuning on in-distribution film, the gap disappears or reverses.
   - Gabb26 also mis-cites Mammo-CLIP as reporting ~0.91 on CBIS-DDSM (see the header).
6. **VersaMammo: first in its own benchmark, near the bottom in Nguy26.**
   - Own: ranks first in 50/68 internal experiments, frozen (Huang25 abstract).
   - Nguy26: cancer OOD 0.581, below DINOv3 0.677 (Nguy26 Table 3).
   - Reason: Nguy26 evaluates the **stage-1 ViT** backbone, not the distilled EfficientNet-B5 that VersaMammo releases and evaluates (Nguy26 §2.2). Different resolution (1024×768 vs 512²) and head-training source as well.
7. **Mammo-FM vs MedSigLIP / DINOv3.** Own (Ghosh25): Mammo-FM beats every baseline, including DINOv3 (shown only in figures). Indep. (Nguy26): Mammo-FM 0.714 vs DINOv3 0.677 on cancer OOD. Same direction, smaller margin. Indep. (Gabb26, fine-tuned on CBIS): Mammo-FM does not beat ResNet-50 in-distribution and ties it on CMMD.
8. **VinDr "cancer" AUC from 0.85 to 0.96.** These are three different BI-RADS groupings (1–3 vs 4–6; 1–2 vs 3–5; 1–2 vs 4–5 with 3 excluded), plus a fourth in Nguy26 (1–2 neg, 5 pos; Nguy26 §3.1). Petr25 discussion: a different grouping "yields a different class balance". Not a model disagreement.
9. **Lotter OMI-DB 0.954 vs 0.959.** The two figures appear in the same preprint (Lot21 text-figure table vs Table 1). Internal inconsistency; the version of record was not read.

---

## 4. Known caveats per source

- **Shen19:** Custom 85/15 split, not the official one. Image-level, each view independent. No CI. INbreast labels are BI-RADS proxies (1–2 vs 4–6, BI-RADS 3 excluded), scored on a validation set, not a separate test set (Shen19 discussion). Downsized to 1152×896.
- **Meta21:** Breast-level (views averaged). CIs on DDSM (188 exams) and INbreast (31 exams) are "very wide". DMV-CNN is run as the single-view instance. Top-1 vs top-5 GMIC wording is inconsistent. CSAW-CC records recall, not benign biopsy. DDSM and CSAW-CC are enriched, so absolute numbers do not carry over to screening populations. The OPTIMAM row was garbled in Docling extraction; the numbers here are from `pdftotext` of Meta21 Table 2. The resampling unit of the bootstrap is not stated.
- **Wu19 / GMIC21:** Not filed. Own numbers come only from the dossier and were not re-checked against the PDFs. They are private NYU data.
- **McK20:** Private data, no code, ~95–99% Hologic devices, architecture only in the supplement (not read). Follow-up windows (39/27 months) differ from the 12-month benchmarks.
- **Lot21:** Preprint read, not the version of record. The reader set is enriched. Site D is diagnostic (64% of tumours > 2 cm). There is the OMI-DB 0.954/0.959 inconsistency.
- **Chen22:** 949 private single-vendor cases, 5-fold CV only, no external test. The headline p = 0.009 is DeiT-small; DeiT-tiny is p = 0.031. CC-only accuracy is 69.3 in the text vs 69.6 in Table 2.
- **Sark24:** Mass-only CBIS-DDSM, split construction not stated, from scratch, no CI. The VinDr label is BI-RADS 1–3 vs 4–6. The single-view Swin-T VinDr AUC (95.88) equals the MV-Swin-T 224² AUC in Table 1 (digest note).
- **Petr25:** Most comparisons use **Hanley–McNeil SE with an assumed r = 0.5**, not paired DeLong. The DeLong tests that are used are **one-tailed**. "Best Test" is the best-of-3 run selected on validation. The two-view gain over prior work is n.s. (p = 0.1366). The VinDr target is BI-RADS 1–2 vs 3–5. It is a preprint.
- **Ghosh24:** No CI and no significance tests. Pretraining corpus is private (UPMC, BI-RADS 0–2). RSNA uses a random 0.7/0.2/0.1 split with 486 cancers. Never evaluated on CBIS-DDSM.
- **Du25:** RSNA uses an 85/15 split (patient-level not stated). Full fine-tuning overfits under 48:1 imbalance and can trail the linear probe (Du25 discussion). Pretrained on EMBED, so EMBED is not OOD for MaMA.
- **Ghosh25:** Preprint. The VinDr cancer label is a BI-RADS proxy. The RSNA fine-tune AUROC and all DINOv3 numbers are shown only in figures (not reported in text). EMBED is in pretraining. Weights are non-commercial only.
- **Huang25:** **All baselines are frozen** with heads trained from scratch, so none are fine-tuned to their best (Huang25 discussion). It uses its own 7:1:2 splits, not the official CBIS-DDSM split. EMBED, RSNA and VinDr train splits are in pretraining. The CBIS-DDSM top-two difference is n.s. (p = 0.354). Preprint.
- **Nguy26:** A linear probe "measures representation quality, not best achievable performance". Cancer labels are heterogeneous across OOD sets (ρ = 0.61, noisy). EMBED, VinDr and RSNA are in some models' pretraining (contamination). VersaMammo is evaluated as the stage-1 backbone only. Per-dataset numbers are in figures only.
- **Gabb26:** The **best-validation-AUC checkpoint is selected on the same partition that is reported** (Gabb26 §3.4; digest reader caveat), so every in-distribution AUC is optimistic. Stacked-seed DeLong inflates n (2,142). Rad-DINO and DINOv2 were run without layer-wise LR decay, and DINOv2 is LR-sensitive. DMID and MIAS labels come from radiology reports. Image-level. "Released under MIT" in the highlights vs "will be released ... upon publication" in Data Availability. It mis-cites Mammo-CLIP's 0.91 as a CBIS result.
- **Oyek26:** Internal inconsistencies:
  - Fig. 3 legend AUCs (0.749/0.769/0.746/0.748) disagree with Table 3 (0.739/0.760/0.748/0.747).
  - Table 5 compares lesion-subset AUCs against the unified model's all-lesion AUC.
  - The FP reduction is reported as 11.9% (at 90% sensitivity) and 9.7% (Youden point) at different operating points.

  Lesion-type routing uses ground-truth annotations (oracle). Full images, not crops. Single dataset, n = 417 test images.
- **Lee17 (CBIS-DDSM):** The official split is made **separately for mass and calcification**, stratified by BI-RADS. A "case" is an abnormality, and "some patients have both mass and calc, so the mass and calc sets overlap" (Lee17 digest). So merging the mass and calc lists can put one patient in both train and test. No source quantifies this. Pathology has **three values** (Malignant, Benign, Benign without call-back). None of the result papers read here states how it maps the third value to binary. BI-RADS assessments were likely updated after workup. Images are digitised film.
- **VinDr23 (VinDr-Mammo):** Labels are radiologist consensus with **no pathology**, and "should not be used to evaluate diagnostic CAD directly". BI-RADS 4+5 together make up < 5%. BI-RADS 2 findings are not boxed.

---

## 5. Bottom line for a practitioner (benign vs malignant on mammography)

### (i) Best in-distribution after fine-tuning

1. **A well-tuned ImageNet CNN at high resolution: EfficientNet-B3, two-view where CC+MLO pairs exist** (Petr25). It holds the strongest **official-split** CBIS-DDSM numbers: single view 0.8343–0.8358 (TTA), two-view 0.8658 ± 0.0239 (Petr25 Tables 2, 4). Two-view beats per-view averaging (one-tailed DeLong p = 0.028).
2. **ResNet-50** is the runner-up. Under matched full fine-tuning it beats Mammo-CLIP-B5 and Mammo-FM (0.867 vs 0.847/0.846; Gabb26 Table 2).
3. **MaMA or Mammo-CLIP-B5 init** if you plan to freeze or partially freeze. They are tied at the top of the frozen CBIS-DDSM table (83.88 vs 83.36, p = 0.354; Huang25 Supp. Table 15).

- **Evidence strength: weak to moderate.**
  - Petr25 is a preprint with Hanley–McNeil SEs, a single dataset and no independent re-run.
  - The Gabb26 ranking is a single study whose checkpoint was chosen on the reported partition.
  - No paper fine-tunes an FM on the **official** split and runs a paired DeLong test against EfficientNet-B3.
- **Unknown:** whether a fully fine-tuned MaMA or Mammo-FM at native resolution beats EfficientNet-B3 on the official split; ROI-crop benign-vs-malignant AUC on a public patient-level split from a strong venue (none found); how much the mass/calc patient overlap inflates merged-subset results.

### (ii) Best robustness to new scanners and sites

1. **GMIC (top-5 ensemble, or top-1 for a single model)** for breast-level malignancy on FFDM, used without retraining. It is best of 5 released models on all three unseen external sets: CMMD 0.825/0.831, OPTIMAM 0.813/0.832, CSAW-CC 0.933/0.943 (Meta21 Table 2, independent, bootstrap CIs, n = 1,775 to 23,395 studies).
2. **MaMA or Mammo-FM as a backbone.** They lead mean OOD cancer AUROC under a frozen linear probe: 0.718 ± 0.014 and 0.714 ± 0.015 vs DINOv3 0.677 (Nguy26 Table 3, independent).
3. **Mammo-CLIP-B5** when fine-tuning on film and transferring. It is the only FM with a significant transfer gain over ResNet-50 on CMMD and DMID (Gabb26 Table 5c). Every model still loses 0.165–0.320 AUC.

- **Evidence strength: moderate for GMIC** (independent, large external sets, but one benchmark and FFDM only). GMIC fails on digitised film: 0.604 on CBIS-DDSM (Meta21 Table 2). **Moderate-weak for the FMs** (one preprint benchmark, linear probe only, heterogeneous cancer labels, pretraining contamination).
- **Unknown:** no study puts GMIC and the 2024–26 FMs on the same external test set. Nobody has measured fine-tuned-FM OOD robustness on pathology-labelled external data with CIs from a strong venue.

### (iii) Best reproducible starting point (public weights + independent validation)

1. **GMIC.**
   - Public weights for 5 instances, Dockerised in Meta21.
   - Independently scored on 7 datasets with CIs.
   - Peer-reviewed (MedIA 2021).
   - License not stated in the sources.
2. **End2end (Shen).**
   - Public weights, and the test patient IDs are published (Meta21 Supp. Table S1).
   - An independent reproduction (0.904, 0.864–0.939) agrees with the paper.
   - It is the project's source of truth, but it transfers poorly (CMMD 0.534).
3. **Mammo-CLIP-B5** as a fine-tuning backbone.
   - Public weights.
   - Re-run independently by Du25, Huang25, Nguy26 and Gabb26.
   - Peer-reviewed (MICCAI 2024).
   - Its own RSNA number did not replicate (0.91 vs 70.94).
   - MaMA is the alternative: also peer-reviewed and independently re-run, with better OOD numbers.

- **Evidence strength: strong for GMIC and End2end reproducibility** (exact weights re-run by a second group). **Moderate for Mammo-CLIP/MaMA** (several independent re-runs, but on non-shared splits that disagree).
- Petrini's released two-view models have **no independent validation** yet. Mammo-FM is non-commercial and a preprint.

**Unknown overall:**
- Every cross-paper ranking here crosses at least one of split, level, label definition or regime.
- The only true head-to-heads are inside Meta21, Huang25 (frozen), Nguy26 (frozen) and Gabb26 (one split).
- A decisive comparison would score GMIC, EfficientNet-B3 two-view, Mammo-CLIP-B5, MaMA and Mammo-FM on the official CBIS-DDSM split and on CMMD, with paired DeLong and patient-level bootstrap. No paper does this yet.
