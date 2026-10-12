# Synthesis — round 2, frequency-domain and transformer global information

Read with `source_of_truth.md` and `literature_matrix.md` in this folder. This file is for designers
who will not open the papers. It builds on `../gapfill-local-global/` (local vs global context,
texture/shape bias, effective receptive field, human gist), on `../synthesis.md` (sim-to-real) and on
the round-1 lits. It does not repeat them. The generalization/overfitting scope belongs to
`../gapfill-generalization-overfit/` and is not covered here.

## Scope (Step 1)

- **Under survey:** two families of cheap ways to give a local model global information:
  - (i) frequency-domain operators that reach the whole feature map in one layer (Fourier token
    mixers, fast Fourier convolution, wavelet convolutions), and frequency as a robustness and
    sim-to-real lever;
  - (ii) attention-based global context (ViT, hybrid CNN–transformers, mammography transformers).
- **Baseline it bears on:** round-1 arm A, a centre-pixel patch CNN.
  - Crop 256×256 px at about 0.085 mm/px, so about 22 mm across.
  - It beat GMIC on M-SYNTH map metrics.
  - It covers less than half of a 9 mm-radius lesion (unseen U1 median area ratio 0.45).
  - It is trained only on M-SYNTH and tested on CBIS-DDSM, CMMD and CDD-CESM.
- **Decisive result in this area:** a global operator added to a **fixed** local model, with
  everything else held equal (FLOPs, parameters, pretraining, augmentation, data). It must be scored
  on **localization**, stratified by lesion size, both in silico and on real images, with a paired
  test.

## Convergence streams

**A. A global frequency branch helps most when the target is large relative to the local receptive
field. A purely global operator is worse than a local one. The local path has to stay.**
- FFC (NeurIPS 2020) splits channels between a local conv branch and a global FFT branch by a ratio
  α. On ImageNet with ResNet-50:
  - α = 0 (vanilla) 76.3; α = 0.25 77.6; α = 0.5 77.8;
  - **α = 1 (all global) 75.2, below vanilla.**
- FFC on COCO keypoints, a localization task:
  - +1.4 AP at 256×192 and +1.7 AP at 384×288 for ResNet-50;
  - smaller gains for deeper ResNets, whose receptive fields are already "saturated".
- LaMa (WACV 2022) changed only the convolution type in one inpainting generator:
  - on **wide** holes, FID was Fourier 2.21, dilated 2.30, regular 3.51 (+59%);
  - on **narrow** holes, regular conv was slightly better (0.60 vs 0.63).
  - So the global branch pays off only when the region to be explained is wide compared with the
    local field, and **dilated convolution gets most of the same benefit**.
- RepLKNet (CVPR 2022): enlarging the kernel from 3×3 to 9×9 raised Cityscapes mIoU by 3.99 but
  ImageNet by only 1.33.
  - "large convolutions boost downstream tasks much more than ImageNet classification".
  - Large kernels enlarge the effective receptive field (ERF); adding depth does not (consistent with
    Luo 2016, held `9003cee20032`).
- WTConv (ECCV 2024): a wavelet-domain conv gives a very large receptive field with log-growing
  parameters.
  - It yields small dense-prediction gains at equal FLOPs: ADE20K +0.3–0.6 mIoU, COCO +0.6–0.7 AP.
- GFNet (NeurIPS 2021) and AFNO (ICLR 2022): FFT-based global filters and Fourier neural operators
  match or beat self-attention on ImageNet and segmentation at lower cost. They scale to large token
  counts, which attention cannot.
- FNOSeg3D (ISBI 2023, BraTS): the Fourier operator was **not** more accurate at native resolution
  (WT Dice 87.8 vs V-Net 88.8). It was far more robust when tested at a resolution it was not
  trained at (86.4 vs 70.6).
- **Inference for arm A (not a finding of any paper).**
  - The 9 mm under-coverage looks like LaMa's "wide hole": the lesion interior is wider than the
    local ERF.
  - The literature predicts that a global or large-field branch helps the **>10 mm stratum** and
    does little for small lesions.
  - It also predicts that a dilated or large-kernel control may do almost as well. That control must
    be in the design.

**B. Networks prefer low frequencies when learning, but CNN decisions still lean on fragile high
frequencies. Low-frequency amplitude is the "style" channel that sim-to-real methods swap.**
- Spectral bias (Rahaman, ICML 2019): networks learn low-frequency functions first.
- Yet ImageNet/CIFAR CNNs classify correctly from high-frequency components alone and misclassify
  the low-frequency reconstruction (Wang H., CVPR 2020).
- Makino 2022 (held `01421c7a589f`) shows the mammography version: DNNs use high-frequency detail for
  soft-tissue lesions that radiologists ignore.
- High-frequency reliance is a robustness cost:
  - Gaussian-noise and adversarial training move models toward low frequencies. They improve noise
    and blur robustness but **hurt contrast and fog** robustness (Yin, NeurIPS 2019).
  - Dropping high-frequency wavelet bands at down-sampling improves noise robustness (WaveCNet,
    CVPR 2020).
  - CNNs latch onto the amplitude spectrum; phase carries structure (APR, ICCV 2021).
- Sim-to-real and cross-domain methods treat **low-frequency amplitude as domain style and phase as
  content**:
  - FDA (CVPR 2020) swaps the low-frequency amplitude of synthetic GTA5 images with that of unlabelled
    real Cityscapes images. It needs no extra network and beat CyCADA by 4.54 mIoU.
  - FACT (CVPR 2021): amplitude mixing alone took PACS from 79.94 to 83.44.
  - FedDG (CVPR 2021) exchanges low-frequency amplitude across hospitals for fundus and prostate
    segmentation: +2.02 and +1.82 Dice on unseen sites.
- Link to this project:
  - M-SYNTH and real images differ most in high-frequency texture (project premise).
  - They also differ in the processing transfer curve, which is a low-frequency, contrast-like
    change (round-2 plan Phase 1a).
  - Yin's trade-off warns that pushing the map toward low frequencies alone may make it **more**
    sensitive to exactly that contrast-type shift. Frequency augmentation should be diverse, not
    one-sided.

**C. Transformers' advantage does not clearly come from long-range attention. Their low-pass, shape
and robustness properties can be had without attention, and attention needs data to learn locality.**
- Self-attention is a low-pass filter:
  - "MSAs are low-pass filters, but Convs are high-pass filters" (Park & Kim, ICLR 2022);
  - a formal proof, with deep ViTs collapsing toward the DC component (Wang P., ICLR 2022).
- Park & Kim attribute MSA gains to "data specificity, not long-range dependency": local 3×3 MSAs
  beat global MSA.
- ViTs need large data:
  - ViT (ICLR 2021): "large scale training trumps inductive bias" only at 14M–300M images.
  - Raghu (NeurIPS 2021): ViT trained on ImageNet alone "does not learn to attend locally in earlier
    layers", and "incorporating local information at lower layers remains vital".
- Shape and robustness without attention:
  - ViTs are less texture-biased and occlusion-robust (Naseer, NeurIPS 2021; Oh 2024, held, for chest
    X-ray and skin).
  - Large-kernel CNNs have a **higher shape bias than Swin** (RepLKNet).
  - Wavelet convolutions raise the shape-decision fraction by 8–12 points (WTConv).
  - A modernized pure CNN beats Swin on COCO and ADE20K (ConvNeXt).
- Medical segmentation under controlled comparison:
  - Transformer and hybrid segmenters fail to beat a well-configured CNN U-Net on any of six 3D
    datasets (nnU-Net Revisited, MICCAI 2024; e.g. AMOS 88.64 vs SwinUNETR 83.81).
  - TransUNet's own ablation: the R50-ViT hybrid without U-Net skips (71.29 DSC) is **below** a pure
    CNN U-Net (74.68). The full model (77.48) needs the CNN's high-resolution features.
  - Matsoukas (ICCV-W 2021): from scratch the CNN is better on CBIS-DDSM mass presence (0.917 vs
    0.908); with ImageNet weights they are equal.
- **Takeaway.** If a transformer helps an M-SYNTH-trained local map, the likely reasons are its
  low-pass/shape bias and its pretraining, not access to distant pixels. The cheaper probes (large
  kernel, FFC, wavelet conv, low-pass augmentation) test the same mechanisms with fewer confounds.

**D. In mammography, transformer detectors look more robust to domain shift, but the evidence is
confounded.**
- Garrucho 2022 (held `4e7b28dfda24`, Artif Intell Med):
  - Eight COCO-pretrained detectors were trained on OPTIMAM Hologic and tested on five unseen
    domains.
  - DETR and Deformable DETR were "the most robust": average FROC AUC 0.76–0.79 vs Faster R-CNN 0.54
    (Friedman p = 5.4e−6).
  - Swapping the ResNet-50 backbone for Swin-B raised Deformable DETR from 0.79 to 0.85. But Swin-B
    has 88M parameters vs 25.6M for ResNet-50 (about 3.4×), and **intensity-scale standardization alone gave 0.86**.
- TransReg (preprint): in a single-view Faster R-CNN, swapping only the backbone (ResNet-50 → Swin-T)
  raised recall at 0.5 FPPI from 0.743 to 0.780 on DDSM and from 0.747 to 0.781 on VinDr. No CI or
  test.
- Swin-SFTNet (ISBI 2023): whole-breast segmentation of small masses with a Swin U-Net beats a CNN
  baseline, but absolute Dice is about 24% on CBIS and the INbreast test set is 17 images.
- No paper measures a **map** (pixel-level localization) from a transformer against a CNN under one
  recipe, and none does so for a model trained on synthetic mammograms.

## Disclosed contradictions

- **Are transformers better for medical images?**
  - No: in-domain segmentation (Isensee 2024) and classification from scratch (Matsoukas 2021).
  - Yes: out-of-domain mammography detection (Garrucho 2022) and occlusion/shift robustness in
    natural images (Naseer 2021).
  - *Moderators:* in-domain accuracy vs out-of-domain robustness; pretraining scale (COCO,
    ImageNet-22k); the detection head (DETR's set prediction vs anchors) is changed together with the
    backbone.
  - For this project the relevant target is out-of-domain (M-SYNTH → real), where the evidence leans
    toward transformers. But it is also the most confounded evidence (Garrucho's intensity
    standardization matched the Swin gain).
- **Is low-frequency amplitude style or signal?**
  - FDA, FACT and FedDG treat it as domain style that can be swapped without changing labels.
  - In mammograms, the background spectrum is a power law (~1/f³). The human detection threshold for
    a mass **rises with its size** because anatomical noise is concentrated at low frequencies
    (Burgess 2001, abstract).
  - A 9 mm-radius mass is itself a low-frequency object.
  - *Moderator:* the size of the swapped window (β) relative to lesion scale.
  - Inference (not tested by any paper): FDA's mask keeps |k| ≤ βH frequency indices. On a 256-px
    crop at 0.085 mm/px (21.8 mm across), FDA's β range 0.01–0.15 swaps frequencies up to about
    0.12–1.8 cycles/mm, i.e. every wavelength longer than about 8.5 mm down to 0.6 mm. Even the
    smallest β FDA used covers the dominant scale of a 5–18 mm mass. The amplitude swap could
    therefore change lesion contrast, which would break the label. **Measure lesion contrast before and after the swap, or
    restrict β, before relying on FDA for masses.**
- **Does the global branch help small lesions?** FFC's largest keypoint gains came at the larger input
  size, and LaMa's only on wide holes. Narrow holes were slightly *worse* with Fourier convs.
  - *Moderator:* object extent relative to the local receptive field.
  - For masses ≤7.5 mm, expect no gain or a small loss. This is a prediction to pre-register, not a
    finding.
- **Low-pass bias: good or bad for M-SYNTH → real?**
  - Good: radiologists are invariant to low-pass filtering for soft-tissue lesions (Makino), and
    ViTs/low-pass models are more robust to high-frequency noise (Park & Kim, WaveCNet).
  - Bad: low-frequency reliance trades away contrast and fog robustness (Yin), and real processing
    curves change contrast.
  - Unresolved for mammography. A cheap inference-only test exists (source_of_truth.md §Protocol 4).

## What this means for the round-2 designs (pre-emptive, not a finding)

1. **A crop-trained global operator is only "global" within the crop.**
   - Arm A is trained on 256-px (22 mm) crops. An FFC/GFNet branch trained on those crops sees the
     whole crop, not the whole breast.
   - Whole-image fully convolutional inference changes the FFT support from train to test.
   - LaMa, GFNet and FNOSeg3D report that Fourier operators transfer across resolution. None tested a
     crop-to-whole-image change with zero-padded breast borders, so this is a design risk.
   - The cleaner first test is a **larger-crop, same-target** variant, so that the global branch's
     support covers 1–2 lesion diameters (Kooi used 5 cm). Test fully-convolutional whole-image
     inference only after that.
2. **Zero-training frequency diagnostics come first. They fit Phase 1a (harmonization at test time).**
   - (a) A Yin-style Fourier sensitivity map of the A1 map on M-SYNTH vs real.
   - (b) Makino-style low-pass (already in the sibling protocol).
   - (c) Test-time amplitude alignment: replace each real image's low-frequency amplitude with an
     M-SYNTH reference amplitude (the FDA operation run in the reverse direction). This sits next to
     the H2 histogram matching already planned.
   - None of these needs a GPU job. All of them respect the round-2 compute hold.
3. **If training is approved, one change at a time, ranked by cost and confound:**
   - (i) FDA / amplitude-mix augmentation from the unlabelled P-pools. This is a data change, with
     the architecture fixed.
   - (ii) A global branch in the last stage(s) of the arm-A trunk:
     - FFC at α ∈ {0.25, 0.5}, or WTConv;
     - with a **dilated / large-kernel control at matched FLOPs and parameters**, because LaMa found
       dilated nearly as good.
   - (iii) A transformer block (AlterNet-style MSA at the end of a stage, or a Swin backbone). This
     is the most confounded (pretraining, parameters, data hunger) and goes last.
4. **Every architectural comparison follows nnU-Net Revisited R1.**
   - Same pretraining (the arm-A trunk is NYU/GMIC-initialized; a transformer cannot share that
     initialization, which is itself a confound to report).
   - Same augmentation and same compute budget.
   - Several seeds, so the gain can be compared with seed-to-seed variation.

## Protocol flags

- **FFC, GFNet, AFNO, WTConv, RepLKNet, ConvNeXt:** natural-image benchmarks (ImageNet, COCO, ADE20K,
  Cityscapes). Single runs, no CIs. WTConv's dense gains (0.3–0.7 points) are within what seed
  variation could produce; no variance is reported.
- **LaMa:** inpainting FID/LPIPS, a generative metric, not localization. The receptive-field
  argument transfers; the numbers do not.
- **FDA, FACT, APR:** natural-image sim-to-real or DG. **No mammography or X-ray evaluation of
  Fourier amplitude swapping was found.**
- **FedDG:** multi-site real-to-real shift in fundus and prostate MRI, and federated. Not
  sim-to-real.
- **nnU-Net Revisited:** 3D CT/MRI segmentation, 5-fold CV means; no paired significance test is
  reported. Its rules (R1–R4) transfer; its numbers do not.
- **Garrucho 2022:**
  - TPR CIs exceed 1.0 in places, so the CI method is likely a normal approximation (not stated).
  - The Swin swap changes parameter count.
  - All detectors are COCO-pretrained.
  - INbreast is one of the test domains. **INbreast data never goes into git** (project rule), and
    INbreast is not a test set for this project.
- **TransReg, Swin-SFTNet, Matsoukas:** preprint or workshop. Random image-level or unstated splits;
  tiny test sets (Swin-SFTNet INbreast n = 17); no tests.
- **Burgess 2001:** abstract only. Use only the numbers quoted in the matrix.

## Gap map

| Searched for | Found? | Matters? |
|---|---|---|
| FFC / GFNet / AFNO / wavelet global operator in **mammography** mass detection or segmentation at a reputable venue | **No.** Only low-tier or unrelated hits (OpenAlex "fast Fourier convolution mammogram"; "wavelet transformer mammography mass segmentation") | **Yes.** A controlled FFC-vs-dilated test on arm A would be new evidence; there is no effect size to power against |
| Fourier amplitude swap / mix (FDA, FACT-style) for **X-ray or mammography**, especially synthetic → real | **No** (Europe PMC, OpenAlex, arXiv; the only near-hit is a 2026 density benchmark where histogram matching beat a DFT-based method, abstract only) | **Yes.** It is the cheapest sim-to-real lever, and the label-safety concern for low-frequency masses (Burgess) is untested |
| Pixel-level localization map from a transformer vs a CNN under one recipe in mammography | No (Garrucho and TransReg are box detection; Swin-SFTNet is small-mass segmentation with a tiny test set) | Moderate to high |
| Lesion-size-stratified effect of a global (Fourier or attention) branch on localization | No. LaMa's wide-vs-narrow masks are the only analogue (inpainting) | **Yes.** It is exactly the 9 mm question |
| Frequency analysis of **in-silico (VICTRE / M-SYNTH) vs real** mammograms as it bears on a trained network | No paper found in this scope. Burgess-type power-law exponents for real mammograms exist; whether VICTRE phantoms match them was not searched here | Moderate. Belongs partly to the sim-to-real lit (`../`) |
| ViT/CNN frequency or shape analysis on mammography | Only Makino (CNNs, classification) and Oh 2024 (chest/skin) | Moderate |
| A source-of-truth paper that adds a global operator to a fixed local model and measures localization with a paired test | **No** | See source_of_truth.md: no source of truth is designated |

## Search record (reproducibility)

- **Library (`sypy find`):** fourier; frequency; spectral; wavelet; transformer; vision transformer;
  swin; TransUNet; attention; domain generalization; domain adaptation; amplitude; low-pass;
  high-frequency; global filter; FNet; receptive field; segmentation; MV-Swin; Chen 2022; multi-view
  transformer; high resolution; Makino; Kooi.
  - Before this survey the library held none of the frequency papers.
  - Held and re-used: Garrucho `4e7b28dfda24`, Oh `2e8087ee29a5`, Makino `01421c7a589f`, Luo
    `9003cee20032`, Chen 2022 `3202d20b4e49`, MV-Swin-T `df446215dc38`.
- **Internet (paper-search MCP only):**
  - `search_papers`:
    - arxiv+semantic: "fast Fourier convolution global receptive field".
    - arxiv+pubmed+openalex+europepmc: "Fourier mammography mass detection segmentation" (no relevant
      hit).
    - arxiv+pubmed+openalex: "frequency domain augmentation domain generalization medical image
      segmentation amplitude spectrum"; "transformer mammography mass detection localization";
      "synthetic to real X-ray frequency domain style transfer amplitude phase" (no relevant hit).
    - arxiv+pubmed+openalex+semantic: "Fourier domain adaptation mammography vendor" (no
      mammography Fourier DG hit).
  - `search_openalex`:
    - "Fourier convolution global receptive field medical image segmentation";
    - "transformer breast mass segmentation mammograms Swin";
    - "human observer detection experiments with mammograms and power-law noise";
    - "fast Fourier convolution mammogram" and "wavelet transformer mammography mass segmentation"
      (both no relevant hit).
  - `search_europepmc`: (Fourier OR "frequency domain" OR amplitude spectrum) AND (mammogram OR
    mammography) AND (generalization OR domain shift OR augmentation). No relevant hit.
  - `search_arxiv`:
    - "detection transformer mammography lesion detection" (no relevant hit);
    - field-tagged Boolean (abs:mammogram AND abs:DETR; abs:mammograms AND abs:transformer AND
      abs:detection AND abs:masses) → 0 results (not evidence of absence);
    - ti:"frequency shortcut" → 0.
  - `search_pubmed`: transformer AND mammography AND detection AND convolutional comparison → 0.
  - `search_semantic`: three queries returned 0 (rate-limited or empty; as in the sibling surveys,
    not evidence of absence).
- **Existence check:** deterministic, by arXiv id (export.arxiv.org) and OpenAlex title search with a
  title-similarity gate ≥ 0.70, plus Crossref for the Burgess DOI. All kept papers resolved at
  similarity ≥ 0.99. The frequency-shortcut paper failed (wrong id, title not found) and was dropped.
- **Fetch:**
  - `download_arxiv` for 28 papers; `download_semantic` for FFC (NeurIPS proceedings PDF).
  - `download_with_fallback` (Sci-Hub disabled) for Burgess failed: no Unpaywall OA URL, because no
    Unpaywall e-mail is configured in the server.
  - PDFs were staged to `~/Downloads` as `r2ft_*.pdf.part` and renamed after a `pdfinfo` check. The
    running copy-mode watcher filed all 29; library ids are in the matrix.
- **Inclusion:** canonical top-venue papers on Fourier/wavelet global operators, spectral bias,
  frequency robustness and Fourier DA/DG; ViT/CNN mechanism analyses; controlled medical CNN vs
  transformer comparisons; mammography detection/segmentation papers with a CNN-vs-transformer
  comparison under one recipe.
- **Exclusion:** MDPI, IEEE Access, low-tier application papers and papers with implausible
  numbers; medical frequency-DG papers on non-X-ray modalities seen only in abstract; anything held
  or covered by the sibling survey (listed in matrix §0).
