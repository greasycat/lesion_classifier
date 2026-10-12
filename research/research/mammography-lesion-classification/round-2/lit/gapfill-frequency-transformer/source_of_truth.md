# Source of truth — round 2, frequency-domain and transformer global information

Read with `literature_matrix.md` and `synthesis.md` in this folder. These stay in force and nothing
here replaces them:
- the round-1 anchors (`../../../round-1/lit/source_of_truth.md`);
- the round-2 sim-to-real anchors (`../source_of_truth.md`);
- the local-vs-global anchors (`../gapfill-local-global/source_of_truth.md`): Kooi 2017 as method
  anchor, Brennan 2018, Gandomkar 2021.

## Decision

**No paper qualifies as a source of truth for the model-side question.** The question is whether a
frequency-domain or attention-based global operator, added to a fixed local mass map, improves
**localization** on real mammograms when the model is trained on M-SYNTH.
- No mammography paper tests a Fourier or wavelet global operator.
- The mammography transformer evidence is box detection or classification, and it changes the
  backbone together with parameter count, pretraining or detector head.
- None of it measures a map, stratifies by lesion size, or trains on synthetic images.

Promoting the nearest paper would import a natural-image or detection metric into a map question.

Four papers are designated as **anchors** for specific parts of a design:

| Role | Paper | Why |
|---|---|---|
| Model side: global operator added to a local mass map, pixel-level localization, sim-to-real | **None qualifies** | See above |
| **Protocol anchor** for any architecture comparison | Isensee et al. 2024, *nnU-Net Revisited*, MICCAI 2024 (LNCS, doi 10.1007/978-3-031-72114-4_47; arXiv 2404.09556; library `a8c324742f6e`) | Full text read. Under controlled conditions, transformer and Mamba gains over a well-configured CNN U-Net vanish. Its validation rules R1–R4 are the field's current standard for "does the new block help" |
| **Method anchor**, frequency global branch | Chi, Jiang & Mu 2020, *Fast Fourier Convolution*, NeurIPS 2020 (library `2918605805c9`), with the receptive-field ablation of Suvorov et al. 2022, LaMa, WACV 2022 (doi 10.1109/WACV51458.2022.00323; library `08223de4bcf0`) | Full text read. FFC is a drop-in conv replacement whose local/global channel ratio α is a single knob (α = 0 is the unchanged baseline). LaMa isolates conv type (Fourier / dilated / regular) in one fixed network and shows when the global field pays off |
| **Method anchor**, frequency sim-to-real augmentation | Yang & Soatto 2020, *FDA: Fourier Domain Adaptation for Semantic Segmentation*, CVPR 2020 (doi 10.1109/CVPR42600.2020.00414; library `f9ffb5f3ee2e`) | Full text read. Synthetic → real dense prediction with unlabelled target images. No extra network, one parameter (β). The round-2 plan already has unlabelled real pools (P-CBIS, P-CDD, P-CMMD) |
| **Mammography evidence and protocol anchor**, transformer vs CNN under domain shift | Garrucho et al. 2022, *Artif Intell Med* 132:102386 (doi 10.1016/j.artmed.2022.102386; held `4e7b28dfda24`) | Full text re-read. The only mammography mass-detection study found that compares CNN and transformer detectors under one recipe on unseen domains, with a pre-stated operating point, CIs and a multi-domain rank test |

## Protocol anchor: Isensee et al. 2024 (full text read)

- **Pitfalls and recommendations (quoted or close).**
  - **P1 / R1:** "Coupling the claimed innovation with confounding performance boosters". Named
    boosters: residual encoders the baseline lacks, extra training data, self-supervised pretraining
    vs from-scratch baselines, larger compute budgets, ensembling. R1: "Meaningful validation entirely
    isolates the effect of the claimed innovation by ensuring a fair comparison to baselines where
    the proposed method is not coupled with confounding performance boosters."
  - **P2 / R2:** Baselines must be well configured. Ill-configured U-Nets make architecture claims
    "misleading".
  - **P3 / R3:** Datasets must be suitable and numerous enough. BTCV has "high statistical variance";
    BraTS has "low systematic variance".
  - **P4 / R4:** "5-fold cross-validation with a rotating validation set improves reliability". Ideally
    use "a pool of development datasets and an independent pool of test datasets".
- **Data / task.** Six 3D segmentation datasets: BTCV n = 30, ACDC 200, LiTS 131, BraTS 1,251, KiTS
  489, AMOS 360.
- **Metric.** DSC (%), mean over 5-fold CV. They also compare intra-method SD (across folds) with the
  SD between methods, to judge whether a dataset can separate methods at all.
- **Reported numbers (DSC).**

  | Dataset | nnU-Net (org.) | SwinUNETR | nnFormer | CoTr |
  |---|---|---|---|---|
  | AMOS | 88.64 | 83.81 | 81.55 | 88.02 |
  | KiTS | 86.04 | 81.27 | 75.85 | 84.59 |
  | BTCV | 83.08 | 78.89 | 80.86 | 81.95 |

  - SwinUNETR inside nnU-Net vs inside Auto3DSeg: nnU-Net wins on 5 of 6 datasets.
  - U-Mamba's gain disappears against a matched "No-Mamba Base".
- **Statistical test.** None beyond CV means and the SD comparison. A design must add its own paired
  test (below).
- **What a design takes from it:**
  - Hold FLOPs/params, pretraining, augmentation, data and compute fixed.
  - Include the "same network without the new block" baseline (their No-Mamba Base, here α = 0 or the
    dilated control).
  - Report seed or fold variation next to the effect.

## Method anchor: FFC (Chi 2020) + LaMa ablation (Suvorov 2022) (full text read)

- **FFC specification.**
  - Input X ∈ R^{H×W×C} is split by channel into X^l, a fraction (1 − α_in) of C, and X^g, a fraction
    α_in. The output is split by α_out.
  - Y^l = f_l(X^l) + f_{g→l}(X^g); Y^g = f_g(X^g) + f_{l→g}(X^l).
  - f_l, f_{g→l} and f_{l→g} are ordinary convolutions.
  - f_g is the "spectral transformer":
    - 1×1 conv halves the channels;
    - a **Fourier Unit** (real 2D FFT → concatenate real and imaginary parts → 1×1 conv + BN + ReLU
      in the frequency domain → inverse FFT; receptive field = the whole feature map);
    - plus a Local Fourier Unit (the FU on a 2×2 split of a quarter of the channels, semi-global);
    - a residual connection, then 1×1 conv restores the channels.
  - Free parameter: α. The authors set α_in = 0 in the shallowest layers and α_in = α_out elsewhere.
  - Cost for ResNet-50 at α = 0.5: 4.5 vs 4.1 GFLOPs, 27.7M vs 25.6M params.
- **Reported numbers (FFC).**
  - ImageNet ResNet-50 top-1 by α: 0 → 76.3; 0.125 → 77.3; 0.25 → 77.6; 0.5 → 77.8; 0.75 → 77.6;
    1 → 75.2.
  - COCO keypoints, SimpleBaseline ResNet-50: 70.4 → 71.8 AP (256×192); 72.2 → 73.9 AP (384×288).
  - No CIs; single runs.
- **LaMa ablation (Table 2, Places, same generator, only the conv type changed).**

  | Conv | Params | Narrow masks FID | Wide masks FID |
  |---|---|---|---|
  | Fourier | 27M | 0.63 | **2.21** |
  | Dilated | 46M | 0.66 | 2.30 (+4%) |
  | Regular | 46M | **0.60** | 3.51 (+59%) |

- **What a design takes from it.**
  - The global branch is a **channel fraction** added to a local path, never a replacement.
    α = 1 underperformed vanilla.
  - The benefit is expected only where the region to be explained is wide relative to the local
    field.
  - A dilated control is mandatory because it nearly matched Fourier.
  - Mapping for arm A: try α ∈ {0.25, 0.5} in the last stage(s) only. Compare with α = 0 and with a
    dilated/large-kernel variant at matched FLOPs.
  - Pre-register the expectation that any gain sits in the >10 mm stratum.

## Method anchor: FDA (Yang & Soatto 2020) (full text read)

- **Specification.**
  - For source image x_s (synthetic, labelled) and a random target image x_t (real, unlabelled):
    x_{s→t} = F^{-1}([M_β ∘ F^A(x_t) + (1 − M_β) ∘ F^A(x_s), F^P(x_s)]).
  - F^A and F^P are the amplitude and phase of the FFT.
  - M_β is 1 on the centred low-frequency square |h| ≤ βH, |w| ≤ βW and 0 elsewhere.
  - Train the segmenter on x_{s→t} with the source labels. Optional: entropy loss on target
    predictions, and averaging three models trained with different β (multi-band transfer, MBT).
- **Free parameter.** β. Authors: β ≤ 0.15 (artifacts appear as β → 1); used β = 0.01, 0.05, 0.09.
  λ_ent = 0.005, η = 2.0.
- **Data / task.** GTA5 → Cityscapes and SYNTHIA → Cityscapes semantic segmentation, DeepLabV2 and
  FCN-8s, mIoU on the Cityscapes validation set.
- **Reported numbers.**
  - Single-β models perform similarly across β.
  - β = 0.09 without entropy loss beats CyCADA by 4.54 mIoU.
  - MBT averaging adds 3.9% relative over the best single model.
- **Statistical test.** None (single runs, mIoU).
- **What a design takes from it, and the caveat.**
  - The cheapest sim-to-real lever. It needs only the P-pools already planned.
  - It can also be run **in reverse at test time**: give real images an M-SYNTH low-frequency
    amplitude. That needs no training and belongs with Phase 1a harmonization.
  - **Caveat (inference; see synthesis.md contradictions).** On a 256-px crop at 0.085 mm/px, even
    β = 0.01 swaps wavelengths longer than about 8.5 mm. Masses are low-frequency objects in a 1/f³
    background (Burgess 2001), so the swap may change lesion contrast.
  - Before training with FDA, measure lesion-to-background contrast in M-SYNTH crops before and after
    the swap. Pre-register an acceptance limit, for example a median contrast change of at most 10%.

## Mammography anchor: Garrucho et al. 2022 (full text re-read)

- **Models.**
  - ATSS, AutoAssign, DETR, Deformable DETR, Faster R-CNN, PAA, VFNet, YOLOF (MMDetection),
    COCO-pretrained, fine-tuned on OPTIMAM Hologic.
  - Then single-source DG on Deformable DETR: intensity-scale standardization (ISS), Cutout, RandConv,
    MixStyle, and a Swin-B backbone in place of ResNet-50.
- **Data.** Source: OPTIMAM Hologic, split by case. Unseen: OPTIMAM Siemens / GE / Philips, INbreast,
  BCDR.
- **Metric.**
  - TPR at **0.75 FPPI** with a 95% CI. The CI method is not stated; some upper bounds exceed 1.0.
  - FROC AUC over FPPI ∈ [0, 1].
  - Hit = IoU > 10% (chosen after checking that higher IoU thresholds lowered TPR on training data).
- **Statistical test.** Friedman test on FROC AUC ranks across the six domains, then the Nemenyi
  post-hoc test (critical difference), following Demšar.
- **Reported numbers (average FROC AUC over 6 domains).**
  - Detectors: Deformable DETR 0.79; DETR 0.76; VFNet 0.73; AutoAssign 0.71; YOLOF 0.71; ATSS 0.69;
    PAA 0.55; Faster R-CNN 0.54. Friedman p = 5.38e−06.
  - DG on Deformable DETR: ISS 0.86; Swin backbone 0.85; Cutout 0.82; MixStyle 0.81; RandConv 0.77;
    ISS + Cutout 0.87; ISS + Cutout + Swin 0.89.
  - Swin-B 88M params vs ResNet-50 25.6M.
- **What a design takes from it.**
  - Report a fixed low-FP operating point with a CI, plus the FROC AUC.
  - When several domains are tested (T-CBIS, T-CDD, T-CMMD), a rank test across domains is the
    authors' choice. Our paired bootstrap per domain stays primary.
  - A transformer's out-of-domain gain must be compared against an **intensity-standardization
    baseline**. In Garrucho that alone matched the Swin gain.
  - **INbreast data never goes into git** and INbreast is not a test set for this project.

## Protocol the round-2 experiments should obey (where this scope applies)

1. **Baseline.** The arm-A local map (A1/A2 as defined in `../../plan.md`), unchanged. Any global
   operator counts as a win only against that map, on the same images, with the operator as the only
   change (Kooi; Isensee R1).
2. **Controls that must be in any architecture arm.**
   - (a) the same network with the new block at α = 0, or without it;
   - (b) a **dilated or large-kernel** variant at matched FLOPs and parameters (LaMa, RepLKNet);
   - (c) for any transformer arm, the same pretraining source or an explicit statement that
     pretraining differs, and an intensity-standardization baseline (Garrucho).
3. **Metrics.**
   - Keep the round-2 map metrics: PxAP, Bx/W NLL, FROC with sensitivity at
     0.125/0.25/0.5/1/2/4 FP per image, and CPM.
   - Add:
     - (a) every localization metric stratified by mask equivalent radius (≤7.5 / 7.5–10 / >10 mm),
       with the pre-registered prediction that a global branch helps only the >10 mm stratum;
     - (b) the in-silico U1 area ratio (9 mm), the direct test of the under-coverage;
     - (c) on real data, sensitivity at a single low-FP point with a CI, as Garrucho reported at
       0.75 FPPI. The round-2 plan's 0.5 FPPI point can serve.
4. **Zero-training frequency diagnostics (CPU or inference only; allowed under the compute hold).**
   - (a) Fourier sensitivity map (Yin): add a single Fourier basis perturbation at fixed norm to
     M-SYNTH test crops and to real crops. Record the change in lesion-pixel log-odds on a frequency
     grid.
   - (b) Makino low-pass (sibling protocol).
   - (c) Test-time reverse FDA: replace each real image's low-frequency amplitude (β ∈ {0.005, 0.01})
     with the mean M-SYNTH amplitude. Score A1 as an extra Phase 1a variant next to H2.
   - Report all three as descriptive. No paper has done them for mammography maps.
5. **Statistics.**
   - Unchanged from round 2: paired patient-level bootstrap of the difference, 2,000 replicates;
     Holm within each phase.
   - Add seed variation for architecture arms: at least 3 seeds, so the effect can be compared with
     seed-to-seed SD (Isensee's intra- vs inter-method SD logic).
   - Report full-curve and low-FP results separately (Kooi).
6. **Ordering under the compute hold.**
   - Items 4(a)–(c) need no training.
   - Training arms (FDA augmentation, then FFC/WTConv vs dilated, then a transformer block) wait for
     the user's go. The order is chosen to bring in confounds one at a time.
