# Literature matrix — round 2, sim-to-real gap fill

One row per paper.
- **Grade:** A = top venue with full text read; B = reputable venue, abstract-level or full text of
  moderate relevance; C = preprint, or a supporting dataset/tool paper.
- **Text:** F = full text read; Ab = abstract only (PDF fetch failed).
- Papers already held in the library are excluded (see the round-1 lists).

## 1. Synthetic / in-silico → real transfer

| Paper | Venue | Text | Method | Metric | Key finding (verbatim or close) | Grade |
|---|---|---|---|---|---|---|
| Gao et al. 2023, SyntheX (arXiv 2206.06127) | Nat Mach Intell | F | DeepDRR realistic simulation vs naive/heuristic; regular vs strong DR; CycleGAN and ADDA; precisely matched real control | Landmark error, Dice | "Realistic simulation combined with strong domain randomization ... performs on a par with ... CycleGAN with domain randomization ... as well as real data training". Scaled synthetic beats Real2Real, 6.29 vs Real2Real, p = 0.032. ADDA + strong DR got worse | A |
| Cha et al. 2020 (doi 10.1117/1.JMI.7.1.012703) | J Med Imaging | Ab | MC-GPU in-silico mammograms (2,000 images, 2,522 masses, 4 densities) added to CBIS-DDSM training; Faster R-CNN | FROC on CBIS-DDSM test, 361 images / 378 masses | "generally observed an improved test FROC curve when training with the synthetic images"; the gain depends on the real and synthetic amounts. Abstract reports only mixtures | B |
| Sizikova et al. 2024 (arXiv 2407.01561; BJR\|AI doi 10.1093/bjrai/ubae007) | BJR\|Artificial Intelligence (FDA review) | F | Review of synthetic data for radiology AI | — | "the problem of mitigating the 'synth2real' gap still remains a hurdle"; lists VICTRE and M-SYNTH as lesion-detection resources | B |
| Gao, Fessler, Chan 2021 (doi 10.1109/TMI.2021.3066896) | IEEE TMI | Ab | DBT denoiser trained on in-silico DBT (dedicated simulator + digital phantoms) | CNR, d′ | Transfer to human DBT reported as "promising ... on a small independent test set". Sim-to-real for denoising, not detection | B |
| Badal et al. 2021, MC-GPU (doi 10.1016/j.cpc.2020.107779) | Comput Phys Commun | Ab | The VICTRE simulator: a-Se direct detector with depth-of-interaction, fluorescence, electronic noise, anti-scatter grid, focal spot | — | Generates the M-SYNTH-type images. Lists the physical factors (blur, noise, grid) that a randomization should span | C |

## 2. Lesion insertion into real images

| Paper | Venue | Text | Method | Metric | Key finding | Grade |
|---|---|---|---|---|---|---|
| Pezeshk et al. 2017 (doi 10.1109/TMI.2016.2640180) | IEEE TMI (FDA) | Ab | Seamless blending of a lesion extracted from a source image into a target image (tool covers CT and mammography); training augmentation | Classifier AUC | Insertion "can improve classifier performance for small training datasets". The experiments are on chest-CT nodules | B |
| Shaheen et al. 2014 (doi 10.1118/1.4890590) | Med Phys | Ab | 3D mass models (MRI-derived and spiculated) projected into real 2D DM and DBT | Reader ROC for real vs simulated | Readers could barely tell simulated from real masses: AUC 0.54 [0.50, 0.66] in 2D, 0.67 [0.55, 0.79] in DBT | B |
| Van Camp et al. 2025 (doi 10.1117/1.JMI.12.S2.S22006) | J Med Imaging | Ab | Calcification clusters simulated into real lesion-free CEM low-energy images; varying synthetic:real ratios | Detection sensitivity, AUC, internal + external | "trained exclusively with synthetic data detected over 60% of malignant lesions"; synthetic data "most effective when complementing real data"; sensitivity plateau 0.80 | B |
| Van Camp et al. 2023 (doi 10.1088/2516-1091/acc4fc) | Prog Biomed Eng (review) | Ab | Taxonomy of lesion models and insertion: intensity scaling, hybrid (into real image), total simulation, AI-based | — | Defines the "hybrid" route used here | C |

## 3. Physics-informed augmentation, processing and harmonization

| Paper | Venue | Text | Method | Metric | Key finding | Grade |
|---|---|---|---|---|---|---|
| Mackenzie et al. 2012 (doi 10.1118/1.4704525) | Med Phys | Ab | Converts DM images to another detector: linearize to air kerma → blur to target MTF → add electronic, quantum and structure noise to the target NPS → correct grid, scatter, glare | CDMAM threshold | Simulated vs target thresholds: −4% (CR), 0% (CSI); ≤11% across doses. Built for observer studies, not DL | B |
| Moriakov et al. 2023 (arXiv 2308.14369) | arXiv (venue not confirmed) | F | Processed → raw translation (multi-vendor) for lesion volume | Pearson r, ICC | Vendor processing is undisclosed. Example processing: raw ↦ (C − log(raw+1))^γ, with C = sup log(raw+1) and γ ≥ 1 | C |
| Verboom et al. 2024 (doi 10.1117/1.JMI.11.1.014001) | J Med Imaging | Ab | Breast segmentation trained on raw + processed images from 6 vendors | Dice | Adding raw images keeps Dice 0.95–0.96. Held-out vendor Dice change −0.23 to +0.02 | B |
| Marshall & Bosmans 2022 (doi 10.1088/1361-6560/ac9a34) | Phys Med Biol (review) | F | Compares virtual clinical trial platforms | — | "The VICTRE platform produces 'For Processing' images". Bottleneck: "difficulties in accessing/applying relevant, vendor specific image processing" | B |
| Billot et al. 2023, SynthSeg (arXiv 2107.09559) | Med Image Anal | F | Trains on images synthesized from label maps with fully randomized contrast and resolution | Dice on 5,000 real scans | Segments unseen contrasts and resolutions "without retraining or fine-tuning". The canonical medical DR result | A |
| Tobin et al. 2017 (arXiv 1703.06907) | IROS | F | Domain randomization with non-realistic textures | Localization error | A detector trained only on simulation localizes real objects to 1.5 cm | A (general) |

## 4. Unsupervised and test-time adaptation

| Paper | Venue | Text | Method | Metric | Key finding | Grade |
|---|---|---|---|---|---|---|
| Ganin et al. 2016, DANN (arXiv 1505.07818) | JMLR | F | Gradient-reversal domain classifier on features | Target accuracy | Canonical feature-level UDA | A |
| Hoffman et al. 2018, CyCADA (arXiv 1711.03213) | ICML | F | CycleGAN pixel adaptation + a semantic-consistency (task) loss + feature adaptation | Target mIoU / accuracy | The label-preserving pixel translation recipe, synthetic → real | A |
| Wang et al. 2021, Tent (arXiv 2006.10726) | ICLR | F | Test-time BN statistics + entropy minimization of the BN affine parameters | Error under shift | "estimates normalization statistics and optimizes channel-wise affine transformations" | A |
| Quintana et al. 2024 (HAL hal-04577704) | IEEE ISBI | F | Supervised contrastive DA across mammography post-processing domains (GE HealthCare) | AUC | Independent-test AUC rises from 0.745 to 0.816. Gains depend on initialization and data size | B |

## 5. Calibration under shift

| Paper | Venue | Text | Method | Metric | Key finding | Grade |
|---|---|---|---|---|---|---|
| Ovadia et al. 2019 (arXiv 1906.02530) | NeurIPS | F | Benchmark of uncertainty methods under shift | ECE, Brier, NLL | Temperature-scaling ECE "increases significantly as the shift increases ... calibration on the i.i.d. validation dataset does not guarantee calibration under distributional shift". Ensembles are best | A |
| Park et al. 2020 (arXiv 2003.00343) | AISTATS | F | Importance-weighted calibration + a DA feature map, using unlabelled target data | ECE | Beats standard calibration under covariate shift | A |
| Wang et al. 2020, TransCal (arXiv 2007.08259) | NeurIPS | F | Hyperparameter-free post-hoc calibration for DA with bias/variance control | ECE | DA models gain accuracy "at the expense of well-calibrated probabilities" | A |
| Tomani et al. 2021 (arXiv 2012.10988) | CVPR | F | Perturb the validation set, then post-hoc calibrate | ECE under drift | Networks stay "overconfident ... under domain shift even after re-calibration"; perturbation fixes much of it | A |
| Gong et al. 2021 (arXiv 2104.00742) | ICCV | F | Calibrate within clusters of multiple calibration domains; no target data needed | ECE | Uses several calibration domains to shrink the gap to the target | A |

## 6. Real datasets for localization, calibration and presence testing

| Paper | Venue | Text | Contents relevant here | Grade |
|---|---|---|---|---|
| Khaled et al. 2022, CDD-CESM (doi 10.1038/s41597-022-01238-0) | Sci Data | F | 2,006 images: low-energy (DM-like) and subtracted CESM; 310 mass images; **751 normal images**; segmentation annotations; pathology | B |
| Matsoukas et al. 2020, CSAW-S (arXiv 2008.00807) | arXiv / ICML-adjacent (venue not confirmed) | F | 342 mammograms from 172 patients with expert **cancer masks**; test set 26 images / 23 patients (tiny) | C |
| Jeong et al. 2023, EMBED (doi 10.1148/ryai.220047) | Radiol AI | Ab | 3.4 M screening and diagnostic images, racially diverse, granular ROI annotations; access-controlled | B |
| Moreira et al. 2012, INbreast (doi 10.1016/j.acra.2011.09.014) | Acad Radiol | — | Dataset paper; existence confirmed (DOI resolves; cited by Verboom 2024). **Content not verified here** (fetch returned HTML) | C |

## Dropped or not kept (logged)

- Alfaro Vergara 2025 (JDI): in-silico DBT segmentation. Evaluated mostly on in-silico ROIs; **synthetic test only**.
- Mota 2022 (J Imaging, MDPI): simulated DBT only; **synthetic test only**.
- Lee & Nishikawa 2025 (JDI): CycleGAN lesion simulator/remover. Relevant as evidence that CycleGAN can
  add or remove lesions, but abstract-only and real-data trained. Mentioned in the synthesis, not kept.
- Garrucho 2023 (Front Oncol): CycleGAN density augmentation. Lower-tier venue. Its DG predecessor is held.
- Nguyen 2026 (IEEE Access): UDA CBIS-DDSM ↔ VinDr, AP50 0.44/0.40. Abstract only, lower tier.
- Shen T 2021 (CMPB): GAN mass insertion into healthy mammograms. Lower tier, abstract only.
- PseudoCal (arXiv 2307.07489): venue not verified. Not kept.
- AAPM TG-234 (Med Phys 2025): VCT standards. Off-target for DL transfer.
