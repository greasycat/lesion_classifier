# Literature matrix: density / semi-supervised / OOD / calibration gap-fill (round 1)

One row per paper. "Read" means the full text was read. "Abstract only" means no full text could be
obtained, and the row claims nothing beyond the abstract. Grades: A = top venue or canonical, and
the protocol is sound for our use. B = peer-reviewed, with protocol limits that matter for us.
C = preprint, or a weak protocol for our use.

Dataset flags: CBIS = CBIS-DDSM, INb = INbreast, CMMD, VinDr = VinDr-Mammo, EMBED. "PL split" means
the paper states a patient-level (or patient-exclusive) split.

## Canonical method papers (general ML)

| Paper | Venue | Claim / method | Metric | Key finding (verified) | Code | Grade |
|---|---|---|---|---|---|---|
| Sohn et al., FixMatch (arXiv 2001.07685) | NeurIPS 2020 | Pseudo-labels from a weakly augmented view, kept only above a confidence threshold, used as targets for a strongly augmented view (consistency + entropy minimisation) | Error rate | 88.61% accuracy on CIFAR-10 with 4 labels per class. Read. | yes (github google-research/fixmatch) | A |
| Oliver et al., Realistic Evaluation of Deep SSL (arXiv 1804.09170) | NeurIPS 2018 | Evaluation protocol P.1–P.6 for SSL | Error rate | Against a tuned supervised baseline the SSL gain shrinks (Π-model 20.26→16.37% vs a reported 34.85→12.36%). ImageNet transfer (12.09%) beat every SSL method. Mismatched unlabeled classes "can actually hurt performance". Read. | yes | A (sets the SSL protocol) |
| Grathwohl et al., JEM (arXiv 1912.03263) | ICLR 2020 | Reinterpret classifier logits as an energy: p(x) ∝ Σ_y exp f(x)[y], E(x) = −LogSumExp_y f(x)[y]. Train log p(y\|x) by cross-entropy and log p(x) by SGLD; unlabeled x can enter the p(x) term | Accuracy, ECE, OOD AUROC, adversarial robustness | Better calibration, OOD detection and robustness. CIFAR-100: baseline 74.2% vs JEM 72.2% accuracy, with JEM "nearly perfectly calibrated". The authors say the gradient estimators "are quite unstable" and models "regularly diverged". Read. | yes (wgrathwohl/JEM) | A (method), untested on medical data |
| Izmailov et al., FlowGMM (arXiv 1912.13025) | ICML 2020 | Normalizing flow (RealNVP) mapping x to a latent Gaussian mixture, one component per class. Exact likelihood for labeled and unlabeled data, plus a consistency term | Accuracy | Beats M1+M2 VAE and matches DIGLM on MNIST/SVHN/CIFAR-10. The authors say results are "not directly comparable" with consistency/GAN SOTA because invertible architectures are "much less powerful for classification". Read. | yes | A (method), weak accuracy on images |
| Nalisnick et al., Do Deep Generative Models Know What They Don't Know? (arXiv 1810.09136) | ICLR 2019 | Probes likelihood-based OOD detection | Log-likelihood | Flows, VAEs and PixelCNNs trained on CIFAR-10 assign higher likelihood to SVHN. Also FashionMNIST vs MNIST, CelebA vs SVHN, ImageNet vs CIFAR/SVHN. Read. | n/a | A (negative control) |
| Guo et al., On Calibration of Modern Neural Networks (arXiv 1706.04599) | ICML 2017 | Temperature scaling; ECE | ECE, reliability diagrams | "temperature scaling – a single-parameter variant of Platt Scaling – is surprisingly effective". Read. | yes | A (calibration reference) |

## Semi-supervised learning in medical imaging and mammography

| Paper | Venue | Data / split | Method | Metric | Key finding (verified) | vs strong supervised? | Code | Grade |
|---|---|---|---|---|---|---|---|---|
| Liu et al., SRC-MT (arXiv 2005.07377; DOI 10.1109/TMI.2020.2995518) | IEEE TMI 2020 | ISIC 2018 (20% labeled), ChestX-ray14 official split. Not mammography | Mean Teacher + sample-relation consistency | AUC | Mean Teacher over a 20%-label supervised DenseNet: +2.81 AUC on ISIC, +1.31 on ChestX-ray14 (78.83). SRC-MT reaches 79.23 on ChestX-ray14. Read. | Same backbone baseline and 100%-label upper bound, but no pretrained-transfer comparator. Gains of 1–3 AUC points | yes (liuquande/SRC-MT) | A (medical SSL classification reference) |
| Calderon-Ramirez et al., MixMatch for mammograms (arXiv 2107.11696; DOI 10.1007/s11517-021-02497-6) | Med Biol Eng Comput 2022 | Source: INb or CBIS (supervised pretraining). Target: private CR-Chavarria-2020, 282 images, 14 positive from 4 patients. 10 patient-disjoint 70/30 subsets; n_l = 20/40/60 | MixMatch + fine-tuning (SSDL+FT) vs supervised fine-tuning (S+FT) | G-Mean (also F2, accuracy) | n_l=20, G-Mean SSDL vs supervised. INbreast source: 0.6764 vs 0.6682 (VGG19), 0.6774 vs 0.6767 (ResNet-152). CBIS source: 0.7313 vs 0.5163 (VGG19), supervised s.d. 0.28. Significance threshold p < 0.1. Read. | Yes, same backbone, but tiny n and huge variance. With INbreast as source the gain is ≤0.012 | not found | B (only mammography SSL classification read in full; underpowered) |
| Chen et al., BRAIxDet (arXiv 2301.13418; DOI 10.1016/j.media.2024.103192) | MedIA 2024 | Private ADMANI (patient-wise 90/10) + CBIS official split, with fully-annotated fraction 1/16–3/4 | Weakly supervised multi-view classifier pretraining, then student–teacher (Mean Teacher-style) detector | mAP, Recall@0.5 FPPI | SOTA over Unbiased Teacher, Soft Teacher, etc. under incomplete annotation. Detection, not benign-vs-malignant classification. Read. | Compared with other SSL detectors and a fully-labelled protocol | partial (uses public repos) | A venue, B relevance |
| Tang et al., DTSL "Locate Then Classify" (DOI 10.1007/s10278-026-02286-3) | J Imaging Inform Med 2026 | INbreast (split not stated in abstract) | Heterogeneous dual-teacher consensus SSL for segmentation; encoder transferred to a classifier | DSC, IoU, AUC | Abstract: 30% pixel labels recover 81.5% of fully-supervised DSC. INbreast classifier AUC 0.872, sensitivity 0.837 vs the radiologist mean 0.803. **Abstract only.** | Unknown | anonymous link | C (unverified beyond abstract) |

## Explicit density / generative classifiers in medical imaging

| Paper | Venue | Data / split | Method | Metric | Key finding (verified) | Code | Grade |
|---|---|---|---|---|---|---|---|
| Favero et al., Conditional diffusion models are medical image classifiers (arXiv 2502.03687) | preprint (2025) | CheXpert (pleural effusion vs no finding, balanced 20,404) and ISIC melanoma (balanced 10,212). Random 80/10/10 image-level split | Class-conditional diffusion. Classify by comparing denoising error per class over 501 steps, with majority voting | Accuracy, F1 | Diffusion classifiers trail the best discriminative models. CheXpert: UNet-DM 84.5 / DiT 86.1 vs ResNet-50 91.6. ISIC: 91.8 / 90.4 vs Swin-B 95.9. Fine-tuned Stable Diffusion: 85.0 / 94.8. Uncertainty comes from the vote distribution. Read. | project page | C (preprint, no patient split, no AUROC) |

No mammography paper using JEM, normalizing-flow or diffusion **classification** was found (see synthesis gap map).

## Density / reconstruction-based anomaly and OOD detection in mammography

| Paper | Venue | Data / split | Method | Metric | Key finding | Code | Grade |
|---|---|---|---|---|---|---|---|
| Tardy & Mateus (DOI 10.1109/TMI.2021.3050040) | IEEE TMI 2021 | INbreast + private multi-manufacturer | Mixed self- and weakly-supervised abnormality reconstruction, auxiliary classification | Image AUC, region TPR, pixel F1 | Abstract: "image-wise AUC up to 0.86", region detection TPR 0.93, pixel F1 64% on malignant masses. **Abstract only (paywalled).** | not found | B (abstract-verified) |
| Park et al. (DOI 10.1038/s41598-023-29521-z) | Sci Rep 2023 | StyleGAN2 trained on normal mammograms only. Test: 50 cancer + 50 normal | GAN inversion / reconstruction anomaly score | Sensitivity | Abstract: "high sensitivity". Normal vs cancer, not benign vs malignant. **Abstract only (OA copy failed to download).** | not stated | C |
| Zhang et al., HAND (arXiv 2409.11534; DOI 10.1109/jbhi.2025.3638713) | IEEE JBHI 2025 | Trained on curated in-distribution RSNA screening images (7,623 studies). Tested on RSNA (300) and external Mayo (220 OOD studies) | CNN+transformer reconstruction + latent discriminator + synthetic OOD + gradient reversal | AUROC ID vs OOD | OOD here means implants, biopsy clips, poor quality and motion: acquisition-level, not lesion-level. HAND reaches 0.93 internal / 0.85 external AUROC. f-AnoGAN reaches 0.93 / 0.67, and VQ-VAE 0.86 / 0.46. Read. | yes (github zheminzhang96) | B |

## Calibration, domain shift and site/scanner adaptation in mammography

| Paper | Venue | Data / split | Method | Metric | Key finding (verified) | Code | Grade |
|---|---|---|---|---|---|---|---|
| de Vries et al. (DOI 10.1148/ryai.220146) | Radiology: AI 2023 | 55,916 UK screening attendees, Hologic, commercial AI (Mia) | Threshold recalibration per site and software version | Recall rate, sensitivity | Prespecified threshold → 48.3% recall. Site calibration → 13.0% (service level 5.0%). A software upgrade raised recall about threefold and required per-version thresholds. Read. | n/a | A (shift evidence; threshold, not probability, calibration) |
| Garrucho et al. (arXiv 2201.11620; DOI 10.1016/j.artmed.2022.102386) | Artif Intell Med 2022 | OPTIMAM, INbreast, BCDR: 4,352 FFDM from 2,382 subjects across six domains (scanners and datasets). Single-source training, five unseen domains | Eight detectors compared; single-source DG training pipeline | mAP / detection | Their pipeline generalised better than transfer-learning approaches "in four out of five domains". Covariate shifts examined: age, density, mass size, malignancy. Read. | yes | B (detection, not classification) |
| Yang et al., MammoDG (arXiv 2308.01057) | preprint 2023 | Seen: CBIS, CMMD, TOMMY1. Unseen: TOMMY2, INbreast. Breast-level splits | Multi-view + multi-instance contrastive learning for DG | AUC | Unseen INbreast AUC 0.7889 vs baseline 0.6623 and GMIC 0.6791. **But "we chose the checkpoint with the best performance on Unseen domain as the final model"**, so test-set selection inflates the unseen numbers. Read. | not found | C (selection leak) |
| Akyüz et al., DoSReMC (arXiv 2508.15452) | preprint 2025 | NYU-pretrained model fine-tuned on HCTP (private, Türkiye), VinDr-Mammo, CSAW-CC. Patient-exclusive splits | Fine-tune only BN + FC layers, plus domain-adversarial training | ROC-AUC, PR-AUC | Argues "BN layers are a primary source of domain dependence". BN+FC-only fine-tuning restores cross-domain performance at lower cost. Read. | not found | C (preprint, relevant mechanism) |

## Not kept (see synthesis for reasons)

Calderon-Ramirez et al. IJCNN 2021 (MixMatch uncertainty for mammograms; same group and data
regime, superseded by the MBEC paper). NorMatch (arXiv 2211.09593; flows + SSL, general images).
MAM-E (Sensors 2024; diffusion synthesis, not classification). DIFLF (CMPB 2025; single-source DG,
not read). Cross-Center VL Transformer (PMC 2026; no metadata). Wu, Wu & Lotter 2020 (arXiv
2006.00086; GAN lesion synthesis for augmentation, private data).
