# Synthesis: density-based and semi-supervised classification for mammography (gap-fill, round 1)

Read with `source_of_truth.md` (here) and `literature_matrix.md` (here). The main survey is in `../`.

## The user's idea, stated precisely

"A classifier that optimizes for an underlying probability density, could be semi-supervised" can
mean three different models. The literature treats them separately:

1. **Density of the images, p(x), used as a regulariser for p(y|x).** This is JEM (shared logits
   define p(x) through LogSumExp), FlowGMM (an exact flow likelihood with a class-conditional
   Gaussian mixture in latent space) and generative SSL in general (M1+M2 VAE). Unlabeled images
   contribute through log p(x).
2. **Low-density separation without an explicit density.** This is consistency regularisation,
   pseudo-labelling and entropy minimisation (FixMatch, Mean Teacher, MixMatch). It is the cluster
   assumption that the decision boundary should lie in low-density regions of p(x), but p(x) is
   never modelled. These methods dominate the empirical record.
3. **A density for normals only, used as an anomaly or OOD score.** Examples are Tardy & Mateus,
   Park (StyleGAN2) and HAND. This answers "normal vs abnormal" or "in- vs out-of-distribution",
   not "benign vs malignant". It is useful as a gate in front of the classifier, not as the classifier.

## Convergence

**C1. SSL gains are real but small once the supervised baseline is strong, and transfer often
matches or beats them.**
- Oliver 2018: the SSL gap shrinks under equal tuning, and ImageNet transfer beat every SSL method.
- SRC-MT (TMI 2020): +1.3 to +2.8 AUC over a same-backbone 20%-label baseline.
- Calderon-Ramirez 2022: the only mammography SSL classification paper read in full. With INbreast
  as source, MixMatch adds ≤0.012 G-Mean. The large CBIS-source gain (0.73 vs 0.52) sits on a
  supervised s.d. of 0.28, 4 positive patients and p < 0.1.
- For this project the transfer comparator is strong. The library already holds mammography
  foundation models (Mammo-CLIP, MaMA, Mammo-FM, VersaMammo), and the main dossier shows Shen's
  ImageNet-initialised pipeline already at 0.88–0.91 AUROC on CBIS-DDSM.
- **The failure mode the orchestrator asked about, "SSL gains do not survive against a strong
  fully-supervised baseline", is the expected outcome unless the labeled set is small.** No
  mammography paper read here shows SSL beating a tuned supervised + foundation-model baseline on a
  public patient-level split.

**C2. Explicit image-density models are worse classifiers than discriminative ones, but
better-calibrated.**
- JEM: −2.0 points accuracy on CIFAR-100, with near-perfect ECE.
- FlowGMM: invertible architectures are "much less powerful for classification".
- Diffusion classifiers (Favero 2025): 4–7 points below the best discriminative model on CheXpert
  and ISIC, with 501 denoising steps per image.
- The cost of the generative term is paid in accuracy and compute. The return is calibration and
  uncertainty.

**C3. Pixel-space likelihood is an unreliable OOD signal; reconstruction and feature-space scores
do better, but only on acquisition-level OOD.**
- Nalisnick 2019: flows, VAEs and PixelCNNs give higher likelihood to SVHN than to CIFAR-10.
- In mammography, HAND's reconstruction baselines collapse on external data (VQ-VAE 0.86 → 0.46
  AUROC). HAND holds 0.85, but its OOD classes are implants, clips and poor quality.
- No paper shows a density model separating benign from malignant lesions.

**C4. Scanner/site/software shift is large and acts on thresholds and normalisation statistics.**
- de Vries 2023: 48.3% recall at the vendor threshold vs a 5% service level. A software upgrade
  tripled recall.
- DoSReMC 2025: BN statistics are "a primary source of domain dependence". Re-tuning only BN + FC
  layers recovers cross-domain performance.
- Garrucho 2022: single-source DG beats transfer in 4 of 5 unseen domains for mass detection.
- So for external CMMD/INbreast tests, **p(x) shift is the operative problem**, and density-ratio
  thinking matters most at deployment.

## Disclosed contradictions

- **"Diffusion classifiers are competitive" (Favero title and abstract) vs their own Table 2.** The
  best DM (fine-tuned Stable Diffusion) is 85.0 vs 91.6 accuracy on CheXpert. On ISIC, 94.8 vs 95.9
  is competitive. The moderator is the dataset: the near-tie occurs on balanced, random-split,
  image-level ISIC. None of this was tested on mammography or at mammogram resolution.
- **JEM's calibration advantage vs Guo 2017's temperature scaling.** JEM reports near-perfect ECE
  against an uncalibrated baseline and names Platt scaling only as an alternative that needs extra
  data. Whether JEM beats a temperature-scaled baseline is not settled in the paper. **Treat this
  as open, and test it.**
- **Calderon-Ramirez's own conclusion ("significant improvements") vs its Table 6.** With INbreast
  as source the improvement is within noise. The moderator is the choice of source dataset, which
  the authors themselves flag ("a strong influence of the source dataset").
- **MammoDG's unseen-domain gains vs its model selection.** The checkpoint was chosen on the unseen
  domain, so the 0.79 INbreast AUC is not a clean held-out estimate.
- **Split definition (carried over).** The orchestrator's note says "official CBIS-DDSM
  patient-level split", while Shen used a custom 85/15 patient split (see
  `../source_of_truth.md`). BRAIxDet uses the official CBIS split. Fix one split per round.

## Gap map

| Searched for | Found? | Does the absence matter? |
|---|---|---|
| FixMatch / FlexMatch / Mean Teacher / MixMatch for **benign vs malignant mammography on CBIS-DDSM/INbreast/CMMD/VinDr/EMBED with a patient-level split and AUROC** | No. The nearest are Calderon-Ramirez (private target, G-Mean) and Tang 2026 (INbreast AUC 0.872, abstract only) | **Yes, this is the open slot.** A properly controlled SSL study on public mammography (Oliver P.1–P.6) would itself be a contribution, positive or negative |
| JEM / energy-based classifiers in mammography or any medical imaging | No hit (arXiv "joint energy-based model medical image classification" returned nothing relevant; Semantic Scholar returned empty for JEM queries, a possible rate-limit) | **Yes.** Applying JEM to mammography is untested, so that slot is a novelty claim to check again before claiming it |
| Normalizing-flow or VAE **classifiers** (generative classifiers) for mammography | No. Only a VAE-feature self-supervised model on INbreast/MIAS (Appl Intell 2024, not kept: reports 0.99 AUC on INbreast, implausibly high, protocol not checked) | Moderate. Flows on pixels are known to be weak classifiers, while flows on features are untested here |
| Diffusion-model classifiers on mammography | No (only diffusion synthesis, e.g. MAM-E) | Low to moderate, given C2 and the compute cost at 1152×896 |
| Likelihood / flow-based normal-only anomaly detection in mammography | Partly: GAN/reconstruction (Park, Tardy, HAND). No flow-likelihood mammography paper found | Low for this task (benign vs malignant). Useful only as an OOD gate |
| Temperature scaling / ensembles / MC-dropout calibration studies for **mammography lesion malignancy** | Not beyond Sensors 2026 (already in the library) and de Vries (threshold). Calderon-Ramirez IJCNN 2021 (MixMatch improves uncertainty) found but not kept | **Yes.** ECE for benign-vs-malignant mammography classifiers is barely reported. Adding ECE with a temperature-scaled baseline is cheap and new |
| Density-ratio / importance-weighting domain adaptation for mammography | No explicit importance-weighting paper. Shift is handled by BN adaptation (DoSReMC), DG (Garrucho, MammoDG) and threshold recalibration (de Vries) | Moderate. Covariate-shift reweighting via a domain classifier is unexplored here |

The per-source zeros are bounded: Semantic Scholar returned empty on several title queries in this
session, which looks like rate-limiting rather than absence. Each gap above was checked against at
least one other source (arXiv, OpenAlex, Europe PMC or PubMed).

## Search strategy (reproducible)

- **Library first**: `sypy find` for "semi-supervised mammography", "normalizing flow",
  "energy-based", "anomaly detection mammography", "calibration", "domain adaptation mammography",
  "FixMatch", "diffusion classifier". Only "calibration" hit, returning Sensors 2026, which is
  already in the library.
- **paper-search MCP**:
  - `search_papers` (semantic, arxiv, pubmed): "semi-supervised mammography classification".
  - Semantic Scholar: SSL mammogram pseudo-label; FlowGMM title; Oliver title; JEM title (empty);
    Nalisnick title (empty); hybrid flows title (empty).
  - arXiv: semi-supervised mammogram; mammography anomaly / OOD / domain adaptation / calibration /
    diffusion; conditional diffusion medical classifiers; MammoDG; JEM medical; SRC-MT; BRAIxDet;
    Calderon-Ramirez; Garrucho; Tardy.
  - OpenAlex: Tardy title; SSL mammogram consistency; mammography DG multi-vendor; mammography
    calibration.
  - PubMed: SSL mammography; mammography anomaly generative; DA vendor (empty); calibration.
  - Europe PMC: Boolean mammography × {SSL terms}, {DA/DG}, {calibration/uncertainty},
    {anomaly/OOD/flow/diffusion}.
  - PMC and HAL title lookups (the HAL tool errored).
- **Inclusion**: benign vs malignant or cancer classification, detection, OOD or shift on
  mammography, plus the most foundational general-ML method papers (FixMatch, Oliver, JEM,
  FlowGMM, Nalisnick, Guo).
- **Exclusion**: ultrasound, histopathology, MRI; segmentation-only work; MDPI/Diagnostics-style
  papers reporting ≥0.97 accuracy on random image splits.

## Coverage-gap pass (adversarial)

- **Cherry-picking toward "SSL does not help"?** The negative-leaning evidence (Oliver, Calderon's
  own Table 6) is balanced by SRC-MT's consistent +1–3 AUC and BRAIxDet's SOTA SSL detection. The
  conclusion is only that SSL must be shown against strong baselines, not that it fails.
- **Under-weighted**: BRAIxDet does show SSL helps when the fully-annotated fraction is small
  (1/16). That is the regime where SSL should be tested here, i.e. fewer labeled CBIS-DDSM
  patients, not the full set.
- **Missed angle**: self-supervised pretraining (MAE/DINO on unlabeled mammograms) is the
  practical competitor to semi-supervised p(x) modelling. It is covered by the foundation-model
  papers already in the library, so it was not re-searched.
