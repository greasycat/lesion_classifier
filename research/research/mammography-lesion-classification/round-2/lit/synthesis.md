# Synthesis — round 2, sim-to-real gap fill

Read with `source_of_truth.md` and `literature_matrix.md`. This file is for designers who will
not open the papers.

## Scope (Step 1)

- **Under survey:** how to make lesion maps trained on M-SYNTH transfer to real mammograms, and how
  to test them there. M-SYNTH is FDA VICTRE in silico, 2D DM, CC only, spiculated masses, raw a-Se
  "for processing" images. The real targets are CBIS-DDSM (digitized film) and CMMD (8-bit
  for-presentation FFDM).
- **Baseline:** the unadapted round-1 arms (A: calibrated centre-pixel patch map; B: calibrated GMIC)
  applied to real images.
- **Decisive result:** on a real test split never used for any fitting, a mitigation improves
  lesion-localization (pixel AUROC/PxAP on mass masks) and/or presence AUROC over the unadapted
  model, by a paired test. Real-data calibration is reported as measured, not inferred.

## What the round-1 context implies before any method is chosen

1. **The real test so far did not test what M-SYNTH taught.** M-SYNTH labels are presence and
   location of a spiculated mass. Benign vs malignant AUROC on CBIS/CMMD measures a different task.
   Neither real set contains normal images, so image-level presence AUROC cannot be computed on
   them at all.
2. **The appearance gap has a known physical structure.** M-SYNTH is raw ("For Processing"):
   - Marshall & Bosmans 2022: "The VICTRE platform produces 'For Processing' images".
   - CMMD is for-presentation (vendor-processed, 8-bit).
   - CBIS is digitized film.
   Moriakov 2023 states that vendor processing is undisclosed. It writes a representative processing
   step as raw ↦ (C − log(raw+1))^γ: log compression, inversion, then a gamma. A model trained on raw
   intensities sees a different intensity transfer function from any clinical image.
3. **Round-1 unseen validation showed a size failure in silico.** For 9 mm lesions the map covers
   less than half the lesion (median area ratio 0.45). M-SYNTH's training radii were 5 and 7 mm. Real
   CBIS/CMMD mask sizes have not been tabulated here; the project should compute them from its own
   masks. Any real masses above the trained size range will show this coverage problem independently
   of the domain gap, so read the localization metric stratified by mask size.

## Convergence streams

**A. Realistic physics plus strong randomization is the strongest target-free route (X-ray
evidence, not mammography).**
- SyntheX (Nat Mach Intell 2023) gives the only controlled ablation.
  - Realistic DeepDRR simulation beats naive and heuristic simulation.
  - Strong DR beats regular DR.
  - Realistic simulation + strong DR is "on a par with" CycleGAN + DR and with real-data training.
  - Scaled-up synthetic training beats the real-trained model (p = 0.032).
- SynthSeg (MedIA 2023): full contrast and resolution randomization gives brain-MRI segmentation
  that works across contrasts "without retraining".
- Tobin 2017: even non-realistic textures transfer when variation is wide enough.
- Mammography-specific physics for *what* to randomize is mature but has never been used to train DL:
  - Mackenzie 2012 converts DM images to a target detector's MTF, NPS (electronic, quantum and
    structure noise) and grid response, validated within 0–11% on CDMAM.
  - Badal 2021 lists what MC-GPU models: a-Se depth-of-interaction blur, electronic noise, grid,
    focal spot.

**B. Lesion insertion into real backgrounds is the mammography community's own bridge, and it is
label-preserving by construction.**
- The FDA group's Pezeshk 2017 (TMI) blending tool covers mammography and CT. Its training gains
  were shown on CT nodules.
- Shaheen 2014: readers could not reliably tell inserted 3D mass models from real masses in 2D
  (AUC 0.54 [0.50, 0.66]).
- Van Camp 2025 (JMI, CEM, calcifications): a detector trained only on lesions inserted into real
  backgrounds "detected over 60% of malignant lesions" in real data. Adding the synthetic cases helped
  most when real data were scarce, with a sensitivity plateau of 0.80.
- Cha 2020 (FDA, JMI) used fully simulated MC-GPU mammograms as augmentation and improved FROC on the
  exact CBIS-DDSM test set this project uses (361 images, 378 masses).
- The hybrid route keeps the exact mask, so localization and calibration labels stay known. The
  background, which carries most of the gap, becomes real.

**C. Feature-level and test-time adaptation help accuracy but not calibration.**
- DANN, CyCADA and Tent are the canonical tools.
- In mammography, DoSReMC (held) shows batch-norm layers carry most of the domain dependence.
- Quintana 2024 (ISBI, GE HealthCare) shows contrastive DA across post-processing domains raises
  independent-test AUC from 0.745 to 0.816.
- TransCal (NeurIPS 2020): DA models gain accuracy "at the expense of well-calibrated probabilities".
- Ovadia 2019: temperature-scaled ECE rises with shift.
- So any adaptation step must be followed by a calibration step that also accounts for shift.

**D. Calibration under shift has three target-light recipes.**
- Tomani 2021: perturb the calibration set before fitting.
- Gong 2021: calibrate across multiple calibration domains.
- Park 2020 / TransCal: importance-weight the calibration with unlabelled target data.
- Label-shift re-estimation by EM/BBSE on unlabelled target data is already held (Saerens, Lipton,
  Alexandari, RLSbench). It applies to prevalence only, not covariate shift.
- None of these has been tested on dense maps or on mammography.

## Disclosed contradictions

- **Does realism matter?** Tobin: non-realistic random textures suffice. SyntheX: realistic beats
  naive. *Moderator:* how much the task signal is texture. A subtle mass in parenchyma is a texture
  and contrast signal, so the mammography case sits on SyntheX's side. Keep the physics realistic
  and randomize around it.
- **Randomization vs adaptation.** SyntheX: strong DR ≈ CycleGAN, and ADDA + strong DR is worse.
  DANN/CyCADA benchmarks show adaptation gains. *Moderators:* simulator realism and the availability
  of unlabelled target data. This project has unlabelled real data (CBIS train, CMMD), so both are
  testable. SyntheX predicts no large gap between them.
- **Can CycleGAN be trusted with lesions?** CyCADA adds a semantic-consistency loss for exactly this
  reason. Lee & Nishikawa 2025 (JDI, not kept) use CycleGAN deliberately to add and remove lesions,
  which shows that unconstrained translation changes labels. Pixel translation is not
  label-preserving unless it is constrained or checked.
- **Synthetic alone vs synthetic plus real.** Van Camp: synthetic-only works partly. Synthetic data
  is "most effective when complementing real data". Cha: gains depend on the real:synthetic ratio.
  This project's design forbids real training labels, so it lives in the weaker regime by choice.
  Lesion insertion into *unlabelled* real normals uses real images without real labels, which keeps
  that design.
- **Calibration fix: ensembles vs post-hoc under shift.** Ovadia favours ensembles. Tomani and Gong
  make post-hoc work. *Moderator:* whether the perturbation family covers the real shift. For
  mammography, the processing and detector differences are well characterized (Mackenzie, Moriakov),
  so a physics-based perturbation set is plausible.

## Protocol flags

- **Synthetic test only.** Alfaro Vergara 2025 and Mota 2022 (in-silico DBT) were not kept.
  M-SYNTH's own paper evaluates in silico only. Round 1's calibration claims are also in-silico only,
  as already stated.
- **Cha 2020:** full text not fetched. Checkpoint and operating-point selection, and CBIS patient
  overlap, are unaudited. Its validation set was 120 images, separate from test, per the abstract.
- **Van Camp 2025:** abstract only. It reports internal and external real tests (good). Threshold
  source unaudited.
- **CSAW-S:** test set of 26 images. Use it as a qualitative or secondary localization check only.
- **Moriakov 2023:** arXiv, venue not confirmed. Cite only the processing model it states.
- **Quintana 2024:** 4-page ISBI paper, private data. Split level not audited.
- **This project (pre-emptive):**
  - Do not fit BN statistics, CycleGAN, temperature, prevalence or thresholds on the real test
    patients. Do not select checkpoints on the real test.
  - CBIS-DDSM: build the unlabelled adapt pool from the official *training* split, split by patient.
  - CMMD: split by patient (CC and MLO of one breast must stay together).
  - INbreast, if used: split by patient, not by image.

## Gap map

| Searched for | Found? | Matters? |
|---|---|---|
| Peer-reviewed mammography detector/classifier/map trained **only** on VICTRE/M-SYNTH and tested on real images (PubMed, Europe PMC, OpenAlex, arXiv, Crossref; Semantic Scholar empty) | **No.** Closest: Cha 2020 (mixture), Van Camp 2025 (CEM, calcifications, real backgrounds) | **Yes.** There is no published baseline; round 2's real number is new evidence |
| Transfer of **pixel-level calibration** from synthetic to real (any modality) | No | **Yes.** Real-data map calibration is unprecedented; it must be measured, not claimed |
| Physics-informed detector or processing emulation used as **DL augmentation** in mammography | No reputable DL paper. The physics exists (Mackenzie 2012) but for observer studies | Yes. A cheap, novel arm |
| Lesion insertion into real 2D mammograms for DL mass detection, peer-reviewed, with real test | Only indirect: Pezeshk (CT), Shaheen (realism), Van Camp (CEM calcifications). GAN insertion papers are lower tier | Yes. A hybrid-insertion arm would be new for masses |
| UDA from synthetic to real in mammography | None reputable. Real↔real only: Quintana (processing), DoSReMC (held), Nguyen 2026 IEEE Access (film ↔ FFDM, abstract) | Moderate |
| Public raw+processed paired mammograms with lesion masks | Not found (OPTIMAM is restricted; Verboom and Moriakov use private pairs) | Moderate. Processing emulation cannot be fitted on paired data; it must be randomized |
| Real datasets with normals + lesion masks | CDD-CESM (751 normals, masks), VinDr (held; boxes + BI-RADS 1), EMBED (ROIs; access-controlled), CSAW-S (cancer masks, no normals stated), INbreast (dataset facts unverified) | Yes. Needed to test presence at all |

## Search record (reproducibility)

- **Library (`sypy find`):** sim-to-real; VICTRE; in silico; lesion insertion; domain adaptation;
  domain randomization; INbreast; synthetic mammography; CycleGAN; test-time adaptation; calibration
  domain shift; uncertainty dataset shift; calibration; vendor; harmonization; simulation;
  tomosynthesis; Garrucho; batch normalization; MammoDG; CBIS-DDSM; VinDr; augmentation; label shift;
  pseudo-label; EMBED; CMMD; Moreira; adversarial; Ganin; SimGAN; Unberath; Pezeshk; Ovadia; Tomani;
  TransCal; Billot. Hits were already-held papers only (M-SYNTH, DoSReMC, Garrucho DG, MammoDG,
  label-shift set, calibration set, CBIS, VinDr).
- **Internet (paper-search MCP only):**
  - `search_papers` (pubmed, openalex, europepmc, arxiv, crossref, semantic) on: VICTRE / in-silico
    mammography DL training; lesion insertion into real mammograms; SyntheX; DBT in-silico training
    tested on clinical images; seamless lesion insertion; UDA mammography mass detection; raw vs
    processed vendor processing; M-SYNTH robustness; Sizikova/Badano synthetic data; SynthSeg; Tent;
    Ovadia; calibrated prediction under covariate shift; TransCal; post-hoc calibration under domain
    drift; INbreast; CycleGAN vendor translation; domain randomization; Mackenzie detector
    conversion; hybrid lesion images for AI evaluation; Shaheen 3D mass models; CDD-CESM; CSAW-S;
    EMBED; CyCADA; DANN; AI threshold recalibration across vendors; simulated dose reduction and AI.
  - `search_pubmed` with Boolean in-silico/VICTRE × mammography/DBT × DL × clinical, and lesion
    insertion × DM/DBT × DL.
  - `search_arxiv` free-text queries returned off-topic results. Semantic Scholar search returned 0
    for every query this session (that source returned nothing; it is not evidence of absence).
- **Inclusion:** mammography/DBT or X-ray sim-to-real with a real-data test; or a canonical top-venue
  method (DR, UDA, TTA, calibration under shift); or a real dataset with masks or normals.
- **Exclusion:** synthetic-only tests, MDPI/Frontiers/low-tier application papers, theses, papers
  already held.
- **Fetch:** `download_arxiv`, `download_hal` and `download_semantic` (publisher OA links) only.
  - PMC-hosted PDFs returned HTTP 403 through Semantic Scholar's link. Recorded as
    `none — fetch failed`.
  - `download_with_fallback` was **not** used because it can fall through to Unpaywall.
  - No Unpaywall query, no e-mail sent to any service, no Sci-Hub.
