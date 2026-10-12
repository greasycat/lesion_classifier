# Literature matrix: round 2, generalization and overfitting gap fill

One row per paper. Survey date 2026-10-11.
- **Grade:** A = top venue, full text read; B = reputable venue, abstract only or full text of
  moderate relevance; C = preprint or low-tier venue, or a supporting tool/guideline.
- **Text:** F = full text read; Ab = abstract only (PDF fetch failed or paywalled; the cited claim is
  in the abstract); F(pre) = full text of the arXiv/medRxiv version, cited claim checked there.
- Sim-to-real papers are in `../literature_matrix.md` and are not repeated here. Papers already in the
  library are marked with their id and are not re-surveyed. They are listed only where this scope
  leans on them.

## 1. How big is the internal-to-external drop?

| Paper | Venue | Text | Design | Metric | Key finding (verbatim or close) | Grade |
|---|---|---|---|---|---|---|
| Yu, Mohajer, Eng 2022 (doi 10.1148/ryai.210064) | Radiol AI | Ab | Systematic review: 83 studies, 86 DL radiology algorithms with external validation, 2015 to 2021 | Internal minus external AUC/accuracy | "70 of 86, 81%" showed some drop; "42 of 86, 49%" a drop of ≥0.05; "21 of 86, 24%" a drop of ≥0.10. "No study characteristics were found to be associated with the difference" | B |
| Kim et al. 2019 (doi 10.3348/kjr.2019.0025) | Korean J Radiol | Ab | 516 imaging-AI diagnostic studies, 2018 | Design features | "only 6% (31 studies) performed external validation". None of the 31 combined cohort design, multiple institutions and prospective collection | B |
| **Wang X et al. 2020** (doi 10.1016/j.jacr.2020.01.006) | J Am Coll Radiol | Ab | 6 mammogram classifiers trained on DDSM (or DDSM + others), tested on INbreast, MIAS and a private set (UKy) | AUROC | Published models reported validation AUROC 0.88 to 0.95. On the three external sets all six fell to "between 0.44 ... and 0.65". **Closest public-dataset analogue to this project** | B |
| Schaffter et al. 2020, DREAM (doi 10.1001/jamanetworkopen.2020.0265) | JAMA Netw Open | Ab | Crowdsourced challenge (126 teams). Trained on KPW (US), then a second independent cohort from Karolinska (Sweden) | AUC; specificity at radiologist sensitivity | Top algorithm AUC 0.858 (US) and 0.903 (Sweden). No single algorithm beat radiologists. The ensemble + radiologist reached AUC 0.942 | B |
| **Hsu et al. 2022** (doi 10.1001/jamanetworkopen.2022.42343) | JAMA Netw Open | Ab | DREAM challenge ensemble (CEM), retrospective external test at UCLA: 37,317 exams, 26,817 women | AUROC; subgroup sensitivity and specificity | CEM AUROC 0.85 at UCLA vs 0.90 (KPW) and 0.92 (Karolinska). CEM+R had lower sensitivity in women with prior breast cancer (0.596 vs 0.850) and lower specificity in Hispanic women. The authors call it underspecification | B |
| Salim et al. 2020 (doi 10.1001/jamaoncol.2020.3321) | JAMA Oncol | Ab | 3 commercial AI CAD systems, Stockholm case-control (739 cancers, 8,066 controls) | AUC; sensitivity at radiologist specificity | AUC 0.956 / 0.922 / 0.920. At first-reader specificity (96.6%), sensitivity 81.9 / 67.0 / 67.4%. Products differ a lot on the same external data | B |
| Anderson et al. 2022 (doi 10.1016/j.jacr.2021.11.008) | J Am Coll Radiol | Ab | Systematic review of independent external validation of screening-mammography AI: 13 studies | AUC, QUADAS-2 | Most studies had risk of bias or applicability concerns for patient selection (69%) and reference standard (69%). Only two used registry-linked ground truth | B |
| Freeman et al. 2021 (doi 10.1136/bmj.n1872) | BMJ | Ab | Systematic review of test accuracy: 12 studies, 131,822 women | Accuracy vs radiologists | "34 (94%) of 36 AI systems ... were less accurate than a single radiologist". "Promising results in smaller studies are not replicated in larger studies" | B |
| de Vries et al. 2023 (library `72581fefb7cd`; doi 10.1148/ryai.220146) | Radiol AI | F | One commercial AI (Mia) on 55,916 Scottish screening attendees across mammography units and software versions | Recall rate, sensitivity | "The prespecified threshold resulted in high recall rates (48.3%)", 13.0% after local threshold calibration. A system software upgrade gave "a threefold increase in the recall rate". Calibrated on Selenia, failed on Selenia Dimensions | A |
| Gabbualoy et al. 2026 (library `1669e4404b05`; doi 10.3390/s26123911) | Sensors (MDPI) | F | 5 backbones fine-tuned on CBIS-DDSM, tested on CMMD, DMID, MIAS; 3 seeds; paired DeLong + BH-FDR | AUC, ECE | "consistent AUC drops of 0.165 to 0.320 for every model". Temperature scaling gave "0.01 to 0.05 absolute" ECE improvement and "did not restore clinically acceptable calibration". **Same train/test datasets as this project** | C (venue) |
| Koh et al. 2021, WILDS (arXiv 2012.07421) | ICML | F | Benchmark; Camelyon17-WILDS = tumour patches across hospitals | ID vs OOD accuracy | Camelyon17: ID 93.2 (5.2) vs OOD 70.3 (6.4). Tuning on ID val gave OOD 65.8; tuning on OOD val gave 70.3. Large seed variance OOD | A |

## 2. Shortcut learning and spurious confounds

| Paper | Venue | Text | Design | Metric | Key finding | Grade |
|---|---|---|---|---|---|---|
| Geirhos et al. 2020 (doi 10.1038/s42256-020-00257-z; arXiv 2004.07780) | Nat Mach Intell (perspective) | F(pre) | Conceptual. i.i.d. vs o.o.d. test sets | — | "Shortcuts are decision rules that perform well on standard benchmarks but fail to transfer to more challenging testing conditions". Recommends o.o.d. tests as the way to expose them | A |
| **Zech et al. 2018** (doi 10.1371/journal.pmed.1002683) | PLoS Med | F | Pneumonia CNNs on 158,323 CXRs from NIH, Mount Sinai (MSH), Indiana (IU); site-prevalence manipulation | AUC, DeLong | CNNs detected the hospital system for "99.95% NIH ... and 99.98% MSH" images. "Laterality labels were particularly influential". Prevalence differed (MSH 34.2% vs NIH 1.2%), so "merely sorting by hospital system achieved an AUC of 0.861". Pooled MSH+NIH: internal AUC 0.931, IU external 0.815 | A |
| **DeGrave, Janizek, Lee 2021** (doi 10.1038/s42256-021-00338-7) | Nat Mach Intell | F | COVID CXR models where **positives and negatives come from different sources** ("near worst-case confounding"); saliency maps + generative counterfactuals | AUC internal vs external | Internal AUC 0.992 / 0.995, external 0.76 / 0.70: "half of the models' predictive performance is lost". Saliency falls on laterality tokens and image borders. "evaluation of a model on external data is insufficient to ensure AI systems rely on medically relevant pathology" | A |
| Badgeley et al. 2019 (doi 10.1038/s41746-019-0105-1) | npj Digit Med | F | Hip-fracture CNN on 17,587 radiographs; also predicted 5 patient traits and 14 process variables from the image | AUC, DeLong | Scanner model was predicted from the image at AUC 1.00. On a test set balanced across patient and process variables, fracture AUC fell to "0.52, 95% CI 0.46–0.58" | A |
| Roberts et al. 2021 (doi 10.1038/s42256-021-00307-0) | Nat Mach Intell | F | Systematic review: 62 COVID imaging-ML papers after quality screening | Risk of bias | None was of potential clinical use. Names "Frankenstein datasets" (datasets assembled from other datasets) and paediatric pneumonia controls, so a model "is merely detecting children versus adults" | A |
| Oakden-Rayner et al. 2020 (doi 10.1145/3368555.3384468; arXiv 1909.12475) | ACM CHIL | F(pre) | Hidden-stratification measurement: schema completion, error auditing, clustering | Subset performance | Hidden subsets can cause "performance differences of up to 20% on clinically important subsets". Occurs with low prevalence, poor label quality, subtle features, spurious correlates | A |
| **Compton et al. 2023** (arXiv 2308.04431) | arXiv (MLHC submission; venue not confirmed) | F | 4 public CXR datasets × 9 labels; one-hospital vs two-hospital training | Worst-group accuracy | "in 43% of settings, a model trained on data from two hospitals has poorer worst group accuracy over both hospitals than a model trained on just a single hospital's data". Prevalence balancing "is not always an effective strategy" | C |
| **Hajishafiezahramini et al. 2026** (arXiv 2607.15416) | arXiv (preprint) | F | Screening set NLBSD plus CBIS-DDSM and CMMD positives; frozen Mammo-CLIP linear probe; patient-level splits | AUC, DeLong + Holm | Adding external positives lowered AUC from 0.737 to 0.620–0.644 in every configuration. Dataset-of-origin probe: macro AUC 0.9998, per-class 99.7 / 98.8 / 100.0% "despite identical preprocessing and normalization". Notes CBIS-DDSM and CMMD "contain no normal screening cases" | C |
| Brown et al. 2023 (doi 10.1038/s41467-023-39902-7) | Nat Commun | F | ShorT: vary the gradient scaling of an attribute head in a multitask net; relate attribute encoding to subgroup performance | Fairness gap vs encoding | Gives a direct test for shortcutting on a known attribute. Also shows cases "when shortcutting is not responsible for unfairness" | A |
| Gichoya et al. 2022 (doi 10.1016/S2589-7500(22)00063-2; arXiv 2107.10356) | Lancet Digit Health | F(pre) + Ab | Race prediction from CXR, CT, mammograms, and others | AUC | Mammography race AUC 0.81 (published abstract; preprint table 0.82 image / 0.84 study). The ability persists under corruption and cropping. Hidden attributes are encoded in mammograms | A |

## 3. Evaluation overfitting, leakage, test size, underspecification, calibration

| Paper | Venue | Text | Design | Metric | Key finding | Grade |
|---|---|---|---|---|---|---|
| **D'Amour et al. 2022** (arXiv 2011.03395; JMLR) | JMLR | F | Stress tests across CV, medical imaging (retinal, dermatology), NLP, EHR | Variation across seeds on stress tests | Predictors "identical up to their random seed can produce predictors that encode distinct shortcuts". Retinal models differing only in seed have "nearly identical" calibration on cameras 1–4 but "qualitatively different" calibration on held-out camera 5 | A |
| Miller et al. 2021, Accuracy on the line (arXiv 2107.04649) | ICML | F | ID vs OOD accuracy across many models and shifts | Linear fit of OOD on ID accuracy | OOD accuracy is strongly correlated with ID accuracy for most shifts. Camelyon17-WILDS (hospital shift) is a named exception: "OOD accuracy is highly variable across the spectrum of ID accuracies, and there is no precise linear trend" | A |
| **Varoquaux & Cheplygina 2022** (doi 10.1038/s41746-022-00592-y) | npj Digit Med | F | Review + analysis of 8 Kaggle medical-imaging challenges (public vs private leaderboard) | Evaluation noise vs winner gap | In 5 of 8 challenges, "the evaluation noise is worse than the winner gap". Best practices: separate test data "from the start"; select hyperparameters "without ever using data from the test set"; test set of "at least several hundreds samples, ideally thousands", with CIs; report variability from random seeds | A |
| Varoquaux 2018 (doi 10.1016/j.neuroimage.2017.06.061; arXiv 1706.07581) | NeuroImage | F | Simulations + neuroimaging cross-validation | Accuracy error bars | Sample sizes give "large error bars, eg ±10% for 100 samples". "The standard error across folds strongly underestimates them" | A |
| Maier-Hein et al. 2018 (doi 10.1038/s41467-018-07619-7; arXiv 1806.02051) | Nat Commun | F(pre) | All biomedical image analysis challenges to 2016 | Ranking robustness (bootstrap) | Median test cases per task: 20. Under bootstrap, the winner stays the winner for only 21% (DSC), 11% (HD), 9% (HD95) of 2015 segmentation tasks | A |
| Recht et al. 2019 (arXiv 1902.10811) | ICML | F | New CIFAR-10 / ImageNet test sets | Accuracy | Drops of 3–15% (CIFAR-10) and 11–14% (ImageNet). "the accuracy drops are not caused by adaptivity", but by slightly harder images. Bounds how much test reuse alone explains | A |
| **Yagis et al. 2021** (doi 10.1038/s41598-021-01681-w) | Sci Rep | F | Slice-level vs subject-level CV for 2D CNNs on brain MRI | Accuracy | Slice-level splits inflated accuracy by 29–55%. With random labels: "about 96% ... (slice-level split) and 50% accuracy (subject-level split)" | A |
| Kapoor & Narayanan 2023 (doi 10.1016/j.patter.2023.100804; arXiv 2207.07048) | Patterns | F(pre) | Survey of leakage in ML-based science | — | Leakage found in 17 fields; "taxonomy of 8 types of leakage". Proposes model info sheets | A |
| Van Calster et al. 2019 (doi 10.1186/s12916-019-1466-7) | BMC Med | F | STRATOS position paper | Calibration-in-the-large, slope, curves | "At external validation, calibration curves require sufficiently large samples". A slope < 1 means risks are too extreme | A |
| Riley et al. 2021 (doi 10.1002/sim.9025) | Stat Med | Ab | Sample-size formulas for external validation (binary outcome) | O/E, calibration slope, C, net benefit | Worked example (event rate 0.018): "at least 9835 participants (177 events)", "driven by the calibration slope criterion, which we anticipate will often be the case" | B |

## 4. Mitigations with evidence

| Paper | Venue | Text | Method | Metric | Key finding | Grade |
|---|---|---|---|---|---|---|
| **Gulrajani & Lopez-Paz 2021, DomainBed** (arXiv 2007.01434) | ICLR | F | 9 DG algorithms × 7 datasets × 3 model-selection rules | Accuracy | "when carefully implemented, empirical risk minimization shows state-of-the-art performance across all datasets". Test-domain ("oracle") selection must be disclosed as such: "Researchers should disclaim any oracle-selection results" | A |
| Zhang H et al. 2021 (doi 10.1145/3450439.3451878; arXiv 2103.11163) | ACM CHIL | F | 8 DG methods on multi-site CXR and EHR | OOD performance | DG methods "do not consistently achieve significant gains in out-of-distribution performance over empirical risk minimization on real-world medical imaging data" | A |
| Zhang L et al. 2020, BigAug (doi 10.1109/TMI.2020.2973595) | IEEE TMI | Ab | Stacked augmentation (n = 9 transforms) on a single source domain; prostate, LA, LV; MRI and ultrasound | Dice drop to unseen domain | Source-to-unseen drop: BigAug 11%, conventional augmentation 39%, CycleGAN DA 25% | B |
| Tellez et al. 2019 (doi 10.1016/j.media.2019.101544; arXiv 1902.06543) | Med Image Anal | F(pre) | Stain augmentation vs normalization; 4 tasks, 9 labs; train one centre, test others | AUC | "any type of stain color augmentation, i.e. HSV or HED transformation, should always be used". Augmentation can be combined with network-based normalization. Classical normalizations did not beat grayscale | A |
| Karani et al. 2021 (doi 10.1016/j.media.2020.101907; arXiv 2004.04668) | Med Image Anal | F(pre) | Test-time adaptation of a shallow image-normalization CNN, guided by a denoising-autoencoder label prior | Dice, multi-centre MRI | Per-image TTA "consistently provides performance improvement" across brain, heart, prostate | A |
| Garrucho et al. 2022 (library `4e7b28dfda24`) | Artif Intell Med | (held) | Single-source DG pipeline for mass detection, 5 unseen domains | — | Already held and covered in round-1 lits. Cited here only as the mammography DG reference | — |

## 5. Reporting and validation standards

| Paper | Venue | Text | Scope | Key point attributed (abstract-level only) | Grade |
|---|---|---|---|---|---|
| Park & Han 2018 (doi 10.1148/radiol.2017171920) | Radiology | Ab | Methodological guide to clinical evaluation of imaging AI | Explains spectrum and prevalence effects, and "the importance of using an adequate external dataset obtained from a well-defined clinical cohort to avoid overestimating the clinical performance as a result of overfitting ... and spectrum bias" | B |
| Tejani et al. 2024, CLAIM 2024 Update (doi 10.1148/ryai.240300) | Radiol AI | Ab | Reporting checklist for imaging AI | Existence and scope confirmed only. **Individual items not verified here** (full text not fetched) | C (guideline) |
| Collins et al. 2024, TRIPOD+AI (doi 10.1136/bmj-2023-078378) | BMJ | Ab | Reporting guideline for prediction models (regression or ML) | 27-item checklist that "supersedes the TRIPOD 2015 checklist". **Individual items not verified here** | C (guideline) |

## Dropped or not kept (logged)

- Banerjee et al. 2023, "'Shortcuts' causing bias in radiology AI" (JACR, doi 10.1016/j.jacr.2023.06.025):
  exists, but no abstract was returned and the PDF fetch returned HTML. Nothing could be attributed, so it
  was **dropped (gray zone)**.
- Mongan et al. 2020, CLAIM original (doi 10.1148/ryai.2020200029): superseded by the 2024 update, and
  the abstract returned was truncated. Not kept.
- Godau et al. 2025 MedIA, prevalence shift: the MICCAI 2023 version is already held (`6e5782e0c5d6`).
- Ciurescu et al. 2026, Diagnostics meta-analysis (pooled AUC 0.890, I² 97.4%): MDPI, recent, not read in
  full. Noted, not kept.
- Ochman et al. 2026, Diagnostics review of AI reporting guidelines (recommends CLEAR, CLAIM 2024): MDPI.
  Not kept.
- Otálora et al. 2019 (Front Bioeng, DANN vs stain normalization): lower tier; Tellez covers the same
  question. Not kept.
- Jia et al. 2026 (arXiv, Mirai phenotypes including clip shortcuts): arXiv only, abstract only, risk model
  not detection. Not kept.
- Teney et al. 2022 (underspecification method): D'Amour covers the concept. Not kept.
- Wang Y et al. 2024 AAAI (lost DG attributed to too few training domains): theoretical, not read. Not
  kept.
