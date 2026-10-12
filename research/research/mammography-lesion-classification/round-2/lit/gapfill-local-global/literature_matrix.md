# Literature matrix — round 2, local vs global gap fill

One row per paper. Scope: what local (patch, receptive-field-limited) and global (whole-breast,
context, bilateral, temporal) image information each contribute to mass detection and localization,
in models and in human readers.

- **Grade:** A = top venue with full text read; B = reputable venue, abstract-level or full text of
  moderate relevance; C = preprint, workshop/proceedings, or tangential.
- **Text:** F = full text read; Ab = abstract only (PDF fetch failed or paywalled).
- **Held** = already in the library from round 1; listed in §0 with the numbers re-read for this
  question, and not re-filed. Library ids in backticks.

## 0. Held papers re-read for this question (not new keepers)

| Paper | Library id | What it shows about local vs global (re-read from the PDF) |
|---|---|---|
| Shen Y. et al. 2021, GMIC, MedIA 68:101908 | `01b1d59f506f` | Ablation (Table 2, GMIC-ResNet-18, NYU test, image-level AUC malignant / benign): global module only 0.892 / 0.776; local patches only 0.897 / 0.778; average 0.905 / 0.785; learned fusion 0.913 / 0.791. Table 3: if the local module gets **random** patches instead of saliency-chosen ones, AUC(M) falls to 0.629. Saliency-map DSC is low (0.228 malignant at top-3% pooling, Table 4). Global and local are each nearly as good alone at image level; the global map's job is to pick where the local net looks |
| Wu N. et al. 2020, arXiv 2009.09282 (local + global for biopsied lesions) | `beb0a13bca99` | Lesion-level benign vs malignant on 600 test lesions: local patch net 0.778; global saliency maps alone 0.695 ("global context alone was not highly" informative); patch + saliency + location 0.799 (best). Global context adds about +0.02 AUC on top of local |
| Liu K. et al. 2021, GLAM, MIDL | `84e57e5ae2b7` | Global saliency selects patches, local net segments them at high resolution (round-1 PxAP convention) |
| Park J. et al. 2024, 3D-GMIC, IEEE TMI | `1110f6f1d13f` | GMIC idea carried to DBT volumes (round-1 gap-fill) |
| Shen L. et al. 2019, Sci Rep (round-1 source of truth) | `1994a4ab424b` | Patch classifier → whole-image classifier. This is the DL model Gandomkar 2021 (below) combined with the human gist signal |
| Wu N. et al. 2019, IEEE TMI (DMV-CNN) | round-1 row 3 | Its single-breast classifier is the DNN that Raat 2023 (below) tested on "global-signal" mammograms |
| Garrucho L. et al. 2022, Artif Intell Med | round-1 gap-fill | Abstract: mass-detection domain shift analysed by breast density, **mass size**, age and malignancy |

## 1. Context, bilateral and temporal information in mass detection (mammography models)

| Paper | Venue | Text | Method | Metric | Key finding (verbatim or close) | Grade |
|---|---|---|---|---|---|---|
| Kooi & Karssemeijer 2017 (doi 10.1117/1.JMI.4.4.044501; arXiv 1703.07715) | J Med Imaging 4(4):044501 | F | Candidate patch CNN (250×250 px = 5 cm at 200 µm). Adds the **contralateral** or **prior** patch at a linearly mapped location: (1) two-stream fusion CNN, (2) CNN features + gradient-boosted trees | ROC AUC on candidates, bootstrap CI | Baseline 0.87 [0.853, 0.893]. Symmetry, fusion: 0.895 [0.877, 0.913]: "significant difference at high specificity on the interval [0, 0.2], p = 0.02 ... but no significant difference on the full AUC (p = 0.14)". Temporal: 0.884, "improvements were consistent" but "not found to be significant" | A |
| Liu Y. et al. 2022, AGN (doi 10.1109/TPAMI.2021.3085783; arXiv 2105.10160) | IEEE TPAMI 44(10):5947 | F | Mask R-CNN + bipartite graph (ipsilateral CC↔MLO) + inception graph (bilateral) | Recall at FPs/image (R@t) on DDSM and in-house | Table 9, DDSM R@0.5: single-view Mask R-CNN 84.0; + bilateral IGN 85.6; + ipsilateral BGN 86.2; both 87.6. In-house R@0.5: 76.7 → 82.0. No CI or test reported for the ablation | A |
| Wang X. et al. 2023, DisAsymNet (doi 10.1007/978-3-031-43990-2_6; arXiv 2307.02935) | MICCAI 2023 (LNCS) | F | Bilateral asymmetry transformer + self-adversarial disentanglement of the "normal" breast; **synthesizes asymmetry by pasting DDSM tumours into normal bilateral pairs** | AUC with 95% CI; weakly supervised localization TIoU | DDSM abnormal AUC: single-view ResNet-18 0.768 (0.740–0.797) vs DisAsymNet 0.845 (0.822–0.868). Weakly supervised localization on DDSM, mean TIoU: ResNet-18 7.9% vs 19.2%; INbreast 21.4% vs 60.0% | B |
| Yang Z. et al. 2021, MommiNet-v2 (doi 10.1016/j.media.2021.102204) | Med Image Anal | Ab | HRNet tri-view network: bilateral + ipsilateral analysis at once | Mass detection on DDSM + in-house | Abstract: radiologists "use both" bilateral and ipsilateral analysis; MommiNet-v2 "can simultaneously perform bilateral and ipsilateral analysis" and reports state-of-the-art detection. Ablation numbers not read | B |
| Wei J. et al. 2011 (doi 10.1118/1.3560462) | Med Phys | Ab | Pre-DL CAD: single-view detection, then ipsilateral two-view fusion (FP reduction) + bilateral fusion (asymmetry), decision tree | Breast-based FROC; FPs from 200 normals; JAFROC | Sensitivity at 0.5 / 1.0 FP per image: single-view 58% / 77% → four-view 76% / 87%, "statistically significant (p < 0.0001) by JAFROC" | B |

## 2. Local features, texture vs shape, receptive field (models)

| Paper | Venue | Text | Method | Metric | Key finding | Grade |
|---|---|---|---|---|---|---|
| Brendel & Bethge 2019, BagNet (arXiv 1904.00760) | ICLR 2019 | F | ResNet-50 variant restricted to small patches (9, 17, 33 px); class evidence is summed over patches "without taking into account their spatial ordering" | ImageNet top-5; part-interaction analysis | 87.6% top-5 with 33×33 px patches; AlexNet-level with 17×17. "VGG-16 exhibits few interactions between image parts spaced by more than 30 pixels." Deeper nets show more interaction | A |
| Geirhos et al. 2019 (arXiv 1811.12231) | ICLR 2019 | F | Texture–shape cue-conflict images; Stylized-ImageNet training | Shape-bias fraction vs humans | ImageNet CNNs "strongly biased towards recognising textures rather than shapes". Training on Stylized-ImageNet gives a shape bias, better robustness to distortions and better detection transfer | A |
| Hermann, Chen & Kornblith 2020 (arXiv 1911.09071) | NeurIPS 2020 | F | Controlled training-factor study of texture bias | Shape bias, OOD accuracy | "random-crop augmentation increases texture bias"; less aggressive crops + colour/noise/blur augmentation gives shape-majority classification and better OOD accuracy. Texture bias comes mostly from data and augmentation, not architecture | A |
| Burgert et al. 2025 (arXiv 2509.20234) | NeurIPS 2025 | F | Suppress global shape, local shape (patch shuffle), texture (bilateral filter) or colour, separately | Accuracy drop per suppression | ImageNet CNNs are "not inherently texture-biased but predominantly rely on local shape features". On MedMNIST (path, retina, blood, derma, chest) reliance "varies substantially across datasets" | B |
| Luo et al. 2016, effective receptive field (arXiv 1701.04128) | NIPS 2016 | F | Theory + measurement of gradient influence of input pixels on an output unit | ERF size | The ERF "has a Gaussian distribution and only occupies a fraction of the full theoretical receptive field"; it starts small and grows during training | A |
| Makino et al. 2022 (doi 10.1038/s41598-022-10526-z; arXiv 2011.14036) | Sci Rep 12 | F | Gaussian low-pass filtering of screening mammograms; reader study vs NYU DNNs; subgroups microcalcification vs soft-tissue lesion (mass, asymmetry, distortion) | Change in predictive confidence vs filter severity | "for soft tissue lesions, we found that humans are invariant to low-pass filtering, while DNNs are sensitive". The high-frequency components used only by DNNs lie "outside of the regions found most suspicious by radiologists". Seen only with subgroup analysis | A |
| Oh, Kim & Ryu 2024 (doi 10.1038/s41598-024-58382-3) | Sci Rep 14 | F | CNN vs ViT on CheXpert, ChestX-ray14, ISIC2017: corruption, translation, occlusion, shape-only / texture-only lesions | AUC change | "CNNs learn higher frequency features, whereas ViT learns lower ones ... ViT actively utilizes shape information"; ViT degrades less under occlusion. No mammography | B |

## 3. Human readers: global gist and global-to-local search

| Paper | Venue | Text | Method | Metric | Key finding | Grade |
|---|---|---|---|---|---|---|
| Evans et al. 2013 (doi 10.3758/s13423-013-0459-3) | Psychon Bull Rev | F | Radiologists and cytologists, 250–2,000 ms presentations, then localize on a blank outline | d′ | Above chance at all durations (radiologists d′ ≈ 1; cytologists ≈ 1.2; naive ≈ 0.25); localization was at chance, "suggesting that categorization was based on a global signal" | A |
| Evans et al. 2016 (doi 10.1073/pnas.1606187113) | PNAS 113(37) | Ab | Brief presentation with spatial-frequency, symmetry and size manipulations; contralateral-normal breast | d′, localization | d′ ≈ 1 at half a second but "at chance in localizing"; signal "stronger in the higher spatial frequencies"; not dependent on left–right symmetry; present in the **contralateral normal breast**; "not ... a simple assessment of breast density" | A (Ab) |
| Brennan et al. 2018 (doi 10.1038/s41598-018-26100-5) | Sci Rep 8:8717 | F | 23 radiologists, 200 unilateral CC images, 500 ms, then breast-shaped mask; recall rating 0–100; 5 categories × 40 | Per-reader AUC vs Normal; Wilcoxon signed-rank vs 0.5 | Median AUC − 0.5: Cancer 0.313, Contra 0.148, Prior-Vis 0.142, Prior-Invis 0.055 (all above chance). Gist strength not associated with density, lesion type, **lesion size** or position (Kruskal–Wallis, Table 4) | A |
| Evans, Culpan & Wolfe 2019 (doi 10.1259/bjr.20190136) | Br J Radiol | F | 59 observers, bilateral priors 3 years before visible cancer, 500 ms | d′, AUC | Small but significant: d′ ≈ 0.21–0.22, AUC ≈ 0.54; correlated with cases read per year; not explained by density | B |
| Chin et al. 2018 (doi 10.1186/s41235-018-0123-6) | Cogn Res Princ Implic | F | Upright vs inverted bilateral mammograms (1,000 ms) and faces; experienced radiologists vs residents | d′ | Experienced radiologists show an inversion effect for mammograms; residents do not. Rapid normal/abnormal discrimination is "a form of learned, holistic processing" | B |
| Kundel et al. 2007 (doi 10.1148/radiol.2422051997) | Radiology 242 | Ab | Eye tracking, 9 readers, 20 normal + 20 subtle cancers | Time to first fixation; ROC d_a | Median time to fixate a cancer 1.13 s; d_a linearly related to time to first fixation, r² = 0.81. Rapid first fixation is "evidence for a global perceptual process" that pinpoints location | A (Ab) |
| Park H.-B. et al. 2023 (doi 10.1117/1.JMI.10.S1.S11911) | J Med Imaging 10(S1) | Ab | 500 ms then 2,500 ms presentation; dual-trace signal detection model of ROC (continuous-global + discrete-local) | Hierarchical Bayesian DTSD | Expertise shows "largely in a continuous-global component" at 500 ms; the gain at the second viewing is "driven by better processing of discrete-local information" while global processing "remained saturated" | B |
| Sheridan & Reingold 2017 (doi 10.3389/fpsyg.2017.01620) | Front Psychol (review) | F | Review of holistic-processing evidence | — | Global impression guides subsequent search (global-focal model, Nodine & Kundel 1987). Flags Litchfield & Donovan 2016 as evidence against an initial-glimpse benefit | C |
| Gandomkar et al. 2023 (doi 10.1371/journal.pone.0284605) | PLoS One | Ab | 39 radiologists rate the same images twice at 500 ms | ICC, kappa | Intra-reader reliability poor to moderate; inter-reader ICC 0.31. "the absence of an abnormal gist does not reliably signal a normal case" | B |
| Siviengphanom et al. 2024 (doi 10.1093/bjr/tqad025) | Br J Radiol | Ab | 130 hand-crafted **global** radiomic features predict averaged high- vs low-gist images (13 observers, 4,191 CC images), random forests, 10-fold CV | AUC | AUC 0.69 (Cancer) to 0.84 (Prior-Visible); key features cluster shade, SD, skewness, kurtosis, range | B |

## 4. Human–model link: does model evidence match or help readers?

| Paper | Venue | Text | Method | Metric | Key finding | Grade |
|---|---|---|---|---|---|---|
| Gandomkar et al. 2021 (doi 10.1038/s41598-021-99582-5) | Sci Rep 11 | F | Exp. 1: 19 radiologists, gist (500 ms) vs normal reading. Exp. 2: 53 radiologists' gist scores combined with the **Shen 2019 patch-based DL score** by SVM, leave-one-out CV | rm-corr; AUC with CI | Gist vs full-read correlation: cancers rm-corr 0.012 (p = 0.82), normals 0.238. AUC: average-reader gist 0.76 (0.62–0.86), DL 0.79 (0.63–0.89), SVM 0.88 (0.79–0.94). Gist carries evidence the local-patch DL model lacks | A |
| Raat, Kyle-Davidson & Evans 2023 (doi 10.1186/s41235-022-00457-8) | Cogn Res Princ Implic | F | Naive observers trained on normal / obvious / subtle / **global-signal** (contralateral or prior) mammograms; compared with the Wu 2019 single-breast DNN, with and without heatmaps | d′; DNN AUC; Spearman | Learners improved on global-signal images (poorly retained). The DNN separated obvious/subtle cancers from normals but "AUC dropped considerably for the global mammograms"; heatmap version better. "The human visual system can tune itself to complex global signals not easily captured by current deep neural networks" | B |
| Rodríguez-Ruiz et al. 2019 (doi 10.1148/radiol.2018181371) | Radiology 290(2) | Ab | 14 radiologists, 240 exams, MRMC, with vs without AI giving **local** region scores on click, lesion marks and an exam score | AUC, sensitivity, reading time | AUC 0.89 vs 0.87 (p = .002); sensitivity 86% vs 83% (p = .046); reading time unchanged | A (Ab) |
| Gommers et al. 2025 (doi 10.1148/radiol.243688) | Radiology 316(1) | Ab | 12 radiologists, 150 exams, eye tracking, with vs without AI region suspicion scores (1–100) | AUC; fixation coverage; time to first lesion fixation | AUC 0.93 → 0.97 (p < .001). Breast fixation coverage fell (11.1% → 9.5%), fixation time on the lesion rose (4.4 → 5.4 s), time to first lesion fixation did not change (3.4 vs 3.8 s, p = .13) | A (Ab) |

## Dropped or not kept (logged)

- **Adamo, "Human-Centered Explainable AI ..." (library `4f01b65f4004`):** a letter of intent, not
  a paper. It cannot be cited as evidence. It is relevant project context, since it argues saliency
  heatmaps "do not match how radiologists read images".
- **Liu Y. et al. 2019, contrasted bilateral network (MICCAI, doi 10.1007/978-3-030-32226-7_53):**
  exists, but no PDF or abstract was obtained. Superseded by AGN (same group, TPAMI).
- **Jung et al. 2018 RetinaNet/FPN on INbreast (PLoS One):** multi-scale detector, but it has no
  size-stratified or context ablation. Off-question.
- **Bilalić et al. 2022 (chest X-ray holistic processing, Cogn Res):** not mammography. Consistent
  with Chin 2018. Not kept.
- **Wu C.-C. et al. 2020, gist in DBT (JMI):** consistent with the 2D findings. DBT is out of scope.
- **Raat et al. 2021 (gist with unlimited exposure, Cogn Res):** consistent with the kept papers.
  Not needed.
- **Semizer et al. 2018, "Texture as a diagnostic signal in mammograms" (CogSci proceedings):**
  directly relevant (texture statistics carry the lesion-free global signal), but the PDF could not be
  fetched and the venue is proceedings. **Gap-zone → not cited.**
- **Kim H.-E. et al. 2020 (Lancet Digit Health) and Goh et al. 2025 (JMIR):** AI assistance raised
  reader AUC. Per their abstracts, neither separates the effect of the map from the effect of the
  score (Goh gave heatmaps and risk scores together). Not kept.
- **MDPI, IEEE Access and other low-tier transformer-vs-CNN mammography papers** (MammoFormer etc.):
  excluded by venue rule.
