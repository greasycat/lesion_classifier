# Literature matrix: patch heatmap / prior shift / map calibration / smoothing gap-fill (round 1)

One row per paper. "Read" means the full text was searched and the cited passages were read in it.
"Abstract only" means no full text could be obtained, and the row claims nothing beyond the abstract
(plus, for Saerens, the restatement in Alexandari 2020, which was read).
Grades: A = top venue or canonical, and the protocol is sound for our use. B = peer-reviewed, with
limits that matter for us. C = preprint, or a weak protocol for our use.
Dataset flags: CBIS = CBIS-DDSM, INb = INbreast. "Masks" means it evaluates against pixel masks.

## 1. Wu 2019 lineage and other mammography patch / detection maps

| Paper | Venue | Method | Metric | Key finding (verified) | Data / masks | Code | Grade |
|---|---|---|---|---|---|---|---|
| Wu et al. 2020, "Reducing false-positive biopsies..." (arXiv 2009.09282) | arXiv preprint | Reuses Wu 2019's 4-class patch scheme (20/35/5000/4945 patches per epoch, class weight inverse to class ratio), DenseNet-161 patch net + aggregation net fed GLAM-style global saliency maps and location maps | Lesion-level AUC (malignant vs benign biopsied lesions) | Lesion score = average over 100 patches overlapping the lesion of malignant/benign scores renormalised to sum to 1. AUC 0.8 on 600 test lesions; model selection on 850 validation lesions. Read. | NYU private; no masks metric | not stated in text | C |
| Liu K. et al. 2021, GLAM (arXiv 2106.07049) | MIDL 2021 (PMLR) | Weakly supervised: global saliency map picks patches, local net segments them at high resolution; trained with image labels only | Soft Dice, PxAP (image- and dataset-level), image AUC | Malignant Dice 0.390 (GLAM) vs 0.325 (GMIC) vs 0.250 (CAM) vs 0.504 (fully supervised U-Net). Model selection on validation segmentation performance. Read. | NYU private (pixel masks for a subset) | yes (github nyukat/GLAM) | B |
| Ribli et al. 2018 (Sci Rep 10.1038/s41598-018-22437-z; arXiv 1707.08401) | Sci Rep | Faster R-CNN detector of benign/malignant lesions; image score = max over detections | Breast-level AUC with bootstrap 95% interval; lesion-level FROC on INb | INb AUC 0.95 (0.91-0.98, 10,000 bootstraps); 90% of malignant lesions at 0.3 FP/image. Trained on DDSM + private Semmelweis data, tested on INb (benign annotations ignored, malignant masks turned into boxes). Read. | DDSM train, INb test; boxes, not pixel calibration | yes (github riblidezso/frcnn_cad) | A |
| Agarwal et al. 2019 (J Med Imaging 10.1117/1.JMI.6.3.031409) | JMI | Patch-based CNN mass detector (VGG16/ResNet50/InceptionV3), trained on CBIS, transferred to INb | FROC, 5-fold CV | TPR 0.98 +/- 0.02 at 1.67 FPI with CBIS-pretraining vs 0.91 at 2.1 FPI with ImageNet. Abstract only. Split unit of the 5-fold CV cannot be audited. | CBIS -> INb | not checked | B |
| Kooi et al. 2017 (MedIA 10.1016/j.media.2016.07.007) | MedIA | Candidate-location patch CNN vs hand-crafted mammography CAD, about 45,000 images | ROC / FROC | CNN beats traditional CAD at low sensitivity, comparable at high; adding location/context features helps at high specificity. Abstract only. | private Dutch screening | no | B |

## 2. Canonical whole-slide tumour-probability maps (pathology)

| Paper | Venue | Method | Metric | Key finding (verified) | Code | Grade |
|---|---|---|---|---|---|---|
| Wang et al. 2016 (arXiv 1606.05718) | ISBI 2016 CAMELYON16 winner, tech report | GoogLeNet patch classifier, tumour vs normal patches, hard-negative mining (retrain enriched with false-positive regions); heatmap per WSI; slide score = random forest on 28 heatmap features; lesions = threshold heatmap at 0.90, connected components | Slide AUC; CAMELYON FROC score (mean sensitivity at 1/4, 1/2, 1, 2, 4, 8 FPs per WSI) | Slide AUC 0.925; FROC score 0.7051, top of the challenge. How 0.90 was chosen is not stated in the text read. Read. | not stated | B |
| Liu Y. et al. 2017 (arXiv 1703.02442) | arXiv (Google) | Inception-v3 on 299 px patches, predicts label of the **central 128x128** region; sampling picks normal or tumour with equal probability, then a slide uniformly, then a patch; inference stride 128 (= centre size, so no overlap averaging) with 8 rotation/flip TTA; slide score = **max of heatmap**; lesion points by non-maximum suppression (threshold t = 0.5, radius r) | FROC at 0.25-8 FP per slide, slide AUC, bootstrap CIs (2000 samples) | 92.4% sensitivity at 8 FP vs 82.7% previous best; slide AUC above 97%; found two mislabelled training slides. Connected-component post-processing gives 1-5% FROC gain when FROC < 80% but is sensitive to threshold. Read. | no | A- (preprint, but canonical) |
| Ehteshami Bejnordi et al. 2017 (JAMA 10.1001/jama.2017.14585) | JAMA | CAMELYON16 challenge report: 32 algorithms vs 11 pathologists | Slide AUC; lesion-level FROC / TPF at FP per normal WSI | Best algorithm AUC 0.994; top lesion-level TPF 72.4% at 0.0125 FP per normal WSI. Abstract only (PMC5820737 exists; fetch through MCP failed). | n/a | A |

## 3. Prior-shift / label-shift correction

| Paper | Venue | Method | Key finding (verified) | Code | Grade |
|---|---|---|---|---|---|
| Saerens, Latinne & Decaestecker 2002 (Neural Computation 14(1):21-41, 10.1162/089976602753284446) | Neural Comput. | Bayes re-weighting of posteriors to new priors; EM to estimate unknown new priors; test for prior change | Abstract: adjusted outputs "always" beat unadjusted in accuracy when priors differ; EM beats the standard prior estimator. EM equations verified via Alexandari 2020 Sec 2.2 restatement. Full text not obtained. | n/a | A (canonical) |
| Lipton, Wang & Smola 2018, BBSE (arXiv 1802.03916) | ICML 2018 | Estimate target label distribution from the confusion matrix of any black-box predictor; importance-weighted ERM to correct | Consistent "even when predictors are biased, inaccurate, or uncalibrated, so long as their confusion matrices are invertible"; also a shift-detection test. Read. | no own repo found in text | A |
| Alexandari, Kundaje & Shrikumar 2020 (arXiv 1901.06852) | ICML 2020 | EM (Saerens) after **bias-corrected calibration** (BCTS = temperature + class-specific biases, fit by NLL on held-out data) | EM + BCTS beats BBSL and RLLS; the EM objective is concave; plain temperature scaling shows systematic bias that hurts EM. Read. | yes (github kundajelab/labelshiftexperiments) | A |
| Esuli, Molinari & Sebastiani 2020 (ACM TOIS 39(2), 10.1145/3433164) | ACM TOIS | Systematic re-evaluation of SLD (= Saerens EM) | SLD helps "only when the number of classes ... is very small and the classifier is calibrated"; otherwise slow or no convergence, and harm. Abstract only. | n/a | B |
| Menon et al. 2021, logit adjustment (arXiv 2007.07314) | ICLR 2021 | Post-hoc or in-loss logit adjustment by log class priors | Weighting the loss by P(y)^-1 targets P_bal(y|x) proportional to P(y|x)/P(y); post-hoc adjustment s_y(x) - tau*log P(y) is Fisher-consistent for balanced error. This is the identity that converts Wu's inverse-frequency-weighted outputs back to a target prior. Read. | yes (google-research/logit_adjustment) | A |

## 4. Calibration of dense / pixel-wise maps and how to measure it

| Paper | Venue | Method | Key finding (verified) | Data | Code | Grade |
|---|---|---|---|---|---|---|
| **Mehrtash et al. 2020 (IEEE TMI 10.1109/TMI.2020.3006437; arXiv 1911.13273)** | IEEE TMI | CE vs Dice loss for FCN calibration; deep ensembles to calibrate; segment-level uncertainty | Dice-loss + BN FCNs are poorly calibrated; CE better (strictly proper) but hard under heavy background imbalance; ensembles improve calibration. Calibration (NLL, Brier, ECE%) reported on whole image AND on dilated foreground bounding boxes; bootstrap n=100, p < 0.01. Read. | brain, heart, prostate MRI | no repo link found in text | A |
| Ding et al. 2021, Local Temperature Scaling (arXiv 2008.05105) | ICCV 2021 | CNN predicts a per-pixel temperature map; fit on held-out validation by NLL | Local T(x) > 0 rescales logits without changing argmax, so calibration is a post-processing step that preserves accuracy; beats global TS and image-based TS on COCO, CamVid, LPBA40. Read. | natural + brain MRI | own repo not found in text (baseline repos only) | A |
| Jungo & Reyes 2019 (arXiv 1907.03338) | MICCAI 2019 | Benchmark of voxel-wise uncertainty methods | Methods are "well-calibrated at the dataset level" but "miscalibrated at subject-level". Read. | BraTS, ISLES | yes (github alainjungo/reliability-challenges-uncertainty) | A |
| Popordanoska et al. 2021 (MICCAI 2021, LNCS 10.1007/978-3-030-87193-2_64; arXiv 2112.12560) | MICCAI 2021 | Theory + 18 training strategies | Per-image calibration gives an unbiased area/volume as the sum of pixel probabilities; **convex combinations (averages) of calibrated classifiers preserve volume but not calibration**. Read. | BraTS 2018, ISLES 2018 | yes | A |
| Nixon et al. 2019, "Measuring Calibration in Deep Learning" (arXiv 1904.01685) | CVPR-W 2019 | Study of ECE design choices | Even-width bins concentrate mass in one or two bins; recommends class-conditional, adaptive binning and L2 norm. Read. | classification benchmarks | yes | B+ |

## 5. Stitching / smoothing overlapping patch predictions

| Paper | Venue | Method | Key finding (verified) | Code | Grade |
|---|---|---|---|---|---|
| Isensee et al. 2021, nnU-Net (Nat Methods 10.1038/s41592-020-01008-z; arXiv 1904.08128) | Nat Methods | Sliding window at training patch size, half-patch overlap, **Gaussian importance weighting** of softmax, mirror TTA | "The accuracy of segmentation decreases towards the borders of the window"; Gaussian weighting suppresses stitching artifacts. Read. | yes | A |
| Pielawski & Wählby 2020 (PLoS One 10.1371/journal.pone.0229839; arXiv 1910.07831) | PLoS One | Window-weighted recombination at stride = half window; Hann, Bartlett-Hann, triangular, pyramidal | Hann best by SSIM; windows must sum to 1 at half-window stride, else extra normalisation adds artifacts. Read. | no repo link found in text | B |
| Kamnitsas et al. 2017, DeepMedic (MedIA 10.1016/j.media.2016.10.004; arXiv 1603.05959) | MedIA | Dense training on sampled segments + 3D fully connected CRF post-processing | Equal per-class patch sampling "biases the classifier towards rare classes and may result in over-segmentation"; CRF removes false positives. Read. | yes | A |
