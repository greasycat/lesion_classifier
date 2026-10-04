# Round-2 plan: making the arm-A lesion map transfer to real mammograms, and measuring the transfer

Status: DRAFT, 2026-10-03. Nothing has been run for round 2.

> **Gate pending: round 1 has no `decision.md` yet.** The round-1 winner has not been formally declared, and the
> claim audit and validation have not been signed off. This plan assumes that arm A (centre-pixel net, L5) goes
> forward, because it beat B1 on every M-SYNTH map metric (W NLL -47 to -54%, Holm p<0.01; PxAP 0.68 vs 0.14) and
> kept that lead on the unseen sets. If the gate rules otherwise, Phases 1-4 still apply. Only "A1" in the tables
> changes.

Inputs: round-1 `plan.md` and `designs/{A,B}.toml`; results in `experiments/mammography-lesion-classification-r1{A,B}/`
and `experiments/round1_unseen_validation/`; round-2 survey in `round-2/lit/` (`source_of_truth.md`,
`literature_matrix.md`, `synthesis.md`) and `round-2/filing.toml`. Library ids are given as `xxxxxxxxxxxx`. Papers
the library does not hold are cited by DOI and marked **(no id, abstract only)**.

## Question
The arm-A lesion probability map is trained only on M-SYNTH. Does it transfer to real digital mammograms? The test
must be on what M-SYNTH actually teaches: **where a mass is and whether one is present**, not benign vs malignant.
Which zero-label or low-label mitigations improve that transfer, and is the map's real-data calibration measured on
real labels rather than inferred from in-silico results?

## Why round 1's real check is replaced
- Round 1 scored real data with benign-vs-malignant AUROC: A L5 0.522 on CBIS CC and 0.518 on CMMD. M-SYNTH labels
  are presence and location of a spiculated mass, so that number measures a task the model was never taught (survey
  `source_of_truth.md` Protocol §2). It stays only as a legacy row labelled "mismatched task".
- CBIS-DDSM Mass-Test and the CMMD mass subset contain **no normal images**, so presence AUROC cannot be computed on
  them (survey gap 7).
- Real CBIS masses are mostly not spiculated. Margins over 378 Mass-Test lesions: ill-defined 92, circumscribed 87,
  spiculated 82, obscured 50, microlobulated 21, blank 17. Mass sizes have not been tabulated, but many CBIS masses are
  larger than the 9 mm radius where round-1 A already covered under half the lesion (unseen U1: area ratio 0.45). All
  real localization metrics are therefore **stratified by margin and by mask size**.

## Fixed decisions
| Item | Decision |
|---|---|
| Round-1 artifacts | Round-1 checkpoints, preds and results are **read-only**. The user's M-SYNTH behaviour study uses them. Round 2 writes only to new `experiments/mammography-lesion-classification-r2*` dirs |
| Map under test | **A1** = round-1 arm-A centre net + L5 (and L4), frozen. **A2** = A1 recipe with the round-1 carry-over fixes (Phase C). Every mitigation is compared with A2 on identical real images, and A1 is reported next to it. B1 and GMIC zero-shot are scored as references only (no B retraining; see Open questions) |
| Lesion scope | Mass only. Single view, CC primary (M-SYNTH is CC only); MLO reported as a secondary stress set |
| Training labels | M-SYNTH only, plus **synthetic** lesions inserted into unlabelled real normals (Phase 3). No real lesion label is used for training unless the user approves the optional carve-out in Phase 3b |
| Real test sets (never fitted on) | **T-CBIS**: CBIS-DDSM Mass-Test, 361 images / 201 patients / 378 masses (CC: 170 images, 162 patients); ROI masks for localization and calibration. **T-CDD**: CDD-CESM *low-energy* images, test-patient half; mass images vs **normal images from the same dataset**, for presence and localization. **T-CMMD**: CMMD mass breasts vs calcification-only breasts, presence only (no masks; "mass-absent", not normal) |
| Normals source (named) | **CDD-CESM low-energy normals** (Khaled 2022, `8672b1b58ea4`; public on TCIA). Normals are never borrowed from a different dataset than the positives, because the dataset itself would then separate the classes. Secondary if access is granted: INbreast (`e12e827ad3b1`), VinDr-Mammo BI-RADS 1 (`4e08c78cfb89`) |
| Real unlabelled adaptation pools | **P-CBIS**: CBIS-DDSM *Mass-Train* images, labels never read (patients checked disjoint from Mass-Test; any overlap is dropped). **P-CDD**: CDD-CESM adapt-patient half. **P-CMMD**: CMMD patient-split half, so T-CMMD is the other half. BN statistics, EM priors, harmonizer settings and insertion backgrounds come only from these pools |
| Splits | Every real split is by **patient**. CDD-CESM and CMMD are split 50/50 by patient, stratified by finding type, with seed 0 and manifests written before any model is run |
| Model selection | Never on real test, never on M-SYNTH cal (carry-over fix). A new **train_val** slice of 40 train phantoms (as in arm B) picks checkpoints. M-SYNTH cal is used only for calibration |
| Statistics | Shen protocol for image level (`1994a4ab424b`; `4b437c60e599`): AUROC, 2,000-replicate patient-level bootstrap CI, paired DeLong. Pixel and lesion metrics: paired patient-level bootstrap of the difference (2,000 replicates), as in round-1 unseen validation. Holm correction over each phase's pre-registered primary contrasts, at alpha 0.05 |
| In-silico guard | The user's study depends on M-SYNTH, so every mitigation also reports M-SYNTH test_p10 W NLL, Bx NLL and PxAP (round-1 protocol, Mehrtash `e06ad87275ea`). **Non-regression**: W NLL no more than 10% worse than its own base, and PxAP no more than 0.02 lower |
| Runner / compute | `uv run`; 1x RTX 3090 24 GB; AMP |

## Phase 0: the real-data test M-SYNTH actually teaches (protocol, run before any mitigation)
Data prep (CPU):
- Add CBIS Mass-Train and CDD-CESM downloads, plus `cdd_cesm.py` and `cbis_masstrain.py` prep scripts, then
  `cmmd_presence.py` (calcification-only breasts as mass-absent, `both` excluded as in round 1).
- Real pixel spacing is the first thing to fix:
  - CBIS DICOMs carry no spacing; round 1 assumed 0.05 mm. Recover the digitizer per case from the original DDSM
    `.ics` headers (DDSM used three scanners at about 42-50 um; verify these values). If that fails, keep 0.05 mm and
    report a +/-15% scale sensitivity.
  - CDD-CESM ships as JPEG with no spacing. Infer it from the vendor (GE vs Hologic) and the image size, and flag it.
- Tabulate mask equivalent radius and margin for every real lesion before any model is scored.

Metrics. Each is scored for A1 L5, A1 L4, B1, GMIC zero-shot saliency (a real-trained localization reference) and a
**non-learned blob baseline**: a multi-scale difference-of-Gaussians at 5-12 mm radius on the harmonized image,
which shows whether the net beats a dumb detector.
1. **Localization within lesion images (T-CBIS; T-CDD positives).** Primary: **PxAP**, the pixel average precision
   over breast pixels of lesion-bearing images, pooled (GLAM convention, `84e57e5ae2b7`). Also mean per-image pixel
   AUROC and the top-1 hit rate (argmax inside the mask dilated by 2 mm). The chance level (lesion-pixel fraction) is
   reported next to every number.
   - CBIS exclusions: 13 mis-sized masks are excluded from pixel metrics and listed (round-1 prep), and a rescaled
     variant is reported as a sensitivity check.
   - CBIS images can hold findings that are not annotated, so CBIS false-positive figures are an upper bound.
2. **FROC.**
   - Candidates are local maxima of the map after NMS with a 7.5 mm suppression radius.
   - A candidate is a hit if it falls in a mask dilated by 2 mm; each lesion counts once.
   - Sensitivity at 0.125/0.25/0.5/1/2/4 FP per image, plus the CPM (mean over 0.25-4).
   - On T-CBIS the FP rate is **per lesion image** (there are no normals) and is labelled that way. On T-CDD, FPs come
     from all images, normals included.
3. **Real map calibration on lesion pixels.**
   - Bx set (mask box dilated 8 mm, as in round 1): NLL, Brier, ACE, mean p on lesion pixels vs the observed lesion
     fraction, and p<0.1 reliability on a logit axis.
   - W set on lesion images and per-image area ratio sum(p)/mask area.
   - The prior is declared, not fitted: the analytic log-prior shift to image prevalence 1, so pi_t_pix = f_pix from
     M-SYNTH cal (0.01554). Round-1 P6 showed this shift transfers in silico.
   - On T-CDD, W metrics include normals, with the dataset's own image prevalence declared from the split counts.
   - Labelled **approximate**: CBIS outlines are coarse, so the lesion-pixel labels are noisy. Survey gap 2 says no
     prior work transfers dense calibration from synthetic to real, so this is measured, never inferred.
4. **Presence AUROC** on T-CDD (CC primary). The image score is fixed in advance as round 1's top-N mean (5 mm disc);
   max-pixel is secondary. Secondary: T-CMMD mass vs calcification-only breasts.
5. Strata for 1-3: mask equivalent radius (<=7.5 / 7.5-10 / >10 mm), margin (spiculated vs other), and CBIS breast
   density.

- **Hypothesis H0:** A1's map carries real localization signal: PxAP is above chance and above the blob baseline. Its
  probabilities are not calibrated on real lesions, and the spiculated and <=10 mm strata localize best.
- **Falsifiable predictions:**
  - (a) A1 L5 PxAP on T-CBIS CC has a lower 95% CI bound above the lesion-pixel fraction.
  - (b) A1 beats the blob baseline on PxAP (paired, p<0.05).
  - (c) Real Bx NLL is at least 2x the M-SYNTH test_p10 Bx NLL (0.256), and the median area ratio falls outside
    [0.5, 2].
  - (d) PxAP for spiculated masses exceeds PxAP for the other margins.
  - (e) On T-CDD, presence AUROC has a lower CI bound above 0.5.
  - If (a) fails, the map carries no real localization signal and every later phase is judged on a model starting
    at chance, which is reported as such.
- **Cost:** about 0.3 GPU-h of inference (4 maps x about 1,500 real images). Metrics run on CPU.
- **Support:** Shen 2019 `1994a4ab424b` (statistics); Mehrtash 2020 `e06ad87275ea` (Bx/W calibration); GLAM
  `84e57e5ae2b7` (PxAP); Wang 2016 `edfbce51cd09` / Litjens `957255393a2f` (FROC); CBIS `d47ee75f018f`; CDD-CESM
  `8672b1b58ea4`; Ovadia `d718ac49f159` (calibration degrades under shift, so it must be measured).

## Phase C: round-1 carry-overs, which build A2 (in silico first)
- **C1, 9 mm under-coverage.** Two arms, so the fix is tested both with and without the condition in training:
  - **C1a, multi-scale inference** (no retrain). Run the A1 FCN at scales {1, 0.75, 0.5} and fuse by per-pixel max
    of the analytic-shifted logits, with isotonic refit on cal. U1 stays held out, so this tests generalization.
  - **C1b, add r9 to training and calibration.** Download r9 (fatty/scattered only, all 3 lesion densities, dose
    100) for **train and cal phantoms only**. U1 uses test phantoms, so they stay untouched.
  - H: under-coverage comes from the trained size range (5/7 mm), not from contrast. Round 1 found it uniform across
    lesion density.
  - Prediction: U1 median area ratio rises from 0.45 to [0.7, 1.4], and U1 Bx NLL falls by at least 30% (paired
    phantom bootstrap). Test r5/r7 Bx NLL is not worse by more than 10%.
  - If C1a fixes U1 alone, the problem is scale and not training data, which also matters for large real masses.
- **C2, arm-A model selection.** Retrain with checkpoint selection on train_val (40 train phantoms), so cal is used
  only for calibration. Round-1 best epoch was 2 for both nets, so report the epoch curve.
- **C3, parameters that had to be guessed.**
  - GMIC beta: round-1 B used 10^-4.5. It is not published for model 1; the GMIC paper searched 10^[-5.5,-3.5] and
    t in {1, 3, 5, 10, 20}% (`01b1d59f506f`, Hyperparameter Tuning). Since B is not retrained in round 2, record it
    as a documented assumption. If the gate keeps B, run a 3-point beta sweep {10^-5.5, 10^-4.5, 10^-3.5} on
    train_val at about 0.5 GPU-h each.
  - Wu window rule: the "any lesion pixel in window" label is not in the Wu 2019 main text (`fa1923861569`). It lives
    in its supplement or tech report, which the library does not hold. Rename that net "window-any-pixel" and stop
    attributing the rule to Wu. It only feeds the L2/L3 references.
  - GMIC/NYU pixel spacing: not stated. The paper resizes inputs to 2944x1920, so the local net has no fixed mm scale.
    Report it as a limitation of the A1 trunk initialisation.
  - CBIS spacing: see Phase 0.
- **A2** = C1b + C2 (+ C1a if it helps). It is the base for Phases 1-4 and must pass the in-silico guard against A1.
- **Cost:** about 0.5 GPU-h to retrain (round-1 centre net: about 35 min for 15 epochs) plus about 0.3 GPU-h of
  multi-scale inference. The r9 download is about 10 GB.
- **Support:** round-1 unseen validation (`experiments/round1_unseen_validation/README.md`); SynthSeg `a7d035ea6c74`
  (randomizing resolution and scale gives scale robustness).

## Phase 1: zero-new-data mitigations (no real labels, no real training images)
Each is compared with A2 on T-CBIS (PxAP primary), T-CDD and T-CMMD, and must pass the in-silico guard.

**1a. Matched preprocessing and harmonization at test time (no retraining).**
- Variants, applied to real images only and cumulatively:
  - H0: round-1 pipeline (resample by spacing, per-image breast standardisation).
  - H1: corrected spacing.
  - H2: breast-pixel histogram matching of each real image to the M-SYNTH train breast-pixel distribution, using
    only that image's own histogram and an M-SYNTH reference, with no cross-image statistics.
  - H3: approximate inverse processing. A raw-equivalent is computed as exp(C - x^(1/gamma)) - 1, the inverse of
    Moriakov's illustrative processing model `8085699669fe` (eq. 1). gamma comes from a fixed grid and is chosen on
    the **P-pools** by moment-matching to M-SYNTH, never on test.
- Measured fact (3 images checked): M-SYNTH DICOM values put the lesion brighter than its surround and air at 0, so
  polarity already matches for-presentation images. The **transfer function** differs, with a heavy-tailed linear
  range (max up to 65,535), so H2 and H3 target the curve, not the sign.
- Sanity check: apply the forward processing model to M-SYNTH test, then each harmonizer, and confirm M-SYNTH
  metrics come back to within 5%.
- H: part of the gap is a deterministic intensity-curve and scale mismatch.
- Prediction: the best of H1-H3 raises T-CBIS CC PxAP by at least 15% relative over H0 (paired p<0.05). The effect is
  larger on CMMD/CDD (processed FFDM) than on CBIS (film).
- **Cost:** about 0.3 GPU-h.
- **Support:** Marshall & Bosmans `f630425fc564` (VICTRE outputs "For Processing" images; vendor processing is a
  bottleneck); Moriakov `8085699669fe` (the processing model is illustrative; vendor curves are undisclosed); Verboom
  `a94002d76ecc` (mixing raw and processed images generalizes across vendors, though the raw side was not tested
  across vendors).

**1b. Physics-informed domain randomization (retrain A2).**
- Each training crop draws, in order:
  1. A **processing model**: (C - log(raw+1))^gamma with C and gamma random, a random window/level, 8-bit
     quantization with p=0.5, and film-like sigmoid contrast with p=0.3 (for CBIS).
  2. A **detector model**: MTF blur with a Gaussian sigma of 0-2 px, plus electronic, quantum (dose-scaled) and
     structured noise at a random dose of 20-100%. The structure follows Mackenzie 2012; MC-GPU detector terms
     (Badal 2021) set the ranges.
  3. A **resolution model**: pixel-spacing jitter of 0.05-0.10 mm, re-sampled.
- Three nets on identical seeds: **DR-reg** (SyntheX regular DR: noise, gamma 0.7-1.3, crop), **DR-phys** (1+2+3),
  and **DR-phys+strong** (adds SyntheX strong DR without inversion, which would break the polarity fact above).
- H: physics-shaped randomization makes the real images "one more variation".
- Predictions:
  - DR-phys beats DR-reg on T-CBIS PxAP and T-CDD presence AUROC (paired, Holm), and DR-reg beats A2.
  - The gain is modest. SyntheX at matched data size did **not** reach real-data parity (9.05 vs 8.15 mm,
    librarian note on `d6229718b5c2`), so this phase predicts no parity claim.
  - Strong DR may hurt (as in SyntheX for ADDA and some Dice cells), and that is reported if it does.
  - In silico: DR costs up to 10% M-SYNTH W NLL; beyond that it fails the guard.
- **Cost:** 3 nets x about 0.7 GPU-h, plus 2 extra seeds of the winning variant (variance) = about 3.5 GPU-h. The
  CPU augmentation pipeline must be profiled first, since round-1 I/O already needed a memmap.
- **Support:** SyntheX `d6229718b5c2` (method anchor); SynthSeg `a7d035ea6c74`; Tobin `8c242bc74b4e`; Badal 2021
  doi 10.1016/j.cpc.2020.107779 **(no id, abstract only)**; Mackenzie 2012 doi 10.1118/1.4704525 **(no id, abstract
  only; paywalled)**. Survey gap 3: no DL paper uses this physics as augmentation in mammography, so the arm is new.

**1c. BN / test-time adaptation (inference-time, unlabelled P-pools only).**
- **AdaBN**: re-estimate every BN layer's running mean and variance on the P-pool of the target site, using
  whole-image forward passes. That is the FCN deployment context, which also tests whether round 1's FCN-vs-crop logit
  shrinkage (lesion -1.18 / background +0.59) is a BN-statistics effect.
- **Tent** on top: update BN gamma/beta only by entropy on P-pool batches, one pass, with Tent's own LR. The adapted
  model is then **frozen and applied to test**, never adapted on test batches.
- Applied to both A2 and the Phase-1b winner.
- H: most of the site dependence lives in BN statistics.
- Predictions:
  - AdaBN raises T-CBIS PxAP over A2 (paired p<0.05).
  - Tent adds no further gain, and its real Bx NLL is worse than AdaBN's (adaptation trades calibration for accuracy,
    TransCal). Phase 4 therefore follows it.
- **Cost:** about 0.3 GPU-h.
- **Support:** DoSReMC `ec628751345d` (BN+FC adaptation against scanner shift); Tent `c1d26a8da6d3` (needs batches;
  fails on some shifts); Quintana 2024 `8c6360c8aa55` (processing-domain adaptation 0.745 to 0.816, but on a
  synthetic LUT over the same GE images, and no gain with CBIS initialization); TransCal `ca86c686c09d`. AdaBN itself
  is not held in the library, so cite Tent and DoSReMC.

## Phase 2: real-pretrained backbone with frozen or low-LR early layers
- A1/A2 already start from the NYU GMIC local-net ResNet-18 (real NYU screening data), but round 1 fine-tuned all
  layers at 3e-5, so the real-data features may have been overwritten.
- Freeze ladder on the Phase-1 winner's recipe:
  - F0: all layers trained (A2).
  - F1: conv1+layer1 frozen, **with their BN statistics frozen at the NYU values**.
  - F2: conv1..layer2 frozen.
  - F3: layer-wise LR decay of 0.3 per stage, nothing frozen.
- H: early filters and their normalisation learned on real mammograms carry over better than M-SYNTH-tuned ones.
- Prediction: the best of F1-F3 beats F0 on T-CBIS PxAP (paired p<0.05) while staying within the in-silico guard. If
  every F is at or below F0, the backbone is not the bottleneck.
- Optional secondary backbone: a mammography foundation model (Mammo-CLIP `2009972d6066`, Mammo-FM `c3af74ea65a3`),
  **only if its pretraining data provably excludes CBIS-DDSM, CMMD and CDD-CESM**. This is unverified; see Open
  questions.
- **Cost:** 3 nets x about 0.6 GPU-h = about 2 GPU-h.
- **Support: weak, and stated as weak.**
  - The survey ranking does not cover this step.
  - Indirect: DoSReMC `ec628751345d` (domain dependence sits in BN), Quintana `8c6360c8aa55` (initialization changes
    the adaptation gain), and the FM robustness benchmark `cd068bdaf98f` (external-set robustness varies by backbone).
  - No held paper tests freezing for sim-to-real.

## Phase 3: synthetic lesions inserted into real normal backgrounds; optional small labeled real set
**3a. Hybrid insertion (supported indirectly, survey rank 2).**
- Lesion signal = log(I_present) - log(I_absent) for the same M-SYNTH phantom and dose. Lesion-absent images are
  pixel-identical across lesion settings, so the signal is exact.
- Insert it additively in the approximate log domain (the H3 inverse) of **real normal backgrounds**:
  - the P-CDD normals;
  - CBIS Mass-Train image regions at least 20 mm from any annotated mass (this reads Mass-Train masks only to *avoid*
    real lesions, never as targets; it needs user approval);
  - VinDr BI-RADS 1 normals, if access is granted.
- The gain on the lesion signal is randomized x[0.5, 2] to span processing, and placement follows the M-SYNTH
  location distribution within dense tissue. Masks are exact by construction.
- Fine-tune A2 (or the Phase-1/2 winner) on a 50:50 mix of M-SYNTH and hybrid crops. The phantom train_val slice
  plus a held-out hybrid val (backgrounds from separate patients) selects the checkpoint.
- H: the background carries most of the gap, and making it real while keeping exact labels closes most of it.
- Predictions:
  - Hybrid fine-tuning beats the Phase-1 winner on T-CDD presence AUROC and on T-CBIS PxAP (paired, Holm).
  - The gain is larger for spiculated masses than for the other margins, since the inserted lesions are spiculated.
  - Real Bx calibration improves less than ranking.
- Audit: a 50-image realism check. A small CNN must tell hybrid crops from real-mass crops; AUROC near 0.5 is
  desirable (an analogue of Shaheen's reader AUC 0.54).
- **Cost:** CPU insertion; fine-tune 2 variants (with and without CBIS backgrounds) x about 0.7 GPU-h = about
  1.5 GPU-h.
- **Support:**
  - Shaheen 2014 doi 10.1118/1.4890590 **(no id, abstract only)**: 2D reader AUC 0.54 [0.50, 0.66]. Its DBT AUC of
    0.67 excludes 0.5, so the realism claim is 2D-only.
  - Pezeshk 2017 doi 10.1109/TMI.2016.2640180 **(no id, abstract only)**: training gains shown on chest CT, not
    mammography.
  - Van Camp 2025 `9759067270d3`: CEM **calcifications** only. "Synthetic-only" still used COCO pretraining and real
    validation, and found 0.63 of malignant lesions externally.
  - Cha 2020 doi 10.1117/1.JMI.7.1.012703 **(no id, abstract only)**: synthetic mammograms improved FROC on this same
    CBIS test set, but only mixed with real training data.
  - Van Camp 2023 review `c0ea22c474b9`: the hybrid vs total-simulation taxonomy.
  - No paper does this for masses with a real test (survey gap 4), so the result would be new.

**3b. Small separate labeled real set (optional, gated by the user; the survey only partly supports it).**
- Candidate: INbreast (`e12e827ad3b1`): 115 cases / 410 images, 116 masses with contour masks in 107 images,
  Siemens FFDM (the closest real detector to M-SYNTH's Siemens-like a-Se), no official split. Access is by request
  and not yet obtained.
- Proposed use, in order of preference:
  1. **Calibration and selection only**: fit the Phase-4 per-site affine for FFDM and choose among Phase-1/2/3
     variants. This keeps training synthetic-only.
  2. Low-LR fine-tune of the head and last stage (about 0.3 GPU-h), only if the user approves dropping the
     "synthetic-only training" claim.
- Patient-level split; INbreast is then not a test set.
- Support for (2): Van Camp `9759067270d3` (synthetic "most effective when complementing real data") and Cha 2020
  (gain depends on the real:synthetic ratio), both mixture results. That is enough to justify the option, not to
  pre-register a win.

## Phase 4: calibration transfer (after any adaptation)
- **4a. Unlabelled prior re-estimation.**
  - BCTS on M-SYNTH cal, then Saerens EM on the **P-pool** pixel posteriors of each site, re-estimating the lesion
    pixel fraction f_pix,site. Apply the analytic log-prior shift on test. BBSE is the cross-check.
  - Round-1 L4em matched L5 in silico, and EM recovered pi within 1.5x at p >= 0.10 but failed at p05.
  - Caveat: EM assumes pure label shift, while the real gap is mostly covariate, so this corrects the prior only.
- **4b. Shift-aware in-silico calibrators (target-free).**
  - Fit the isotonic or affine map on M-SYNTH cal **perturbed** by the Phase-1b processing and detector family
    (Tomani-style), with multiple calibration domains (Gong-style, one per processing setting).
  - Optional: importance weighting with a domain classifier trained on P-pool vs M-SYNTH (Park / TransCal).
- **4c. Per-site affine recalibration (labeled, only where a carved labeled set exists).**
  - Temperature+bias (2 params, Godau-style) per site, fit on a site's labeled slice: INbreast-cal (3b), or a CBIS
    Mass-Train labeled slice *if the user approves*. Never on test patients.
  - Without approval, 4c runs only for the FFDM site with INbreast and is labelled "different site, same detector
    family".
- H: real-data miscalibration is part prior shift (fixable without labels) and part covariate shift (needs a
  shift-aware or per-site fit).
- Predictions:
  - 4a lowers real Bx NLL vs the declared-prior map (paired p<0.05) and moves the median area ratio toward 1.
  - 4b lowers real Bx NLL further but costs no more than 10% of M-SYNTH in-domain NLL (Tomani's TS-P lost in-domain
    calibration).
  - 4c gives the lowest real NLL, but its gain does not carry to a site it was not fit on.
  - Monotone calibrators leave PxAP and AUROC unchanged; checked.
- **Cost:** about 0.2 GPU-h of inference. Fits run on CPU.
- **Support:**
  - Prior shift: Saerens 2002 doi 10.1162/089976602753284446 **(no id)**; Alexandari `53abe98dec9c`; BBSE
    `ee4641113125`; TTLSA `042be5582328`; RLSbench `09cb41c5d60e`; Esuli `9718c199a2c3` (EM needs calibrated
    inputs).
  - Recalibration: Godau `6e5782e0c5d6`; per-site threshold recalibration under system shift `72581fefb7cd`.
  - Shift-aware calibration: Tomani `09367e5bf93c`; Gong `dfae645fa6a9` (its headline compares copied, not rerun,
    numbers); Park `e7c951621bde` (the full method is not the best variant); TransCal `ca86c686c09d` (gap to oracle
    remains).
  - Ovadia `d718ac49f159`.

## Not in round 2 (deferred, with reason)
- CycleGAN/CyCADA pixel translation (`961e13706f18`, survey rank 4) needs a lesion-preservation audit. SyntheX predicts
  no gain over 1b. Deferred unless 1b fails.
- DANN/ADDA (`4e884f6c14b0`, rank 6) is ablation-only. SyntheX found ADDA with strong DR got worse.
- B retraining and the GMIC beta sweep (see C3).

## Compute summary (1x RTX 3090)
| Phase | GPU-h |
|---|---|
| 0 real protocol + baselines | 0.3 |
| C carry-overs (A2, multi-scale) | 0.8 |
| 1a harmonization / 1b DR (3 nets + 2 seeds) / 1c BN-Tent | 0.3 / 3.5 / 0.3 |
| 2 freeze ladder | 2.0 |
| 3a insertion (2 variants) / 3b optional fine-tune | 1.5 / 0.3 |
| 4 calibration transfer | 0.2 |
| real + M-SYNTH re-inference for every variant (about 12 maps) | 1.5 |
| **Total** | **about 11 GPU-h** (+1-2 h margin). CPU-heavy: insertion, augmentation and metrics |

## Known risks
- **Domain-confounded presence.** Positives and normals must come from the same dataset and acquisition.
  - CDD-CESM: GE far outnumbers Hologic (1,175 vs 80 scored abnormal images), and about 30% of images were manually
    cropped. If cropping or vendor correlates with label, presence AUROC is inflated. Report AUROC within GE only, and
    with cropped images excluded.
- **CDD-CESM counts.** The "751 normal images" counts both modalities, so there are about 376 low-energy normals (~751/2).
  CESM low-energy is DM-like but acquired in a contrast protocol. Its pixel spacing is unknown (JPEG).
- **CBIS film and spacing.** CBIS is digitized film (an H&D curve, not a vendor LUT), and its spacing is still
  uncertain. A wrong spacing mimics the r9 coverage failure. Phase 0 fixes spacing before any comparison.
- **Coarse and missing CBIS labels.** Some outlines are coarse, 13 masks are mis-sized, and some findings are
  unannotated. Real calibration on CBIS is approximate, and FP rates are upper bounds.
- **Task mismatch.** M-SYNTH teaches spiculated masses only, while 78% of CBIS test masses are not spiculated, so
  localization gains may come only from the spiculated stratum. That is reported, not averaged away.
- **Small CC test.** T-CBIS CC has 170 images / 162 patients, so the minimum detectable PxAP change is uncertain.
  Pre-register 15% relative, and also report all-view T-CBIS (361 images) as a secondary set.
- **Many variants, few test sets.** Choosing the "best" harmonizer, DR or freeze level on test is p-hacking. Within
  each phase, selection uses only P-pool proxies, the M-SYNTH train_val, or INbreast-cal (3b). Test sees one
  pre-declared variant per contrast, and Holm applies over phase contrasts.
- **Adaptation hurts calibration** (TransCal, Ovadia), which is why Phase 4 follows Phases 1c and 3.
- **EM at low pixel prevalence** failed in silico at p05 (0.60 of truth), and real pixel fractions may be lower still.
- **Insertion realism is unverified for these backgrounds.** Shaheen tested 3D models in 2D DM with readers, not CNN
  separability. The log-domain inverse is approximate because vendor processing is undisclosed (Moriakov). A
  separable hybrid lets the net learn the insertion artifact; the realism audit catches this.
- **Evidence quality.** Ten keepers are abstract-only (Cha, Pezeshk, Shaheen, Mackenzie, Badal and others), and several
  filed PDFs are preprints. No paper gives a mammography sim-to-real baseline (survey gap 1). Every real number here
  is new evidence with no external comparator.
- **GPU contention.** The user's M-SYNTH behaviour study is running now. Round-2 jobs must queue behind it and must not
  touch round-1 checkpoints or preds.
- **Leakage through pretrained weights.** Any foundation backbone pretrained on CBIS, CMMD or CDD-CESM invalidates
  that test. NYU GMIC weights are safe (NYU data only).

## Phase order and gates
1. Phase 0 runs and is written up **before** any mitigation result is seen; the protocol is then frozen.
2. Phase C builds A2 and must pass the in-silico guard.
3. Phase 1 (a, then b, then c).
4. Phase 2.
5. Phase 3a. Phase 3b runs only on user approval.
6. Phase 4 runs on each phase winner.
7. Run `/validate-experiment` and `/audit-claims`, then write the round-2 `decision.md`, which needs round 1's
   `decision.md` to exist first.
- Proposed round-2 design framings for the next step: **A = mechanism** (target-free: 1a + 1b + 4b; claim "the gap is
  physics-shaped") vs **B = baseline** (A2 + target-statistics adaptation: 1c + 3a + 4a; claim "real backgrounds and
  real statistics are what is missing").

## Data to acquire (round 2)
| Dataset | Use | Access (verify) |
|---|---|---|
| M-SYNTH r9, train+cal phantoms | C1b | HF `didsr/msynth`, CC0; about 10 GB |
| CBIS-DDSM Mass-Train | P-CBIS (unlabelled pool); optional insertion backgrounds and 4c slice | TCIA public; size to be measured (668 GB free on /data/1TB) |
| DDSM `.ics` headers | CBIS digitizer and spacing | public DDSM site; availability unverified |
| CDD-CESM | T-CDD and P-CDD; normals | TCIA public; low-energy images only |
| INbreast | 3b labeled carve-out | by request; not yet obtained |
| VinDr-Mammo | optional normals / insertion backgrounds | PhysioNet credentialed |

## Open questions for the user
1. **Gate:** confirm arm A goes forward as the round-1 winner (no `decision.md` yet), and that B is scored only as a
   reference (no retraining, no beta sweep).
2. **Normals:** is CDD-CESM low-energy (public, GE-heavy, CESM protocol) acceptable as the primary normal source? Or
   should we wait for INbreast or VinDr access, which are closer to standard FFDM?
3. **Labeled carve-outs:**
   - (a) May INbreast be used as a labeled calibration/selection set (Phase 3b-1), which removes it as a test set?
   - (b) May a labeled CBIS *Mass-Train* slice be used for per-site affine recalibration (4c)? It is the same dataset
     as T-CBIS but patient-disjoint.
   - (c) May real masks ever be used for training (3b-2), which ends the "synthetic-only" claim?
4. **CBIS Mass-Train masks for insertion:** may they be used only to *exclude* real lesions when sampling insertion
   backgrounds?
5. **Primary endpoint:** confirm T-CBIS CC PxAP as the primary localization endpoint and T-CDD CC presence AUROC as
   co-primary, with FROC and real Bx NLL secondary.
6. **Foundation backbones:** worth checking Mammo-CLIP / Mammo-FM pretraining data for test-set overlap, or keep the
   NYU trunk only?
7. **Scheduling:** may round-2 GPU jobs run while the behaviour study is active, or only when it is idle?
8. **CMMD split:** halving CMMD into an adapt pool and a test set shrinks T-CMMD. Is that acceptable, or should CMMD
   stay test-only and get no adaptation?

## User decisions (2026-10-03)
| Question | Decision |
|---|---|
| Round-1 winner | **Arm A** carried into round 2; GMIC (B) is a reference only. The round-1 gate (`/validate-experiment`, `/audit-claims`, `decision.md`) still runs before anything from round 1 is claimed. |
| Labeled real data outside the test sets | **All three allowed:** INbreast for calibration/model selection (so INbreast is not a test set); a CBIS-DDSM **Mass-Train** slice (patient-disjoint from Mass-Test) for per-site recalibration; **real-mask training** permitted. The "synthetic-only" claim therefore applies only to arms that don't use it; every arm states which real labels it touched. |
| Normals for the presence test | **CDD-CESM low-energy** (masses and normals from the same dataset). Vendor/cropping confound to be reported. |
| Round-2 compute | **Not yet.** No round-2 GPU jobs until the user says go (behaviour study in progress). Planning, downloads and code may proceed only if the user asks. |
