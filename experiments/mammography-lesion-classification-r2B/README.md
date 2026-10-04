# Round 2, arm B: baseline (target statistics): real backgrounds, site BN statistics, prior / affine recalibration

Purpose: test design B (`research/mammography-lesion-classification/round-2/designs/B.toml`, binding). The hypothesis is
that A2's deficit on real mammograms comes from target statistics. Two swaps should close part of it:
- the synthetic backgrounds are replaced by real ones (M-SYNTH lesion signals inserted into unlabelled P-pool images,
  with the centre-pixel 1:1 sampling kept);
- the M-SYNTH BN statistics are replaced by each site's P-pool statistics (AdaBN).
Expectation: pre-registered below, copied from the design on 2026-10-04 before any arm-B net, map or score existed.
Created: 2026-10-04. Plan: `research/mammography-lesion-classification/round-2/plan.md`. Frozen real-data protocol: Phase 0
(`experiments/mammography-lesion-classification-r2-phase0/protocol.toml` v1, `scripts/r2/p0_eval.py`).

**Status (2026-10-04): run and scored. The hypothesis is refuted: every arm-B ingredient lowers real localization.**
- **C1 fails in the opposite direction.** B\* T-CBIS CC PxAP is 0.051 vs B0 (A2) 0.270: a difference of -0.219
  [-0.277, -0.165], Holm p = 0.003, -81% relative. B\* is also below the blob floor (0.088). R1 holds.
- Both ingredients hurt on their own. B3a (hybrid fine-tuning, base BN) gives 0.108; B1c-site (AdaBN) gives 0.151.
  B1c-MS (the context control) gives 0.087 and B1c-tent 0.013, which is chance. Site statistics beat M-SYNTH whole-image
  statistics (+0.064 [0.037, 0.098]), but both are far below A2's crop-trained BN statistics.
- **C3 (4a) and C4 (4c) both raise B\* Bx NLL** (Holm p = 0.003 each). EM on B\* runs away (f_pix_hat / f_pix_true =
  81). 4c fits W NLL on the pool but leaves Bx NLL 72% higher on test. P5 and P6 fail; R6 holds.
- B3a **passes** the in-silico guard vs A2, and its M-SYNTH PxAP is even higher (0.699 vs 0.645). So the real-data loss
  is not an in-silico regression.
- The realism audit separates hybrid from real crops with AUROC 0.85: under the 0.9 flag, but far from 0.5. A post hoc
  check finds that B3a scores hybrids higher and real masses lower than A2 does.
- Every number below comes from `splits.json`, `insertion.json`, `audit.json`, `train_history_b3a_s*.json`, `pool.json`,
  `results_msynth.json`, `results_real.json` or `posthoc_crops.json`.

## Base model (flagged; this is not the arm's own choice)
- Base = **A2 = A2_L5**, the pre-registered Phase-C map. Design B names A2 as its base, and the workflow task names it too.
- Phase C reported that A2_L5 **fails the in-silico guard vs A1** on test_p10 PxAP (-0.039; the limit is -0.02). It said
  that the base for Phases 1-4 is a user decision. No user decision was found in the repo, so arm B runs on A2_L5 as
  designed (as arm A did). Every arm-B contrast is against A2 (B0), and A1 L5 is reported next to it on the same images.
- A2MS_L5 (not selected in Phase C) is not used anywhere in arm B.

## Hypothesis (design B.toml)
Swapping A2's synthetic backgrounds for real ones and its M-SYNTH BN statistics for each site's P-pool statistics raises
T-CBIS CC PxAP by at least 15% relative over A2, and the gain is concentrated in dense breasts (density 3-4).
Unlabelled EM prior re-estimation (4a) cannot fix real calibration, because the real lesion-pixel prior is not shifted.
Only a 2-parameter per-site affine fit on a labelled, patient-disjoint Mass-Train slice (4c) brings the median area ratio
into [0.5, 2].

## Variants (all scored on identical real images)
- **B0** = A2_L5, unadapted (reference). A1_L5 is reported next to it.
- **B1c-MS** = A2 with BN running statistics re-estimated by whole-image passes over M-SYNTH train (context control).
- **B1c-site** = A2 with BN running statistics re-estimated per site from whole-image passes over that site's P-pool
  (P-CBIS for T-CBIS, P-CMMD for T-CMMD). Cumulative average, eval mode, weights unchanged.
- **B1c-tent** = B1c-site, then one Tent pass over the P-pool (BN gamma/beta only, mean binary entropy of breast-cell
  probabilities, batch 4 whole images). Frozen afterwards. Secondary.
- **B3a** = A2 fine-tuned on a 50:50 mix of M-SYNTH crops and hybrid crops. Seed 0 is declared; seeds 1-2 are variance.
- **B\*** = B3a seed 0 + B1c-site. The declared deliverable. Calibration: the L5 recipe refit on the B3a net's own M-SYNTH
  cal maps (base BN), applied after the site BN swap.
- Calibration ladder on B0 and B\*: **decl** (frozen Phase-0 rule, pi_pix = 0.01554 x image prevalence); **4a** (BCTS on
  M-SYNTH cal, Saerens EM on the P-pool pixel posteriors, analytic shift to f_pix_site); **4c** (per-site temperature +
  bias on the map logit, fit by W NLL on the labelled P-CBIS cal4c slice; CBIS only).

Real labels this arm touches (user-approved 2026-10-03), all outside the test sets: CBIS Mass-Train masks, used to
exclude real lesions from insertion backgrounds and negatives, for the realism-audit real crops, for the EM truth and
to fit 4c. No real mask is a training target. **The arm is not "synthetic-only".**

## Pre-registration (copied from the design; frozen)
**Primary Holm family (alpha 0.05; T-CBIS CC; paired patient bootstrap, 2,000 replicates, seed 0)**
- C1: B\* vs B0, PxAP.
- C2: B\* vs B0, T-CDD CC presence AUROC (DeLong). If T-CDD is still blocked, C2 is reported as not run and Holm runs over
  C1, C3, C4.
- C3: B\* 4a vs B\* decl, Bx NLL.
- C4: B\* 4c vs B\* decl, Bx NLL.

**Predictions.** Support requires P1, P2 and P5.
- P1 (C1): B\* PxAP >= 1.15 x B0, paired CI above 0, Holm p < 0.05. CPM moves the same way.
- P2: B1c-site PxAP > B1c-MS (paired CI above 0), and B3a PxAP > B0 (paired CI above 0).
- P3: the B\* - B0 PxAP gain is larger in density 3-4 than in density 1-2 (difference-in-differences > 0).
- P4 (C2): needs T-CDD.
- P5 (C4): 4c lowers B\* Bx NLL by at least 30% relative to decl (Holm p < 0.05) and moves the median area ratio into
  [0.5, 2].
- P6 (C3, predicted negative): 4a does NOT lower Bx NLL. EM f_pix_hat / f_pix_true on P-CBIS is at most 0.6 for B0 and
  rises toward 1 for B\* without reaching 0.8.
- P7: Tent adds no PxAP over B1c-site (CI covers 0) and has a higher Bx NLL.
- Guard: B3a passes the in-silico guard vs A2 (test_p10 W NLL <= 1.10 x A2, PxAP >= A2 - 0.02; base BN, L5 refit).

**Refutations.**
- R1: the B\* - B0 PxAP CI covers 0, or the gain is under 15% relative.
- R2: B1c-site <= B1c-MS on PxAP within CI (BN effect is deployment context, not site statistics).
- R3: B3a <= B0 on PxAP within CI AND the density difference-in-differences CI covers 0.
- R4: B3a fails the in-silico guard; B\* is then not deliverable.
- R5: 4a lowers Bx NLL (paired p < 0.05) with EM ratio within [0.67, 1.5].
- R6: 4c leaves the median area ratio outside [0.5, 2], or lowers Bx NLL by under 30%.
- R7 (round level, for the orchestrator): arm A's deliverable matches or beats B\* on T-CBIS CC PxAP.

**Expected failures (pre-registered).** (1) 4a: EM ratio <= 0.6 on P-CBIS, 4a Bx NLL >= decl, area ratio falls.
(2) T-CMMD: the B\* AUROC upper CI bound stays below 0.5. (3) >10 mm masses: area ratio below 0.5, blob floor (0.382) at
or above B\*. (4) Tent: mean p on lesion pixels falls vs B1c-site, Bx NLL rises, PxAP unchanged.

**Realism audit** (before any real scoring): 50 hybrid vs 50 real Mass-Train mass crops at matched radius, small CNN,
5-fold patient CV. AUROC above 0.9 flags separability; every B3a gain is then reported with that caveat.

## Method and declared choices (fixed before any real score was computed)
- **Pools and splits** (`b_prep.py`, `splits.json`). P-CBIS patients are split bg 60 / hval 10 / cal4c 30 (seed 0), within
  strata of the patient's view set. P-CMMD is split bg 90 / hval 10. The contamination asserts pass: P-CBIS shares no
  patient with Mass-Test and P-CMMD none with T-CMMD. They are asserted again in `b_pool.py`.
  - bg: 415 patients / 736 images (694 usable); hval: 69 / 126 (118); cal4c: 207 / 369 (351).
  - P-CMMD bg: 797 patients / 2,344 images; hval: 89 / 264.
  - AdaBN, Tent and EM use every pool image that can be framed: 1,228 P-CBIS and 2,608 P-CMMD images.
- **Frame cache.** Pool images are framed by the frozen Phase-0 frame and cached as uint16 on `/data/1TB`. The cached
  breast masks equal the Phase-0 frame on 12 of 12 checked images (relative quantisation error < 1.1e-5).
- **Lesion signal** (`templates_*`, `insertion.json`). See deviation 1.
  - s_unit = [log(I_ld1.1 + 1) - log(I_ld1.0 + 1)] / 0.1 for the same phantom, radius and dose 100, with the local DC
    removed. The inserted signal is s = g x s_unit x (ld - d0), with ld drawn from {1.0, 1.06, 1.1}.
  - **d0 = 0.754**, from the median ld1.0 lesion-minus-ring contrast over the s_unit contrast (median 0.246, IQR
    0.138-0.309).
  - Templates: 1,000 from train phantoms (r5 400, r7 400, r9 200) and 50 from train_val phantoms (hybrid-val).
- **Insertion domain.** u = x^(1/gamma), where x is the image rescaled by its breast 0.5/99.5 percentiles. A per-image
  affine sets the breast-pixel sd of u to the M-SYNTH train log(v + 1) sd (0.624). Adding s there brightens the lesion
  in the forward image.
  - gamma_site comes from the grid {0.5, 0.75, 1, 1.5, 2, 3} by matching breast-pixel skewness to M-SYNTH (-1.32):
    **P-CBIS 2.0**, and **P-CMMD 3.0, at the grid edge**.
- **Placement.** Each lesion is centred on a breast pixel whose 5 mm box mean is above the breast median, at least 5 mm
  from the skin. On P-CBIS it is also at least 20 mm outside every Mass-Train mask. Lesions are separated by
  r_i + r_j + 10 mm. The gain is g ~ logU[0.5, 2].
- **Bank.** 24,000 crops, exactly 6,000 positive and 6,000 negative per site. They come from 668 P-CBIS images
  (386 patients) and 2,000 P-CMMD images (788 patients). Positive radii: r5 4,707, r7 4,872, r9 2,421.
  - Hybrid-val: 2,000 crops (500 / 500 per site) from hval patients x train_val lesions.
  - Negatives are uniform over non-lesion breast pixels of the inserted copy and of the clean copy, excluding P-CBIS
    masks dilated 20 mm.
- **B3a** (`b_train.py`). A2 init; each step has 32 M-SYNTH crops (the round-1 sampler, unchanged) and 32 hybrid crops
  (8 pos / 8 neg per site). AdamW at lr 1e-5 with cosine decay on all layers, AMP, 1,050 steps per epoch, 8 epochs.
  - Selection uses the mean of the NLL on A2's 4,096 train_val crops and on the 2,000 hybrid-val crops.
  - Seeds 0, 1 and 2 use different M-SYNTH plans, hybrid draws and torch seeds.
- **AdaBN** (`b_pool.py`). Whole-image passes on the frame, breast-standardised, with BN momentum None, BN in train mode
  and no grad.
- **Tent.** Starts from B1c-site and makes one shuffled pool pass in batches of 4. Adam at lr 1e-3 updates BN gamma/beta
  only, on the mean binary entropy of sigmoid(z) over breast cells.
- **4a.** BCTS is fit on the a2_cal_p50 breast cells (A2: a 1.022, b -3.373; B3a: a 0.945, b -2.655; pi_src 0.00743).
  Saerens EM runs on the 4,096-bin logit histogram of the bilinearly upsampled BCTS probability over pool breast pixels.
  The test map is upsample(sigmoid(a z + b + logit(f_pix_site x prev) - logit(pi_src))).
- **4c.** a x logit(p_decl) + b, fit by binned W NLL on the 351 P-CBIS cal4c images with complete masks.
  - B0: a 0.367, b -1.297; binned W NLL 0.0732 -> 0.0517.
  - B\*: a 0.215, b -3.760; binned W NLL 0.1543 -> 0.0664.
- **Real scoring** (`b_real_eval.py`). The Phase-0 functions are imported unchanged and only the map builder is swapped.
  A1_L5 reproduces Phase 0 exactly (0.0). A2_L5 reproduces Phase C to within 4.1e-8 (PxAP).

## Deviations (smallest possible, all listed)
1. **Lesion source.** M-SYNTH has no lesion-absent twin of a lesion phantom: odd cases carry the lesion, and even cases
   are different phantoms (checked: correlation 0.58 between case 1 and case 2). So the design's
   s = log(I_present) - log(I_absent) "for the same phantom" cannot be formed.
   - The ld1.1 and ld1.0 images of the same phantom are identical outside a diffuse noise floor, which gives the
     lesion's shape exactly (s_unit, positive on the mask for 1,000 of 1,000 templates after DC removal).
   - The full-lesion amplitude needs d0, which is estimated from the data.
   - Some ld pairs differ by a global log offset (|DC| median 0.0077, max 24.6), so the local DC is removed.
   - The b_prep header expected more than 90% of |s_unit| inside the window. It is 0.59 (median), so **that
     expectation failed**: the ld difference carries an image-wide noise floor. Inside the window that floor has sd 0.03
     against 0.78 on the mask (per unit density).
2. **gamma_site.** Mean and sd are matched by the per-image affine, so gamma is chosen on skewness alone. The grid is arm
   A's. P-CMMD sits at the grid edge (3.0).
3. **Bank storage.** float16 289 px crops, not uint16 256 px, so all four flips keep the exact centre geometry (checked
   against acore.centre_crop). The inserted copy is standardised with the clean image's breast mean and sd.
4. **Excluded pool images.** 3 P-CBIS images without a recovered spacing, and 65 with incomplete Mass-Train masks, are
   kept out of bg / hval / cal4c and the EM truth. They stay in AdaBN, Tent and EM.
5. **Realism audit.** A frozen ResNet-18 trunk with a logistic head is used, not a trained CNN, because 100 crops are too
   few to train one. The real crops come from cal4c patients.
6. **Tent.** The BN normalisation keeps the site running statistics, rather than Tent's batch statistics, so the deployed
   map is frozen and single-image as the design requires. The entropy is that of the net's own sigmoid(z).
7. **4a.** EM runs at pixel level, while BCTS is fit on cells (the round-1 recipe).
   - For P-CMMD, f_pix_site uses the declared T-CMMD prevalence (1152/1414) as the pool prevalence, because P-CMMD labels
     are not read. It is a diagnostic only.
   - 4a is not applied to T-CMMD, where a uniform shift leaves AUROC unchanged.
8. **4c optimiser (bug fix).** The first plain-Newton fit diverged for B0 (a = 5.4e12). It was replaced by damped Newton
   with backtracking, and the em4c pool pass was rerun. This happened before any real-test number had been computed.
9. **Not scored for arm B:** the legacy 0.05 mm spacing sensitivity (Phase 0 scored it for A1 only). T-CDD (C2, P4) is
   not run because the images are absent.
10. **Added (declared, read only):** arm A's deliverable DR-phys s0 L5 as a T-CBIS map, for the cross-arm R7.
11. **Added post hoc:** `posthoc_crops.json` (A2 vs B3a centre logits on the audit crops), written after the real scores
    were seen.

## Files (canonical outputs, written by `scripts/r2b/`)
- `splits.json`: pool patient splits and contamination asserts.
- `insertion.json`: frame-cache check, gamma_site, lesion templates and d0, bank composition.
- `audit.json`: realism audit. `posthoc_crops.json`: the POST HOC diagnostic.
- `train_history_b3a_s{0,1,2}.json`; `checkpoints/` (git-ignored: B3a weights, `pool_states.pt` (BN / Tent states),
  `pool_hists_*.npz`).
- `pool.json`: AdaBN / Tent summaries, EM (4a) with the Mass-Train truth, 4c fits.
- `results_msynth.json` (guard and stress rows), `per_image_msynth.csv`, `iso_fits_r2b.json` (M-SYNTH cal fits, BCTS).
- `results_real.json`, `per_image_tcbis.csv`, `per_image_tcmmd.csv`: real data and Holm.
- `infer_checks.json`, `preds/` (git-ignored).
- Code: `scripts/r2b/` (`bshared.py`, `b_prep.py`, `b_bank.py`, `b_audit.py`, `b_train.py`, `b_infer.py`,
  `b_msynth_eval.py`, `b_pool.py`, `b_real_eval.py`, `b_posthoc.py`, `run_b.sh`).
- Large regenerable binaries on `/data/1TB/breasts/artifacts/r2B/`: frame cache, templates, bank.
- Logs: `logs/mammography-lesion-classification-r2B_*.log`.

## Results

### Data, insertion and realism audit
- Hybrid crops are visibly bright blobs on both sites. On P-CMMD (gamma 3) they are fainter.
- **Realism audit** (`audit.json`; 50 hybrid vs 50 real, patient-grouped 5-fold CV):
  - With the GMIC NYU trunk, AUROC is **0.854** (fold seed 0, declared). Over seeds 0-9 the mean is 0.823 (range
    0.781-0.870).
  - With A2's trunk, AUROC is 0.840 (mean 0.821).
  - It is not above 0.9, so there is no formal flag. It is far from the wanted 0.5, so the hybrid is largely separable.
- **Post hoc** (`posthoc_crops.json`; median max centre logit):

  | net | real masses | hybrids |
  |---|---|---|
  | A2 | 3.36 | -0.13 |
  | B3a s0 | 1.21 | 6.93 |
  | B3a s1 | 1.89 | 5.57 |
  | B3a s2 | 1.44 | 6.46 |

  A2 already rates real masses as more lesion-like than the hybrids. Fine-tuning moves the net toward the hybrid
  signature and away from real masses.

### Training (`train_history_b3a_s*.json`)
| seed | best epoch | criterion | train_val NLL | hybrid-val NLL | minutes |
|---|---|---|---|---|---|
| A2 start | | 1.365 | 0.0877 | 2.643 | |
| s0 (declared) | 7 | 0.231 | 0.162 | 0.300 | 9.1 |
| s1 | 2 | 0.218 | 0.108 | 0.328 | 9.1 |
| s2 | 4 | 0.216 | 0.130 | 0.302 | 9.1 |

The hybrid task is learned (hybrid-val accuracy 0.86). The M-SYNTH train_val NLL rises from 0.088 to 0.11-0.16.

### In-silico guard vs A2_L5 (test_p10; paired phantom bootstrap, 2,000)
| map | W NLL | ratio to A2 [95% CI] | PxAP | PxAP - A2 [95% CI] | Bx NLL | area ratio | guard |
|---|---|---|---|---|---|---|---|
| A2_L5 | 0.003287 | 1 | 0.645 | 0 | 0.264 | 0.716 | |
| A1_L5 | 0.003141 | | 0.684 | | 0.256 | 0.718 | |
| **B3a s0 L5** | 0.003410 | 1.037 | **0.699** | +0.055 [0.013, 0.100] | 0.276 | 0.958 | **pass** |
| B3a s1 L5 | 0.003361 | 1.022 | 0.713 | +0.068 [0.028, 0.116] | 0.280 | 0.991 | pass |
| B3a s2 L5 | 0.003432 | 1.044 | 0.708 | +0.063 [0.027, 0.106] | 0.291 | 0.952 | pass |

- Reproduction: A2_L5 and A1_L5 match Phase C with relative difference 0.0. R4 is not triggered.
- B3a s0 W NLL ratio to A2: CI [0.920, 1.152]. B3a s0 vs A1 in silico: PxAP difference [-0.018, 0.046] (p = 0.34), W NLL
  ratio [0.968, 1.210].
- test_p50 (context): B3a s0 W NLL 0.01199 vs A2 0.01117, PxAP 0.754 vs 0.757.
- **Stress rows** (site states applied to M-SYNTH test_p10, not gated). The whole-image BN states are destructive in
  silico too, so it is not a real-site effect alone:

  | map | W NLL | PxAP |
  |---|---|---|
  | B\* with CBIS BN | 0.00494 | 0.487 |
  | B\* with CMMD BN | 0.00700 | 0.388 |
  | B1c-site (CBIS BN) | 0.00978 | 0.440 |
  | B1c-MS | 0.00666 | 0.402 |

### Pool fits (`pool.json`)
- **AdaBN shift.** Mean |delta mean| / sd over the 20 BN layers: A2 to M-SYNTH whole-image 0.30 (first layer 1.37);
  A2 to P-CBIS 0.14 (0.79); A2 to P-CMMD 0.13 (0.66). The whole-image context moves the statistics more than the real
  sites do.
- **Tent.** Entropy falls from 0.022 to 6.5e-5 on P-CBIS, and from 0.021 to 1.6e-5 on P-CMMD. That is the
  majority-class collapse predicted in expected failure (4).
- **EM on P-CBIS** (truth from Mass-Train masks over 1,163 complete images: f_pix_true 0.0121 pooled, 0.0143 mean of
  ratios):
  - B0: f_pix_hat 0.00374, **ratio 0.31** (BBSE 0.30). Mean BCTS q on lesion pixels 0.128.
  - B\*: f_pix_hat 0.976, **ratio 81** (BBSE 2.56). Its posteriors on the pool average 0.073 (10 x pi_src), and EM
    diverges toward 1.
  - P-CMMD (diagnostic): B0 3.1e-6, B\* 0.90.

### Real data, frozen Phase-0 protocol (T-CBIS CC primary: 163 images / 156 patients / 170 lesions; chance 0.0130; approximate labels)
| map | PxAP [95% CI] | CPM | top-1 | Bx NLL [95% CI] | Bx mean p on lesion px (obs 0.185) | median area ratio | W NLL |
|---|---|---|---|---|---|---|---|
| A1_L5 | 0.265 [0.206, 0.331] | 0.492 | 0.429 | 1.014 [0.871, 1.162] | 0.112 | 0.245 | 0.0732 |
| **B0 = A2_L5** | 0.270 [0.210, 0.341] | 0.480 | 0.417 | 0.891 [0.765, 1.023] | 0.167 | 0.483 | 0.0672 |
| B0_4a | 0.268 | 0.478 | 0.423 | 1.047 | 0.111 | 0.224 | 0.0754 |
| B0_4c | 0.270 | 0.480 | 0.417 | 0.574 [0.510, 0.639] | 0.116 | **1.011** | 0.0493 |
| B1c-MS L5 | 0.087 [0.066, 0.109] | 0.200 | 0.110 | 0.551 | 0.125 | 3.31 | 0.0898 |
| B1c-site L5 | 0.151 [0.114, 0.196] | 0.389 | 0.331 | 0.433 | 0.367 | 6.05 | 0.1131 |
| B1c-tent L5 | 0.013 [0.011, 0.016] | 0.014 | 0.006 | 2.905 | 0.000 | 0.000 | 0.2038 |
| B3a s0 L5 | 0.108 [0.080, 0.147] | 0.293 | 0.270 | 0.685 | 0.080 | 1.14 | 0.0591 |
| B3a s1 L5 | 0.159 [0.116, 0.214] | 0.362 | 0.313 | 0.657 | 0.109 | 1.12 | 0.0569 |
| B3a s2 L5 | 0.126 [0.091, 0.171] | 0.314 | 0.270 | 0.640 | 0.094 | 1.27 | 0.0577 |
| **B\* decl** | **0.051 [0.039, 0.069]** | 0.173 | 0.141 | 0.448 [0.406, 0.494] | 0.226 | 8.12 | 0.1353 |
| B\* 4a | 0.044 | 0.179 | 0.135 | 4.133 | 0.994 | 95.9 | 5.006 |
| B\* 4c | 0.051 | 0.173 | 0.141 | 0.770 [0.703, 0.836] | 0.019 | 1.29 | 0.0661 |
| arm A DR-phys s0 L5 | 0.306 [0.244, 0.374] | 0.482 | 0.436 | 0.931 | 0.169 | 0.335 | 0.0680 |
| blob | 0.088 [0.062, 0.120] | 0.133 | 0.141 | | | | |

**Pre-registered Holm family (T-CBIS CC; C2 not run, so Holm runs over C1, C3, C4)**
| contrast | difference [95% CI] | p_boot | p_Holm | prediction | verdict |
|---|---|---|---|---|---|
| C1 B\* - B0, PxAP | -0.219 [-0.277, -0.165] (-81%) | 0.001 | 0.003 | >= +15%, CI > 0 | **P1 fails; R1** (significant in the wrong direction). CPM -0.307 [-0.372, -0.250] |
| C3 B\* 4a - decl, Bx NLL | +3.68 [3.55, 3.84] | 0.001 | 0.003 | 4a does not lower Bx NLL | not lowered, as predicted; P6 still **fails**, because EM ratio B\* = 81 (predicted 0.31 < ratio < 0.8). R5 not triggered |
| C4 B\* 4c - decl, Bx NLL | +0.322 [0.288, 0.353] (+72%) | 0.001 | 0.003 | >= 30% lower, area ratio in [0.5, 2] | **P5 fails; R6** (the area ratio 8.12 -> 1.29 does enter [0.5, 2], but Bx NLL rises) |

**Decomposition (secondary, T-CBIS CC, paired, no Holm)**
- B1c-site - B1c-MS PxAP: +0.064 [0.037, 0.098]. That half of P2 holds, so R2 is not triggered, but both are far below
  B0. The whole-image BN pass is destructive in both cases.
- B1c-site - B0: -0.120 [-0.157, -0.084]; B1c-MS - B0: -0.184 [-0.245, -0.131].
- B3a - B0: -0.162 [-0.211, -0.118]. P2's second half fails. Seeds s1 and s2 are also below B0:
  [-0.155, -0.072] and [-0.191, -0.102].
- B\* - B3a: -0.057 [-0.086, -0.034].
- B1c-tent - B1c-site: PxAP -0.138 [-0.183, -0.101], Bx NLL +2.47 [2.27, 2.66]. P7 fails on PxAP: Tent is not neutral, it
  collapses. Expected failure (4) holds: mean p on lesion pixels goes from 0.367 to 5e-7.
- **4c on B0** (secondary): Bx NLL 0.891 -> 0.574 (-36%, [-0.388, -0.249]) and median area ratio 0.483 -> 1.011. PxAP is
  unchanged (-0.0004). On the unadapted map, the labelled per-site affine does what P5 predicted for B\*.
- 4a on B0: Bx NLL +0.155 [0.128, 0.181], area ratio 0.483 -> 0.224. Expected failure (1) holds for B0, with EM ratio
  0.31 <= 0.6.
- Monotone check: 4c changes PxAP by less than 5e-4 on both maps. 4a differs slightly because of isotonic ties
  (B\* 0.051 -> 0.044; B0 0.270 -> 0.268).
- **Density** (P3; pooled within groups, 71 vs 92 CC images):

  | map | density 3-4 PxAP | density 1-2 PxAP |
  |---|---|---|
  | B0 | 0.163 | 0.379 |
  | B\* | 0.061 | 0.054 |

  - The difference-in-differences is +0.224 [0.122, 0.314], so P3 "holds" formally. But both gains are **negative**:
    -0.101 in density 3-4 and -0.325 in density 1-2.
  - The signature is a smaller loss where A2 was already weak, not a gain in dense breasts.
- **Radius and margin** (CC):
  - >10 mm (18 images): B\* 0.136 vs B0 0.310 vs blob 0.382. B\*'s median area ratio there is 1.77 (B0 0.14), so
    expected failure (3) is half right: the blob floor stays above B\*, but B\* over-covers rather than under-covers.
  - Spiculated (41 images): B\* 0.076 vs B0 0.347.
- **MLO and all views:**
  - MLO PxAP: B0 0.107, B1c-site 0.061, B3a 0.062, B\* 0.030 (blob 0.035; A1 0.172).
  - All views: B0 0.160, B\* 0.037.
  - Every arm-B variant is below B0 in every view (all CIs exclude 0).
- **T-CMMD CC** (707 images, 576 mass / 131 calcification-only; top-N AUROC, a preference not a presence measure; P-CMMD
  site states):

  | map | AUROC [95% CI] |
  |---|---|
  | A1 | 0.288 |
  | B0 | 0.414 [0.365, 0.464] |
  | B1c-MS | 0.481 |
  | B1c-site | **0.531 [0.472, 0.586]** |
  | B1c-tent | 0.472 |
  | B3a | 0.460 |
  | B\* | 0.443 [0.387, 0.498] |
  | blob | 0.638 |

  - DeLong vs B0: B1c-site +0.116 (p = 0.0002), B\* +0.029 (p = 0.36), B3a +0.045 (p = 0.21).
  - Expected failure (2) holds: the B\* upper CI bound is 0.498, below 0.5.
  - The site BN statistics are the only arm-B ingredient that moves T-CMMD to chance or above.
- **R7 (cross-arm, for the orchestrator):** B\* - arm A DR-phys s0 PxAP -0.255 [-0.313, -0.198]. R7 is triggered: arm A's
  deliverable beats B\*.

### Reading (scope-honest)
1. **Arm B's claim is refuted on T-CBIS.** Real backgrounds plus site BN statistics lower CC PxAP from 0.270 to 0.051,
   below the non-learned blob. The loss is significant after Holm and holds in every view, every seed and every stratum.
2. **B3a passes the in-silico guard and fails on real data.** Its M-SYNTH PxAP rises (0.645 -> 0.699), but its real
   PxAP falls (0.270 -> 0.108).
   - The realism audit (AUROC 0.85) and the post hoc logits fit one reading: the net learned the hybrid's insertion
     signature, and real masses that look unlike it are pushed toward negative.
   - Design risk (5) names this mechanism. This experiment does not isolate it: the d0 estimate, the gamma_site choice
     and real masses among the unlabelled negatives are not varied.
3. **Whole-image AdaBN is destructive, even in silico.** On M-SYNTH, B1c-MS halves the map quality (stress row).
   - On real data, site statistics are better than M-SYNTH whole-image statistics (P2 first half). That points to a
     deployment-context effect plus a smaller site effect, not to "site statistics are what is missing".
   - AdaBN does make real maps over-predict (area ratio 6) with lower Bx NLL. That is calibration bought by spreading
     probability, not ranking.
4. **Calibration.** Unlabelled EM fails both ways: it under-estimates on B0 (0.31) and diverges on B\* (81).
   - The labelled 2-parameter affine fixes B0's real calibration (Bx NLL -36%, area ratio 1.01) but not B\*'s, whose
     W-fit increases Bx NLL.
   - "Affine is enough" holds for the unadapted map only. It is a CBIS-only, same-dataset fit (design risk 7).
5. Real labels touched: CBIS Mass-Train masks only (exclusions, audit, EM truth, 4c fit). Labels are approximate, and
   CBIS FP rates are upper bounds. T-CDD (co-primary) is still not run.
6. The base model is A2_L5, which fails its own guard vs A1 (flag above). A1 L5 sits next to every number. Every arm-B
   variant is also below A1 on T-CBIS CC (B\* - A1 -0.214 [-0.273, -0.160]).

## Compute
- **GPU wall clock: about 1.6 h**, against the design's 3.3 GPU-h. It breaks down as:
  - audit + probe: 2 min
  - B3a training: 29 min (3 x 9.1)
  - M-SYNTH inference: 3 min
  - in-silico scoring: 3 min
  - pool passes (AdaBN, Tent, EM / 4c): 9 min, plus a 2.5 min em4c rerun (deviation 8)
  - stress rows: 3 min
  - real inference: 7 min
  - real scoring: 35 min
- **CPU:** frame cache 6.5 min (20 GB on `/data/1TB/breasts/artifacts/r2B`), templates 3 min, bank 2 min. The first
  bank and cache attempts failed on a wrong mask path, a non-deterministic seed and a quota-loop bug. All were fixed
  before training.
- Round-1, Phase-0, Phase-C and arm-A directories were only read.
