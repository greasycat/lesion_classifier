# Round 2, arm A: mechanism (target-free physics randomization, harmonizer, shift-aware calibration)

Purpose: test design A (`research/mammography-lesion-classification/round-2/designs/A.toml`, binding). The hypothesis is that
the M-SYNTH-to-real localization gap of the A2 lesion map comes mostly from the image-formation chain: intensity transfer
curve, detector MTF and noise, pixel pitch and scale, and vendor high-frequency enhancement.
Expectation: pre-registered below. It was written on 2026-10-04, after the noise-model check and the code smoke tests and
before any full S0, training or real-data result existed.
Created: 2026-10-04. Plan: `research/mammography-lesion-classification/round-2/plan.md`. Frozen real-data protocol: Phase 0
(`experiments/mammography-lesion-classification-r2-phase0/protocol.toml` v1, `scripts/r2/p0_eval.py`).

**Status (2026-10-04): run and scored.**
- **Mixed result. The mechanism signature reproduces in silico; the real gain is fragile.**
- S0 holds P0 a-c: the chain cuts A2 test_p10 PxAP by 38%, more in dense breasts, and shrinks lesion logits. The
  calcification probe (P0 d) fails.
- **C1** (DR-phys s0 vs A2, T-CBIS CC PxAP) is significant after Holm: +0.036 [0.006, 0.062], p_holm = 0.045.
  - It is **not robust to seed**. DR-phys s1 is *worse* than A2 (0.233 vs 0.270), and the s0-s1 spread of 0.074
    exceeds the gain.
- **C2** (DR-phys vs DR-reg) is not significant, so R2 holds: no evidence that the gain is physics-shaped rather than
  generic.
- **C3** (H3 harmonizer) is not significant (R3).
- **C4** (4b calibrator) lowers Bx NLL significantly, but only by 2.2%, against the predicted 15% or more (P4 fails).
- **R5 is triggered:** DR-phys lowers T-CMMD AUROC further (0.364 vs 0.414, DeLong p = 0.033).
- Every net and calibrator passes the in-silico guard vs A2.
- Every number below comes from `s0_results.json`, `h3.json`, `noise_model.json`, `train_history_*.json`,
  `results_msynth.json` or `results_real.json`.

## Base model (flagged; this is not the arm's own choice)
- Base = **A2 = A2_L5**, the pre-registered Phase-C map. Design A names A2 as its base, and the workflow task names it too.
- Phase C reported that A2_L5 **fails the in-silico guard vs A1** on test_p10 PxAP (−0.039; the limit is −0.02). It also
  said that the base for Phases 1-4 is a user decision. No user decision was found in the repo.
- So arm A runs on A2_L5 as designed. Every arm-A contrast is relative to A2, and A1 is reported next to it, so the
  numbers stay interpretable if the user later picks another base.
- A2MS_L5, which was not selected, is not used anywhere in arm A.

## Hypothesis (design A.toml)
The localization gap is substantially caused by the image-formation chain. Three things follow:
- (i) pushing M-SYNTH test through that chain reproduces the real-data failure signature in silico;
- (ii) training A2 under physics-shaped randomization (DR-phys) raises T-CBIS CC PxAP over both A2 and a matched generic
  randomization (DR-reg);
- (iii) a calibrator fit only on physics-perturbed M-SYNTH cal lowers real Bx NLL.

## Pre-registration (copied from the design; frozen)
**P0 (S0, A2 only, test_p10, K = 8 fixed draws)**
- The relative PxAP drop, averaged over the draws, is at least 25%.
- The drop is larger in hetero+dense than in fatty+scattered.
- The lesion-minus-background logit contrast shrinks and the median area ratio falls.
- The calcification-probe max-p ratio (cluster vs the same location without specks) rises at least 2x under the
  unsharp-mask component.
- **R0:** a relative drop under 10%, or no density dependence. Either one withdraws the arm's claim; P1-P2 are still
  reported.

**Primary contrasts (T-CBIS CC, Holm over C1-C4 at alpha 0.05; paired patient bootstrap, 2,000 replicates, seed 0)**
- C1: DR-phys s0 L5 vs A2 L5, PxAP. P1 predicts a gain of +0.03 to +0.08 (Holm p < 0.05).
- C2: DR-phys s0 L5 vs DR-reg L5, PxAP. P2 predicts DR-phys wins, and DR-reg lands within +/−0.02 of A2.
- C3: A2+H3 vs A2 L5, PxAP. P3 predicts at least +15% relative, and a gain smaller than DR-phys's.
- C4: DR-phys 4b vs DR-phys L5, Bx NLL. P4 predicts at least 15% lower. The median area ratio rises but stays below 0.5,
  and PxAP and AUROC stay unchanged (monotone map).
- C5 (DR-phys vs A2, T-CDD presence AUROC) joins the family when the T-CDD images exist. They still do not, so C5 is not
  run.

**Refutations**
- R1: the C1 CI includes 0 or is negative.
- R2: the C2 CI includes 0 or favours DR-reg. This refutes "physics-shaped" even if P1 holds.
- R3: the C3 CI includes 0.
- R4: 4b does not lower Bx NLL, or lowers it only by failing the guard.
- R5: the DR-phys gain sits in density 1-2 rather than 3-4, or the T-CMMD AUROC falls.

**In-silico guard (vs A2_L5, test_p10, point estimates)**
- W NLL no more than 1.10x, and PxAP no more than 0.02 lower.
- A failure is reported and costs that variant winner status. No replacement variant is drawn.

**Seed rule**
- The DR-phys vs A2 delta is called robust only if it exceeds the s0-s1 spread.

**Expected failures (pre-registered)**
- The >10 mm stratum, the spiculated vs other margin gap, and absolute real Bx calibration are not fixed.

## Method and declared choices (all fixed before any arm-A result)
- **Nets.** Every net is the A2 recipe, imported unchanged: `scripts/patch_msynth/train.py` sampler and plans, the
  `scripts/r2c/c_train.py` schedule, the same GPU contrast/noise jitter, and the same 4,096 unperturbed train_val
  selection crops.
  - The only difference is the crop augmentation in `scripts/r2a/aphys.py`.
  - DR-reg (p 0.8) and DR-phys s0 (p 0.8) share A2's sampler plans (seed 1000 + epoch) and crop centres.
  - DR-phys s1 changes the plans, the torch seed and the theta stream.
  - The identity branch of each DR net is A2's crop, bit for bit (selftest).
  - A perturbed train_val curve is logged as a diagnostic only.
- **Phi_theta.** The ranges are declared in the `aphys.py` header. The order is scale +/−15% about the target, then pitch
  U(0.05, 0.10) mm, MTF sigma U(0, 2) px, quantum noise at dose U(0.2, 1), electronic noise, structure noise (p 0.3),
  T(v) (s/vmax log-uniform over 1e-3..10, gamma U(0.5, 2)), W/L tail clip 0-2%, film sigmoid (p 0.3), unsharp mask
  (p 0.5, r U(1, 8) mm, amount U(0, 1.5)), 8-bit quantisation (p 0.5), and finally breast standardisation from the
  8x-downsampled copy. Crops carry a 96 px margin.
  - Ranges the design leaves open were fixed here: electronic sd, structure amplitude and scale, sigmoid kappa and mu,
    and unsharp sigma = r/2.
- **Noise gain (design risk 1).** `noise_model.json` (`a_noise.py`) uses 40 train phantoms x 4 dose pairs from M-SYNTH
  only.
  - Noise variance is **not linear** in the stored value. Its exponent is alpha = 3.06 (IQR 3.02-3.12), and the 1/dose law
    holds: the median c100 is 2.4-2.8e-4 across the four doses.
  - alpha ≈ 3 is the signature of a stored value proportional to 1/(detector counts).
  - So, as the design's risk-1 mitigation prescribes, noise is injected with the measured power law
    c100 · v'^alpha · (1/d − 1), where v' is v divided by the image's breast median. This is equivalent to Gaussian
    noise after the variance-stabilising transform. It replaces k·v·(1/d − 1) (logged deviation).
- **S0.** test_p10 (667 images / 67 lesion images) under the identity and 8 fixed draws (seed 20261004).
  - The per-component stress test applies each of the 7 components alone, forced on with each draw's parameters.
  - Scoring uses A2_L5, with the p10 isotonic refit on a2_cal_p10 from the saved r2C logits.
  - The identity must reproduce Phase C's A2_L5 within 1%.
  - Calcification probe: 300 lesion-free test_p10 images (seed 0). Each gets one cluster of 5-15 Gaussian specks
    (FWHM 0.15-0.4 mm) in a 10 mm disc, with peak contrast U(1, 3) x the local quantum-noise sd.
    - Max-p is read in a 6 mm disc, against the same disc without specks.
    - Conditions: identity, the unsharp mask alone (8 draws' settings), and Phi without its geometric step (8 draws).
      Geometry is left out so that the cluster location stays fixed.
    - A2_L5 is primary. The L4 max-p (same ranking, no isotonic steps) is a declared resolution aid only.
- **H3** (`a_h3.py`). r = exp(C x^(1/gamma)) − 1 on breast pixels rescaled by their 0.5/99.5 percentiles.
  - **Deviation:** the design's literal exp(C − x^(1/gamma)) − 1 inverts polarity, turning a bright lesion dark, which
    contradicts the design's own polarity fact. The polarity-preserving inverse of T is used instead.
  - C = log(1 + R), with R the median 99.5/0.5 percentile ratio of M-SYNTH train breast pixels.
  - gamma per site comes from the grid {0.5, 0.75, 1, 1.5, 2, 3}. It is chosen on 300 unlabelled P-pool images (P-CBIS
    for T-CBIS, P-CMMD for T-CMMD) by the standardised distance of mean skewness and log kurtosis to M-SYNTH train.
  - The per-image gamma is a sensitivity only.
- **4b.** Isotonic on the pooled L4 logit histogram of the a2_cal full view (990 images) under the identity plus the same
  8 draws, followed by the declared analytic shift.
  - Real: it shifts to prevalence 1, as Phase 0 does.
  - In silico: it is fit at p_full and shifted to p10.
  - The unperturbed full-view L5 ("L5full") is reported as the calibrator-data control.
  - It is applied to DR-phys s0 (primary, C4) and to A2 (secondary).
- **Real scoring.** The Phase-0 functions in `scripts/r2/p0_eval.py` are imported unchanged; only the map builder is
  swapped, as Phase C did.
  - The real L5 of every net = its full-view isotonic + shift to prevalence 1 (Phase-C convention).
  - The A1_L5 and A2_L5 reproductions must match Phase 0 and Phase C exactly.

## Deviations (smallest possible, all listed)
1. **Noise model.** It follows the power law (alpha 3.06), not linear k·v. This is the design's own risk-1 branch.
2. **H3 inverse.** The polarity-preserving form is used, with a declared constant C.
3. **Profiling gate.**
   - The per-crop chain runs at 0.18 s/step (3.2 min/epoch; A2's recipe already ran at 0.117 s/step), with GPU
     utilisation under 50%.
   - The design's fallback (pre-render 4 theta draws per memmap tile) would need about 240 GB for 6,598 full images x 4
     draws and would cut diversity.
   - Since the per-crop chain fits the 4 GPU-h budget, per-crop randomization was kept.
4. **DR-reg.**
   - It runs at p 0.8 to match DR-phys.
   - The "random 90% crop rescaled" is implemented as a zoom U(1.0, 1.11) about the target pixel, so that the centre
     label stays defined.
5. **Calcification probe.** It uses 300 images and no geometric step. L4 max-p is added as a secondary. Erosion treats
   the image border as non-breast (a crash fix: specks fell outside the image at the chest wall).
8. **P-CBIS pool for H3.** The 3 of 1,231 Mass-Train images with no recovered DDSM spacing are excluded, because they
   cannot be framed.
9. **Compute.** About 4.8 GPU-h productive, against the about-4 budget (see Compute).
6. **Optional DR-phys+strong is not run.** The budget was kept for the three core nets.
7. **T-CDD (C5) is not run.** The images are still absent.

## Files (canonical outputs)
- `noise_model.json`: risk-1 check, alpha and c100.
- `s0_results.json`, `s0_per_image.csv`, `s0_probe.csv`, `a2_iso_p10.json`: S0.
- `h3.json`: H3 C, gamma per site, sanity.
- `train_history_{drreg_s0,drphys_s0,drphys_s1}.json`; `checkpoints/` (git-ignored).
- `preds/` (git-ignored), `infer_checks.json`, `cal4b_hist.npz` (git-ignored, summarised in `results_msynth.json`).
- `results_msynth.json`, `per_image_msynth.csv`, `iso_fits_r2a.json`: in-silico guard and calibrators.
- `results_real.json`, `per_image_tcbis.csv`, `per_image_tcmmd.csv`: real data, Holm.
- Code: `scripts/r2a/` (`aphys.py`, `aeval.py`, `a_noise.py`, `a_s0.py`, `a_h3.py`, `a_train.py`, `a_infer.py`,
  `a_msynth_eval.py`, `a_real_eval.py`, `run_a.sh`).
- Logs: `logs/mammography-lesion-classification-r2A_*.log`.

## Results

### Checks
- **S0 identity reproduces Phase C exactly.** A2_L5 on test_p10 gives W NLL 0.003287, PxAP 0.6446 and Bx NLL 0.2636,
  with a relative difference of 0.0 (`s0_results.json` `reproduction_A2_L5_test_p10`).
- **In-silico scorer reproduces Phase C exactly.** A2_L5 and A1_L5 on test_p10 (W NLL 0.003287 / 0.003141, PxAP
  0.645 / 0.684) match with a relative difference of 0.0 (`results_msynth.json` `reproduction`).
- **Real scorer reproduces Phase 0 and Phase C.**
  - A1_L5 on T-CBIS CC: PxAP 0.2652, CPM 0.4918, Bx NLL 1.0138, exactly.
  - A2_L5: PxAP 0.2704, CPM 0.480, Bx NLL 0.891, within 5.8e-7. The residual comes from reading the isotonic fit back
    from JSON.
- **Inference.** On both real sets, 0 breast masks differ from Phase 0, and the A2 logits match r2C exactly (max abs
  difference 0.0) (`infer_checks.json`).
- **The aphys selftest passes.** Its identity crop equals A2's crop, T and H3 are monotone, and H3 inverts T exactly.
  The noise injection gives variance 0.02222 against a model value of 0.02230.

### Noise model (design risk 1; `noise_model.json`)
- Inputs: 40 train phantoms x 4 dose pairs, 160 fits.
- The variance of the dose difference scales as v'^alpha with **alpha = 3.06 (IQR 3.02-3.12)**, not linearly.
- The 1/dose law holds: the median c100 is 2.76 / 2.50 / 2.44 / 2.40 e-4 at doses 20 / 40 / 60 / 80.
- So the stored M-SYNTH value behaves like 1/(detector counts), and DR-phys injects noise with the measured power law
  (the design's risk-1 branch).

### S0: mechanism exposure on A2 (test_p10, 667 images / 67 lesion images / phantom bootstrap)
| quantity | identity | Phi_theta, 8 draws | prediction | verdict |
|---|---|---|---|---|
| PxAP | 0.645 | 0.571, 0.268, 0.418, 0.550, 0.437, 0.042, 0.445, 0.446 | drop >= 25% | **holds**: 38.4% [31.1, 46.6] |
| relative PxAP drop, fatty+scattered (30 lesion images) | 0.946 | mean 0.677 | | 28.4% |
| relative PxAP drop, hetero+dense (37 lesion images) | 0.446 | mean 0.203 | larger in dense | **holds**: 54.5%; difference [0.130, 0.389], p = 0.001 |
| median (lesion − background) FCN logit shift | 0 | −0.46 to −9.69, mean −3.83 | shrinks | **holds** |
| median area ratio | 0.716 | mean 0.202 | falls | **holds** |
| probe max-p ratio, cluster vs same disc without specks | 1.00 | unsharp mask alone: mean 1.04; Phi without geometry: 1.00 | >= 2x under unsharp mask | **fails** (1.04x; L4 secondary 0.95x) |

- R0 is not triggered: the drop is not under 10%, and the density dependence is present.
- **Per component** (each alone, forced on, mean over 8 draws; relative PxAP drop / W NLL ratio):
  - film sigmoid 28.8% / 1.55
  - curve T (+ W/L) 12.9% / 1.32
  - geometry 7.2% / 1.11
  - unsharp mask 6.4% / 1.20
  - quantisation 6.4% / 1.10
  - noise 4.6% / 1.08
  - MTF 2.2% / 1.21

  The intensity transfer (sigmoid and curve) carries most of the drop. This is a component sweep on A2 only, with no
  per-component retraining (design risk 2).
- **Probe.** The specks almost never change the A2_L5 max-p in their disc. Under the identity, the isotonic L5 is
  step-shaped at low p, and the median max-p is identical with and without specks. The unsharp mask does not create
  calcification firing in silico. The T-CMMD calcification preference (Phase 0) is therefore **not** reproduced by
  this chain.

### H3 harmonizer (`h3.json`)
- C = log(1 + 14.9) = 2.77. The M-SYNTH train breast pixels give skewness −0.50 (sd 0.10) and log kurtosis 0.72
  (sd 0.06), over 200 images.
- **gamma = 3.0 for both pools**, which is the edge of the grid.
- The standardised moment distance falls monotonically along the grid and is still large at gamma = 3: 94 for P-CBIS
  and 276 for P-CMMD. No grid value brings the real pools close to M-SYNTH.
- The per-image gamma is 3.0 for 263 of 361 T-CBIS images and 1,401 of 1,414 T-CMMD images.
- **Sanity check fails.** Forward T at gamma 3, then H3, gives M-SYNTH test_p10 PxAP 0.569 vs 0.645 (−11.7%; limit 5%).
  H3 is not a clean inverse of the declared curve, because of the percentile rescaling. C3 carries this caveat.

### Training (`train_history_*.json`; selection = A2's 4,096 unperturbed train_val crops)
| net | best epoch | train_val NLL | perturbed NLL at best (diagnostic) | minutes |
|---|---|---|---|---|
| A2 (Phase C) | 4 | 0.0877 | | 30.6 |
| DR-reg s0 | 7 | 0.0866 | 0.256 | 49.9 |
| DR-phys s0 | 7 | 0.0910 | 0.133 | 55.6 |
| DR-phys s1 | 5 | 0.1010 | 0.141 | 56.5 |

- Epoch-0 NLL matches A2's (0.237 for DR-reg, 0.231 for DR-phys), as expected for an identical head-only epoch.
- DR-phys roughly halves the NLL on perturbed crops relative to DR-reg (0.133 vs 0.256).

### In-silico guard vs A2_L5 (test_p10; paired phantom bootstrap, 2,000 replicates)
| map | W NLL | ratio to A2 [95% CI] | PxAP | PxAP − A2 [95% CI] | Bx NLL | median area ratio | guard |
|---|---|---|---|---|---|---|---|
| A2_L5 (base) | 0.003287 | 1 | 0.645 | 0 | 0.264 | 0.716 | |
| A1_L5 (context) | 0.003141 | | 0.684 | | 0.256 | 0.718 | |
| DR-reg L5 | 0.003194 | 0.971 [0.895, 1.044] | 0.676 | +0.032 [−0.003, 0.073] | 0.261 | 0.874 | pass |
| DR-phys s0 L5 | 0.003075 | 0.935 [0.840, 1.025] | 0.690 | +0.045 [0.004, 0.092] | 0.261 | 0.721 | pass |
| DR-phys s1 L5 | 0.003321 | 1.010 [0.903, 1.126] | 0.654 | +0.009 [−0.040, 0.056] | 0.264 | 0.853 | pass |
| A2 4b | 0.003406 | 1.036 [0.991, 1.102] | 0.644 | −0.001 [−0.021, 0.017] | 0.247 | 0.592 | pass |
| DR-phys 4b | 0.003155 | 0.960 [0.871, 1.054] | 0.678 | +0.034 [−0.013, 0.082] | 0.246 | 0.725 | pass |

- In silico, DR-phys s0 is no worse than A1: PxAP difference [−0.025, 0.036], p = 0.69.
- 4b vs the unperturbed full-view isotonic (DR-phys): W NLL difference [−1.3e-5, 3.7e-5] (p = 0.30); Bx NLL
  difference [−0.0069, −0.0035] (p = 0.001).
- test_p50 (context): DR-phys s0 has W NLL 0.01143 vs A2 0.01117 and PxAP 0.753 vs 0.757.

### Real data, frozen Phase-0 protocol (T-CBIS CC primary: 163 images / 156 patients / 170 lesions; chance 0.0130; approximate labels)
| map | PxAP [95% CI] | CPM [95% CI] | top-1 | Bx NLL [95% CI] | Bx mean p on lesion px (observed fraction 0.185) | median area ratio |
|---|---|---|---|---|---|---|
| A1_L5 | 0.265 [0.206, 0.331] | 0.492 [0.425, 0.566] | 0.429 | 1.014 [0.871, 1.162] | 0.112 | 0.245 |
| A2_L5 | 0.270 [0.210, 0.341] | 0.480 [0.411, 0.555] | 0.417 | 0.891 [0.765, 1.023] | 0.167 | 0.483 |
| DR-reg L5 | 0.284 [0.224, 0.351] | 0.461 [0.390, 0.527] | 0.423 | 0.955 [0.827, 1.087] | 0.166 | 0.369 |
| **DR-phys s0 L5** | **0.306 [0.244, 0.374]** | 0.482 [0.416, 0.556] | 0.436 | 0.931 [0.799, 1.068] | 0.169 | 0.335 |
| DR-phys s1 L5 | 0.233 [0.179, 0.294] | 0.412 [0.343, 0.480] | 0.380 | 0.862 [0.732, 1.000] | 0.192 | 0.685 |
| DR-phys 4b | 0.307 [0.244, 0.374] | 0.485 [0.419, 0.556] | 0.429 | 0.910 [0.781, 1.044] | 0.174 | 0.380 |
| A2 4b | 0.268 [0.207, 0.339] | 0.480 [0.411, 0.554] | 0.423 | 0.716 [0.618, 0.817] | 0.179 | 0.700 |
| A2+H3 L5 | 0.276 [0.216, 0.346] | 0.486 [0.414, 0.556] | 0.423 | 0.882 [0.758, 1.013] | 0.168 | 0.489 |
| A2+H3 per-image gamma | 0.267 [0.209, 0.333] | 0.491 [0.420, 0.561] | 0.417 | 0.890 | 0.157 | 0.416 |
| blob | 0.088 [0.062, 0.120] | 0.133 [0.094, 0.174] | 0.141 | | | |

**Pre-registered Holm family (T-CBIS CC; paired patient bootstrap, 2,000 replicates)**
| contrast | difference [95% CI] | p_boot | p_Holm | prediction | verdict |
|---|---|---|---|---|---|
| C1 DR-phys s0 − A2, PxAP | +0.036 [0.006, 0.062] | 0.015 | **0.045** | +0.03 to +0.08, Holm p < 0.05 | P1 holds formally; **not robust to seed** (s0-s1 spread 0.074 > 0.036) |
| C2 DR-phys s0 − DR-reg, PxAP | +0.022 [−0.005, 0.046] | 0.108 | 0.186 | DR-phys > DR-reg | **P2 fails, R2**: the gain is not shown to be physics-shaped (DR-reg − A2 = +0.014, inside +/−0.02 as predicted) |
| C3 A2+H3 − A2, PxAP | +0.006 [−0.001, 0.013] (+2.1% relative) | 0.093 | 0.186 | >= +15% relative | **P3 fails, R3** |
| C4 DR-phys 4b − L5, Bx NLL | 0.931 → 0.910 (−2.2%), [−0.025, −0.017] | 0.001 | **0.004** | >= 15% lower | significant but **P4 fails** on size; not R4 (it does lower Bx NLL and passes the guard). Area ratio 0.335 → 0.380 (< 0.5, as predicted); PxAP 0.306 → 0.307 (monotone map) |

C5 (T-CDD presence) is not run: the images are absent.

**Seed.**
- DR-phys s1 vs A2 on CC PxAP: [−0.067, −0.011] (p = 0.009); CPM [−0.120, −0.025].
- The second seed of the same recipe is *below* A2 on CC, so the C1 gain belongs to one seed, not to the recipe.
- A2 itself is a single seed.

**Secondary (not in Holm)**
- **Density interaction (CC).**
  - The DR-phys − A2 gain is +0.021 in density 3-4 and +0.004 in density 1-2. The difference is [−0.043, 0.072]
    (p = 0.57), so it has the predicted direction and is not significant.
  - Per density (A2 / DR-phys): 1: 0.514 / 0.468; 2: 0.340 / 0.394; 3: 0.151 / 0.184; 4: 0.192 / 0.202.
- **Radius (CC).**
  - **>10 mm (18 images): A2 0.310, DR-phys 0.401.** The difference is [0.009, 0.150] (p = 0.03); the blob floor is
    0.382.
  - The design pre-registered that this stratum would *not* be fixed. Scale jitter of +/−15% moved it.
  - <=7.5 mm (107 images): 0.248 vs 0.268, CI includes 0.
- **Margin (CC).** Spiculated (41): A2 0.347, DR-phys 0.360, CI includes 0. Other (122): 0.246 vs 0.287, [0.006, 0.072].
  - The gain is in non-spiculated masses. The spiculated-other gap narrows from 0.101 to 0.073, which runs against the
    pre-registered "does not shrink".
- **MLO and all views reverse Phase C's A2 regression.**
  - MLO PxAP (185 images): A2 0.107, DR-reg 0.190, DR-phys s0 0.204, DR-phys s1 0.169 (A1 0.172).
    - DR-phys − A2 [0.064, 0.129] and DR-reg − A2 [0.055, 0.113], both p = 0.001. DR-phys − DR-reg [−0.015, 0.042].
  - All views (348): DR-phys 0.252 vs A2 0.160, [0.065, 0.117]. DR-phys − DR-reg [−0.001, 0.039] (p = 0.06).
  - On MLO even s1 beats A2, so randomisation helps where A2 was weakest, but generic DR-reg does about as well.
- **T-CMMD CC** (707 images, 576 mass / 131 calcification-only breasts; top-N AUROC, mass vs calcification preference):

  | map | AUROC [95% CI] |
  |---|---|
  | A1 | 0.288 [0.243, 0.336] |
  | A2 | 0.414 [0.365, 0.464] |
  | DR-reg | 0.414 [0.363, 0.464] |
  | DR-phys s0 | 0.364 [0.313, 0.420] |
  | DR-phys s1 | 0.245 [0.193, 0.303] |
  | A2+H3 | 0.456 [0.404, 0.506] |
  | blob | 0.638 |

  - DeLong vs A2: DR-phys −0.050 (p = 0.033), DR-phys s1 −0.169 (p = 6e-10), A2+H3 +0.041 (p = 1e-9).
  - **R5 (signature contradiction) is triggered**: DR-phys makes the calcification preference worse, not better.
  - The per-image-gamma H3 moves T-CMMD in the predicted direction but stays below 0.5.
- **4b on A2** (secondary): Bx NLL 0.891 → 0.716 and area ratio 0.483 → 0.700, with PxAP 0.270 → 0.268 (isotonic ties).
  - The shift-aware calibrator helps A2 far more than DR-phys, which already saw the physics family in training.

### Reading (scope-honest)
1. **The physics chain can produce the real failure signature in silico (P0 a-c), but not the calcification part
   (P0 d).** The arm's claim is therefore not withdrawn under R0. The film-sigmoid and transfer-curve components carry
   most of the in-silico damage.
2. **Training through that chain is not shown to transfer better than generic augmentation.**
   - C1 is nominally significant for seed 0.
   - Seed 1 of the same recipe is below A2, and C2 (physics vs generic) is null.
   - Under the design's own seed rule the DR-phys gain is not robust. R2 refutes the "physics-shaped" claim.
3. **The deterministic inverse curve (H3) does nothing measurable.** Its gamma sits at the edge of the grid, and its
   sanity check fails.
4. **Shift-aware calibration (4b) improves real Bx NLL only slightly on DR-phys (−2.2%), well short of the predicted
   15%.** On A2 it does much more (−20%), which is a secondary result.
5. **Robust across this arm:** all DR nets improve MLO and all-view localization over A2, so A2's MLO regression is
   reversed.
6. **Labels.** Real labels are approximate (coarse CBIS outlines). CBIS FP rates are upper bounds. No real data was
   fitted on, and no real label was read except the frozen test masks at scoring.

## Compute
- **GPU wall clock, productive:** S0 64 min, H3 2.5 min, training 162 min (49.9 + 55.6 + 56.5), inference 27 min,
  in-silico scoring 4 min, real scoring 27 min. Total about 4.8 h, against the design's about 3.1 GPU-h.
- **Lost to failed attempts:** a first S0 stopped for speed fixes (about 6 min), a second S0 that crashed in the probe
  after its stress pass (about 58 min), and loader profiling (about 10 min).
- **Why it took longer:** the job was CPU-bound throughout (GPU utilisation under 50%), and three nets at about
  53 min each exceed the design's 0.7 GPU-h estimate.
- The optional DR-phys+strong was not run.
