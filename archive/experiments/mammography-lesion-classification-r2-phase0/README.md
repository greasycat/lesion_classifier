# Round 2, Phase 0: the frozen real-data protocol and the round-1 baselines

Purpose: set the real-data test that M-SYNTH actually teaches (where a mass is, and whether one is present), freeze it
before any mitigation exists, and score the frozen round-1 models plus a non-learned floor on it.
Expectation: plan.md Phase 0, hypothesis H0 and predictions (a)-(e) (listed below with verdicts).
Created: 2026-10-04. Plan: `research/mammography-lesion-classification/round-2/plan.md` (binding, including the
"User decisions (2026-10-03)" table).

**Status.** The protocol is frozen (`protocol.toml`, version 1). T-CBIS and T-CMMD are scored. **T-CDD is not scored**:
the CDD-CESM low-energy JPEGs cannot be downloaded (the TCIA Faspex server returned HTTP 500, code 1202, again on
2026-10-04). So the co-primary T-CDD presence AUROC and prediction (e) stay open. No mitigation has been run.
Round-1 directories were only read.

## Frozen protocol (summary; `protocol.toml` is binding)
The protocol was written before `p0_infer.py` first ran. The order was: `protocol.toml`, then `p0_lesions.py` (lesion
table), then inference, then scoring. One edit came after the first write and before any model ran: the T-CDD label
encoding was corrected to `tcdd_label` 1 = mass, 0 = normal, as the manifest stores it.

| item | frozen choice |
|---|---|
| Test sets (never fitted) | **T-CBIS**: Mass-Test, 361 images / 201 patients / 378 masses; CC primary (170 images / 162 patients), MLO and all-view secondary. **T-CDD**: CDD-CESM low-energy test half, mass (76 CC) vs strict normal (88 CC). **T-CMMD**: mass breasts vs calcification-only breasts (707 CC, 576 vs 131), test half |
| Spacing | T-CBIS: DDSM `.ics` digitizer spacing (`manifests/cbis_ddsm/spacing.csv`; CC: 93 x 0.050, 73 x 0.0435, 4 x 0.042 mm). Round-1 0.05 mm kept only as a sensitivity. T-CMMD: DICOM, 0.0941 mm. T-CDD: vendor pitch x native/JPEG rows, flagged |
| Common frame | Arm A's real preprocessing at 0.085 mm, chest wall on top (`acore.real_preprocess`). Masks and every other model's map are moved onto it. `r2core.selftest` checks the frame and the zero-shot inputs against both round-1 pipelines (bit-identical, `selftest_frame.json`) |
| Maps | **A1 L5** (primary): centre FCN, L4 at the 'full' prior, then the saved isotonic, then the analytic shift to image prevalence 1. **A1 L4**: zero fit, pi = f_pix = 0.01554. **B1**: r1B main GMIC on the same frame through `bcore.to_gmic`, saved `map_fits.full.B1`, same analytic shift. **GMIC zero-shot**: 5 released models; map = model mean of max(benign, malignant) saliency; 'fit' variant primary, 'native' secondary. **blob**: masked DoG, r = 5-12 mm, on the standardised frame at 0.34 mm |
| Mis-sized masks | 13 Mass-Test masses (13 images; 7 CC) have only a 0.870x binary mask. Primary: these images are excluded from pixel, calibration and FROC metrics. Sensitivity: the mask is rescaled to full size and the images are included |
| Localization | **PxAP** pooled over breast pixels of lesion images (primary), with the lesion-pixel fraction as chance. Also mean per-image pixel AUROC, and top-1 hit (argmax inside the mask dilated by 2 mm) |
| FROC | Local maxima at 0.34 mm, greedy NMS at 7.5 mm, top 50 per image. A hit is inside the 2 mm dilated mask, and each lesion counts once. Sensitivity at 0.125-4 FP/image; CPM = mean over 0.25-4. On T-CBIS, FP are **per lesion image** |
| Calibration | Probability maps only. Bx = lesion boxes dilated 8 mm, AND breast. W = breast pixels of lesion images. NLL, Brier, ACE15, mean p vs observed lesion fraction, p<0.1 reliability, median area ratio. Declared prior, nothing fitted. CBIS labels are **approximate** |
| Presence | Score = top-N mean, N = 10,871 px (5 mm disc). Max pixel secondary |
| Strata | Mask equivalent radius <=7.5 / 7.5-10 / >10 mm, margin spiculated vs other, density 1-4 |
| Statistics | 2,000 patient-level bootstrap replicates (seed 0); paired bootstrap for pixel contrasts; DeLong for AUROC. Holm family: (b), (d), (e) |

## Data facts tabulated before scoring (`lesion_summary.json`, `lesions_tcbis.csv`)
- T-CBIS CC: 177 masses on 170 images. Equivalent-radius strata with the corrected spacing: <=7.5 mm 118, 7.5-10 mm 39,
  >10 mm 20. Margins: spiculated 42, other 135.
- All views: median radius 6.30 mm (IQR 5.13-7.92). Under the legacy 0.05 mm spacing the median is 6.80 mm.
- T-CDD: 502 hand-drawn regions on the 156 test-half mass images (boxes in JPEG pixels only; no images yet).

## Results: T-CBIS CC (primary; 163 images / 156 patients / 170 lesions; 7 mis-sized-mask images excluded)
All numbers are from `results.json` (`tcbis.views.CC`). 95% CIs come from the patient bootstrap. Chance (the pooled
lesion-pixel fraction) is 0.0130 [0.0109, 0.0152].

| map | PxAP | mean pixel AUROC | top-1 hit | FROC CPM | sens @ 1 FP/lesion image |
|---|---|---|---|---|---|
| **A1 L5** | **0.265 [0.206, 0.331]** | 0.831 [0.798, 0.865] | 0.429 [0.354, 0.506] | 0.492 [0.425, 0.566] | 0.500 |
| A1 L4 | 0.266 [0.207, 0.332] | 0.836 | 0.429 | 0.493 [0.425, 0.568] | 0.500 |
| B1 | 0.088 [0.066, 0.117] | 0.820 | 0.172 | 0.205 [0.150, 0.259] | 0.200 |
| GMIC zero-shot (fit) | 0.091 [0.066, 0.124] | 0.759 | 0.221 | 0.233 [0.174, 0.292] | 0.206 |
| GMIC zero-shot (native; median breast coverage 0.80) | 0.096 [0.072, 0.125] | 0.723 | 0.282 | 0.307 [0.245, 0.370] | 0.306 |
| blob floor | 0.088 [0.062, 0.120] | 0.789 | 0.141 | 0.133 [0.094, 0.174] | 0.053 |

FROC sensitivity of A1 L5 at 0.125 / 0.25 / 0.5 / 1 / 2 / 4 FP per lesion image: 0.253 / 0.306 / 0.394 / 0.500 / 0.582 /
0.676. Every FP figure is an upper bound, because CBIS has unannotated findings and no normals.

Paired PxAP differences (CC; `secondary_paired.CC`): A1 L5 minus B1 is [0.126, 0.234] and A1 L5 minus zero-shot (fit)
is [0.122, 0.231], both p = 0.001 (the bootstrap floor). B1 minus blob is [-0.038, 0.039] (p = 0.96), and zero-shot
(fit) minus blob is [-0.035, 0.043] (p = 0.84). On CPM, every learned map beats blob. A1 L5 minus B1 on CPM is
[0.216, 0.371].

### Real lesion-pixel calibration (approximate labels; declared prior, prevalence 1)
| map | Bx NLL | Bx mean p vs observed lesion fraction | mean p on lesion px | Bx ACE15 | W NLL | median area ratio (IQR) | p<0.1 bins inside band |
|---|---|---|---|---|---|---|---|
| A1 L5 | 1.014 [0.871, 1.162] | 0.026 vs 0.185 | 0.112 | 0.188 | 0.0732 | 0.245 (0.093-0.560) | 0 / 8 |
| A1 L4 | 1.157 [1.009, 1.309] | 0.014 vs 0.185 | 0.066 | 0.171 | 0.0819 | 0.097 (0.031-0.291) | 0 / 10 |
| B1 | 0.897 [0.789, 1.018] | 0.032 vs 0.185 | 0.044 | 0.153 | 0.0662 | 0.444 (0.214-0.799) | 0 / 10 |

On these approximate labels, every map under-predicts real lesion pixels: the observed lesion fraction is above the
predicted p in every low-p bin (`reliability_tcbis_cc.png`). The A1 L5 real Bx NLL is about 4x its M-SYNTH test_p10
value (0.256). B1 has the lower Bx NLL (A1 L5 minus B1 is [0.019, 0.217], p = 0.017), even though it ranks lesion pixels
far worse.

### Strata (CC; image-level strata; images with mixed strata dropped: radius 3, margin 0)
| stratum | images | A1 L5 PxAP [CI] | chance | A1 L5 top-1 | blob PxAP | B1 PxAP | zero-shot fit PxAP |
|---|---|---|---|---|---|---|---|
| radius <=7.5 mm | 107 | 0.244 [0.168, 0.324] | 0.0069 | 0.364 | 0.022 | 0.081 | 0.084 |
| radius 7.5-10 mm | 35 | 0.399 [0.282, 0.524] | 0.0163 | 0.571 | 0.158 | 0.163 | 0.150 |
| radius >10 mm | 18 | 0.282 [0.174, 0.456] | 0.0481 | 0.444 | 0.382 | 0.120 | 0.107 |
| spiculated | 41 | 0.371 [0.245, 0.508] | 0.0150 | 0.561 | 0.125 | 0.112 | 0.092 |
| other margins | 122 | 0.229 [0.173, 0.296] | 0.0124 | 0.385 | 0.079 | 0.085 | 0.096 |
| density 1 / 2 / 3 / 4 | 20 / 72 / 47 / 24 | 0.511 / 0.318 / 0.180 / 0.161 | 0.008-0.021 | 0.55 / 0.44 / 0.38 / 0.38 | 0.10 / 0.07 / 0.11 / 0.10 | | |

Lesion-level FROC sensitivity at each map's own 1-FP threshold is in `strata.lesion_froc_sens_at_1fp`. For A1 L5 it is
0.42 for <=7.5 mm, 0.65 for 7.5-10 mm and 0.65 for >10 mm lesions, and 0.60 for spiculated vs 0.47 for other margins.
In the >10 mm stratum the blob floor (PxAP 0.382) is above A1 L5 (0.282). There are only 18 images there, so this is a
point comparison, not a test.

### Secondary views (`tcbis.views.MLO`, `.all`)
- MLO (185 images): A1 L5 PxAP 0.172 [0.125, 0.225] vs chance 0.0088; CPM 0.313. Blob: 0.035 and CPM 0.056. B1: 0.093
  and CPM 0.187.
- All views (348 images): A1 L5 PxAP 0.213 [0.167, 0.266]; CPM 0.400.

### Sensitivities
- **Rescaled masks** (the 7 CC images included, 170 images): A1 L5 PxAP 0.266 [0.206, 0.333], B1 0.093, blob 0.088.
  The ranking of maps does not change.
- **Legacy 0.05 mm spacing** (round-1 pipeline, the Phase-1a H0): A1 L5 PxAP 0.253 [0.200, 0.315] vs 0.265 with the
  corrected spacing; CPM 0.499 vs 0.492; Bx NLL 1.067 vs 1.014; median area ratio 0.220 vs 0.245. The spacing
  correction moves the A1 numbers less than their CIs.

## Pre-registered predictions (plan.md Phase 0)
| | prediction | result | verdict |
|---|---|---|---|
| (a) | A1 L5 PxAP on T-CBIS CC: lower CI above chance | 0.265 [0.206, 0.331] vs 0.0130 (20x) | **holds** |
| (b) | A1 L5 beats blob on PxAP (paired, Holm) | diff [0.112, 0.244], p_boot = 0.001, Holm p = 0.002 | **holds** |
| (c) | Real Bx NLL >= 2 x 0.256, and median area ratio outside [0.5, 2] | 1.014; 0.245 | **holds** |
| (d) | PxAP spiculated > other | 0.371 vs 0.229, diff [0.001, 0.284], p_boot = 0.049, Holm p = 0.049 (over b, d) | **holds, borderline** |
| (e) | T-CDD CC presence AUROC lower CI above 0.5 | not run (no images) | **open** |

The Holm family was declared as {b, d, e}. Only b and d could be tested, so the adjusted p values are over those two.
When (e) is run, (d) stays significant only if (e)'s p is below 0.049. Otherwise (d)'s Holm-adjusted p becomes at least
0.098 and (d) fails. The bootstrap p for (d) is also close to the resolution of a 2,000-replicate bootstrap.

H0 is supported on T-CBIS. A1's map carries real localization signal: it is far above chance, above the blob floor, and
above both real-trained GMIC references. It is not calibrated on real lesions: it under-predicts lesion pixels by about
7x inside Bx. Spiculated masses localize better than the other margins. The best radius stratum is 7.5-10 mm, not
<=7.5 mm. H0 named "spiculated and <=10 mm" as the best-localized strata, so the size half is only partly confirmed.

## T-CMMD presence (secondary; mass breasts vs calcification-only breasts)
Declared prevalence: 0.815. AUROC [95% CI], CC: 707 images / 669 patients.

| score | CC | MLO |
|---|---|---|
| A1 L5 top-N | 0.288 [0.243, 0.336] | 0.362 [0.313, 0.408] |
| A1 L4 top-N | 0.290 [0.245, 0.338] | 0.364 |
| B1 top-N | 0.484 [0.421, 0.548] | 0.568 |
| GMIC zero-shot (fit) top-N | 0.240 [0.192, 0.293] | 0.183 |
| GMIC zero-shot image output | 0.224 [0.175, 0.278] | 0.168 |
| blob top-N | 0.638 [0.584, 0.692] | 0.637 |

Every learned map, and GMIC's own classifier output, scores the calcification-only breasts **higher** than the mass
breasts. Only the blob floor is above 0.5.

**Post hoc** (`posthoc_tcmmd.json`, `scripts/r2/p0_posthoc.py`; added after these numbers were seen; descriptive, no
CI):
- The inversion is not an acquisition confound: it persists within CMMD subset D1 (A1 L5 0.310, zero-shot 0.247) and
  within D2 (0.255, 0.233).
- It is strongest among malignant cases (A1 L5 0.245; zero-shot image output 0.173), and 100 of the 131
  calcification-only breasts are malignant.
- The maps respond to calcification findings, so on CMMD "mass-absent" is not "lesion-free". T-CMMD as defined measures
  mass vs calcification preference, not presence.
- It stays in the protocol as a secondary endpoint, but it cannot support a presence claim. The co-primary presence
  test remains T-CDD (mass vs strict normal), which is blocked.

## Checks
- `selftest_frame.json`: on 3 CBIS and 2 CMMD images, the frame and breast mask equal `acore.real_preprocess`, and the
  zero-shot 'native'/'fit' inputs equal `eval_zeroshot.preprocess`.
- Back-mapping (scratch check, numbers not saved): a downsampled copy of each GMIC input, mapped back to the frame,
  correlates 0.98-1.00 with the frame image. For B's `to_gmic` window it is 0.76-1.00; the low value is an image taller
  than the 2944-row window, where `map_to_native` replicates edge values.
- `qc_tcbis_cc.png`: 8 random CC images (seed 0). The lesion outlines sit on visible masses, and B1 and zero-shot
  activations coincide with them where they fire.
- The breast mask covers 5-95% of the frame for every image of every set (inference log).

## Deviations and limitations
- **B1 on real images** uses the common 0.085 mm frame through `bcore.to_gmic`, which is B's M-SYNTH training geometry.
  Round-1 B real scoring used the zero-shot native input instead, so B's fusion logit here is not the round-1
  `r1B/preds/main/real_*.csv` value.
- **GMIC zero-shot map definition** (model mean of max(benign, malignant), 'fit' primary) is a Phase-0 choice; upstream
  defines no lesion map. 'Native' covers a median of only 80% of CC breast pixels at CBIS resolution, and the uncovered
  pixels get the map minimum.
- **Spacing:** Phase 0 already uses the corrected CBIS spacing, so the plan's Phase-1a H0 to H1 step is measured here as
  a sensitivity (above) and is not a mitigation contrast.
- **FROC on T-CBIS** counts FP per lesion image; these are upper bounds.
- **Calibration labels are approximate** (coarse CBIS outlines). The low-p reliability band is a patient bootstrap of
  those labels, not of the outline error.
- **Bootstrap p floor**: about 0.001 with 2,000 replicates.
- **Not run:** T-CDD (images), so prediction (e), the T-CDD vendor/cropping confound checks and T-CDD localization.
  When the JPEGs arrive, `p0_infer.py` needs the T-CDD spacing rule (vendor pitch x native/JPEG rows) filled in
  (`jobs_for('tcdd')` raises until then). The T-CDD hand-drawn regions include non-mass findings, so a mass-only region
  filter must be fixed before any T-CDD localization is scored.
- GPU use was about 10 minutes of inference (T-CBIS 3 min, legacy 2 min, T-CMMD 5 min). The final scoring run took about 15 minutes. A first inference attempt ran out of host memory; it was rerun with bounded streaming
  (`logs/r2_phase0_infer_oom1.log`).

## Files
- Protocol: `protocol.toml`. Results: `results.json`; post hoc: `posthoc_tcmmd.json`.
- Per image / lesion / candidate: `per_image_tcbis.csv`, `per_image_tcbis_legacy005.csv`, `per_lesion_tcbis.csv`,
  `froc_candidates_tcbis.csv.gz`, `per_image_tcmmd.csv`.
- Lesion tables: `lesions_tcbis.csv`, `lesions_tcdd.csv`, `lesion_summary.json`.
- Figures: `reliability_tcbis_cc.png`, `qc_tcbis_cc.png`. Self-test: `selftest_frame.json`.
- Raw outputs (git-ignored): `preds/<set>_partNN.npz`.
- Code: `scripts/r2/` (`r2core.py`, `p0_lesions.py`, `p0_infer.py`, `p0_eval.py`, `p0_posthoc.py`).
- Logs: `logs/r2_phase0_*.log`.

Reproduce: `uv run python scripts/r2/p0_lesions.py && uv run python scripts/r2/p0_infer.py && uv run python
scripts/r2/p0_eval.py && uv run python scripts/r2/p0_posthoc.py` (delete `preds/_scored_*.pkl` to force a rescore).
