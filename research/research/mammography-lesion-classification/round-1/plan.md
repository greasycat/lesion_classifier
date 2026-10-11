# Round-1 plan — calibrated lesion probability maps (mass), GMIC → calibration

Status: draft, decisions fixed 2026-10-03. M-SYNTH facts confirmed from the paper/repo (library `5b8c8efd0f08`).

## Question
Can a lesion probability map be made *calibrated* — including its low-probability region, so rare/subtle
masses get a small-but-honest probability instead of a confident zero — and does calibration alone (on GMIC)
get there, or does it need a prior-corrected patch map?

## Fixed decisions
| Item | Decision |
|---|---|
| Lesion scope | **Mass only** |
| Training data | **M-SYNTH** (Sizikova et al., NeurIPS 2023 D&B, `5b8c8efd0f08`; HF `didsr/msynth`, CC0) — see M-SYNTH facts below |
| Starting weights | NYU pretrained GMIC (real NYU screening data) → retrained on M-SYNTH |
| Real data | **Test-only**: CBIS-DDSM mass, official test split; CMMD mass cases. Never used for training or calibration |
| Calibration | **Fit and judged on M-SYNTH only** (known ground truth, declared prevalence). Real data → image-level AUROC transfer only |
| Labels | BENIGN_WITHOUT_CALLBACK → benign (real sets) |
| Image-level reference | Shen 2019 End2end (`1994a4ab424b`) and GMIC zero-shot; AUROC, patient-level bootstrap CI, paired DeLong |
| Map-calibration reference | Mehrtash 2020 (`e06ad87275ea`) protocol |

## Phases
0. **Data.** M-SYNTH `device_data` + `segmentation_mask` + `metadata`. Read pixel size/dimensions from `.mhd`/DICOM
   headers and keep native resolution (the authors' 224×224 resize is far below GMIC's input). Split **by phantom ID
   across all parameter folders** (each phantom recurs across dose/size/density; lesion-absent images may be
   duplicated across folders — dedupe by hash first). Suggested 70/10/20 of the 1,200 phantoms, stratified by
   density. Training prevalence is ~50% (odd IDs carry a mass). Calibration and test splits are **subsampled to a
   declared screening-like prevalence** (e.g. 5% and 1%) — this is what makes the prior-correction step testable.
   CBIS-DDSM mass official test split; CMMD filtered to mass cases; patient-level.
1. **GMIC reproduction.** NYU weights zero-shot on CBIS-DDSM-mass test and CMMD-mass (sanity vs meta-repository:
   CMMD 0.825 was all lesions, so expect a different number for mass-only). Then retrain on M-SYNTH.
2. **Design B — calibrate GMIC.** Image level: temperature, temperature+bias, isotonic. Map level: saliency map
   upsampled to pixel grid, calibrated against M-SYNTH masks. Expect a flat low tail (top-t pooling + sparsity
   pushes background to ~0 — Wu/GMIC digests); measuring how flat is itself a result.
3. **Design A — calibrated patch map.** Wu-style patch classifier on the same backbone (GMIC's local network or
   ResNet), trained on M-SYNTH patches → per-window prior correction (temperature+bias → EM / known prevalence,
   log-prior shift) → half-overlap Gaussian stitching → calibrate the smoothed map (isotonic / region-pooled).
4. **Compare A vs B on M-SYNTH test.** Pixel NLL, Brier (primary); ACE, per-image calibration, adaptive-bin ECE,
   reliability for p<0.1; whole image AND dilated lesion boxes, background included; explicit rule for
   lesion-free images (Reinke). Ranking: PxAP, FROC (NMS). Patient(phantom)-level bootstrap CIs.
   Real sets: image AUROC + paired DeLong for A, B, GMIC zero-shot, Shen End2end.
5. **Rare-case test (in silico).** Strata available: mass radius 5/7/9 mm; mass density 1.0/1.06/1.1 × glandular
   (1.0 = least conspicuous); breast density fatty/scattered/hetero/extremely dense; dose 20–100%. Hardest cell:
   5 mm, density 1.0, extremely dense, 20% dose. Report calibration + FNR per stratum. Hold-out variant: remove
   mass density 1.0 (or 5 mm) from training and test whether the map still assigns those lesions honest small
   probabilities.
6. **Optional: conformal risk control** threshold on the calibrated map (Angelopoulos `b0e299f52d7d`; adaptive
   Blot `3e6a1fde636b`) with target missed-lesion-pixel rate; marginal over lesion-bearing images.

## Known risks
- **Sim-to-real gap.** Calibration is judged only in silico by design; real data shows only whether *ranking*
  transfers. Any claim that maps are calibrated on real mammograms is out of scope for this round.
- M-SYNTH is **CC view only, one breast, no MLO/contralateral/prior**: everything is single-image; GMIC's
  breast-level CC+MLO averaging is unavailable. Real test sets are scored at image level on CC views to match.
- Spiculated masses only, exactly one per positive image; one simulated detector (Siemens-like a-Se, 28/30 kV).
- No published sim-to-real result exists (only real→synthetic with INbreast) — Phase 1/4 real-data AUROC is new evidence.
- CBIS-DDSM is digitized film; CMMD is FFDM; M-SYNTH is simulated FFDM — three domains.
- Novelty (calibrated lesion map) is unverified until `/audit-claims` prior-art check.

## Open
- ~~Lesion-absent bottleneck~~ resolved 2026-10-03: added doses 20/40/60/80% for lesion density 1.0, radius 5 mm
  (4,800 images). Dedup now 9,000 images (3,000 lesion-absent = 600 phantoms × 5 doses); train/cal/test
  6,300/900/1,800; test_p05 32 pos, test_p10 67, test_p20 150, test_p50 600; cal_p05 16 (flagged), cal_p10 33.
  Note: doses 20–80% exist only for lesion density 1.0 / 5 mm, so dose and lesion settings are not crossed.
- Then: Step 3 designs (`direction-researcher` A=mechanism / B=baseline) seeded with this plan, `--no-lit`.

## Downloaded data (2026-10-03, `config/datasets.yml`, data_root `/data/1TB/breasts`)
- **M-SYNTH subset** (`msynth/`, 47 GB): lesion density 1.0/1.06/1.1 × radius 5/7 mm × dose 100% × 4 breast
  densities = 7,200 images (24 cells × 300, 3,600 lesion-present) + 1,200 segmentation projections + bounds.
  **Lesion-absent images are identical across lesion density and radius** (600 groups × 6 copies by
  `pixel_sha1`; one group 5 + a near-duplicate): only **600 unique lesion-absent images** vs 3,600 lesion-present,
  i.e. ~86% prevalence after dedup, not 50%. Splits and prevalence subsampling must dedupe on `pixel_sha1` first.
  A single 65535 hot pixel appears in ~half the images of both classes (not lesion-linked): clip in preprocessing.
- **CBIS-DDSM Mass-Test** (`cbis-ddsm/`, 18.6 GB, 750 series / 739 PatientIDs) + mass case-description CSVs.
- **CMMD** (`cmmd/`, 22.9 GB, 1,775 series) + clinical sheet (mass cases selected from it later).

## Prepared data (2026-10-03, `scripts/prep/`, manifests in `manifests/`)
- **M-SYNTH masks** (`msynth_masks.py` → `<msynth>/masks_binary/`): the official recipe (>42 inside bounds) gives
  empty masks on this release; masks are taken locally (smooth, half-way threshold between lesion core and
  annulus, component at .loc). All 1,200 pass QC: area 0.90–1.03 × πR², centroid ≤ 0.28 mm from .loc.
- **M-SYNTH splits** (`msynth_splits.py` → `manifests/msynth/`): dedup = one lesion-absent image per
  (phantom, dose) → 4,200 images; phantom split 70/10/20 stratified by density × presence (train/cal/test
  phantoms 840/120/240; test 840 images, 720 lesion-present). **Prevalence views are negative-limited**:
  test_p50 120 pos, test_p20 30 pos, test_p10 13, test_p05 6; cal_p20 15, cal_p05 3 → low-prevalence views
  are too small at dose 100 alone (see Open).
- **CBIS-DDSM Mass-Test** (`cbis_masstest.py`): 378 masses on 361 images (170 CC), 201 patients, 40.2% malignant
  images; masks found 365/378 (13 masks have a different size than their mammogram, a known CBIS defect;
  flagged, not rescaled; image-level AUROC unaffected).
- **CMMD mass** (`cmmd_mass.py`): 1,149 mass breasts ('both' excluded: 461), 2,298 images (1,149 CC),
  64.1% malignant; 8-bit for-presentation, 0.094 mm pixels (vs M-SYNTH 16-bit raw, 0.085 mm).

## M-SYNTH facts (paper + repo)
- 2D DM, CC only; 1,200 phantoms (300/density); 44,914 images = 150 parameter combos × 300.
- Spiculated mass, radius 5/7/9 mm (9 mm only in fatty/scattered); mass density 1.0/1.06/1.1; one per positive image.
- ~50% lesion-present (odd phantom IDs); presence label + `.loc` coordinates; pixel masks released later [repo].
- Dose 20/40/60/80/100% of clinical; Siemens-like a-Se detector; float32 `.raw`+`.mhd` and DICOM [repo].
- No official split (authors used 200/50/50 per 300-image group). Baseline: EfficientNet-B0 presence AUC (iMRMC CIs).
- License CC0 1.0; `huggingface.co/datasets/didsr/msynth`; code `github.com/DIDSR/msynth-release`.
