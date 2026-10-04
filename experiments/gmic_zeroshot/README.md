# GMIC zero-shot baseline (round-1 plan, phase 1)

Released NYU GMIC-ResNet-18 weights applied without any training or calibration to real
CC mammograms. Real data here is test-only.

- Code: `scripts/gmic/eval_zeroshot.py` (run: `uv run scripts/gmic/eval_zeroshot.py`; log in `logs/gmic_zeroshot.log`)
- Upstream: `third_party/GMIC`, github.com/nyukat/GMIC @ `594029efe6184bcca3a151fa1dd46c5fd620cb25` (unmodified, imported as a library)
- Weights: `third_party/GMIC/models/sample_model_{1..5}.p` (shipped in the repo); score = mean of the 5 models' malignant output ("ensemble" in the upstream README)

## Preprocessing (upstream recipe)
1. DICOM pixel array to float32 (all images are MONOCHROME2).
2. Orientation: every image is flipped so the breast faces right (chest wall on the left), which is what GMIC expects.
   The flip is decided from the image content (the brighter half is the chest wall side), not from laterality, because 58/170
   CBIS-DDSM images do not follow the "R views face left" convention (CMMD: 1/1149). Columns `flip_content` / `flip_laterality`.
3. Crop: upstream `crop_img_from_largest_connected` (mask > 0, 100 erosions, largest component, 100 dilations, 50 px buffer).
4. Window: upstream `extract_center` (best 2944x1920 window centre) + `loading.process_image` (2944x1920 window, zero padding if
   the crop is smaller, no augmentation noise, per-image standardisation).
5. Inference on the GPU in full fp32 (TF32 disabled), batch 1, `percent_t` per model from upstream `PERCENT_T_DICT`.

Upstream does **not** resize: the window is taken at native resolution. That is the primary result (`native`).
A sensitivity variant (`fit`, columns prefixed `fit_`) resizes the cropped breast, keeping aspect, to fit inside 2944x1920 first.

Check against upstream: on the repo's 8 sample CC images (model 1) our pipeline gives malignant scores within 0.051 of the
README's table (exam 0 exact; `selftest_sample_data.csv`). The upstream notebook itself reports 0.207 for an image its README
lists as 0.933, so the README table is not exactly reproducible with current PyTorch either.

## Results (image-level AUROC, 95% CI from 2,000 bootstrap resamples of patients, percentile, seed 0)

| set | images (mal/ben) | patients | native ensemble (primary) | fit ensemble |
|---|---|---|---|---|
| CBIS-DDSM mass test, CC | 170 (66/104) | 162 | 0.522 [0.433, 0.611] | 0.601 [0.512, 0.687] |
| CMMD mass, CC | 1149 (737/412) | 1095 | 0.662 [0.631, 0.693] | 0.640 [0.607, 0.672] |

Per-model AUROCs are in `results.json`. Both sets contain only breasts with a mass, so the task is benign vs malignant mass,
harder than screening (cancer vs no cancer), where GMIC was developed. On CBIS-DDSM (scanned film, about 2x finer pixels
than the window was designed for) the native recipe is at chance level; the visual QC sheets (`qc_*.png`, the first 32 native
inputs) show correct orientation and cropping, so we read this as domain shift, not a preprocessing bug, but have not proved it.

## Files
- `predictions_cbis_ddsm.csv`, `predictions_cmmd.csv`: one row per image: manifest keys, label, `malignant_pred` (primary),
  `benign_pred`, per-model `malignant_pred_m1..m5`, the same for `fit_`, and preprocessing provenance (flip, crop window, centres).
- `results.json`: AUROC + CI for every variant/model, counts, commit, settings.
- `selftest_sample_data.csv`, `qc_cbis_ddsm.png`, `qc_cmmd.png`.
