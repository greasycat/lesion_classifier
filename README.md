# classifiers — calibrated lesion probability maps for mammography

Lesion (mass) probability heatmaps trained on the synthetic M-SYNTH mammograms, calibrated so that a map value is a
probability, and tested on real digital mammograms. Research log and decisions: `research/mammography-lesion-classification/`.

## Heatmaps and top-k boxes for the behaviour study (start here)

```
uv sync                                                    # environment (torch + CUDA 12.8)
# heatmaps -> <msynth>/heatmaps/A1d_p10/{png,maps,index.csv}
uv run python scripts/behavior/msynth_heatmap.py render --manifest manifests/msynth/test_p10.csv --view p10
uv run python scripts/behavior/msynth_heatmap.py render --images images/ld1.0/dose100/r5mm/dense/003/image.png \
    --view p10 --set style=stimulus
# top-k boxes -> <msynth>/heatmaps/A1d_p10_top3/{png,places.csv}
uv run python scripts/behavior/msynth_heatmap.py topk --manifest manifests/msynth/test_p10.csv --view p10 --k 3 \
    --min-p 0.01 --heat boxes --set style=stimulus
uv run --group notebook jupyter lab notebooks/topk_heatmaps.ipynb   # pick images by parameters, top-k boxes, styles
uv run --group notebook jupyter lab notebooks/preview_heatmaps.ipynb # heatmap preview + visual settings
```

In Python:
```python
import msynth_heatmap as mh                       # sys.path: scripts/behavior
model = mh.HeatmapModel()                         # A1 checkpoint + calibrators
m = model.map("images/ld1.0/dose100/r5mm/dense/003/image.png", view="p10")   # m["prob"]: calibrated p per pixel
places = mh.top_places(m, k=3, min_p=0.01)        # rank, p, peak row/col, box (r0, c0, r1, c1), on_lesion
fig = mh.render_places(m, places, mh.VizConfig.load(), heat="boxes")      # or mh.render(m, cfg) for the plain map
```

- **Model:** round-1 arm A (A1 L5), `experiments/mammography-lesion-classification-r1A/checkpoints/centre/best.pt`
  (read-only; the behaviour study depends on it).
- **View** = declared image prevalence of the stimulus set (`p05`, `p10`, `p20`, `p50`, `full` = 2/3); it shifts every
  probability, never the ranking. Pick the one that matches the stimuli.
- **Calibration:** `density` (default) = one curve per view and breast density, honest within each density;
  `--calib pooled` reproduces the round-1 maps (`A1_<view>/`). See `experiments/behavior_heatmaps/README.md`.
- **Top-k places:** the k highest peaks, >= `--sep-mm` (10) apart, with p >= `--min-p`; box = region around the peak
  with p >= half the peak (`--box-frac`), not crossing into another peak's area. `--heat full | boxes | none`.
  `places.csv` has one row per place (p, peak, box in pixels and mm, `on_lesion` when the mask is known).
- **Visual settings:** `config/heatmap_viz.yml` (or `--set key=value`). `style=stimulus` writes a native-resolution
  image with no axes and no lesion outline, for participants; `style=figure` is for inspection.
- Explained for a behavioural audience: `slides/prob_ai_explained/prob_ai_explained.pdf`; study ideas: `behavior_ideas.md`.

## Results at a glance (current stage, 2026-10-08)

| | M-SYNTH test (density calibration) | INbreast, real FFDM (frozen, no fitting) |
|---|---|---|
| image AUROC (lesion vs none) | 0.93 at 10 % prevalence | 0.76 (GMIC zero-shot: 0.84) |
| top-1 / 3 / 5 place sensitivity (recall) | 0.84 / 0.94 / 0.985 (p10) | 0.52 / 0.76 / 0.82 (CC: top-3 0.83) |
| pixel average precision | 0.71 (p10) | 0.27 (CC 0.34) |
| calibration | honest overall and per density (pixel O/E 0.95-1.02) | does not transfer (map understates ~24x) |

- The behaviour study runs on M-SYNTH, where the maps are calibrated and validated. Dense breasts are the hard case
  (top-3 0.84; faint lesions rank behind look-alike tissue).
- On real images A1 localizes about as well as GMIC (better on CC) but GMIC detects better; neither is calibrated.
- Details: `experiments/behavior_image_detection/`, `experiments/behavior_heatmaps/`, `experiments/inbreast_scoring/`.
- Open / on hold (user's call): recalibrating on the INbreast cal half; any training (real-mask fine-tune, MLO views,
  patch-size or dense-supervision ablations); the round-1 / round-2 gates.

## Layout

| Path | What |
|---|---|
| `config/datasets.yml` | data root (`/data/1TB/breasts`) and every dataset's location, source, licence, role (INbreast: no redistribution, manifests git-ignored) |
| `config/heatmap_viz.yml` | heatmap visual defaults |
| `scripts/msynth`, `scripts/tcia` | dataset downloads (M-SYNTH from Hugging Face; CBIS-DDSM, CMMD via TCIA; CDD-CESM via Faspex) |
| `scripts/prep` | masks, splits and manifests (M-SYNTH phantom splits, CBIS-DDSM, CMMD, CDD-CESM, DDSM pixel spacing) |
| `scripts/patch_msynth`, `scripts/gmic_msynth`, `scripts/gmic` | round 1: arm A (patch map), arm B (calibrated GMIC), GMIC zero-shot |
| `scripts/r2`, `scripts/r2a`, `r2b`, `r2c`, `r2x` | round 2: frozen real-data protocol (Phase 0), arms A and B, carry-overs (A2), extras |
| `scripts/behavior` | the packaged heatmap / top-k tool, and the behaviour-stage evaluations (detection, density calibration, INbreast) |
| `scripts/viz`, `scripts/unseen` | round-1 review heatmaps and unseen-condition validation (kept for provenance) |
| `manifests/` | per-dataset image lists, splits and QC tables (paths relative to each dataset root) |
| `experiments/` | one directory per experiment (README, `meta.toml`, results); checkpoints and preds are git-ignored |
| `research/` | plans, designs, literature dossiers and filing per round |
| `artifacts/` | SHA-256 lists for the binary snapshots on the data drive, restore instructions, third-party pins |
| `notebooks/` | `preview_heatmaps.ipynb` (heatmap + visual settings), `topk_heatmaps.ipynb` (top-k boxes by image parameters) |

Large binaries (checkpoints, predictions, big CSVs) live outside git under
`/data/1TB/breasts/artifacts/classifiers/<snapshot>/`; see `artifacts/README.md` to verify or restore.
`third_party/` (GMIC, Shen 2019 End2end weights) is git-ignored and pinned in the same file.
