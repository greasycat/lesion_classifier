# classifiers — calibrated lesion probability maps for mammography

Lesion (mass) probability heatmaps trained on the synthetic M-SYNTH mammograms, calibrated so that a map value is a
probability, and tested on real digital mammograms. Research log and decisions: `research/mammography-lesion-classification/`.

## Heatmaps for the behaviour study (start here)

```
uv sync                                                    # environment (torch + CUDA 12.8)
uv run python scripts/behavior/msynth_heatmap.py fit       # once: per-prevalence calibrators (already committed)
uv run python scripts/behavior/msynth_heatmap.py render --manifest manifests/msynth/test.csv \
    --where lesion_present=1 --view p10 --set style=stimulus     # -> <msynth>/heatmaps/A1_p10/{maps,png,index.csv}
uv run --group notebook jupyter lab notebooks/preview_heatmaps.ipynb   # interactive preview + visual settings
```

- **Model:** round-1 arm A (A1 L5), `experiments/mammography-lesion-classification-r1A/checkpoints/centre/best.pt`
  (read-only; the behaviour study depends on it). Maps reproduce the round-1 results exactly.
- **View** = declared image prevalence of the stimulus set (`p05`, `p10`, `p20`, `p50`, `full` = 2/3); it shifts every
  probability. Pick the one that matches the stimuli.
- **Calibration:** `--calib density` (recommended) uses one calibration curve per breast density, so p is honest
  within each density; the default `pooled` reproduces the round-1 maps. See `experiments/behavior_heatmaps/README.md`.
- **Visual settings:** `config/heatmap_viz.yml` (or `--set key=value`). `style=stimulus` writes a native-resolution
  overlay with no axes and no lesion outline, for participants; `style=figure` is for inspection.
- Pipeline details (preprocessing, model, training, calibration): `scripts/patch_msynth/` and the arm A README.

## Layout

| Path | What |
|---|---|
| `config/datasets.yml` | data root (`/data/1TB/breasts`) and every dataset's location, source, licence, role |
| `config/heatmap_viz.yml` | heatmap visual defaults |
| `scripts/msynth`, `scripts/tcia` | dataset downloads (M-SYNTH from Hugging Face; CBIS-DDSM, CMMD via TCIA; CDD-CESM via Faspex) |
| `scripts/prep` | masks, splits and manifests (M-SYNTH phantom splits, CBIS-DDSM, CMMD, CDD-CESM, DDSM pixel spacing) |
| `scripts/patch_msynth`, `scripts/gmic_msynth`, `scripts/gmic` | round 1: arm A (patch map), arm B (calibrated GMIC), GMIC zero-shot |
| `scripts/r2`, `scripts/r2a`, `r2b`, `r2c`, `r2x` | round 2: frozen real-data protocol (Phase 0), arms A and B, carry-overs (A2), extras |
| `scripts/behavior` | the packaged heatmap tool |
| `scripts/viz`, `scripts/unseen` | round-1 review heatmaps and unseen-condition validation (kept for provenance) |
| `manifests/` | per-dataset image lists, splits and QC tables (paths relative to each dataset root) |
| `experiments/` | one directory per experiment (README, `meta.toml`, results); checkpoints and preds are git-ignored |
| `research/` | plans, designs, literature dossiers and filing per round |
| `artifacts/` | SHA-256 lists for the binary snapshots on the data drive, restore instructions, third-party pins |
| `notebooks/` | heatmap preview notebook; `topk_heatmaps.ipynb`: interactive top-k place viewer by image parameters |

Large binaries (checkpoints, predictions, big CSVs) live outside git under
`/data/1TB/breasts/artifacts/classifiers/<snapshot>/`; see `artifacts/README.md` to verify or restore.
`third_party/` (GMIC, Shen 2019 End2end weights) is git-ignored and pinned in the same file.
