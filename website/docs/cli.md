---
sidebar_position: 7
title: CLI reference
---

# CLI reference

```
uv run python -m msynth_heatmap {render,topk} [options]
```

## Common options

| option | default | |
|---|---|---|
| `--images PATH ...` | | image paths, relative to the M-SYNTH root or absolute (one of `--images` / `--manifest`) |
| `--manifest CSV` | | CSV with an `image` column, e.g. `manifests/msynth/test.csv` |
| `--where col=value ...` | | filter the manifest, e.g. `lesion_present=1 dose_pct=20` |
| `--limit N` | all | first N images |
| `--view` | `p10` | `p05`, `p10`, `p20`, `p50`, `full`: declared prevalence |
| `--calib` | `density` | `density` or `pooled` |
| `--out DIR` | `<M-SYNTH>/heatmaps/A1d_<view>` | output folder (`A1_` for pooled; `topk` adds `_top<k>`) |
| `--viz YAML` | `config/heatmap_viz.yml` | visual settings |
| `--set key=value ...` | | override visual settings |
| `--device` | auto | `cuda` or `cpu` |

## `topk` only

| option | default | |
|---|---|---|
| `--k` | 3 | number of places |
| `--min-p` | 0 | minimum probability |
| `--sep-mm` | 10 | minimum distance between places |
| `--box-frac` | 0.5 | box = region with p ≥ frac × peak p |
| `--heat` | `full` | `full`, `boxes`, `none` |
| `--no-ranks` | off | hide rank numbers |
| `--save-maps` | off | also write the maps |
