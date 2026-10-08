---
sidebar_position: 3
title: Heatmaps
---

# Heatmaps

```bash
uv run python -m msynth_heatmap render --manifest manifests/msynth/test_p10.csv --view p10
uv run python -m msynth_heatmap render --images images/ld1.0/dose100/r5mm/dense/003/image.png --view p10 --set style=stimulus
uv run python -m msynth_heatmap render --manifest manifests/msynth/test.csv --where lesion_present=1 breast_density=dense --limit 20
```

## Choose the prevalence

`--view` declares how often images in **your stimulus set** contain a lesion:

| view | prevalence |
|---|---|
| `p05` | 5 % |
| `p10` | 10 % (default) |
| `p20` | 20 % |
| `p50` | 50 % |
| `full` | 2/3 |

It changes every probability but never which spot is hottest. Use the view that matches the stimuli.

## Two styles

| `style` | for | looks |
|---|---|---|
| `figure` (default) | inspection | mammogram and overlay side by side, colour bar, title, true lesion outline |
| `stimulus` | participants | one native-resolution image, no axes, no outline |

![Stimulus style with top-3 boxes](/img/examples/topk_stimulus.png)

## Visual settings

Defaults live in `config/heatmap_viz.yml`; change any of them with `--set key=value`.

| key | default | meaning |
|---|---|---|
| `cmap` | `inferno` | colormap |
| `scale` | `log` | `log`: every candidate visible, colour = absolute p; `linear`: only high p visible |
| `log_floor` | `0.001` | p below this is not coloured (log scale) |
| `alpha` | `0.7` | overlay opacity at full colour |
| `alpha_by_p`, `alpha_gamma` | `true`, `0.5` | opacity = alpha × norm(p)^gamma, so faint spots stay faint |
| `threshold` | `0` | p below this is never coloured |
| `layout` | `side_by_side` | figure only: `overlay`, `side_by_side`, `map` |
| `contour` | `true` | figure only: outline the true lesion |
| `crop`, `pad` | `true`, `40` | crop to the breast, with a margin in pixels |

## Outputs

| file | contents |
|---|---|
| `png/<stem>.png` | the rendered image (`<stem>` = `ld1.0_dose100_r5mm_dense_003` for `.../ld1.0/dose100/r5mm/dense/003/image.png`) |
| `maps/<stem>.npz` | `prob` (float32, H × W, 0 outside the breast), `breast` (bool), `view`, `prevalence`, `image` |
| `index.csv` | one row per image: `max_p`, `mean_p_breast`; with a lesion mask also `mean_p_lesion`, `max_p_lesion`, `mean_p_background` |
| `viz_config.json` | the visual settings used |
