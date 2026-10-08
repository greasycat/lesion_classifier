---
sidebar_position: 5
title: Python
---

# Python

Run from the project root (or add it to `sys.path`):

```python
import msynth_heatmap as mh

model = mh.HeatmapModel()                                  # GPU if available; device="cpu" to force
m = model.map("images/ld1.0/dose100/r5mm/dense/003/image.png", view="p10")
m["prob"].max()                                            # calibrated p per pixel (H x W)

places = mh.top_places(m, k=3, min_p=0.01)
# [{'rank': 1, 'p': 0.033, 'row': 172, 'col': 1588, 'box': (126, 1552, 218, 1626), 'box_mm': (7.8, 6.3), 'on_lesion': False}, ...]

cfg = mh.VizConfig.load(overrides={"style": "figure", "cmap": "magma"})
fig = mh.render(m, cfg)                                    # heatmap figure (stimulus style returns an RGB array)
fig = mh.render_places(m, places, cfg, heat="boxes")       # heatmap with boxes
```

## What `map()` returns

| key | |
|---|---|
| `prob` | calibrated p per pixel, 0 outside the breast |
| `image`, `breast`, `lesion` | the mammogram, breast mask, true lesion mask (or `None`) |
| `view`, `prevalence`, `calib_mode`, `density` | settings used |
| `z`, `params` | raw cell scores and calibration parameters (used by `top_places`) |

`map(image, view, density=None, mode=None)`: `mode="pooled"` uses one calibration curve for all breast densities;
`density=` overrides the density read from the manifests.
