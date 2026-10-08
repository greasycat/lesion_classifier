---
sidebar_position: 4
title: Top-k places
---

# Top-k places and boxes

```bash
uv run python -m msynth_heatmap topk --manifest manifests/msynth/test_p10.csv --view p10 --k 3
uv run python -m msynth_heatmap topk --images images/ld1.1/dose100/r5mm/hetero/043/image.png --view p10 \
    --k 3 --min-p 0.01 --heat boxes --set style=stimulus
```

![Top-5 places on a dense breast; the true lesion (cyan) is place 3](/img/examples/topk_figure.png)

## How places are chosen

1. Find the peaks of the map and rank them by probability.
2. Keep the highest `k`, at least `--sep-mm` apart (default 10 mm), with p ≥ `--min-p`.
3. Box each place: the region around the peak where p ≥ `--box-frac` × peak p (default half), not crossing into another
   peak's area, at least one 2.7 mm cell wide.

## Options

| option | default | effect |
|---|---|---|
| `--k` | 3 | number of places |
| `--min-p` | 0 | drop places below this probability; with `--min-p 0.01` an image can show fewer than k places |
| `--sep-mm` | 10 | minimum distance between places |
| `--box-frac` | 0.5 | box size: fraction of the peak p |
| `--heat` | `full` | `full`: whole heatmap; `boxes`: heat only inside boxes; `none`: boxes on the plain mammogram |
| `--no-ranks` | off | hide the rank numbers |
| `--save-maps` | off | also write `maps/<stem>.npz` |

## Output: `places.csv`

One row per place: `image`, `stem`, `view`, `calib_mode`, `density`, `rank`, `p`, peak `row` / `col`,
box `box_r0`, `box_c0`, `box_r1`, `box_c1` (pixels, end-exclusive), `box_h_mm`, `box_w_mm`, and `on_lesion`
(peak within 2.7 mm of the true lesion; empty when no mask is known).

## How often the lesion is among the places

M-SYNTH test images with a lesion, 10 % prevalence:

| places shown | lesion included |
|---|---|
| top 1 | 84 % |
| top 3 | 94 % |
| top 5 | 98.5 % |

Dense breasts are the hard case (top 3: 84 %). Lesions found at rank 4–5 usually have p below 0.01.
