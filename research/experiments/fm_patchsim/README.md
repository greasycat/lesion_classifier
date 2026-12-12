# Patch similarity in frozen Mammo-FM vs the calibrated lesion heatmap

Question: if a mammogram is cut into patches and each patch is embedded by frozen Mammo-FM, how do the patches resemble
each other, and does that structure line up with the calibrated Mammo-FM heatmap (`../fm_heatmap/`)? Request: user,
2026-10-20 ("patchify an image then compute the distribution of similarity of patches and compare that with the
calibrated heatmap"; then "do CBIS only and an 100 MSYNTH subset"). **Inference only**: Mammo-FM, the two probes and the
INbreast calibrators are used as they are; the lesion / background prototypes are mean embeddings of CBIS
Mass-Training points (no fitted weights).

**Method** (`scripts/fm/fm_patchsim.py`). Patches three ways, all unit 512-d Mammo-FM embeddings:
- `cell`: one final-map cell (~3 x 2 mm, the heatmap's own 29 x 48 grid);
- `box10`: mean of the cells within 10 mm around each cell (same grid; neighbouring boxes overlap);
- `crop`: 10 mm tiles (>= 50 % breast) encoded alone at 256 x 256.

Scores per breast patch: `odd_mean` = 1 - mean cosine to the other patches of the same breast; `odd_knn` = 1 - mean
of the 10 nearest patches more than 20 mm away; `proto` = cosine to the CBIS lesion prototype; `contrast` = proto -
cosine to the background prototype. Map = the 20 + 40 mm and 5 + 10 mm probe maps, calibrated with the INbreast
calibrators at each set's own mass share (recomputed in the same pass; identical to `../fm_heatmap`'s CBIS maps, max
logit difference 0.0). Lesion patch = >= 50 % lesion or holds a lesion centre.

Sets: CBIS Mass-Test (348 images, all masses: no mass vs normal) and M-SYNTH test, 100 images (seed 0, 67 mass + 33
normal; read-only use of the round-1 frames).

## Results

Lesion-patch AUROC (patches pooled over mass images), hit@1 (the image's top patch is lesion; patient-bootstrap 95 %
CI), median per-image Spearman with the calibrated 5 + 10 mm map.

| Score | CBIS AUROC | CBIS hit@1 | CBIS rho vs map | M-SYNTH AUROC | M-SYNTH hit@1 | M-SYNTH rho vs map |
|---|---|---|---|---|---|---|
| **map 5+10** (reference) | 0.940 | 0.46 [0.40, 0.52] | - | 0.854 | 0.39 [0.26, 0.52] | - |
| map 20+40 | 0.937 | 0.41 | 0.76 | 0.833 | 0.19 | 0.55 |
| cell odd_mean | 0.805 | 0.09 [0.06, 0.12] | 0.50 | 0.602 | 0.13 | 0.25 |
| cell odd_knn | 0.666 | 0.05 | 0.05 | 0.591 | 0.09 | 0.01 |
| box10 odd_mean | 0.763 | 0.12 | 0.42 | 0.582 | 0.16 | 0.32 |
| box10 odd_knn | 0.640 | 0.07 | 0.03 | 0.601 | 0.13 | 0.04 |
| cell proto | 0.935 | 0.45 [0.39, 0.50] | 0.76 | 0.770 | 0.33 | 0.51 |
| box10 contrast | 0.934 | 0.45 [0.40, 0.51] | 0.73 | 0.808 | 0.33 | 0.40 |
| crop odd_knn | 0.732 | 0.04 | 0.18 | 0.543 | 0.07 | 0.02 |
| crop contrast | 0.823 | 0.16 | 0.34 | 0.629 | 0.09 | 0.01 |

(crop rows are scored on the tile grid against the tile-mean calibrated map; on that grid the map gets CBIS AUROC
0.953, hit@1 0.50; M-SYNTH 0.838, 0.33.) M-SYNTH image mass vs normal (max over patches): map 5+10 0.62, cell proto
0.70, oddness 0.54-0.56.

**Pairwise cosine** (mean; `pairwise.png`):

| | CBIS LL / LB / BB | M-SYNTH LL / LB / BB (normal images) |
|---|---|---|
| cell | 0.75 / 0.02 / 0.19 | 0.85 / 0.22 / 0.32 (0.32) |
| box10 | 0.82 / 0.07 / 0.22 | 0.95 / 0.31 / 0.42 (0.42) |
| crop | 0.84 / 0.75 / 0.79 | (1 lesion tile per image) / 0.79 / 0.79 (0.80) |

Crop vs box10 embedding of the same place: median cosine 0.16 (CBIS), 0.22 (M-SYNTH).

## Reading
- **Inside the whole-image pass the patch space has clear lesion structure:** lesion patches are near-duplicates of
  each other (LL ~0.8-0.95) and *less* similar to background than background is to itself (LB 0.02-0.31 vs BB
  0.19-0.42). So a lesion is an outlier in its own breast, and label-free mean oddness finds it above chance
  (CBIS AUROC 0.81) and tracks the calibrated map moderately (rho 0.50). But it rarely ranks the lesion first
  (hit@1 0.09 vs the map's 0.46): other odd tissue (nipple, skin line, dense patches; see `examples.png`) is just as odd.
- **kNN oddness fails** (rho ~0): a mass usually has a look-alike somewhere more than 20 mm away in the same breast,
  so "unlike its nearest far patches" is not a lesion signal here; and it makes a ring around the lesion.
- **The lesion prototype is essentially the map:** one mean vector from CBIS Mass-Training gives CBIS AUROC 0.935 /
  hit@1 0.45 (map 0.940 / 0.46) and rho 0.76 with the map. The probe adds little over the class-mean direction
  in-distribution; on M-SYNTH it adds more (0.85 vs 0.77-0.81 AUROC).
- **Crops encoded alone collapse** (all pairs ~0.75-0.85, no LB vs BB gap) and sit far from the in-context
  embedding of the same place (cosine ~0.2). Mammo-FM's patch information depends on whole-breast context; isolated
  crops are out of distribution. Use cells, not crops.
- M-SYNTH (synthetic phantom, 100 images) is harder on every score, including the map; wide CIs.
- Versus the expectation set before scoring: oddness correlation and AUROC on CBIS somewhat higher than expected (0.50,
  0.81), on M-SYNTH as expected; prototype close to the map, crops worst: as expected; kNN oddness below expectation.

## Within-bin similarity by heatmap quintile (`bins_cbis.png`, `bins_msynth.png`, `bins.json`)
User request 2026-10-20: per image, the breast's cells split into 5 within-image quintiles of the calibrated 5 + 10 mm
map p; per bin, the density of all n_bin choose 2 cell cosines; 10 images each (seed 1; CBIS 10 mass, M-SYNTH 7 mass +
3 normal). Script `scripts/fm/fm_patchsim_bins.py`.

Median over images of a bin's mean pair cosine (Q1 = lowest p) and lesion cells per bin (all 10 images):

| | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| CBIS mean cos | **0.52** | 0.42 | 0.29 | 0.24 | 0.28 |
| CBIS lesion cells | 3 | 4 | 13 | 31 | 68 |
| M-SYNTH mean cos | **0.51** | 0.41 | 0.37 | 0.35 | 0.35 |
| M-SYNTH lesion cells | 0 | 1 | 7 | 5 | 75 |

**Reading.** Opposite of the expectation in the script header: the *lowest*-p bin is the most self-similar (curve
centred ~0.5-0.7), similarity falls with p, and the top bin is centred near 0. The lowest-p cells are uniform
background; the top quintile (~200 cells, ~20 % of the breast) holds the lesion (a few to ~30 cells) plus heterogeneous
dense / edge tissue. Lesion-lesion pairs show as a small bump near 1 in Q5 on images with many lesion cells (e.g.
CBIS #257, M-SYNTH #848), but they are a tiny share of Q5's pairs (median ~0.1 %, at most 2.5 %: e.g. 10 lesion cells in a 200-cell bin = 45 of 19,900 pairs); the bin holds 57 % (CBIS) and 85 % (M-SYNTH) of all lesion cells, totals 68 / 75 over 10 images. So "high p" is not one tissue type in Mammo-FM's space:
it is the lesion cluster plus mixed tissue that are unlike each other, while low p is one homogeneous cluster.
Normal M-SYNTH images show the same ordering, weaker.

## Caveats
- Only 2 sets, CBIS masses only (no normals); M-SYNTH n = 100 (67 mass). Box10 pairs overlap with neighbours, so LL
  and near pairs are inflated in that mode; cell mode has no shared pooling.
- The prototype comes from the same dataset (other patients) as CBIS Mass-Test, so CBIS is in-distribution for it.
- Crop input scale (256 px for 10 mm) is a choice, not tuned.

## Files
- `results.json`: per set x patch mode x score: lesion-patch AUROC, hit@1 + CI, lesion rank percentile, mass vs
  normal (M-SYNTH), per-image Spearman vs both maps; pairwise summaries; crop vs box10 agreement; map check.
- `bins_cbis.png`, `bins_msynth.png`, `bins.json`: within-bin pair cosine by heatmap quintile, 10 images per set.
- `pairwise.png`: pair-cosine densities by pair type. `examples.png`: one mass image per set, map vs scores as
  within-breast ranks.
- Per-patch scores, pair histograms, prototypes and the recomputed maps: `/data/1TB/breasts/cbis-ddsm/derived/fm_r1/mammofm/patchsim/` (not in git).
