# Mammo-FM RetinaNet detector (CBIS, frozen encoder)

Training go: user, 2026-10-16. Mammo-FM's authors released detector code (`src/codebase/Detectors/retinanet`) but no
trained detector and no report generator (upstream `52c3968`, Hugging Face `batmanLab/Mammo-FM`: CLIP checkpoints
only). So we trained their RetinaNet head ourselves. Script: `research/scripts/fm/fm_detect.py`.

## Setup
- **Model:** the authors' RetinaNet: FPN on EfficientNet-B5 blocks 26 / 37 + head, 9 anchors per place, focal loss
  (alpha 0.25, gamma 2), NMS 0.5. It sits on the Mammo-FM image encoder (`mammofm_batman.tar`), whose weights *and* BN
  statistics are frozen; 12.6 M head parameters are trained.
- **Data:** CBIS Mass-Training mass boxes (986 images; the CBM validation patients, 177 images, are held out to choose
  the epoch).
- **Input:** the probes' 1520 x 912 frame (`fm_extract.to_input`), padded to 1536 x 928 for the FPN.
- **Training:** horizontal / vertical flips, Adam 1e-4 with cosine decay, batch 4, 30 epochs (~1 h on a 3090).
- **Epoch choice:** validation lesion sensitivity at 1 FP / image picked **epoch 8** (0.87). Validation is flat to
  slightly falling after epoch ~10 while the training loss keeps dropping.
- **Scoring:** top-20 boxes per image; a hit = box centre within 4 mm of the lesion mask, the rule used for A1's
  candidates and the Mammo-FM peaks. The same images are scored for:
  - A1's candidates (`cands` in the index, top 5, A1 z);
  - Mammo-FM 5 + 10 mm map peaks (local maxima >= 10 mm apart, probe logit).

## Results (`results.json`)
| Set (images / mass images) | Source | Top-1 hit | Top-3 hit | Sens @ 0.5 FP/img | Sens @ 1 FP/img | Sens @ 2 FP/img | Mass vs normal AUROC (top score) |
|---|---|---|---|---|---|---|---|
| CBIS Mass-Test (348 / 348) | **detector** | **0.77** | **0.88** | **0.74** | **0.80** | **0.85** | - |
| | FM peaks | 0.58 | 0.80 | 0.58 | 0.65 | 0.75 | - |
| | A1 | 0.38 | 0.53 | 0.33 | 0.43 | 0.53 | - |
| TOMPEI clean (2002 / 951) | **detector** | **0.75** | **0.88** | **0.69** | **0.77** | **0.84** | **0.79** |
| | FM peaks | 0.44 | 0.69 | 0.41 | 0.53 | 0.66 | 0.71 |
| | A1 | 0.45 | 0.78 | 0.40 | 0.58 | 0.74 | 0.66 |
| DMID clean (369 / 169) | **detector** | **0.76** | **0.88** | **0.70** | **0.77** | **0.81** | **0.83** |
| | FM peaks | 0.60 | 0.75 | 0.55 | 0.66 | 0.75 | 0.75 |
| | A1 | 0.24 | 0.44 | 0.11 | 0.20 | 0.36 | 0.58 |
| VinDr test (390 / 218) | **detector** | **0.68** | **0.78** | **0.59** | **0.64** | **0.73** | **0.77** |
| | FM peaks | 0.52 | 0.69 | 0.48 | 0.56 | 0.63 | 0.67 |
| | A1 | 0.50 | 0.66 | 0.39 | 0.53 | 0.64 | 0.66 |

Median IoU of the detector's top box with the lesion box, over the mass images:

| Set | Median IoU |
|---|---|
| CBIS | 0.59 |
| TOMPEI | 0.34 |
| DMID | 0.39 |
| VinDr | 0.39 |

## Reading
- **Best on every set.** The detector is the strongest box source everywhere, external sets included (TOMPEI, DMID,
  VinDr: none seen in training).
- **Top-1 hit and image AUROC:**
  - Top-1 hit rate rises by about 0.15–0.30 over the Mammo-FM peaks.
  - Image-level mass vs normal from the top box score is 0.77–0.83, above the map maximum and A1.
- **Box shape transfers less well than position.** IoU drops from 0.59 in-site to about 0.35–0.4 outside CBIS. That
  fits CBIS's loose ROI boxes (outline bounding boxes) differing from the other sites' outlines and boxes.
- **Caveats:**
  - A1 is scored on its stored top 5 candidates only.
  - The detector is trained on CBIS masses only, with no normal images, so its false-positive behaviour on normals is
    untrained; the image AUROC above is nonetheless above A1's.
  - One seed, one run.

## Files
- **Checkpoint (heads only):** `/data/1TB/breasts/artifacts/classifiers/fm_det_r1/retinanet.pt`, with `train_log.json`
  and `train.log` alongside.
- **Per-image top-20 boxes (frame px):** `/data/1TB/breasts/cbis-ddsm/derived/fm_r1/mammofm/detector/<set>.json`.
- **Second-opinions viewer:** the detector's boxes are the third *Boxes* option. Mammo-FM's probes read each box at
  its centre (`site/fm_points.py`).
