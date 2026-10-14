# Frozen mammography CLIP models as a second opinion on A1's candidates (zero-shot)

Question: does a mammography vision-language model (Mammo-CLIP, Mammo-FM) add anything to A1 + the concept model
(`../cbm_r1/`) in the human-in-the-loop reading, where the expert sees A1's top k candidates? Nothing is trained.

**Models (frozen, not in git).** Code and weights under `/data/1TB/breasts/foundation/` (`weights/SHA256SUMS`).
- Mammo-CLIP B5 (Ghosh et al., MICCAI 2024; HF `shawn24/Mammo-CLIP`, `b5-model-best-epoch-7.tar`, UPMC image-report
  pairs; CC BY-NC-SA 4.0). EfficientNet-B5 + BioClinicalBERT.
- Mammo-FM (Ghosh et al., arXiv 2512.00198; HF `batmanLab/Mammo-FM`, `Mammo-FM_BatmanlabTrained_CLIP.tar`; Mayo, UPMC,
  BU, EMBED; academic non-commercial licence). EfficientNet-B5 + ModernBERT.
- **Test-set overlap:** neither pretraining set lists CBIS-DDSM, CMMD or CDD-CESM (all US FFDM screening sites +
  VinDr for Mammo-CLIP). Taken from the authors' statements, not checked image by image.
- Env: `/data/1TB/envs/fm` (torch 2.13, transformers 5.19).

**Method.** `scripts/fm/fm_extract.py`: one whole-image pass per breast frame at the models' 1520 x 912 input; region
embedding = projection of the mean final-map cell features in a 20 or 40 mm box around each A1 candidate (top 20),
lesion centre and random point (pooling and projection commute, so this is the model's own embedding of that
region). Zero-shot score = cos(region, "mass") - cos(region, "no mass") (the authors' prompts). `scripts/fm/fm_eval.py`:
fusion with A1's score (and the concept model's mass-present logit, "CBM") with weights chosen on CBIS validation
patients, then fixed; sets and metrics as `../cbm_r1/a1_detection.json`. Kill rule set before scoring: drop if
fusion lifts TOMPEI recall@5 by < 0.05 and does not cut false regions.

## Results

Candidate AUROC (top-20, mass images) and recall at k per mass. 20 mm box unless noted.

| | CBIS AUROC | CBIS R@1 / R@5 / R@10 | TOMPEI AUROC | TOMPEI R@1 / R@5 / R@10 | TOMPEI image mass vs normal |
|---|---|---|---|---|---|
| A1 | 0.76 | 0.36 / 0.61 / 0.69 | 0.68 | 0.45 / 0.87 / 0.94 | 0.66 |
| CBM mass-present alone | 0.94 | 0.54 / 0.71 / 0.73 | 0.76 | 0.43 / 0.89 / 0.95 | 0.62 |
| Mammo-CLIP "mass" alone | **0.30** (inverted) | 0.02 / 0.10 / 0.25 | **0.20** | 0.00 / 0.07 / 0.27 | 0.53 |
| Mammo-FM "mass" alone | 0.88 | 0.43 / 0.64 / 0.69 | 0.74 | 0.47 / 0.79 / 0.91 | 0.69 |
| A1 + CBM | 0.94 | 0.57 / 0.72 / 0.74 | 0.77 | 0.44 / 0.90 / 0.95 | 0.64 |
| A1 + Mammo-FM | 0.90 | 0.51 / 0.66 / 0.72 | 0.77 | 0.54 / 0.84 / 0.93 | 0.72 |
| **A1 + CBM + Mammo-FM** | 0.95 | 0.59 / 0.72 / 0.74 | 0.80 | **0.57** / 0.90 / 0.95 | **0.74** |
| ceiling (any of top 20) | | 0.75 | | 0.97 | |

Paired vs A1 (patient bootstrap), A1 + CBM + Mammo-FM: CBIS recall@1 +0.23 [0.16, 0.30], recall@5 +0.11 [0.04,
0.18]; TOMPEI recall@1 **+0.12 [0.07, 0.16]**, recall@5 +0.03 [0.00, 0.06]. A1 + CBM alone on TOMPEI: recall@1
-0.02 [-0.06, 0.03], recall@5 +0.03 [0.00, 0.06]. So on TOMPEI Mammo-FM's contribution is the top-1 pick.

FROC on TOMPEI (mass sensitivity at 0.5 / 1 / 2 / 4 false regions per image, normals included): A1 0.40 / 0.57 /
0.73 / 0.85; A1 + CBM 0.31 / 0.57 / 0.80 / 0.91; A1 + CBM + Mammo-FM 0.44 / 0.61 / 0.80 / 0.90.

**Lesion-centred zero-shot concepts** (prompts "round mass", ..., "mass with spiculated margins"): concept AUROC
0.43-0.50 for both models on both sets, shape top-1 0.12-0.37, margin 0.13-0.24, both 0.05-0.12. The concept model:
mean concept AUROC 0.76 CBIS / 0.65 TOMPEI. Zero-shot malignancy ("no malignancy" / "malignancy"), lesion-centred:
0.46-0.56; image-level 0.41-0.57. Concept model 0.83 / 0.76. **No zero-shot descriptor or malignancy signal.**

**Exploratory (added after the first scoring).** The Mammo-CLIP inversion is systematic (also Mammo-FM's alternative
prompt "normal breast tissue" / "breast mass", 0.26-0.46). Letting the CBIS validation grid also pick the sign: it
picks a negative weight for Mammo-CLIP (20 mm) and A1 + CBM - Mammo-CLIP gives TOMPEI recall@5 0.93, +0.06 [0.03,
0.09] vs A1, sensitivity 0.66 / 0.83 at 1 / 2 false regions per image (A1 0.57 / 0.73), but no recall@1 gain (+0.04)
and image mass vs normal 0.63. Not pre-registered; the prompt sign is arbitrary, so this is a hint that the embedding
holds a focal-density axis that a probe would find, not a zero-shot result.

## Reading

- As **detectors** neither replaces A1, and the coverage ceiling (top 20) is unchanged by construction.
- As a **second opinion**, Mammo-FM's zero-shot mass score is about as good as our own CBIS-trained mass-present head
  off-site (TOMPEI candidate AUROC 0.74 vs 0.76) and is complementary to it: the three-way fusion puts the mass first
  in 57 % of TOMPEI images instead of 45 %, and lifts image mass vs normal 0.66 -> 0.74. Recall@5 gains stay at
  +0.03, below the kill threshold of 0.05; false regions at fixed sensitivity drop a little (0.57 -> 0.61 at 1 per
  image). Verdict by the pre-set rule: **marginal pass** (false regions cut), recall@5 criterion failed.
- Zero-shot prompts are unreliable: the sign of the "mass" direction flips between models and prompts, and descriptor
  / malignancy prompts are at chance (as expected from screening BI-RADS 0-2 reports that rarely describe suspicious
  masses). Mammo-CLIP and Mammo-FM add nothing to the concept or report side.
- Next: logistic probes on the frozen embeddings (below).

## Probes on the frozen embeddings (`scripts/fm/fm_probe.py`, training go 2026-10-13)

Logistic (ridge for size) probes on the concatenated 20 + 40 mm region embeddings, fitted on CBIS Mass-Training
patients outside the concept model's validation split; that split picks C / alpha and the fusion weights. Features,
targets and negatives as the concept model; nothing tuned on Mass-Test or TOMPEI.

**Mass-present probe as the second opinion** (TOMPEI clean + normals; CBIS in brackets):

| | Candidate AUROC | R@1 | R@5 | R@10 | Sens. at 0.5 / 1 / 2 false per image | Mass vs normal |
|---|---|---|---|---|---|---|
| A1 | 0.68 [0.76] | 0.45 [0.36] | 0.87 [0.61] | 0.94 | 0.40 / 0.57 / 0.73 | 0.66 |
| CBM present | 0.76 [0.94] | 0.43 [0.54] | 0.89 [0.71] | 0.95 | 0.29 / 0.54 / 0.78 | 0.62 |
| Mammo-CLIP probe | 0.83 [0.94] | 0.62 [0.51] | 0.91 [0.68] | 0.95 | 0.54 / 0.69 / 0.81 | 0.73 |
| Mammo-FM probe | **0.87** [0.95] | **0.71** [0.56] | 0.92 [0.69] | 0.95 | 0.63 / 0.73 / 0.84 | 0.77 |
| A1 + Mammo-FM probe | 0.87 [0.94] | 0.69 [0.55] | **0.93** [0.70] | 0.96 | **0.68 / 0.79 / 0.87** | **0.79** |
| A1 + CBM + Mammo-FM probe | 0.84 [0.96] | 0.58 [0.59] | 0.92 [0.71] | 0.96 | 0.49 / 0.72 / 0.86 | 0.71 |
| ceiling (top 20) | | | | 0.97 [0.75] | | |

Paired vs A1 on TOMPEI: A1 + Mammo-FM probe recall@1 **+0.24 [0.20, 0.28]**, recall@5 **+0.06 [0.03, 0.09]**; A1 + CBM
+ Mammo-FM probe +0.13 [0.08, 0.17] / +0.06 [0.03, 0.08]. **Passes the kill rule** (recall@5 > +0.05 and fewer false
regions: 0.57 -> 0.79 sensitivity at 1 false region per image).

- The fusion rule fixed on CBIS validation prefers the three-way fusion (val top-1 0.548 vs 0.520), because the concept
  model is in-distribution there. Off-site the concept model's present head pulls the ranking down (its weight is
  large), so A1 + Mammo-FM probe is better on TOMPEI. Choosing between them on TOMPEI would be test-set selection;
  a site-neutral validation set (e.g. INbreast as calibration, per the round-2 plan) would be the right arbiter.
- On CBIS (in-distribution for the concept model) the probes are level with or slightly below the concept model.

**Lesion-centred concepts** (probe vs concept model, same masses; paired CIs):

| | CBIS shape / margin / both top-1 | CBIS concept AUROC | CBIS malignancy (bottleneck / direct) | TOMPEI shape / margin / both | TOMPEI concept AUROC | TOMPEI size r | TOMPEI malignancy (bottleneck / direct) |
|---|---|---|---|---|---|---|---|
| Concept model | 0.49 / 0.54 / 0.30 | 0.76 | 0.83 / 0.82 (black box) | 0.29 / 0.33 / 0.12 | 0.65 | 0.39 | 0.76 / 0.74 |
| Mammo-CLIP probe | 0.42 / 0.52 / 0.27 | 0.70 | 0.71 / 0.77 | 0.30 / 0.27 / 0.08 | 0.59 | 0.50 | 0.72 / 0.65 |
| Mammo-FM probe | 0.44 / 0.53 / 0.25 | 0.73 | 0.74 / 0.81 | **0.46** / 0.34 / **0.18** | 0.65 | 0.50 | 0.75 / 0.77 |

Mammo-FM probe vs concept model: CBIS both top-1 -0.05 [-0.11, 0.01], bottleneck malignancy -0.08 [-0.13, -0.04];
TOMPEI both top-1 **+0.06 [0.03, 0.09]**, bottleneck malignancy -0.01 [-0.06, 0.04]. Its TOMPEI shape gain comes
without any TOMPEI labels (the per-site Platt maps in `../cbm_r1/recal_tompei.json` reach 0.53 / 0.61 using them).

**Reading.** A linear read-out of Mammo-FM's frozen region embedding is the best second opinion we have off-site: it
puts the mass first in 69-71 % of TOMPEI images (A1 45 %), finds 79 % of masses at 1 false region per image (A1 57 %),
and separates mass from normal images at 0.79 (A1 0.66). For descriptors it trades CBIS accuracy for transfer: below
the concept model in-distribution, better on TOMPEI shape, level on malignancy. Mammo-CLIP is consistently weaker.

## DMID: a third site (added 2026-10-13)

DMID (Oza et al., Biomed Eng Lett 2024; figshare 24522883, CC BY 4.0): 510 images from Samved Hospital, Ahmedabad,
on a Siemens MAMMOMAT 3000 Nova (film / CR era, 8-bit secondary-capture DICOMs). Prepared by
`scripts/cbm/prep_dmid.py` + `prep_cbm.py --split dmid [--cands 20]`; never fitted on. Assumptions:
- **Spacing 0.05 mm** (not in the files): both image sizes are a 24 x 30 or 18 x 24 cm cassette at 50 um, and the breast
  frames then measure like CBIS (CC median 108 x 200 mm vs 101 x 210 mm).
- **No patient IDs**: bootstrap groups = blocks of 4 consecutive images (the files run MLO-L, MLO-R, CC-L, CC-R).
- Masses: 333 of 349 matched to their mask (16 merged or unmatched, those images left out of the clean set); 28
  images without a mask file use the listed circle. Margin from the dataset's code (circumscribed / spiculated /
  ill-defined), shape from report words on single-mass images only.
- Set as TOMPEI: clean single-mass images (169 masses, 47 % malignant) + 200 normal images from the same site.

| DMID | Candidate AUROC | R@1 | R@5 | R@10 | Sens. at 0.5 / 1 / 2 false per image | Mass vs normal |
|---|---|---|---|---|---|---|
| A1 | 0.58 | 0.24 | 0.54 | 0.65 | 0.11 / 0.19 / 0.30 | 0.58 |
| CBM present | 0.79 | 0.46 | 0.65 | 0.72 | 0.40 / 0.53 / 0.60 | 0.72 |
| Mammo-FM zero-shot | 0.82 | 0.44 | 0.66 | 0.73 | 0.45 / 0.48 / 0.55 | 0.76 |
| Mammo-FM probe | **0.88** | **0.58** | **0.71** | 0.73 | **0.55 / 0.62 / 0.69** | **0.81** |
| A1 + Mammo-FM probe | 0.88 | 0.57 | 0.70 | 0.73 | 0.56 / 0.63 / 0.70 | 0.81 |
| A1 + CBM + Mammo-FM probe | 0.88 | 0.57 | 0.71 | 0.73 | 0.53 / 0.62 / 0.69 | 0.80 |
| ceiling (top 20) | | | | 0.76 | | |

Paired vs A1: A1 + CBM + Mammo-FM probe recall@1 +0.34 [0.24, 0.44], recall@5 +0.17 [0.07, 0.27]. Mammo-CLIP zero-shot
is again inverted (0.19). Here the two fusions agree, so the CBIS-chosen three-way rule costs nothing.

Lesion-centred (169 masses, 81 pseudo-patients; wide CIs):

| DMID | shape / margin / both top-1 | concept AUROC | size r (pred / true) | malignancy bottleneck / direct |
|---|---|---|---|---|
| Concept model | 0.27 / 0.54 / 0.21 | 0.74 | 0.50 (0.47) | 0.80 / 0.80 (black box) |
| Mammo-CLIP probe | 0.35 / 0.56 / 0.21 | 0.77 | 0.60 (0.57) | 0.86 / 0.75 |
| Mammo-FM probe | 0.44 / 0.52 / 0.35 | 0.72 | 0.75 (0.64) | 0.78 / 0.77 |

Mammo-FM probe vs concept model: both top-1 +0.14 [0.00, 0.28]; bottleneck malignancy -0.02 [-0.11, 0.06]. All
models put DMID masses at about half the annotated radius (CBIS ratio 1.0): the DMID outlines look generous
(median radius 11-12 mm vs 6 mm on CBIS), or the spacing guess is off; size on DMID is not interpretable.

**DMID reading.** A1 transfers worst here (candidate AUROC 0.58, first pick right 24 %), and the frozen-embedding
probe recovers most of the gap: first pick right 57-58 %, mass vs normal 0.81. Same direction as TOMPEI, larger
effect. Descriptors: shape transfers better from the Mammo-FM probe than from the concept model (third site in a
row with the gain off-site), margins level, malignancy level.

## VinDr-Mammo: a fourth site (added 2026-10-13)

VinDr-Mammo (Nguyen et al., Sci Data 2023; PhysioNet 1.0.0, checksums verified): 5,000 FFDM exams from two hospitals
in Hanoi (Siemens Mammomat Inspiration 76 %, Planmed Nuance 19 %, IMS Giotto 5 %); spacing in the files. Prepared by
`scripts/cbm/prep_vindr.py` + `prep_cbm.py --split vindr [--cands 20]`; never fitted on (both official splits used).
- **Mammo-CLIP saw VinDr in pretraining** (see Models above): its VinDr rows are not external. Mammo-FM's
  pretraining sites do not include VinDr.
- Masses are **boxes only**: mask = the ellipse inscribed in the box; hit = candidate within 4 mm of it, as elsewhere.
- **No shape / margin labels**: concept metrics do not exist on VinDr. **No pathology**: "malignant" below is a
  BI-RADS proxy (finding BI-RADS 4-5 = suspicious vs 3 = probably benign), not biopsy.
- Set: clean single-mass images (1,002 masses, 541 exams, 50 % BI-RADS 4-5) + 1,000 normal images (250 exams whose four
  images are all BI-RADS 1 with no finding, seed 0). Bootstrap groups = exams.

| VinDr | Candidate AUROC | R@1 | R@5 | R@10 | Sens. at 0.5 / 1 / 2 false per image | Mass vs normal |
|---|---|---|---|---|---|---|
| A1 | 0.69 | 0.45 | 0.70 | 0.77 | 0.35 / 0.50 / 0.62 | 0.67 |
| CBM present | 0.83 | 0.53 | 0.76 | 0.82 | 0.47 / 0.61 / 0.69 | 0.71 |
| Mammo-FM zero-shot | 0.78 | 0.40 | 0.61 | 0.73 | 0.42 / 0.47 / 0.51 | 0.69 |
| Mammo-CLIP probe (not external) | 0.85 | 0.43 | 0.71 | 0.80 | 0.39 / 0.47 / 0.57 | 0.67 |
| Mammo-FM probe | **0.91** | 0.61 | 0.78 | 0.82 | 0.54 / 0.63 / 0.70 | 0.75 |
| A1 + Mammo-FM probe | 0.90 | 0.62 | 0.80 | 0.83 | **0.60** / 0.67 / 0.73 | 0.77 |
| A1 + CBM + Mammo-FM probe | 0.90 | **0.63** | **0.80** | **0.84** | 0.60 / **0.69 / 0.75** | **0.77** |
| ceiling (top 20) | | | | 0.84 | | |

Paired vs A1: A1 + CBM + Mammo-FM probe recall@1 +0.18 [0.14, 0.22], recall@5 +0.10 [0.07, 0.14]; A1 + CBM alone
+0.11 / +0.07. Mammo-FM zero-shot alone is below A1 here (recall@5 -0.09 [-0.13, -0.05]), unlike DMID and TOMPEI; the
probe fixes that. Mammo-CLIP zero-shot again inverted (0.26).

Lesion-centred (1,002 masses, 541 exams), BI-RADS-proxy malignancy AUROC, bottleneck / direct: concept model
0.71 / 0.72 (black box); Mammo-FM probe 0.74 / 0.67 (bottleneck vs concept model +0.03 [-0.02, 0.07]); Mammo-CLIP
probe 0.68 / 0.68. Size: r 0.49-0.63, predicted radius 0.67-0.75 of the box-ellipse radius (median 10 mm); expected,
since a box-inscribed ellipse overstates an irregular mass.

**VinDr reading.** A1 transfers better here than to DMID (0.69 vs 0.58) and the gain shrinks with the gap, but keeps
its sign and CI: the CBIS-chosen three-way fusion puts the right candidate first 63 % vs 45 % and in the top 5 80 % vs
70 %, at the top-20 ceiling by k = 10. Four sites (CBIS, TOMPEI, DMID, VinDr), same direction. Malignancy stays level
with the concept model; descriptors cannot be checked here.

## M-SYNTH test: A1's own domain (added 2026-10-14)

M-SYNTH held-out test phantoms (`manifests/msynth/test.csv`, phantom-disjoint from A1's training): 1,200 lesion renders
(120 phantoms x 5 doses at lesion density 1.0, + densities 1.06 / 1.1 and radius 7 mm at full dose; 5-7 mm radius)
and 600 lesion-free renders (deduplicated by pixels). `prep_cbm.py --split msynth`: the render is already A's frame,
cropped to the stored breast mask's box; breast mask = the stored one. Bootstrap groups = phantoms. Synthetic: no
shape / margin / malignancy labels. Fitted parts still CBIS-only, so M-SYNTH is external to everything except A1.

| M-SYNTH test | Candidate AUROC | R@1 | R@5 | R@10 | Sens. at 0.5 / 1 / 2 false per image | Lesion vs normal |
|---|---|---|---|---|---|---|
| A1 | 0.87 | **0.83** | **0.97** | **1.00** | **0.85 / 0.90 / 0.96** | **0.91** |
| CBM present | 0.78 | 0.57 | 0.77 | 0.91 | 0.51 / 0.55 / 0.60 | 0.68 |
| Mammo-CLIP zero-shot | 0.51 | 0.01 | 0.20 | 0.57 | 0.00 / 0.02 / 0.05 | 0.43 |
| Mammo-FM zero-shot | 0.66 | 0.31 | 0.64 | 0.86 | 0.35 / 0.46 / 0.47 | 0.66 |
| Mammo-CLIP probe | 0.78 | 0.47 | 0.74 | 0.89 | 0.38 / 0.45 / 0.54 | 0.67 |
| Mammo-FM probe | 0.81 | 0.45 | 0.74 | 0.89 | 0.43 / 0.49 / 0.55 | 0.64 |
| A1 + Mammo-FM probe | **0.92** | 0.82 | 0.95 | 0.99 | 0.79 / 0.84 / 0.89 | 0.87 |
| A1 + CBM + Mammo-FM probe | 0.84 | 0.66 | 0.85 | 0.96 | 0.55 / 0.60 / 0.67 | 0.71 |

Paired vs A1: Mammo-FM probe alone recall@5 -0.23 [-0.28, -0.19]; A1 + Mammo-FM probe recall@1 -0.01 [-0.04, 0.02],
recall@5 -0.02 [-0.05, -0.00]; the three-way rule -0.17 / -0.13.

**M-SYNTH reading.** The ranking flips: on synthetic phantoms A1 is best and every real-data model is worse, the
foundation models most of all (Mammo-FM zero-shot 0.66, Mammo-CLIP at chance rather than inverted). The probes recover
part of it (0.78-0.81) but stay below A1, and fusion cannot improve on A1's ranking (recall@5 0.97 already). So
Mammo-FM's lead is a real-image result; it does not transfer to VICTRE renders, and the CBIS-chosen three-way weights
(which lean on the concept model) cost 0.13 of recall@5 here. Fusion weights are domain-specific.

## Caveats
- Input is our windowed 0.125 mm breast frame turned chest wall left, not the authors' DICOM -> PNG pipeline; CBIS is
  digitised film, which neither model saw. Both could lower zero-shot scores.
- Region pooling from a 48 x 29 final map: one cell is about 3 x 2 mm of breast, so 20 mm boxes are few cells.
- Weights chosen on 175 CBIS validation images by top-1 hit among 5 candidates; noisy, and CBIS-specific.

## Files
- `candidate_auroc.{png,csv}`: candidate AUROC of every scorer on all five sets (four real + M-SYNTH test) in one table
  (`scripts/fm/candidate_auroc.py`, collated from the two JSONs; point estimates only).
- `fm_probe.json`: probe fits (C / alpha, validation AUROC per slot), fusion weights, detection metrics per scorer with
  paired CIs, lesion-centred concept / size / malignancy metrics for the probes and the concept model.
- `fm_eval.json`: everything above, per scorer (AUROC, recall at 1/3/5/10/20, FROC, paired deltas with CIs,
  image AUROC), the fusion weights, and lesion-centred zero-shot metrics.
- Embeddings: `/data/1TB/breasts/cbis-ddsm/derived/fm_r1/<model>/{train,test,tompei,dmid,vindr,msynth,text}.npz` (not in git).
