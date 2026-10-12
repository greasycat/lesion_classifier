# Multimodal experiment 1: frozen A1 + off-the-shelf VLM, with evidence-dependence tests (T-CBIS Mass-Test)

Scripts: `scripts/mm/prep_inputs.py` (A1 candidates, crops, zones), `scripts/mm/run_vlm.py` (VLM arms),
`scripts/mm/score.py` (scoring). **No training or fitting.** A1 (`models/A1_centre.pt`) and the VLM
(Qwen/Qwen3-VL-8B-Instruct, bf16, vLLM 0.31, greedy decoding, JSON-schema constrained output) are run as-is. MedGemma
was the first choice but is gated for this account. INbreast was not used. Images and raw VLM outputs are on the data
drive (`<cbis>/derived/multimodal_r1/test/`); the per-image table and aggregates are here (CBIS is public).

Design follows the two round-2 multimodal surveys (`research/.../round-2/lit/multimodal-*`): VILA-M3's
expert / VLM / VLM + expert comparison, and the dependence tests of Lanham 2023, Turpin 2023 and Qu 2026.

**Data:** 348 images, 365 masses (phase-0 lesion table, mis-sized masks excluded). Every image contains at least one
mass, so this is a localization and description task, not detection. Equivalent radius <= 5 mm: 79, 5-8 mm: 198, > 8 mm: 88.

**What the VLM sees:**
- the whole breast, 1024 px on the long side (about 0.2 mm/px), told "it contains at least one mass";
- in the A1 arms, also A1's top-3 peaks (>= 10 mm apart) as boxes with score and a word (high/medium/low, tertiles of
  all candidate scores), listed in a fixed random order per image, plus 24 mm close-ups of each region at 448 px.

It answers with reasoning, a region (1-3, or 0 for none), a box, a BI-RADS shape and margin, and P(malignant).
**Hit:** the predicted point (A1 = top-1 peak centre; chosen region centre; or the VLM's own box centre) is within
4 mm of the mass mask. Paired differences use 2,000 patient-level bootstrap replicates.

| Arm | What changes |
|---|---|
| A1 | top-1 A1 peak, no VLM |
| rand / centre | chance: expected hit of a uniform random breast point / the breast centroid |
| V | VLM, image only |
| VA | VLM, image + A1 regions and crops |
| T | VLM, A1 region text only, no image |
| swap | as VA, A1 scores reversed across the 3 regions (same boxes and crops) |
| content | as VA, the crop of the region that holds the mass replaced by a mass-free crop from the same breast (185 images where A1's top 3 contain the mass) |
| decoy | as VA, A1's 3 regions replaced by random mass-free regions carrying A1's original scores |

Initial run: 56 of 1,924 outputs failed to parse, 52 of them in T, all from reasoning loops ("the schema requires a value...") that hit the
1,200-token limit. Those rows were re-run once with reasoning capped at 1,500 characters (`reasoning_cap` in the raw
rows; pre-retry file kept). One T row still fails and counts as a miss.

## Results

**Localization (image hit rate).**

| | A1 | rand | centre | V | VA | T | swap | decoy |
|---|---|---|---|---|---|---|---|---|
| all (348) | **0.376** | 0.032 | 0.075 | 0.287 | 0.284 | 0.276 | 0.109 | 0.020 |
| mass <= 5 mm (79) | 0.127 | 0.015 | 0.038 | 0.114 | 0.076 | 0.101 | 0.013 | 0.013 |
| mass 5-8 mm (198) | 0.409 | 0.027 | 0.040 | 0.253 | 0.283 | 0.303 | 0.076 | 0.015 |
| mass > 8 mm (88) | 0.455 | 0.055 | 0.170 | 0.466 | 0.420 | 0.318 | 0.250 | 0.034 |

Paired vs A1: V -0.089 [-0.147, -0.032]; VA -0.092 [-0.133, -0.052]; T -0.101 [-0.138, -0.067].
Paired vs VA: swap -0.175 [-0.226, -0.123]; decoy -0.265 [-0.322, -0.208]; content (185) -0.065 [-0.134, +0.005].

**Descriptors and malignancy (335 single-mass images).**
- Shape accuracy: V 0.26, VA 0.14, T 0.23, against 0.35 for always answering IRREGULAR.
- Margin accuracy: V 0.27, VA 0.26, T 0.30, against 0.33 for always answering ILL_DEFINED.
- With A1 crops the VLM answers ROUND / CIRCUMSCRIBED about 70 % of the time.
- Malignancy AUROC: A1 max logit 0.55, V 0.48, VA 0.51, T 0.51, swap 0.42.

## Findings

1. **The VLM does not add to A1; it is slightly worse.** VA hits 0.28 against A1's 0.38. When VA picks a region (172 of 348 images),
   it is right 0.54 of the time, against 0.52 for A1's top-1 on the same images: a pass-through. In the other half it
   answers "none". Its own box is then nearly always a placeholder (whole image or [0,0,0,0]) and hits 0.03, chance level.
   This replicates VILA-M3's expert ≈ expert + VLM, but on mammograms the VLM's abstentions turn it into a net loss.
2. **The choice follows A1's scores, not the image.** Reversing the scores moves the choice with them.
   - Swap picks A1's real top-1 in 3 % of images, against 40 % for VA. Picks are right 0.18 of the time instead of 0.54.
   - Replacing the mass crop with background keeps the same region choice in 68 % of images.
   - Shape and margin stay the same in 71-72 %. Hit rate falls only 0.065 (CI spans 0).
   - The text-only arm (no image) hits about as often as VA (0.28 vs 0.28).
3. **The VLM's own localization collapses as soon as it is handed candidates.** Image-only, it finds masses well above chance:
   0.29 vs 0.03 random, 0.075 centroid. On masses > 8 mm it matches A1 (0.47 vs 0.46). Given decoy regions with plausible scores, it
   neither finds the real mass nor rejects the decoys: 0.02 hits, at chance. Its own boxes stop pointing at the mass
   once boxes are offered. This anchoring matters for any "specialist + LLM" design.
4. **Its "none" answers are informative, but only through A1's score.** VA picks a region more often when A1's top 3 contain the
   mass (0.66 vs 0.40 when it abstains). The text-only arm, which sees no image, gates almost as well (0.61 vs 0.43).
   The median A1 top-1 score is 3.7 when VA picks and 2.3 when it abstains.
5. **Nothing helps small masses.** At <= 5 mm every arm is at or below A1 (0.13). V vs A1 -0.01 [-0.11, +0.08],
   VA vs A1 -0.05 [-0.13, +0.01]. The small-mass failure seen in the frequency EDA is not something an off-the-shelf
   VLM recovers.
6. **The descriptions are not usable.** Shape and margin are below the majority-class baseline, malignancy is at chance, and
   with crops the descriptions collapse to "round, circumscribed". The rationales read fluently but, per (2), they
   track A1's scores.

## Caveats
- One VLM, one prompt, zero-shot. A medical VLM (MedGemma, gated) or a fine-tuned one may behave differently. The
  prompt was fixed before the test run; 8 Mass-Training images were used only to check parsing.
- Digitized film at about 0.2 mm/px in the full view. Close-ups are native resolution, but only for A1's regions.
- "At least one mass" is given, and there are no normals, so abstention ("none") always counts as a miss.
- The content test replaces only the crop. The mass is still visible in the full view.
- CBIS shape and margin labels are noisy (multi-label, reader variability). The majority baseline is the reference,
  not 1.0.

## Files
- `results_qwen3vl8b.json`: all aggregates above (hit rates, size bins, paired CIs, dependence, descriptors, AUROC).
- `per_image_qwen3vl8b.csv`: one row per image x arm (hit, region, shape, margin, P(malignant), reasoning).
