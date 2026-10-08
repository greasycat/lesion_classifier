# Behaviour-study ideas: using a calibrated AI aid

Context: the A1 L5 heatmaps on M-SYNTH (`scripts/behavior/msynth_heatmap.py`), calibrated per declared prevalence
(view `p05` … `p50`). Numbers below are from `experiments/behavior_image_detection/` (M-SYNTH test set).

## Background: what "calibrated" means (for a behavioural audience)

A heatmap value is a **probability statement**: if the map says *p = 0.30* for a spot, then across many spots that got
0.30, about 30 % really are lesion. Like a good weather forecaster: "30 % chance of rain" → rain on about 30 % of those days.

A model can **rank** well (lesions score higher than normal tissue) yet be badly **calibrated** (the numbers don't mean
what they say). These are separate properties, handled separately.

| Signal detection theory | Our model |
|---|---|
| **Sensitivity (d′):** separation of signal and noise | **Ranking:** learned in training, measured by AUROC (≈ 0.92 per image) |
| **Criterion / response bias:** depends on prevalence and payoffs | **Calibration:** set afterwards; moves the numbers to the prevalence without changing the ranking |

The model is trained on lesion and normal patches **50/50**, so its raw output ignores the prevalence (base-rate neglect,
as in the cab problem). Calibration applies **Bayes' rule**: it combines the model's evidence with the stimulus set's
prevalence to give the posterior shown on the heatmap.
1. **Prevalence correction**: a formula swaps the 50/50 training prior for the real one (10 % lesion images → about
   0.16 % of breast pixels are lesion). Nothing is learned here.
2. **Empirical adjustment**: on a held-out calibration set at the same prevalence, a monotone curve is fit so that
   "0.30" really comes out as 30 %.

Consequences:
- The prevalence is a property of the **stimulus set**; choose the view that matches it (`p10` = 10 % lesion trials).
- **Ranking never changes** with the prevalence: hottest spot, top-k places and discrimination are identical; only the numbers change.
- A mismatch misleads: `p50` maps in a 10 % set overstate every probability about fivefold.

*One sentence:* the model learns which spots look most lesion-like; calibration uses Bayes' rule and the set's
prevalence to turn that ranking into honest probabilities, so "30 %" means right about 30 % of the time.

## Separating human behaviour from aid quality

The core idea: **only when the advice is accurate is there a correct answer for how much people should rely on it**,
and that correct answer is the yardstick for human biases.

### 1. The confound calibration removes
If participants follow the AI less than expected, either
- **(a)** a human bias: people discount good advice (algorithm aversion, egocentric discounting), or
- **(b)** a sensible response to a bad advisor: the aid's numbers were distorted (e.g. overconfident).

With an uncalibrated aid these cannot be told apart. With a calibrated aid, (b) is ruled out by construction, so
deviations from appropriate use can be attributed to the human.

### 2. The yardstick: an ideal observer
A perfect Bayesian participant, in log-odds:

> **logit(final judgement) = logit(prevalence) + own evidence + AI evidence**,
> with **AI evidence = logit(p_AI) − logit(prevalence)**

(assuming the reader's impression and the AI carry independent information). Compare behaviour with a trial-level regression:

> logit(participant's rating) or P(says "lesion") = β₀ + β_AI · logit(p_AI) + β_own · (own pre-advice rating) + …

| Result | Interpretation |
|---|---|
| β_AI ≈ 1 | appropriate reliance |
| β_AI < 1 | **under-weighting**: algorithm aversion, egocentric discounting |
| β_AI > 1 | **over-weighting**: automation bias, over-reliance |
| β_AI differs for high vs low p | **distorted probability weighting** (§4) |

Judge–advisor alternative: collect a rating before and after the aid and compute **weight of advice**,
WOA = (post − pre) / (AI − pre) (0 = advice ignored, 1 = fully adopted); compare it to the normative weight.

### 3. Do participants neglect the prevalence themselves?
The aid already includes the prevalence (the view). Two tests:
- **Manipulate the prevalence across blocks** (e.g. 10 % vs 50 % lesion trials, matching maps). A Bayesian shifts the
  criterion (SDT *c*) between blocks. Shifting only as much as the aid's numbers shift = leaning on the aid for the
  prevalence; no shift = prevalence neglect (base-rate neglect).
- **Double counting**: people told "lesions are rare here" who also see a prevalence-adjusted p may discount twice; it
  shows up as β₀ or *c* more conservative than normative.

### 4. High-p deference vs low-p hints
People weight probabilities non-linearly (prospect theory): small p are either ignored (rounded to zero) or
overweighted; near-certain ones are treated as certain. The aid produces both regimes:
- **High p (≥ 0.3)**: the aid is almost always right (precision ≈ 0.9), so deference is correct. Measure whether people
  defer, and whether they over-defer on the rare wrong cases.
- **Low p (0.01–0.1)**: faint spots still contain a meaningful share of lesions (e.g. lesions ranked 2–3 in dense
  breasts; at 10 % prevalence about 21 % of lesion images get an image-level P below 0.1). Do readers inspect these
  hints, or treat "3 %" as "nothing there"?

Analysis: bin trials by the AI's p at the true lesion; plot human hit rate per bin against the AI's own reliability in
that bin. A gap at low p = ignoring weak hints; a gap at high p = over-trusting.

### 5. Complementarity: where humans should add value
Goal of human–AI teaming: the **team beats both** human alone and AI alone.
- **Fatty / scattered breasts**: AI near-perfect (AUROC ≈ 1.0, top-1 ≈ 95–100 %); mostly defer.
- **Dense / heterogeneous breasts**: AI weaker (dense AUROC 0.73, top-1 63 %; top-3 84 %), with lower, more spread-out
  probabilities; a good team member should increase independent scrutiny here.

Test whether people adapt their reliance to the aid's expressed uncertainty: the behavioural meaning of
"well-calibrated trust".

### 6. Caveats to state in a paper
- **Calibration holds on average, not case by case.** "30 % means 30 %" is true across many trials at that prevalence,
  not guaranteed within every subgroup. **Checked per breast density** (`experiments/behavior_image_detection`,
  density section): pooled calibration holds, but fatty / scattered maps over-state p (pixel O/E 0.82-0.88 at p50)
  and hetero / dense maps under-state it (1.08-1.15), mostly for faint values (p 0.001-0.01). So a faint hint is
  worth more in a dense breast than its number says, and less in a fatty one. Density-specific calibrators now
  exist and pass validation (`experiments/behavior_heatmaps/README.md`; `--calib density`), so use them for stimuli.
- **Pixel vs image probabilities.** The heatmap shows pixel-level p (is this spot lesion?), not "is there a lesion in
  this image?". For image-level questions, show the image-level P too or account for the mismatch.
- **Synthetic images.** Calibration is established on M-SYNTH at the declared prevalence; it does not carry over to real
  mammograms (see the round-2 sim-to-real results).
- **Independence assumption.** The ideal-observer weight of 1 assumes independent human and AI evidence. If both rely on
  the same cue (e.g. bright dense regions), the normative weight is below 1; a no-aid baseline block lets you estimate the overlap.

**In short:** a calibrated aid turns "do people use AI well?" into something measurable, because there is a known
right amount of reliance to compare against.
