# Source of truth: round 2, generalization and overfitting gap fill

Read with `literature_matrix.md` and `synthesis.md` in this folder. The round-1 anchors
(`../../../round-1/lit/source_of_truth.md`) and the round-2 sim-to-real anchors
(`../source_of_truth.md`) stay in force. Nothing here replaces them.

## Decision

**No paper qualifies as a model source of truth for this scope.** Generalization and overfitting is a
question about how to *measure*, not a model with a baseline and parameters to replicate. Promoting the
nearest external-validation study (for example Wang 2020) to "source of truth" would give it an authority
it does not have. Its full text was not fetched, and its task (benign vs malignant classification) is
not this project's task.

What this scope does supply is **one protocol anchor and one confound-control design anchor**. Both add
to, and do not replace, the Shen (statistics) and Mehrtash (map calibration) protocol.

| Role | Paper | Why |
|---|---|---|
| **Protocol anchor (evaluation hygiene)** | Varoquaux & Cheplygina 2022, *npj Digital Medicine* (doi 10.1038/s41746-022-00592-y). Full text read | The only verified source in this survey that turns the overfitting literature into an operational checklist for medical imaging. Its claims are backed by its own analysis of 8 Kaggle medical challenges |
| **Confound-control design anchor** | DeGrave, Janizek, Lee 2021, *Nature Machine Intelligence* (doi 10.1038/s42256-021-00338-7). Full text read | The controlled demonstration that positives and negatives from different sources produce a shortcut. Also shows that external testing alone can miss a shortcut |
| Scale reference for real-data drops (not an anchor) | Wang X et al. 2020, *JACR* (abstract only); Gabbualoy 2026 (held `1669e4404b05`); Hajishafiezahramini 2026 (arXiv) | Public-dataset mammography transfer: AUROC 0.44–0.65 externally (Wang); 0.165–0.320 AUC drop CBIS → CMMD/DMID/MIAS (Gabbualoy); dataset of origin separable at macro AUC 0.9998 (Hajishafiezahramini) |

## What the protocol anchor mandates (verbatim, Varoquaux & Cheplygina 2022, "best practices")

- "Safeguarding from data leakage by separating out all test data from the start, before any data
  transformation."
- "A documented way of selecting model hyper-parameters (including architectural parameters for neural
  networks, the use of additional (unlabeled) dataset or transfer learning), without ever using data from
  the test set."
- "Enough data in the test set to bring statistical power, at least several hundreds samples, ideally
  thousands or more, and confidence intervals on the reported performance metric."
- "Rich data to represent the diversity of patients and disease heterogeneity, ideally multi-institutional
  data ... other cohorts with different recruitment go the extra mile to establish external validity."
- "Strong baselines that reflect the state of the art of machine-learning research, but also historical
  solutions ..."
- "A discussion the variability of the results due to arbitrary choices (random seeds) and data sources
  with an eye on statistical significance."
- **Their evidence.** Evaluation noise is the spread of public- vs private-leaderboard differences. In 5 of
  8 Kaggle medical challenges, "the evaluation noise is worse than the winner gap". In one
  (pneumothorax), the private-set drop revealed "an overfit larger than the winner gap".
- **Statistical test.** The paper gives no single test. It asks for CIs and significance that account for
  seed and data variability. The project keeps Shen's test (patient-level bootstrap CI, paired DeLong) and
  the paired patient-level bootstrap for pixel metrics, as in `../source_of_truth.md`.

## What the design anchor mandates (DeGrave 2021)

- **Design.** Two datasets, each with COVID-negative and COVID-positive images from *different* sources
  ("near worst-case confounding"). Train on one, test internally and on the other. Then explain the model
  with saliency maps and generative counterfactuals.
- **Numbers to recognize the failure.** Internal AUC 0.992 ± 0.006 / 0.995 ± 0.003, external AUC
  0.76 ± 0.04 / 0.70 ± 0.05: "half of the models' predictive performance is lost". Saliency highlights
  laterality tokens and image borders.
- **The caveat it adds.** "evaluation of a model on external data is insufficient to ensure AI systems
  rely on medically relevant pathology". Some confounds (patient sex, projection) generalize to the new
  hospital too.
- **Project analogue.** Image-level presence must be scored on positives and negatives from the **same
  dataset**. This is already the plan's T-CDD rule. In addition:
  - check that, within that dataset, vendor / image size / markers do not separate the classes;
  - wherever the model is trained on mixed domains (Phase 3 hybrid), make domain independent of the
    label.

## Protocol additions the round-2 experiments must obey (beyond `../source_of_truth.md`)

1. **No test-set touch, including selection.** Every hyperparameter, checkpoint, threshold, temperature,
   BN statistic and insertion setting comes from M-SYNTH train_val or from a real *adapt* split whose
   patients are disjoint from T-CBIS / T-CDD / T-CMMD. Any selection on real (adapt-split) data is
   labelled "target-domain selection" in the write-up (Gulrajani 2021 ask that such results be
   disclaimed; WILDS shows it is worth several points: Camelyon OOD accuracy 65.8 tuned on ID val vs
   70.3 tuned on OOD val).
2. **Patient-level splits everywhere.** CC and MLO of one patient stay together. Yagis 2021: slice-level
   splitting gave 96% accuracy on random labels.
3. **Same-source negatives, checked.** Presence AUROC only on T-CDD, where normals and masses both come
   from CDD-CESM. Before scoring:
   - tabulate vendor, image size and visible markers by class;
   - if any is imbalanced, also report presence AUROC within strata (a Badgeley-style balanced test).
4. **Confound probe.** On frozen A2 features, train a linear probe to predict **dataset** (M-SYNTH /
   CBIS / CMMD / CDD) and, within CDD-CESM, **vendor**. Report the probe AUROC. High separability is
   expected (Hajishafiezahramini: 0.9998). It is reported as a risk indicator, not as proof that the task
   head uses it.
5. **Domain must not predict the label in training (Phase 3a).** Each real background contributes both a
   lesion-inserted and a lesion-absent crop. Report the per-domain label balance of the training mix.
   Rationale: Compton 2023 and Hajishafiezahramini 2026 found that pooling sources with different label
   rates lowered performance.
6. **Seeds.** Every arm in a real-data comparison has at least 3 seeds. Report the range, not only the
   mean, on T-CBIS PxAP and on real Bx NLL/ECE (D'Amour 2022). In-silico ties do not predict real-data
   order (Miller 2021's Camelyon exception).
7. **Sample size stated, with CIs.** Every real metric reports n (patients, images, lesions) and a
   patient-level bootstrap 95% CI. T-CBIS CC (162 patients) is in the regime where noise of about ±0.07 to
   0.10 is expected (Varoquaux 2018). A claimed improvement needs the paired CI to exclude 0, not just a
   higher mean. Calibration slope/ECE claims need more events than discrimination (Riley 2021; Van Calster
   2019). Pool positives across T-sets only where the label definition matches, and say so.
8. **Label-definition honesty.** T-CMMD (mass vs calcification-only breasts) is reported as "mass presence
   given a finding", not as presence vs normal.
9. **Interpretation scale.**
   - A real-data AUROC near 0.5–0.65 is within the range reported for **real-trained** mammography models
     moved across public datasets (Wang 2020: 0.44–0.65).
   - So such a value is evidence of a domain gap. It is not, by itself, evidence that M-SYNTH training
     failed.
   - The plan's non-learned blob baseline is the right floor for that judgement.

## Gaps that bear on the decision (from `synthesis.md`)

- No peer-reviewed mammography study demonstrates a specific shortcut (vendor, marker, dataset identity)
  in a lesion/cancer model. Only the preprint Hajishafiezahramini 2026 does. Round-2 probes (items 3 and 4)
  would be new evidence.
- No study of pixel-level calibration under real site/vendor shift was found (same gap as
  `../source_of_truth.md`).
- CLAIM 2024 and TRIPOD+AI full texts were not fetched. Their individual items are **not** verified here
  and must be read before any specific item is cited.
