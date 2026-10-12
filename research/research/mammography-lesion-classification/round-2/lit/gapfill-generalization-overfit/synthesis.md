# Synthesis: round 2, generalization and overfitting gap fill

Read with `source_of_truth.md` and `literature_matrix.md` in this folder. This file is for designers
who will not open the papers. The sim-to-real survey in `../synthesis.md` is assumed known and is not
repeated.

## Scope (Step 1)

- **Under survey:** why medical-imaging models, mammography first, lose performance outside their
  development data, and how evaluation itself overstates performance (leakage, test reuse, small
  tests, underspecification, calibration under shift). Also which mitigations have evidence and what
  reporting standards require.
- **Baseline:** none in the model sense. This scope sets how round 2 must *measure* its baseline (the
  unadapted arm A on real data) and which claims the measurement can carry.
- **Decisive result in this literature:** a test on data the model never touched (patient-, site- or
  dataset-disjoint), plus a control that rules out the shortcut route to the same score. Examples:
  balanced or confound-matched test sets (Badgeley), dataset-of-origin probes (Zech, Hajishafiezahramini),
  same-source positives and negatives (DeGrave), several seeds (D'Amour).

## Q1. How big is the drop, and what drives it?

**Size.**
- Across radiology DL, 81% of externally validated algorithms lost performance. 24% lost ≥0.10
  (Yu 2022, 86 algorithms). Only 6% of 2018 imaging-AI papers validated externally at all (Kim 2019).
- **Mammography, public datasets: the drop can reach chance.**
  - DDSM-trained classifiers that validated at 0.71–0.95 fell to 0.44–0.65 AUROC on INbreast, MIAS and a
    private set (Wang 2020, JACR).
  - CBIS-DDSM → CMMD / DMID / MIAS cost every backbone 0.165–0.320 AUC (Gabbualoy 2026, held).
  - Round 1's real AUROC of about 0.52 on CBIS/CMMD (mismatched task) sits inside this range. The range
    comes from *real*-trained models, so a near-chance real number is not evidence on its own that
    M-SYNTH training failed.
- **Mammography, large screening cohorts: the drop is smaller but real, and concentrates in subgroups.**
  - DREAM ensemble: AUROC 0.90–0.92 in development cohorts, 0.85 at UCLA. Sensitivity in women with
    prior breast cancer 0.596 vs radiologists' 0.850 (Hsu 2022).
  - Commercial products differ widely on the same external data: sensitivity 67–82% at matched
    specificity (Salim 2020).
  - Freeman 2021: 34 of 36 systems were less accurate than a single radiologist in large retrospective
    studies. Small studies' promise "not replicated in larger studies".
- Outside imaging-specific work: Camelyon17-WILDS ID 93.2 → OOD 70.3, with large seed spread (Koh 2021).

**Drivers, by evidence strength.**
1. **Acquisition system and software (strong, mammography-specific).** A mammography-unit software
   upgrade tripled an AI's recall rate. A threshold calibrated on Selenia failed on Selenia Dimensions
   (de Vries 2023, held). Dataset-of-origin is recoverable at macro AUC 0.9998 across NLBSD / CBIS-DDSM /
   CMMD after identical preprocessing (Hajishafiezahramini 2026).
2. **Site plus prevalence (strong, CXR).** Site is detectable at 99.9%. When prevalence differs by site,
   site alone gives AUC 0.861 (Zech 2018).
3. **Population and subgroups (moderate).** Hidden strata give up to 20% gaps (Oakden-Rayner 2020).
   Hsu's subgroup failures. Race is encoded in mammograms at AUC 0.81 (Gichoya 2022).
4. **Label and reference-standard definition (moderate, mostly from systematic reviews).** 69% of
   external mammography validations had reference-standard concerns (Anderson 2022). Park & Han 2018:
   spectrum and prevalence change the measured performance.
5. **Preprocessing:** no paper here isolates it for mammography. Hajishafiezahramini shows that identical
   preprocessing does *not* remove dataset signatures. The raw vs processed issue is covered in
   `../synthesis.md`.

Yu 2022 found **no study characteristic** that predicted the size of the drop. The literature can say the
drop is common and large. It cannot predict how large it will be for a given model, so it must be measured.

## Q2. Shortcuts and how to detect them

**Convergent finding:** when a nuisance variable correlates with the label in training, CNNs use it, and
an in-distribution test cannot see it (Geirhos 2020, perspective). Documented carriers:
- laterality tokens and burned-in text (Zech; DeGrave);
- image borders and collimation (DeGrave);
- scanner model, AUC 1.00, and hospital process variables (Badgeley);
- site (Zech);
- patient age group, such as paediatric controls (Roberts);
- **dataset identity when positives and negatives come from different sources.**
  - DeGrave: "near worst-case confounding"; half the AUC is lost externally.
  - Roberts: "Frankenstein datasets".
  - Hajishafiezahramini: mammography, CBIS-DDSM and CMMD.

**Pooling data from several sources can hurt.**
- In 43% of CXR settings, a model trained on two hospitals had worse worst-group accuracy than one
  trained on a single hospital (Compton 2023).
- Adding CBIS-DDSM/CMMD positives to a screening set *lowered* AUC from 0.737 to 0.62–0.64
  (Hajishafiezahramini 2026).
- Prevalence balancing helps only sometimes (Compton).

**Detection methods with evidence:**
1. **Confound probe.** Train a head to predict the nuisance variable (site, dataset, vendor) from the
   image or from frozen features (Zech, Badgeley, Hajishafiezahramini). Near-perfect separability means
   the route exists. It does not prove the task model uses it.
2. **Confound-balanced test set.** Rebalance the test so the nuisance carries no label information. The
   score that survives is the real one: Badgeley's AUC dropped from 0.78 to 0.52.
3. **Same-source positives and negatives**, plus external testing (DeGrave). DeGrave also warns that
   external testing alone can miss a shortcut that happens to transfer.
4. **Saliency and counterfactual inspection** (DeGrave): looking for mass on markers and borders.
5. **ShorT** (Brown 2023): vary how strongly an attribute is encoded and watch performance and fairness
   change. Needs attribute labels.

## Q3. Evaluation overfitting and selection bias

- **Test size.**
  - ±10% accuracy error bars at n = 100 (Varoquaux 2018).
  - Varoquaux & Cheplygina 2022 ask for "at least several hundreds samples, ideally thousands", with
    CIs.
  - In 5 of 8 Kaggle medical challenges, evaluation noise exceeded the winner gap.
  - In biomedical challenges (median 20 test cases), the winner survived bootstrap in only 9–21% of
    segmentation tasks (Maier-Hein 2018).
  - Calibration needs more data than discrimination. Riley 2021's example needs 177 events, "driven by
    the calibration slope criterion". Van Calster 2019: calibration curves need "sufficiently large
    samples".
- **Test reuse and model selection on test.**
  - Recht 2019: new-test-set drops on ImageNet were *not* caused by adaptive reuse, so reuse is not
    always the culprit.
  - In the DG setting, selecting on the target domain is "oracle" selection and must be disclosed
    (Gulrajani 2021).
  - WILDS: tuning on OOD validation instead of ID validation moved Camelyon OOD accuracy from 65.8 to
    70.3 (Koh). Selection on target-like data is worth several points, which is why it must never be
    the test.
- **Leakage.** Splitting by slice instead of subject gave 96% accuracy on *random labels* (Yagis 2021).
  Kapoor & Narayanan 2023 list 8 leakage types across 17 fields. Patient-level splitting is the minimum.
- **Underspecification.**
  - Models that differ only in seed are equal in-distribution but differ on stress sets, including
    calibration on an unseen camera (D'Amour 2022). Hsu 2022 used the term for the DREAM ensemble.
  - Counterweight: OOD accuracy usually tracks ID accuracy linearly (Miller 2021). The named exception
    is a medical hospital shift (Camelyon17): "highly variable ... no precise linear trend".
  - So for a medical site shift, in-distribution rank does not reliably predict real-data rank.
- **Calibration under shift.**
  - Temperature scaling recovers only 0.01–0.05 ECE after CBIS → CMMD/DMID/MIAS transfer. The worst
    cells stay at ECE ≥ 0.30 (Gabbualoy 2026).
  - de Vries: thresholds do not transfer across software versions.
  - Consistent with Ovadia (held) in `../synthesis.md`.

## Q4. Mitigations with evidence

| Mitigation | Evidence | Verdict for this project |
|---|---|---|
| Strong, domain-informed augmentation | BigAug: unseen-domain Dice drop 11% vs 39% with conventional augmentation and 25% with CycleGAN DA. Tellez: stain augmentation "should always be used" | **Best-supported, target-free lever.** Matches round-2 Phase 1 (DR / physics augmentation) |
| DG algorithms (IRM, CORAL, DANN-type) | Not better than ERM on DomainBed (Gulrajani) or on clinical imaging (Zhang H 2021). WILDS: CORAL and IRM below ERM on Camelyon | Low prior. Treat as an ERM-plus-augmentation baseline, not a win |
| Normalization / harmonization | Tellez: classical normalizations did not beat grayscale; network-based normalization plus augmentation was best. Hajishafiezahramini: per-image normalization leaves dataset identity recoverable | Necessary preprocessing, not a fix. Test whether dataset identity survives it |
| Multi-site / multi-dataset training | Helps when sites are balanced (Zech, balanced-prevalence case: P = 0.88 on IU). Hurts when sources carry different label rates (Compton; Hajishafiezahramini) | Only with matched prevalence and same-source negatives |
| Test-time adaptation | Karani 2021: per-image normalization-net TTA gains on multi-centre MRI. Tent and BN adaptation are held (`../`) | Plausible; already in plan Phase 1c/4. Needs a calibration step after it |
| Local recalibration / thresholds | de Vries: local threshold cut recall from 48.3% to 13.0%. Gabbualoy: temperature scaling alone is insufficient | Needed for any operating-point claim; requires labelled real data from a disjoint split |
| Reporting standards | CLAIM 2024, TRIPOD+AI (existence and scope only; items not verified here). Park & Han: external data from a well-defined cohort. Varoquaux & Cheplygina: best-practice list | Use the Varoquaux & Cheplygina list as the operational checklist (see `source_of_truth.md`) |

## Disclosed contradictions

- **Does ID performance predict OOD performance?** Miller 2021: yes, linearly, for most shifts.
  D'Amour 2022 and Hsu 2022: equal ID scores, different OOD behaviour. *Moderator:* the type of shift.
  Miller's own exception is a medical hospital shift (Camelyon17), which is the closest to this project.
  So ID ranking may be informative for general vision but is unreliable here. Report several seeds.
- **Is test-set reuse the cause of optimistic results?** Recht: not on ImageNet. Varoquaux & Cheplygina:
  in medical challenges, evaluation noise exceeds the winner gap. *Moderator:* test-set size. ImageNet's
  test sets are large. Medical test sets are often in the hundreds or fewer, where noise and selection
  dominate. Round-2 real test sets are in the second regime.
- **More data vs spurious data.** The usual advice is multi-site training (Park & Han; Varoquaux &
  Cheplygina: "multi-institutional data"). Compton and Hajishafiezahramini show that adding sources
  lowers performance when label rates differ by source. *Moderator:* whether label prevalence is
  balanced within each source. Zech's balanced-prevalence pooling did not hurt.
- **Does external validation catch shortcuts?** Usually yes: the drop exposes them (Zech; Wang 2020).
  DeGrave: not always, because some shortcuts (patient sex, projection) also hold in the new hospital.
  *Moderator:* whether the confound's link to the label is shared by the external set.
- **DG methods vs augmentation.** DomainBed, Zhang H and WILDS find no DG gain over ERM. BigAug and
  Tellez find large gains from augmentation. These agree once augmentation is counted as part of ERM:
  the gains come from the data distribution, not the algorithm.

## What this means for the round-2 plan (pre-emptive flags)

These are checks against `../../plan.md`. They are not new experiments.

1. **T-CDD presence AUROC (normals and masses both from CDD-CESM): right in principle.** It follows
   DeGrave and Hajishafiezahramini, and the plan already forbids borrowing normals from another dataset.
   Residual risk: *within* CDD-CESM, normals and mass images may differ in vendor (GE vs Hologic,
   inferred), acquisition site or image size. Before scoring:
   - tabulate vendor, image size and laterality-marker presence by class;
   - if they are imbalanced, report presence AUROC within each vendor stratum (a Badgeley-style balanced
     test), and run a frozen-feature vendor probe.
2. **T-CMMD "mass vs calcification-only breasts" is a label-definition contrast, not presence vs
   absence.** Calcification-only breasts carry another finding. It is presence AUROC conditional on a
   finding being present. Report it that way.
3. **Phase 3a hybrid insertion has a built-in shortcut risk.** If most real-background crops are
   lesion-*present* (inserted) and most lesion-absent crops are M-SYNTH, then "real-looking background"
   predicts the label. This is the Compton / Hajishafiezahramini failure.
   - Each real background should appear both with and without an inserted lesion, matched within the
     batch, so the domain carries no label information.
   - The planned realism audit (hybrid vs real-mass crops) does not test this. Add a probe that predicts
     M-SYNTH vs real background from the trained model's features, together with the label balance per
     domain.
4. **Test size.** T-CBIS CC is 170 images / 162 patients. By Varoquaux 2018, AUROC-type CIs at this
   size are wide (roughly ±0.07–0.10 for accuracy-like metrics at n ≈ 100–200). Pixel metrics pool
   many pixels but only about 160 independent patients. Keep the patient-level bootstrap and treat
   differences under about 0.05 as unresolved unless the paired CI excludes 0. Real-data calibration
   claims (ECE, slope) need more events than discrimination (Riley; Van Calster), so pool T-CBIS and
   T-CDD positives for calibration where the label definition allows, and state n.
5. **Underspecification.** The plan already runs 2 extra seeds of the winning Phase-1 variant. D'Amour
   and Miller's Camelyon exception say this should apply to **every arm compared on real data**, at least
   A2 and the winner. Report the seed range on T-CBIS PxAP and real calibration, not just the mean.
   M-SYNTH ties between arms (the in-silico guard) do not predict real-data order.
6. **Model selection.** The train_val (40 phantoms) selection is correct and is the non-oracle choice
   (Gulrajani). The Phase-3 "held-out hybrid val" uses real backgrounds. That is target-like selection,
   in the WILDS sense: legitimate only because its patients are disjoint from T-*. Disclose it as such.
   Never select on any T-* set.
7. **Calibration on real data.** Gabbualoy and de Vries agree that post-hoc rescaling from the source
   does not give calibrated real outputs. Real-data calibration from an M-SYNTH-calibrated map is
   expected to fail and must be measured (already Protocol §5 in `../source_of_truth.md`).
8. **Reporting.** Follow the Varoquaux & Cheplygina checklist (verified here). CLAIM 2024 and TRIPOD+AI
   are the field standards, but their individual items were not verified in this survey. Read them before
   citing any specific item.

## Gap map

| Searched for | Found? | Matters? |
|---|---|---|
| Mammography external-validation drop on public datasets (DDSM/CBIS → INbreast/CMMD/MIAS) | Yes: Wang 2020 (abstract only), Gabbualoy 2026 (held), Hajishafiezahramini 2026 (preprint) | Gives the scale for interpreting the round-2 real numbers |
| Peer-reviewed mammography paper showing a *shortcut* (marker, vendor, dataset identity) driving a lesion/cancer model | Only the preprint Hajishafiezahramini 2026 (dataset identity). No peer-reviewed mammography marker or token study found (PubMed returned 0; OpenAlex returned reviews and a Mirai phenotype preprint) | **Yes.** Mammography shortcut evidence is CXR-borrowed or preprint. A vendor/dataset probe in round 2 would be new evidence |
| Calibration of mammography AI under vendor/site shift, peer-reviewed | Partly: de Vries (thresholds, recall), Gabbualoy (ECE, MDPI). No pixel-level calibration under shift | Yes. Unchanged from `../synthesis.md` gap 2 |
| Underspecification studies in mammography (seed variation on external data) | Only Hsu 2022 invokes the term; no seed-variation experiment found | Moderate. Round 2 can report it directly |
| Lesion-*localization* (not image classification) external-validation drop in mammography | Not in this search; Garrucho 2022 (held) covers detection DG | Moderate |
| Sample-size guidance for external validation of *imaging* AI (as opposed to clinical prediction models) | Only general guidance (Riley 2021; Varoquaux & Cheplygina) | Low. The general guidance transfers |
| Full text of CLAIM 2024 and TRIPOD+AI | Not fetched (HTML / 403) | Low. Read before citing specific items |

## Coverage-gap pass (Step 5)

- **Cherry-picking risk.** The survey leans towards failure papers. Counterweights included on purpose:
  - Miller 2021 (ID predicts OOD);
  - Recht 2019 (reuse is not the cause);
  - Salim 2020 and Schaffter 2020 (good external AUCs in large screening cohorts);
  - Zech's balanced-pooling result.
  The large-cohort mammography numbers (AUC 0.85–0.96 externally) show the drop is not always to chance.
  Near-chance drops come from small public datasets, which is this project's setting.
- **Under-searched angles:**
  - Federated or multi-site mammography training: not searched in depth.
  - Temporal drift: out of scope.
  - DBT: out of scope.
  - Foundation-model robustness: covered by held papers (Nguyen 2026 `cd068bdaf98f`; round-1 lits).
- **What this pass changed:**
  - Added the Miller counterpoint and Recht.
  - Added flag 2 (the T-CMMD label definition).
  - Downgraded Compton to grade C (venue not confirmed).

## Search record (reproducibility)

- **Library (`sypy find`):** external validation; shortcut; overfitting; generalization;
  underspecification; domain generalization; CLAIM; TRIPOD; dataset shift; confounding; spurious;
  harmonization; test set; leakage; calibration; mammography; robustness; vendor; screening; radiology;
  reporting; challenge; chest; bias; augmentation; multi-center; normalization; systematic review;
  benchmark; invariant; out-of-distribution. Relevant hits were already-held mammography generalization
  papers:
  - `72581fefb7cd` de Vries 2023;
  - `1669e4404b05` Gabbualoy 2026;
  - `4e7b28dfda24` Garrucho 2022;
  - `cd068bdaf98f` Nguyen 2026;
  - `d13d13cbca44` MammoDG;
  - `ec628751345d` DoSReMC;
  - `4b437c60e599` meta-repository;
  - plus calibration and label-shift papers.
  No hits for shortcut, underspecification, leakage, CLAIM, TRIPOD.
- **Internet (paper-search MCP only):**
  - `search_papers` (semantic, pubmed, arxiv): "external validation deep learning mammography
    generalization". Semantic Scholar returned 0; arXiv returned off-topic results.
  - `search_pubmed`: external-validation systematic review (radiology); independent external validation
    of mammography AI (errored: XML parse, then succeeded on retry with a different phrasing); variable
    generalization pneumonia; inconsistent performance mammogram (the parse error recurred, so title
    queries were used); DREAM challenge; Freeman BMJ; Anderson JACR; "mammography deep learning spurious
    correlation shortcut" (0 results).
  - `search_europepmc`: two mammography external-validation queries. Results were sorted by recency and
    were mostly 2026 MDPI papers; not used.
  - `search_openalex` (most productive): shortcut learning; DeGrave; Compton; hidden stratification;
    underspecification; Badgeley; Roberts; shortcut learning mammography confounders; cross-dataset
    CBIS-DDSM INbreast CMMD; Yagis; Varoquaux cross-validation failure; Kapoor; Maier-Hein; CLAIM 2024;
    TRIPOD+AI; Park & Han; Van Calster; Riley; DomainBed; BigAug; Zhang H clinical DG; Kim KJR design
    characteristics; Salim; calibration under shift in medical imaging (off-target); Tellez; Karani;
    Recht; WILDS; Accuracy on the line; mammography vendor threshold shift.
  - `search_arxiv` with a `ti:` prefix returned 0 for every query. Plain-text arXiv search was off-topic,
    except the Gichoya preprint and the BigAug title query (no match).
- **Inclusion:** a large external-validation study or systematic review in imaging AI (mammography
  first); a controlled demonstration of a shortcut or evaluation artefact; a canonical top-venue method
  or benchmark for DG, TTA or underspecification; a reporting or validation standard.
- **Exclusion:**
  - MDPI/Frontiers application papers, unless already held;
  - narrative reviews;
  - single-centre "high accuracy" papers;
  - topics already in `../`.
- **Fetch:**
  - `download_arxiv` and `download_semantic` only.
  - Publisher and PMC links gave HTTP 403 for: JAMA Netw Open (Hsu, Schaffter), JAMA Oncol (Salim), BMJ
    (Freeman, TRIPOD+AI), Lancet Digit Health (Gichoya; preprint used), Radiol AI (Yu, CLAIM 2024
    returned HTML), Radiology (Park & Han), Wiley (Riley) and PMC (BigAug).
  - JACR (Wang 2020, Anderson, Banerjee) returned HTML or empty files. KJR (Kim) reset the connection
    3 times.
  - `download_with_fallback` was not used (it can fall through to Unpaywall or Sci-Hub). No e-mail was
    sent to any service.
- **Existence:** all 37 kept papers were resolved deterministically by DOI against Crossref and
  OpenAlex, or by arXiv id against the arXiv API plus an OpenAlex title search. The title-similarity gate
  was ≥0.70; every match was 0.88–1.00. There were no DOI mismatches. The OpenAlex search returned
  HTTP 400 for Recht, which resolved on arXiv.
