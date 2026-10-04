"""CMMD 50/50 patient split into the adaptation pool P-CMMD and the test set T-CMMD.

Purpose: round-2 plan (Fixed decisions, "Splits" and "Real unlabelled adaptation
pools"): CMMD is split 50/50 by patient, stratified by finding type, seed 0, and the
manifests are written before any model is run. P-CMMD is an unlabelled pool (BN
statistics, EM priors, harmonizer settings, insertion backgrounds); T-CMMD is a
real test set, never fitted on.
Expectation: every patient has a single finding type in the clinical sheet (mass,
calcification or both), so stratifying on it is well defined; the two halves differ
by at most one patient per stratum.
Created: 2026-10-04 (round 2, data task 1c).

Split unit: patient (ID1). Stratum: the patient's abnormality type in the clinical
sheet; the script stops if a patient has more than one type.

P-CMMD (p_cmmd.csv): every image of every pool patient (both breasts, also the
contralateral breast that is not in the sheet). Labels are deliberately left out of
this file: the pool is unlabelled by design.

T-CMMD (t_cmmd.csv): presence only, per the plan. Images of test-patient breasts
with abnormality 'mass' (mass_present=1) versus breasts with 'calcification' only
(mass_present=0; "mass-absent", not normal). 'both' breasts are excluded, as in
round 1, and so are contralateral breasts (not in the sheet: status unknown). The
benign/malignant classification is kept as a column for secondary analyses only.

Reads  <cmmd>/metadata/CMMD_clinicaldata_revision.xlsx, <cmmd>/dicom/... (headers only)
Writes <project>/manifests/cmmd/split_patients.csv   patient -> split, stratum
       <project>/manifests/cmmd/p_cmmd.csv, t_cmmd.csv (+ t_cmmd_cc.csv, CC views only)
       a .meta.toml sidecar next to each
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmmd_mass import header_rows  # noqa: E402
from common.config import PROJECT, dataset_dir  # noqa: E402


def write_meta(path, purpose, expectation, extra=None):
    lines = [f'purpose     = "{purpose}"', f'expectation = "{expectation}"',
             f"created     = {date.today().isoformat()}", 'produced_by = "scripts/prep/cmmd_split.py"']
    for k, v in (extra or {}).items():
        lines.append(f"{k} = {v!r}" if not isinstance(v, str) else f'{k} = "{v}"')
    Path(str(path) + ".meta.toml").write_text("\n".join(lines) + "\n")


def split_patients(sheet, seed):
    types = sheet.groupby("ID1").abnormality.agg(lambda x: sorted(set(x)))
    mixed = types[types.map(len) > 1]
    if len(mixed):
        sys.exit(f"{len(mixed)} patients have more than one abnormality type: {list(mixed.index[:5])}")
    pat = types.map(lambda t: t[0]).rename("stratum").reset_index().rename(columns={"ID1": "patient_id"})
    pat = pat.sort_values("patient_id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    split = pd.Series("", index=pat.index)
    for _, idx in pat.groupby("stratum").groups.items():
        idx = np.array(sorted(idx))
        perm = rng.permutation(idx)
        half = len(perm) // 2
        split[perm[:half]] = "P"
        split[perm[half:]] = "T"   # odd stratum: the extra patient goes to T
    return pat.assign(split=split.values)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=None, help="CMMD root (default: config)")
    ap.add_argument("--out", type=Path, default=PROJECT / "manifests" / "cmmd")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = a.root or dataset_dir("cmmd")
    a.out.mkdir(parents=True, exist_ok=True)

    sheet = pd.read_excel(root / "metadata" / "CMMD_clinicaldata_revision.xlsx")
    pat = split_patients(sheet, a.seed)
    pat.to_csv(a.out / "split_patients.csv", index=False)
    tab = pd.crosstab(pat.stratum, pat.split)
    print("patients by stratum x split:\n", tab.to_string())
    write_meta(a.out / "split_patients.csv", "CMMD patient -> P (adaptation pool) / T (test) split, 50/50 stratified by abnormality type",
               "halves differ by at most one patient per stratum", {"seed": a.seed})

    hdr = header_rows(root)
    unknown = set(hdr.patient_id) - set(pat.patient_id)
    if unknown:
        print(f"  {len(unknown)} patients with images but not in the clinical sheet: left out of both files")
    hdr = hdr.merge(pat[["patient_id", "split"]], on="patient_id", how="inner")

    pool = hdr[hdr.split == "P"].drop(columns="split")
    pool.to_csv(a.out / "p_cmmd.csv", index=False)
    write_meta(a.out / "p_cmmd.csv", "P-CMMD unlabelled adaptation pool: all images of the pool-half patients, no labels",
               "patient-disjoint from t_cmmd.csv", {"seed": a.seed, "n_images": len(pool),
                                                    "n_patients": int(pool.patient_id.nunique())})

    br = sheet.rename(columns={"ID1": "patient_id", "LeftRight": "laterality"})
    br = br[br.abnormality.isin(["mass", "calcification"])]
    br = br.assign(mass_present=(br.abnormality == "mass").astype(int))
    test = hdr[hdr.split == "T"].drop(columns="split").merge(
        br[["patient_id", "laterality", "abnormality", "mass_present", "classification", "subtype", "Age"]],
        on=["patient_id", "laterality"], how="inner")
    test.to_csv(a.out / "t_cmmd.csv", index=False)
    test[test.view == "CC"].to_csv(a.out / "t_cmmd_cc.csv", index=False)
    for f, d in [("t_cmmd.csv", test), ("t_cmmd_cc.csv", test[test.view == "CC"])]:
        write_meta(a.out / f, "T-CMMD presence test: mass breasts (1) vs calcification-only breasts (0), test-half patients"
                   + (", CC views" if "cc" in f else ""),
                   "never fitted on; 'both' and contralateral breasts excluded",
                   {"seed": a.seed, "n_images": len(d), "n_patients": int(d.patient_id.nunique()),
                    "n_mass_images": int(d.mass_present.sum())})

    assert not set(pool.patient_id) & set(test.patient_id)
    print(f"P-CMMD: {len(pool)} images, {pool.patient_id.nunique()} patients")
    for name, d in [("T-CMMD", test), ("T-CMMD CC", test[test.view == "CC"])]:
        b = d.groupby(["patient_id", "laterality"]).mass_present.first()
        print(f"{name}: {len(d)} images ({d.mass_present.sum()} mass / {(1 - d.mass_present).sum()} calc-only), "
              f"{d.patient_id.nunique()} patients, {len(b)} breasts ({b.sum()} mass / {(1 - b).sum()} calc-only)")
    n_test_breasts = len(br[br.patient_id.isin(pat.patient_id[pat.split == "T"])])
    print(f"  test-half sheet breasts (mass or calc-only) {n_test_breasts}, with images "
          f"{test.groupby(['patient_id', 'laterality']).ngroups}")


if __name__ == "__main__":
    main()
