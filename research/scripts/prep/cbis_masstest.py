"""Image-level manifest for the CBIS-DDSM Mass-Test real test set (or, with --split train, the Mass-Train pool).

Purpose: one row per full mammogram with its benign/malignant label and ROI masks,
for the round-1 sim-to-real check (image-level AUROC; real data is test-only).

Label: an image is malignant if any of its masses is MALIGNANT; BENIGN and
BENIGN_WITHOUT_CALLBACK both count as benign (plan.md decision).

Masks: in each ROI series the cropped image and the binary mask come in either
file order (00000001/00000002 swap between series), so the mask is identified by
content: binary values and the same shape as the full mammogram. A series with no
such file is reported.

--split train (added 2026-10-04, round 2, data task 1a): the same manifest for
CBIS-DDSM Mass-Train, which round 2 uses as the unlabelled adaptation pool P-CBIS
(its masks may be read only to keep insertion backgrounds away from real lesions;
pathology columns are carried over unchanged but pool consumers must not read them).
Mass-Train patients are checked against Mass-Test by patient number (P_xxxxx);
any overlapping patient is dropped from the train manifest and reported. The
default (--split test) output is unchanged.

Reads  <cbis>/metadata/mass_case_description_{test,train}_set.csv, <cbis>/dicom/... (scripts/tcia/download.py)
Writes <project>/manifests/cbis_ddsm/mass_{test,train}.csv   (+ mass_{split}_cc.csv, CC views only)
       <project>/manifests/cbis_ddsm/mass_{test,train}_lesions.csv   one row per mass
       (train only) mass_train*.csv.meta.toml sidecars
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402


def series_files(root, csv_path):
    """Local DICOM files of the series a CSV path points to (matched on SeriesInstanceUID)."""
    parts = csv_path.strip().split("/")
    d = root / "dicom" / parts[0] / parts[2]
    return sorted(d.glob("*.dcm"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=None, help="CBIS-DDSM root (default: config)")
    ap.add_argument("--out", type=Path, default=PROJECT / "manifests" / "cbis_ddsm")
    ap.add_argument("--split", choices=["test", "train"], default="test",
                    help="official CBIS split: test = Mass-Test (default), train = Mass-Train pool")
    a = ap.parse_args()
    root = a.root or dataset_dir("cbis_ddsm")
    a.out.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(root / "metadata" / f"mass_case_description_{a.split}_set.csv")
    dropped = []
    if a.split == "train":
        test_pat = set(pd.read_csv(root / "metadata" / "mass_case_description_test_set.csv").patient_id)
        overlap = sorted(set(cases.patient_id) & test_pat)
        dropped = overlap
        cases = cases[~cases.patient_id.isin(overlap)]
        print(f"Mass-Train patients also in Mass-Test: {len(overlap)}{' -> dropped: ' + ', '.join(overlap) if overlap else ''}")

    lesions, problems = [], []
    for _, c in cases.iterrows():
        full = series_files(root, c["image file path"])
        if len(full) != 1:
            problems.append(f"{c['image file path'][:40]}: {len(full)} full-image files")
            continue
        fh = pydicom.dcmread(full[0], stop_before_pixels=True)
        shape = (int(fh.Rows), int(fh.Columns))
        mask = None
        for f in series_files(root, c["ROI mask file path"]):
            h = pydicom.dcmread(f, stop_before_pixels=True)
            if (int(h.Rows), int(h.Columns)) == shape:
                px = pydicom.dcmread(f).pixel_array
                if len(np.unique(px)) <= 2:
                    mask = f
        if mask is None:
            problems.append(f"{c['patient_id']} {c['left or right breast']} {c['image view']} "
                            f"abn {c['abnormality id']}: no binary full-size mask in ROI series")
        lesions.append({"image": str(full[0].relative_to(root)), "mask": str(mask.relative_to(root)) if mask else "",
                        "patient_id": c["patient_id"], "laterality": c["left or right breast"],
                        "view": c["image view"], "abnormality_id": c["abnormality id"],
                        "pathology": c["pathology"], "malignant": int(c["pathology"] == "MALIGNANT"),
                        "breast_density": c["breast_density"], "assessment": c["assessment"],
                        "subtlety": c["subtlety"], "mass_shape": c["mass shape"], "mass_margins": c["mass margins"],
                        "rows": shape[0], "cols": shape[1]})
    les = pd.DataFrame(lesions)
    les.to_csv(a.out / f"mass_{a.split}_lesions.csv", index=False)
    img = (les.groupby("image")
              .agg(patient_id=("patient_id", "first"), laterality=("laterality", "first"),
                   view=("view", "first"), malignant=("malignant", "max"), n_masses=("mask", "size"),
                   masks=("mask", lambda m: ";".join(x for x in m if x)),
                   breast_density=("breast_density", "first"), subtlety_min=("subtlety", "min"),
                   rows=("rows", "first"), cols=("cols", "first"))
              .reset_index())
    img.to_csv(a.out / f"mass_{a.split}.csv", index=False)
    img[img.view == "CC"].to_csv(a.out / f"mass_{a.split}_cc.csv", index=False)
    print(f"{len(les)} masses on {len(img)} images ({(img.view == 'CC').sum()} CC) from "
          f"{img.patient_id.nunique()} patients; malignant images {img.malignant.sum()} "
          f"({img.malignant.mean():.1%}); masks found {les['mask'].astype(bool).sum()}/{len(les)}")
    for p in problems:
        print("  PROBLEM", p)
    if a.split == "train":
        for name, d in [("mass_train.csv", img), ("mass_train_cc.csv", img[img.view == "CC"]),
                        ("mass_train_lesions.csv", les)]:
            meta = [f'purpose     = "P-CBIS unlabelled adaptation pool (CBIS-DDSM Mass-Train), {name.split(".")[0]}"',
                    'expectation = "patient-disjoint from Mass-Test; masks only to exclude real lesions from '
                    'insertion backgrounds; pathology columns not read by pool consumers"',
                    f"created     = {date.today().isoformat()}",
                    'produced_by = "scripts/prep/cbis_masstest.py --split train"',
                    f"n_rows = {len(d)}", f"n_patients = {d.patient_id.nunique()}",
                    f"n_problems = {len(problems)}", f"dropped_test_overlap = {dropped!r}".replace("'", '"')]
            (a.out / f"{name}.meta.toml").write_text("\n".join(meta) + "\n")


if __name__ == "__main__":
    main()
