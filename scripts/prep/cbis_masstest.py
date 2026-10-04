"""Image-level manifest for the CBIS-DDSM Mass-Test real test set.

Purpose: one row per full mammogram with its benign/malignant label and ROI masks,
for the round-1 sim-to-real check (image-level AUROC; real data is test-only).

Label: an image is malignant if any of its masses is MALIGNANT; BENIGN and
BENIGN_WITHOUT_CALLBACK both count as benign (plan.md decision).

Masks: in each ROI series the cropped image and the binary mask come in either
file order (00000001/00000002 swap between series), so the mask is identified by
content: binary values and the same shape as the full mammogram. A series with no
such file is reported.

Reads  <cbis>/metadata/mass_case_description_test_set.csv, <cbis>/dicom/... (scripts/tcia/download.py)
Writes <project>/manifests/cbis_ddsm/mass_test.csv   (+ mass_test_cc.csv, CC views only)
       <project>/manifests/cbis_ddsm/mass_test_lesions.csv   one row per mass
"""

import argparse
import sys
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
    a = ap.parse_args()
    root = a.root or dataset_dir("cbis_ddsm")
    a.out.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(root / "metadata" / "mass_case_description_test_set.csv")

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
    les.to_csv(a.out / "mass_test_lesions.csv", index=False)
    img = (les.groupby("image")
              .agg(patient_id=("patient_id", "first"), laterality=("laterality", "first"),
                   view=("view", "first"), malignant=("malignant", "max"), n_masses=("mask", "size"),
                   masks=("mask", lambda m: ";".join(x for x in m if x)),
                   breast_density=("breast_density", "first"), subtlety_min=("subtlety", "min"),
                   rows=("rows", "first"), cols=("cols", "first"))
              .reset_index())
    img.to_csv(a.out / "mass_test.csv", index=False)
    img[img.view == "CC"].to_csv(a.out / "mass_test_cc.csv", index=False)
    print(f"{len(les)} masses on {len(img)} images ({(img.view == 'CC').sum()} CC) from "
          f"{img.patient_id.nunique()} patients; malignant images {img.malignant.sum()} "
          f"({img.malignant.mean():.1%}); masks found {les['mask'].astype(bool).sum()}/{len(les)}")
    for p in problems:
        print("  PROBLEM", p)


if __name__ == "__main__":
    main()
