"""Image-level manifest of CMMD mass cases (external real test set).

Purpose: CMMD images of breasts whose abnormality is a mass, labelled benign or
malignant, for the round-1 sim-to-real check (image-level AUROC; test-only).

The clinical sheet has one row per breast with an abnormality (ID1, LeftRight,
abnormality in {mass, calcification, both}, classification). Only 'mass' is kept
(mass-only scope); 'both' is excluded and counted. View and laterality come from the
DICOM headers: ViewPosition is empty in CMMD, so the view is read from
ViewCodeSequence (cranio-caudal / medio-lateral oblique) and laterality from
ImageLaterality. Images of the contralateral breast (not in the sheet) are not used.

Reads  <cmmd>/metadata/CMMD_clinicaldata_revision.xlsx, <cmmd>/dicom/<ID>/<series>/*.dcm
Writes <project>/manifests/cmmd/mass.csv   (+ mass_cc.csv, CC views only)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402

VIEWS = {"cranio-caudal": "CC", "medio-lateral oblique": "MLO"}


def header_rows(root):
    rows = []
    for f in sorted((root / "dicom").glob("*/*/*.dcm")):
        h = pydicom.dcmread(f, stop_before_pixels=True)
        seq = h.get("ViewCodeSequence")
        meaning = seq[0].get("CodeMeaning") if seq else None
        spacing = h.get("ImagerPixelSpacing")
        rows.append({"image": str(f.relative_to(root)), "patient_id": h.PatientID,
                     "laterality": h.get("ImageLaterality"), "view": VIEWS.get(meaning, meaning),
                     "rows": int(h.Rows), "cols": int(h.Columns), "bits_stored": int(h.BitsStored),
                     "pixel_spacing_mm": float(spacing[0]) if spacing else None})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=None, help="CMMD root (default: config)")
    ap.add_argument("--out", type=Path, default=PROJECT / "manifests" / "cmmd")
    a = ap.parse_args()
    root = a.root or dataset_dir("cmmd")
    a.out.mkdir(parents=True, exist_ok=True)

    sheet = pd.read_excel(root / "metadata" / "CMMD_clinicaldata_revision.xlsx")
    print("abnormality:", sheet.abnormality.value_counts().to_dict())
    mass = sheet[sheet.abnormality == "mass"].rename(columns={"ID1": "patient_id", "LeftRight": "laterality"})
    mass = mass.assign(malignant=(mass.classification == "Malignant").astype(int))

    hdr = header_rows(root)
    if hdr.view.isna().any() or hdr.laterality.isna().any():
        print(f"warning: {hdr.view.isna().sum()} images without view, {hdr.laterality.isna().sum()} without laterality")
    df = hdr.merge(mass[["patient_id", "laterality", "Age", "classification", "subtype", "malignant"]],
                   on=["patient_id", "laterality"], how="inner")
    df.to_csv(a.out / "mass.csv", index=False)
    df[df.view == "CC"].to_csv(a.out / "mass_cc.csv", index=False)
    per_breast = df.groupby(["patient_id", "laterality"]).size()
    print(f"mass breasts in sheet {len(mass)}, matched {len(per_breast)}; images {len(df)} "
          f"({(df.view == 'CC').sum()} CC); malignant images {df.malignant.mean():.1%}; "
          f"images per breast {per_breast.value_counts().to_dict()}; "
          f"bits {df.bits_stored.value_counts().to_dict()}, spacing {df.pixel_spacing_mm.round(4).value_counts().to_dict()}")
    unmatched = mass.merge(hdr, on=["patient_id", "laterality"], how="left", indicator=True)
    n_un = (unmatched._merge == "left_only").sum()
    if n_un:
        print(f"  {n_un} sheet rows with no matching image")


if __name__ == "__main__":
    main()
