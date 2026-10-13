# purpose:     DMID (Oza et al. 2024, figshare 24522883, CC BY 4.0; Samved Hospital, Ahmedabad) as a further external
#              set: grey PNGs from the secondary-capture DICOMs, one binary mask per mass, and records in the
#              prep_cbm.py format (lesion images + normal breasts)
# expectation: none (data prep); about 349 masses on 269 images and 200 normal images
# created:     2026-10-13
"""DICOMs are 8-bit RGB secondary captures (grey in all channels, checked) with no pixel spacing; the scanner is a
Siemens MAMMOMAT 3000 Nova (screen-film / CR unit, per the paper). Spacing 0.05 mm is assumed: both image sizes in the
set, ~4750 x 6000 and ~3520 x 4784, are a 24 x 30 cm and an 18 x 24 cm cassette at 50 um. No patient IDs: pseudo-
patients = blocks of 4 consecutive image numbers (the files run MLO-L, MLO-R, CC-L, CC-R), used only for bootstrap
grouping.

Lesions: metadata rows with a mass code (CIRC / SPIC / MISC, alone or + CALC / ARCH); centre (x, y, top-left origin)
matched to the ROI-mask component that contains it or lies within its listed radius (the mask also holds
calcifications); a component claimed by two listed masses (merged regions) is kept once; images
without an ROI mask file get the listed circles (centre, radius) as masks ("mask_source": "circle"). Margin from
the code (CIRC -> circumscribed, SPIC -> spiculated, MISC 'other, ill-defined' -> ill-defined); shape from the report
words (irregular / oval / round / lobulated) only when the image has one mass, else N/A. Pathology B / M; N (not
defined) -> 'UNKNOWN', and such images are marked multiplicity 'Unknown' so the clean single-mass set leaves them out.

Run:  cd research && uv run --project .. --with pydicom --with pylibjpeg --with pylibjpeg-libjpeg --with tifffile \\
        --with imagecodecs --with openpyxl --with pandas --with scipy python scripts/cbm/prep_dmid.py
Out:  /data/1TB/breasts/dmid/{png,masks}/, /data/1TB/breasts/dmid/derived_records.json (not in git)
"""

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
import tifffile
from scipy import ndimage

DMID = Path("/data/1TB/breasts/dmid")
RAW = DMID / "raw"
SPACING = 0.05
MARGIN = {"CIRC": "CIRCUMSCRIBED", "SPIC": "SPICULATED", "MISC": "ILL_DEFINED"}
SHAPE = {"irregular": "IRREGULAR", "oval": "OVAL", "round": "ROUND", "lobulated": "LOBULATED"}
PATH = {"B": "BENIGN", "M": "MALIGNANT", "N": "UNKNOWN"}


def meta():
    x = pd.read_excel(RAW / "Metadata.xlsx", header=None)
    d = x[x[0].astype(str).str.strip().str.match(r"^IMG")].copy()
    d.columns = ["img", "view", "tissue", "abn", "cls", "x", "y", "r"]
    for c in ("img", "view", "abn", "cls"):
        d[c] = d[c].astype(str).str.strip().str.replace(" ", "")
    for c in ("x", "y", "r"):
        d[c] = pd.to_numeric(d[c], errors="coerce")      # a few radii are '-'
    return d


def report_shape(img):
    t = (RAW / "rep" / "Reports" / f"{img.capitalize()}.txt")
    words = re.findall(r"irregular|oval|round|lobulated", t.read_text(errors="ignore").lower()) if t.exists() else []
    return SHAPE[words[0]] if words else "N/A"


def main():
    (DMID / "png").mkdir(exist_ok=True)
    (DMID / "masks").mkdir(exist_ok=True)
    D = meta()
    recs, notgrey, circles = [], 0, 0
    for img, g in D.groupby("img", sort=True):
        num = int(img[3:])
        a = pydicom.dcmread(RAW / "DICOM Images" / f"{img}.dcm").pixel_array
        if a.ndim == 3:
            notgrey += int(np.abs(a[..., 0].astype(int) - a[..., 1]).max() > 2)
            a = a[..., 0]
        cv2.imwrite(str(DMID / "png" / f"{img}.png"), a)
        view = g.view.iloc[0]
        masses = g[g.abn.str.contains("CIRC|SPIC|MISC")]
        les, dropped = [], 0
        if len(masses):
            mf = RAW / "ROI_Masks" / "ROI Masks" / f"{img}.tif"
            if mf.exists():
                m = tifffile.imread(mf)
                m = (m[..., 0] if m.ndim == 3 else m) > 0
            else:                                  # no ROI mask file: the listed circles (centre, radius) instead
                m = np.zeros(a.shape, np.uint8)
                for row in masses.dropna(subset=["x", "y", "r"]).itertuples():
                    cv2.circle(m, (int(row.x), int(row.y)), int(row.r), 1, -1)
                m = m > 0
                circles += 1
            lab, k = ndimage.label(m)
            comp = [np.argwhere(lab == c + 1)[::25, ::-1] for c in range(k)]    # (x, y) pixels, subsampled
            used = set()
            for j, row in enumerate(masses.dropna(subset=["x", "y"]).itertuples()):
                # the component containing the listed centre, else the nearest within the listed radius (min 50 px)
                dist = np.array([np.hypot(*(P - [row.x, row.y]).T).min() for P in comp]) if k else np.array([np.inf])
                c = int(np.argmin(dist))
                if dist[c] > max(np.nan_to_num(row.r, nan=0.0), 50.0) or c in used:
                    print("unmatched" if c not in used else "shared component", img, row.abn, row.x, row.y, float(dist[c]))
                    dropped += 1
                    continue
                used.add(c)
                f = DMID / "masks" / f"{img}_{j}.png"
                cv2.imwrite(str(f), ((lab == c + 1) * 255).astype(np.uint8))
                code = next(t for t in ("SPIC", "CIRC", "MISC") if t in row.abn)
                les.append({"mask": str(f), "shape": report_shape(img) if len(masses) == 1 else "N/A",
                            "margins": MARGIN[code], "pathology": PATH.get(row.cls, "UNKNOWN"), "subtlety": -1,
                            "density": -1, "dmid_code": row.abn, "mask_source": "roi" if mf.exists() else "circle"})
        mult = ("Normal" if (g.abn == "NORM").all() and not les else
                "Unknown" if any(L["pathology"] == "UNKNOWN" for L in les) or (len(masses) and not les) else
                "Single" if len(les) == 1 and not dropped else "Multiple" if les else "Other")   # 'Other' = calcification-only etc.
        recs.append({"image": f"png/{img}.png", "root": "dmid", "patient_id": f"B{(num - 1) // 4:03d}",
                     "view": "MLO" if view.startswith("MLO") else "CC", "laterality": view[-2],
                     "spacing_mm": SPACING, "split": "dmid", "multiplicity": mult, "lesions": les})
    json.dump(recs, open(DMID / "derived_records.json", "w"))
    C = pd.Series([r["multiplicity"] for r in recs]).value_counts().to_dict()
    print("images", len(recs), C, "masses", sum(len(r["lesions"]) for r in recs), "non-grey RGB", notgrey, "images with circle masks", circles)


if __name__ == "__main__":
    main()
