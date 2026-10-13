# purpose:     VinDr-Mammo (Nguyen et al. 2023, PhysioNet 1.0.0; Hospital 108 + Hanoi Medical University, Vietnam) as a
#              further external set: records in the prep_cbm.py format, every image with a mass box + a sample of
#              BI-RADS 1 normal exams; one mask per mass box (the ellipse inscribed in the box)
# expectation: none (data prep); 1,113 mass images (1,226 boxes), 1,000 normal images
# created:     2026-10-13
"""Images are read from the DICOMs (Siemens Mammomat Inspiration, Planmed Nuance (MONOCHROME1, inverted by the reader),
IMS Giotto); spacing from 'Imager Pixel Spacing' in metadata.csv (0.083-0.085 mm). Patient = study_id (one exam per
patient in VinDr). Both official splits are used: nothing is trained on VinDr.

Lesions: finding rows whose categories include 'Mass'; the box (xmin, ymin, xmax, ymax) becomes a filled ellipse
inscribed in it (closer to a mass outline than the box corners; hit = candidate centre within 4 mm of it, as for the
other sets). No shape / margin labels in VinDr -> 'N/A'. No pathology either: 'pathology' is a BI-RADS proxy from the
finding's BI-RADS (4 or 5 -> 'MALIGNANT' = suspicious, 3 -> 'BENIGN' = probably benign), marked
"pathology_source": "birads". Multiplicity: 'Single' = one mass box on the image (other finding types allowed, listed
in 'other_findings'), 'Multiple' = more. Normals: exams whose four images are all BI-RADS 1 with 'No Finding'; 250
exams drawn with seed 0 (1,000 images), multiplicity 'Normal'.

Run:  cd research && uv run --project .. --with pandas --with opencv-python-headless python scripts/cbm/prep_vindr.py
Out:  /data/1TB/breasts/vindr-mammo/derived/{masks/, records.json} (not in git)
"""

import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

VD = Path("/data/1TB/breasts/vindr-mammo")
OUT = VD / "derived"
N_NORMAL_EXAMS = 250


def main():
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    F = pd.read_csv(VD / "finding_annotations.csv")
    F["cats"] = F.finding_categories.apply(ast.literal_eval)
    B = pd.read_csv(VD / "breast-level_annotations.csv").set_index("image_id")
    M = pd.read_csv(VD / "metadata.csv")
    M = M.loc[:, ~M.columns.duplicated()].set_index("SOP Instance UID")
    spacing = M["Imager Pixel Spacing"].map(lambda s: float(json.loads(s)[0]))

    def rec(img, les, mult, other):
        b = B.loc[img]
        return {"image": str(VD / "images" / b.study_id / f"{img}.dicom"), "root": "vindr", "patient_id": b.study_id,
                "view": b.view_position, "laterality": b.laterality, "spacing_mm": float(spacing[img]),
                "split": "vindr", "vindr_split": b.split, "manufacturer": M.loc[img, "Manufacturer"],
                "multiplicity": mult, "other_findings": other, "lesions": les}

    recs = []
    mass = F[F.cats.apply(lambda c: "Mass" in c)]
    for img, g in mass.groupby("image_id", sort=True):
        h, w = int(g.height.iloc[0]), int(g.width.iloc[0])
        les = []
        for j, r in enumerate(g.itertuples()):
            m = np.zeros((h, w), np.uint8)
            c = (int(round((r.xmin + r.xmax) / 2)), int(round((r.ymin + r.ymax) / 2)))
            ax = (max(1, int(round((r.xmax - r.xmin) / 2))), max(1, int(round((r.ymax - r.ymin) / 2))))
            cv2.ellipse(m, c, ax, 0, 0, 360, 1, -1)
            f = OUT / "masks" / f"{img}_{j}.png"
            cv2.imwrite(str(f), m * 255)
            br = int(r.finding_birads.split()[-1])
            les.append({"mask": str(f), "shape": "N/A", "margins": "N/A",
                        "pathology": "MALIGNANT" if br >= 4 else "BENIGN", "pathology_source": "birads",
                        "finding_birads": br, "subtlety": -1, "density": -1, "categories": r.cats,
                        "box": [float(r.xmin), float(r.ymin), float(r.xmax), float(r.ymax)]})
        other = sorted({c for cs in F[F.image_id == img].cats for c in cs} - {"Mass", "No Finding"})
        recs.append(rec(img, les, "Single" if len(les) == 1 else "Multiple", other))

    nf = F.groupby("image_id").cats.agg(lambda s: all(c == ["No Finding"] for c in s))
    B["clean"] = (B.breast_birads == "BI-RADS 1") & nf.reindex(B.index).fillna(False)
    ex = B.groupby("study_id").clean.agg(["all", "size"])
    ex = sorted(ex[(ex["all"]) & (ex["size"] == 4)].index)
    pick = np.random.default_rng(0).choice(ex, N_NORMAL_EXAMS, replace=False)
    for img in B.index[B.study_id.isin(set(pick))].sort_values():
        recs.append(rec(img, [], "Normal", []))
    json.dump(recs, open(OUT / "records.json", "w"))
    C = pd.Series([r["multiplicity"] for r in recs]).value_counts().to_dict()
    print("images", len(recs), C, "masses", sum(len(r["lesions"]) for r in recs), "clean normal exams available", len(ex))


if __name__ == "__main__":
    main()
