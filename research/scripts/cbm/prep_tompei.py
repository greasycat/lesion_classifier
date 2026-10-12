# purpose:     match TOMPEI-CMMD annotations (polygons drawn on TOMPEI's re-released, orientation/laterality-corrected
#              CMMD MLO images) to the local CMMD DICOMs, and build the record list for prep_cbm.py --split tompei
# expectation: nearly every annotation lands inside the breast of the same-laterality local MLO image as-is; a small
#              number need the other laterality or a horizontal flip (TOMPEI's corrections); unmatched files dropped
# created:     2026-10-11
"""Match rule: for each annotation file (<ID>_MLO_<L|R>), score = fraction of all polygon pixels inside the breast foreground
(pixel > 5 % of max after a 15 px blur). Default: the local MLO image of the stated side, as-is, if score >= 0.95
(TOMPEI re-released CMMD pixels; only a few images were corrected). Otherwise the best of other side / mirrored if it
scores >= 0.95 while as-is scores < 0.8; else dropped. (Best-of-all does not work: MLO masses usually sit where both
the image and its mirror are breast, so the score cannot tell them apart.)
Normal breasts (classification 'Normal'): the MLO image of the stated side, mirrored/swapped like the same patient's
matched lesion file when there is one.

Labels (Imaging Diagnosis Details sheet, per breast): shape irregular / round/oval / polygonal / lobular ->
IRREGULAR / ROUND-OVAL / N/A (no CBIS equivalent) / LOBULATED; margin Indistinct -> ILL_DEFINED, Microlobulated,
Spiculated, Circumscribed, Obscured (Amorphous dropped). Pathology = TOMPEI 'classification' (CMMD biopsy).
Mass-like polygons: label mass, FA (fibroadenoma), lipoma. 'clean' = one mass-like polygon and no additional-mass entry.

Run:  cd research && uv run --project .. --with pydicom --with pandas --with openpyxl python scripts/cbm/prep_tompei.py
Out:  <tompei>/derived/records.json, match.csv
"""

import json
import sys
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eda"))
import frequency_misses as fm  # noqa: E402
from frequency_misses import rc  # noqa: E402

TOMPEI = Path("/data/1TB/breasts/tompei-cmmd")
CMMD = fm.dataset_dir("cmmd")
SPACING = 0.094090909          # CMMD (GE Senographe DS), as in manifests/cmmd/mass.csv; DICOMs carry no PixelSpacing
MASSLIKE = {"mass", "FA", "lipoma"}
SHAPE = {"irregular": "IRREGULAR", "round/oval": "ROUND-OVAL", "lobular": "LOBULATED", "polygonal": "N/A"}
MARGIN = {"indistinct": "ILL_DEFINED", "microlobulated": "MICROLOBULATED", "spiculated": "SPICULATED",
          "circumscribed": "CIRCUMSCRIBED", "obscured": "OBSCURED"}


def sheet():
    x = pd.read_excel(TOMPEI / "TOMPEI-CMMD_clinical_data_v01_20250121.xlsx",
                      sheet_name="Imaging Diagnosis Details Sheet", header=[0, 1])
    x.columns = [a if str(b).startswith("Unnamed") or pd.isna(b) else f"{a.split('.')[0]}|{b}" for a, b in x.columns]
    x = x[x.ID.notna()]
    x["LeftRight"] = x.LeftRight.str.strip()
    return x.set_index(["ID", "LeftRight"])


def polys(path):
    return [(a["label"].strip(), np.array([[p["x"], p["y"]] for p in a["cgPoints"]], np.float32))
            for a in json.load(open(path))]


def fill(pts, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m > 0


def match(job):
    f, opts = job
    P = polys(f)
    out = []
    for img_path, lat in opts:
        im = rc.read_image(CMMD / img_path)
        fg = cv2.blur(im, (15, 15)) > 0.05 * im.max()
        allp = np.zeros(im.shape, bool)
        for _, pts in P:
            allp |= fill(pts, im.shape)
        n = max(allp.sum(), 1)
        for flip in (False, True):
            g = fg[:, ::-1] if flip else fg
            out.append({"file": f.name, "image": img_path, "lat": lat, "flip": flip,
                        "inside": float((allp & g).sum() / n), "shape": list(im.shape)})
    return out


def main():
    H = pd.read_csv(CMMD / "derived_image_headers.csv")
    H = H[H.view_code == "medio-lateral oblique"]
    mlo = {(r.patient_id, r.laterality): r.image for r in H.itertuples()}
    S = sheet()
    files = sorted((TOMPEI / "annotations").glob("*_MLO_*_AnnotationFile.json"))
    jobs = []
    for f in files:
        pid, _, lat = f.name.split("_")[:3]
        opts = [(mlo[(pid, l)], l) for l in (lat, "R" if lat == "L" else "L") if (pid, l) in mlo]
        if opts:
            jobs.append((f, opts))
    with get_context("spawn").Pool(8) as pool:
        M = pd.DataFrame([r for rs in pool.imap(match, jobs, chunksize=4) for r in rs])
    M["stated_lat"] = M.file.str.split("_").str[2]
    best = []
    for f, g in M.groupby("file"):
        asis = g[(g.lat == g.stated_lat) & ~g.flip]
        if len(asis) and asis.inside.iloc[0] >= 0.95:     # default: TOMPEI reuses CMMD pixels unchanged
            best.append(asis.iloc[0].to_dict() | {"asis_inside": float(asis.inside.iloc[0]), "ok": True})
            continue
        alt = g.sort_values("inside", ascending=False).iloc[0]   # clear failure as-is -> accept a corrected placement
        a0 = float(asis.inside.iloc[0]) if len(asis) else 0.0
        best.append(alt.to_dict() | {"asis_inside": a0, "ok": bool(alt.inside >= 0.95 and a0 < 0.8)})
    B = pd.DataFrame(best)
    B["swap"] = B.lat != B.stated_lat
    B.to_csv(TOMPEI / "derived_match.csv", index=False)
    print("files", len(B), "matched", int(B.ok.sum()), "| of matched: as-is", int((B.ok & ~B.swap & ~B.flip).sum()),
          "flip", int((B.ok & B.flip).sum()), "laterality swap", int((B.ok & B.swap).sum()))

    recs, pat_fix = [], {}
    for b in B[B.ok].itertuples():
        pid, _, lat = b.file.split("_")[:3]
        pat_fix[pid] = (b.swap, b.flip)
        if (pid, lat) not in S.index:
            continue
        row = S.loc[(pid, lat)]
        row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
        if row["classification"] not in ("Benign", "Malignant"):
            continue
        P = [(lab, pts) for lab, pts in polys(TOMPEI / "annotations" / b.file) if lab in MASSLIKE]
        if not P:
            continue
        shp = SHAPE.get(str(row["Mass|Shape"]).strip().lower(), "N/A")
        mg = "-".join(dict.fromkeys(MARGIN[t] for t in str(row["Mass|Margin"]).lower().replace(" ", "").split("/")
                                    if t in MARGIN)) or "N/A"
        extra = pd.notna(row.get("Mass - Additional Lesion|Shape"))
        W = b.shape[1]
        recs.append({"image": b.image, "root": "cmmd", "flip": bool(b.flip), "patient_id": pid, "view": "MLO",
                     "laterality": lat, "spacing_mm": SPACING, "split": "tompei",
                     "multiplicity": "Single" if len(P) == 1 and not extra else "Multiple",
                     "lesions": [{"poly": json.dumps({"name": "polygon",
                                                       "all_points_x": ((W - 1 - pts[:, 0]) if b.flip else pts[:, 0]).round(1).tolist(),
                                                       "all_points_y": pts[:, 1].round(1).tolist()}),
                                  "label": lab, "shape": shp, "margins": mg, "pathology": row["classification"].upper(),
                                  "subtlety": -1, "density": -1} for lab, pts in P]})
    n_mass = len(recs)
    # normals: stated side, with the patient's swap applied when known (flip is a property of the image re-release)
    for (pid, lat), row in S.iterrows():
        if row["classification"] != "Normal":
            continue
        swap, flip = pat_fix.get(pid, (False, False))
        l2 = ("R" if lat == "L" else "L") if swap else lat
        if (pid, l2) in mlo:
            recs.append({"image": mlo[(pid, l2)], "root": "cmmd", "flip": False, "patient_id": pid, "view": "MLO",
                         "laterality": lat, "spacing_mm": SPACING, "split": "tompei", "multiplicity": "Normal",
                         "lesions": []})
    json.dump(recs, open(TOMPEI / "derived_records.json", "w"))
    print("records: lesion images", n_mass, "| clean", sum(r["multiplicity"] == "Single" for r in recs),
          "| normals", len(recs) - n_mass)


if __name__ == "__main__":
    main()
