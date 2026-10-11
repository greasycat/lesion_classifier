# purpose:     prepare INbreast (user-provided copy at <data_root>/inbreast) for evaluation: per-image manifest with view,
#              ACR density, BI-RADS and findings; native-resolution mass masks from the OsiriX XML outlines; a per-mass
#              table; a 50/50 patient-level split into cal / holdout; a QC sheet. No model is run.
# expectation: 410 images / 108 patients; 116 'Mass' outlines on 107 images; 67 images without any finding (all
#              BI-RADS 1); masks are brighter than their surroundings (outlines line up with the image); 4084 / 3328 px
#              at the assumed 0.07 mm spacing match the MammoNovation 24 x 30 / 18 x 24 cm detector formats
# created:     2026-10-08
"""INbreast preparation (round-2 decision 2026-10-03: INbreast is a labelled calibration / model-selection set, so it
is not a test set; the 'holdout' half is for checking a calibration fitted on the 'cal' half).

Licence: research use only, no redistribution. Manifests are written under manifests/inbreast/ (git-ignored) and masks
and QC images under <inbreast>/derived/ on the data drive; nothing from the dataset goes into git.

Pixel spacing is not in the anonymised DICOM headers; 0.07 mm (70 um, MammoNovation) is assumed and checked against
the detector formats.

Groups (per image): mass = at least one 'Mass' outline; normal = no outline at all (BI-RADS 1); nonmass_finding = only
other findings (calcifications, clusters, spiculated regions, asymmetries, distortions).

Run: uv run python scripts/prep/inbreast.py
"""

import json
import plistlib
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402

ROOT = dataset_dir("inbreast")
MAN = PROJECT / "manifests" / "inbreast"
DER = ROOT / "derived"
SPACING_MM = 0.07
SEED = 0
NAME_MAP = {"assymetry": "asymmetry", "calcifications": "calcification", "espiculated region": "spiculated region",
            "": "unnamed", "point 1": "unnamed", "point 3": "unnamed"}


def norm_name(n):
    n = n.strip().lower()
    return NAME_MAP.get(n, n)


def points(roi):
    return np.array([[float(v) for v in re.findall(r"[-\d.]+", p)][:2] for p in roi["Point_px"]])


def write_meta(path, purpose, expectation):
    Path(str(path) + ".meta.toml").write_text(
        f'purpose     = "{purpose}"\nexpectation = "{expectation}"\ncreated     = 2026-10-08\n'
        f'produced_by = "scripts/prep/inbreast.py"\n')


def main():
    cs = pd.read_csv(ROOT / "INbreast.csv", sep=";")
    cs.columns = [c.strip() for c in cs.columns]
    cs["file_id"] = cs["File Name"].astype(str).str.strip()
    dcm = {p.name.split("_")[0]: p for p in (ROOT / "AllDICOMs").glob("*.dcm")}
    assert len(cs) == len(dcm) == 410 and set(cs.file_id) == set(dcm), "INbreast.csv and AllDICOMs disagree"

    (DER / "masks" / "mass").mkdir(parents=True, exist_ok=True)
    rows, lesions = [], []
    for r in cs.itertuples(index=False):
        f = dcm[r.file_id]
        _, pid, _, lat, view, _ = f.stem.split("_")
        d = pydicom.dcmread(f, stop_before_pixels=True)
        H, W = int(d.Rows), int(d.Columns)
        findings, masses = [], []
        xml = ROOT / "AllXML" / f"{r.file_id}.xml"
        if xml.exists():
            for im in plistlib.load(open(xml, "rb"))["Images"]:
                for roi in im["ROIs"]:
                    n = norm_name(roi["Name"])
                    findings.append(n)
                    if n == "mass":
                        masses.append(points(roi))
        mask_rel, area = "", 0
        if masses:
            m = np.zeros((H, W), np.uint8)
            for k, pts in enumerate(masses):
                assert len(pts) >= 3, (r.file_id, k)
                one = np.zeros((H, W), np.uint8)
                cv2.fillPoly(one, [np.round(pts).astype(np.int32)], 1)
                a = int(one.sum())
                x0, y0 = pts.min(0)
                x1, y1 = pts.max(0)
                lesions.append({"file_id": r.file_id, "patient_id": pid, "mass_index": k, "n_points": len(pts),
                                "area_px": a, "eq_radius_mm": float(np.sqrt(a / np.pi) * SPACING_MM),
                                "bbox_rc": json.dumps([int(y0), int(x0), int(y1), int(x1)]),
                                "centre_rc": json.dumps([int(round(pts[:, 1].mean())), int(round(pts[:, 0].mean()))])})
                m |= one
            mask_rel = f"derived/masks/mass/{r.file_id}.png"
            cv2.imwrite(str(ROOT / mask_rel), m * 255)
            area = int(m.sum())
        acr = str(r.ACR).strip()
        rows.append({"image": f"AllDICOMs/{f.name}", "mask": mask_rel, "file_id": r.file_id, "patient_id": pid,
                     "laterality": lat, "view": view if view != "ML" else "MLO", "view_csv": str(r.View).strip(),
                     "acr_density": int(acr) if acr.isdigit() else np.nan, "birads": str(r[7]).strip(),
                     "group": "mass" if masses else ("normal" if not findings else "nonmass_finding"),
                     "n_mass": len(masses), "mass_area_px": area,
                     "findings": ";".join(sorted(set(findings))), "rows": H, "cols": W, "spacing_mm": SPACING_MM})
    D = pd.DataFrame(rows)
    L = pd.DataFrame(lesions)

    # patient-level 50/50 split, stratified by (patient has a mass, densest ACR)
    P = D.groupby("patient_id").agg(has_mass=("n_mass", lambda s: int(s.sum() > 0)), acr=("acr_density", "max")).reset_index()
    P["stratum"] = P.has_mass.astype(str) + "_acr" + P.acr.fillna(0).astype(int).astype(str)
    rng = np.random.default_rng(SEED)
    P["split"] = ""
    for _, g in P.groupby("stratum"):
        idx = rng.permutation(g.index.to_numpy())
        P.loc[idx[0::2], "split"] = "cal"
        P.loc[idx[1::2], "split"] = "holdout"
    D = D.merge(P[["patient_id", "split"]], on="patient_id")
    L = L.merge(P[["patient_id", "split"]], on="patient_id")

    # checks (the expectation above)
    assert D.patient_id.nunique() == 108, D.patient_id.nunique()
    assert len(L) == 116 and (D.n_mass > 0).sum() == 107, (len(L), (D.n_mass > 0).sum())
    assert (D.group == "normal").sum() == 67 and set(D[D.group == "normal"].birads) == {"1"}
    sizes = {(int(h), int(w)) for h, w in zip(D.rows, D.cols)}
    det = {(round(h * SPACING_MM), round(w * SPACING_MM)) for h, w in sizes}
    print("image sizes", sizes, "-> mm at 0.07:", det)

    MAN.mkdir(parents=True, exist_ok=True)
    D.to_csv(MAN / "images.csv", index=False)
    L.to_csv(MAN / "masses.csv", index=False)
    P.to_csv(MAN / "split_patients.csv", index=False)
    write_meta(MAN / "images.csv", "one row per INbreast image: view, ACR, BI-RADS, group, mass mask, split",
               "410 images; 107 mass / 67 normal / 236 non-mass finding; patient-level cal / holdout")
    write_meta(MAN / "masses.csv", "one row per INbreast 'Mass' outline: area, equivalent radius at 0.07 mm, bbox, centre",
               "116 masses on 107 images")
    write_meta(MAN / "split_patients.csv", "INbreast patient -> cal / holdout (seed 0, stratified by has-mass x densest ACR)",
               "108 patients, halves differ by at most one patient per stratum")
    qc(D, L)
    s = D.groupby(["split", "group"]).size().unstack(fill_value=0)
    print(s, "\nCC:", D[D.view == "CC"].groupby(["split", "group"]).size().unstack(fill_value=0).to_dict("index"))
    print("mass eq radius mm: median %.1f [%.1f-%.1f]" % (L.eq_radius_mm.median(), L.eq_radius_mm.min(), L.eq_radius_mm.max()))


def qc(D, L):
    """Mask-vs-image check (mean intensity inside each mass vs a ring around it) and a contour sheet."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (DER / "qc").mkdir(parents=True, exist_ok=True)
    M = D[D.group == "mass"].reset_index(drop=True)
    z = []
    for r in M.itertuples():
        img = pydicom.dcmread(ROOT / r.image).pixel_array.astype(np.float32)
        m = cv2.imread(str(ROOT / r.mask), cv2.IMREAD_GRAYSCALE) > 0
        ring = cv2.dilate(m.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool) & ~m & (img > 0)
        z.append((img[m].mean() - img[ring].mean()) / max(img[ring].std(), 1e-6))
    M["mask_contrast_z"] = z
    print(f"mask brighter than its 2 mm ring in {np.mean(np.array(z) > 0):.0%} of mass images (median z {np.median(z):.2f})")
    pick = M.sample(12, random_state=SEED)
    fig, axs = plt.subplots(3, 4, figsize=(16, 14))
    for ax, r in zip(axs.ravel(), pick.itertuples()):
        img = pydicom.dcmread(ROOT / r.image).pixel_array.astype(np.float32)
        m = cv2.imread(str(ROOT / r.mask), cv2.IMREAD_GRAYSCALE) > 0
        lo, hi = np.percentile(img[img > 0], [1, 99.5])
        ax.imshow(np.clip((img - lo) / (hi - lo), 0, 1)[::4, ::4], cmap="gray")
        ax.contour(m[::4, ::4], levels=[0.5], colors="cyan", linewidths=1)
        ax.set_title(f"{r.file_id} {r.laterality}-{r.view} ACR {r.acr_density} BI-RADS {r.birads}\nz {r.mask_contrast_z:.2f}", fontsize=9)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(DER / "qc" / "mass_masks_qc.png", dpi=80)
    M[["file_id", "mask_contrast_z"]].to_csv(DER / "qc" / "mask_contrast.csv", index=False)


if __name__ == "__main__":
    main()
