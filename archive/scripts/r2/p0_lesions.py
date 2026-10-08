# purpose:     round-2 Phase 0 lesion table, written before any model is scored: every T-CBIS mass with its mask
#              file (full-size, or the 0.870x binary mask for the 13 mis-sized ones), margin class, density,
#              corrected-spacing equivalent radius and radius stratum; plus the T-CDD mass-region list (boxes only
#              until the images exist)
# expectation: 378 T-CBIS masses on 361 images; 13 without a full-size mask, each with exactly one binary mask
#              at about 0.870x scale; every Mass-Test image has a corrected spacing
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2-phase0/
  lesions_tcbis.csv (+ .meta.toml)   one row per T-CBIS mass
  lesions_tcdd.csv  (+ .meta.toml)   one row per hand-drawn region on a T-CDD mass image (pixel boxes; no spacing yet)
  lesion_summary.json (+ .meta.toml) counts per stratum
Run: uv run python scripts/r2/p0_lesions.py
"""

import json
import sys
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2core import EXP, PROJECT  # noqa: E402
from common.config import dataset_dir  # noqa: E402

ROOT = dataset_dir("cbis_ddsm")
MAN = PROJECT / "manifests"


def radius_stratum(r):
    return "le7.5" if r <= 7.5 else ("7.5-10" if r <= 10 else "gt10")


def find_rescale_mask(c, shape):
    """The binary ROI file of a mis-sized mass (different shape from the full image)."""
    parts = c["ROI mask file path"].strip().split("/")
    d = ROOT / "dicom" / parts[0] / parts[2]
    hits = []
    for f in sorted(d.glob("*.dcm")):
        px = pydicom.dcmread(f).pixel_array
        if len(np.unique(px)) <= 2 and px.shape != shape:
            hits.append((f, px.shape))
    assert len(hits) == 1, (d, hits)
    return hits[0]


def area(job):
    i, path = job
    return i, int((pydicom.dcmread(path).pixel_array > 0).sum())


def write_meta(path, purpose, expectation, extra=()):
    lines = [f'purpose     = "{purpose}"', f'expectation = "{expectation}"', f"created     = {date.today().isoformat()}",
             'produced_by = "scripts/r2/p0_lesions.py"', *extra]
    Path(str(path) + ".meta.toml").write_text("\n".join(lines) + "\n")


def main():
    EXP.mkdir(parents=True, exist_ok=True)
    les = pd.read_csv(MAN / "cbis_ddsm" / "mass_test_lesions.csv")
    sp = pd.read_csv(MAN / "cbis_ddsm" / "spacing.csv").set_index("image")
    cases = pd.read_csv(ROOT / "metadata" / "mass_case_description_test_set.csv")
    assert les.image.isin(sp.index).all() and sp.loc[les.image.unique(), "spacing_mm"].notna().all()
    les["lesion_idx"] = les.groupby("image").cumcount()
    les["mask_status"] = np.where(les["mask"].isna(), "rescaled", "full")
    les["mask_file"] = les["mask"]
    les["mask_scale"] = 1.0
    for k, r in les[les.mask_status == "rescaled"].iterrows():
        c = cases[(cases.patient_id == r.patient_id) & (cases["left or right breast"] == r.laterality)
                  & (cases["image view"] == r.view) & (cases["abnormality id"] == r.abnormality_id)].iloc[0]
        f, shp = find_rescale_mask(c, (r.rows, r.cols))
        les.loc[k, "mask_file"] = str(f.relative_to(ROOT))
        les.loc[k, "mask_scale"] = round(float(np.mean([shp[0] / r.rows, shp[1] / r.cols])), 4)
    with Pool(16) as pool:
        res = dict(pool.map(area, [(k, ROOT / f) for k, f in les.mask_file.items()]))
    les["mask_area_px"] = pd.Series(res)
    les["spacing_mm"] = sp.loc[les.image, "spacing_mm"].to_numpy()
    # rescaled masks: area measured on the small mask, so convert to full-image pixels
    full_area = les.mask_area_px / les.mask_scale ** 2
    les["eq_radius_mm"] = np.sqrt(full_area / np.pi) * les.spacing_mm
    les["eq_radius_mm_legacy005"] = np.sqrt(full_area / np.pi) * 0.05
    les["radius_stratum"] = les.eq_radius_mm.map(radius_stratum)
    les["spiculated"] = les.mass_margins.fillna("").str.contains("SPICULATED").astype(int)
    les["margin_class"] = np.where(les.spiculated == 1, "spiculated", "other")
    img_bad = set(les.image[les.mask_status == "rescaled"])
    les["image_has_missized_mask"] = les.image.isin(img_bad).astype(int)
    cols = ["image", "lesion_idx", "patient_id", "laterality", "view", "abnormality_id", "mask_file", "mask_status",
            "mask_scale", "mask_area_px", "spacing_mm", "eq_radius_mm", "eq_radius_mm_legacy005", "radius_stratum",
            "mass_margins", "spiculated", "margin_class", "mass_shape", "breast_density", "subtlety", "pathology",
            "image_has_missized_mask"]
    out = EXP / "lesions_tcbis.csv"
    les[cols].to_csv(out, index=False, float_format="%.6g")
    write_meta(out, "T-CBIS mass table for round-2 Phase 0 strata and mask handling (written before any scoring)",
               "378 masses; 13 mis-sized (rescaled) masks; equivalent radius uses the DDSM .ics spacing",
               [f"n_masses = {len(les)}", f"n_rescaled = {int((les.mask_status == 'rescaled').sum())}"])

    # T-CDD: regions on mass images of the test half (boxes in JPEG pixels; spacing inferred later)
    t = pd.read_csv(MAN / "cdd_cesm" / "t_cdd.csv")
    reg = pd.read_csv(MAN / "cdd_cesm" / "lesions.csv")
    mass = t[t.tcdd_label == 1]
    rc = reg[reg.image_name.isin(mass.image_name)].merge(
        mass[["image_name", "patient_id", "view", "mass_margin", "vendor_inferred", "image_present"]], on="image_name")
    rc["box_w_px"], rc["box_h_px"] = rc.x1 - rc.x0, rc.y1 - rc.y0
    out2 = EXP / "lesions_tcdd.csv"
    rc.drop(columns=["shape_json"]).to_csv(out2, index=False)
    write_meta(out2, "T-CDD hand-drawn regions on test-half mass images (JPEG pixel boxes)",
               "no spacing and no images yet (TCIA Faspex failing); used for localization once the JPEGs exist",
               [f"n_regions = {len(rc)}", f"n_mass_images_with_region = {rc.image_name.nunique()}",
                f"n_mass_images = {len(mass)}"])

    def counts(d):
        return {k: int(v) for k, v in d.value_counts().sort_index().items()}
    S = {"tcbis": {}}
    for view in ("CC", "MLO", "all"):
        d = les if view == "all" else les[les.view == view]
        S["tcbis"][view] = {
            "n_masses": len(d), "n_images": int(d.image.nunique()), "n_patients": int(d.patient_id.nunique()),
            "n_masses_rescaled_mask": int((d.mask_status == "rescaled").sum()),
            "n_images_excluded_missized": int(d[d.image_has_missized_mask == 1].image.nunique()),
            "radius_stratum": counts(d.radius_stratum), "margin_class": counts(d.margin_class),
            "margins_raw": counts(d.mass_margins.fillna("(blank)")), "breast_density": counts(d.breast_density),
            "eq_radius_mm_quartiles": [float(q) for q in d.eq_radius_mm.quantile([0, .25, .5, .75, 1])],
            "eq_radius_mm_legacy005_median": float(d.eq_radius_mm_legacy005.median()),
            "spacing_mm_images": counts(d.drop_duplicates("image").spacing_mm)}
    S["tcbis"]["missized_images"] = sorted(img_bad)
    S["tcdd"] = {"n_mass_images": int(len(mass)), "n_mass_images_cc": int((mass.view == "CC").sum()),
                 "n_mass_images_with_region": int(rc.image_name.nunique()), "n_regions": int(len(rc)),
                 "images_present": int(t.image_present.sum())}
    (EXP / "lesion_summary.json").write_text(json.dumps(S, indent=1))
    write_meta(EXP / "lesion_summary.json", "counts per stratum of the Phase-0 lesion tables",
               "radius from corrected spacing; written before any scoring")
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
