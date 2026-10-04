"""Per-image manifest and 50/50 patient split of CDD-CESM low-energy images (T-CDD / P-CDD).

Purpose: round-2 plan (research/mammography-lesion-classification/round-2/plan.md):
T-CDD = mass images vs normal images of the same dataset (presence + localization test,
never fitted on); P-CDD = the other patient half, an unlabelled adaptation pool.
Expectation: 1003 low-energy (Type=DM) images / 326 patients; the split is by patient,
stratified by patient finding type (mass / normal / other), seed 0, and no patient is in
both halves. Built from the annotation files only, so it runs before the images exist;
`image_present` records whether each JPEG is on disk yet.
Created: 2026-10-04 (round 2, data task 2a).

Definitions (fixed here, before any model is run):
  low energy      Type == "DM" in sheet "all" (file P<id>_<side>_DM_<view>.jpg);
                  "CESM" rows (_CM_) are the subtracted images and are not used.
  finding types   the sheets an image is listed in: mass, calcification, asymmetry,
                  distortion, postoperative, postneoadjuvant (CESM-only sheets ignored).
  is_mass         listed in sheet "mass_description" (all 310 rows are DM).
  is_normal       pathology "Normal" AND BIRADS 1 AND in no finding sheet. Images with
                  BIRADS 1 but benign/malignant pathology (lesion occult on DM) and
                  "Normal" images listed in a finding sheet are neither class.
  tcdd_label      1 = is_mass, 0 = is_normal, empty = not in T-CDD.
  mass_is_imln    mass density pattern "IMLN" (intramammary lymph node): kept as mass,
                  flagged so it can be excluded as a sensitivity analysis.
  vendor          INFERRED: the paper names GE Senographe DS and Hologic Selenia
                  Dimensions but not which Machine code is which; code 1 (1880/2006
                  images) is taken as GE because GE is the stated majority vendor.
  cropped         not in the metadata (the paper says ~30% were hand-cropped, per image
                  unknown); left empty, to be derived from the images once downloaded.
  patient stratum mass if any DM image is_mass; else normal if every DM image is_normal;
                  else other.
  segmentations   Radiology_hand_drawn_segmentations_v2.csv regions on DM images; they
                  carry no class attribute, so on an image with a mass and other
                  findings the regions are not mass-specific (n_findings > 1 flags it).

Reads  <cdd_cesm>/metadata/Radiology-manual-annotations.xlsx
       <cdd_cesm>/metadata/Radiology_hand_drawn_segmentations_v2.csv
Writes manifests/cdd_cesm/images.csv     every low-energy image, with split
       manifests/cdd_cesm/t_cdd.csv      test-patient images (T-CDD; filter tcdd_label)
       manifests/cdd_cesm/p_cdd.csv      pool-patient images (P-CDD; labels not to be read)
       manifests/cdd_cesm/lesions.csv    one row per DM segmentation region
       manifests/cdd_cesm/summary.json   counts per split / stratum / label / vendor
       + a .meta.toml sidecar for each
"""

import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402

SEED = 0
FINDING_SHEETS = {"mass_description": "mass", "calcifications": "calcification", "asymmetry": "asymmetry",
                  "distortion": "distortion", "postoperative": "postoperative",
                  "postneoajuvant chemotherapy": "postneoadjuvant"}
VENDOR = {1: "GE", 2: "Hologic"}  # inferred, see header
PATH = "Pathology Classification/ Follow up"


def region_geometry(js):
    g = json.loads(js)
    name = g.get("name")
    if name in ("polygon", "polyline"):
        xs, ys = g["all_points_x"], g["all_points_y"]
    elif name == "circle":
        xs = [g["cx"] - g["r"], g["cx"] + g["r"]]
        ys = [g["cy"] - g["r"], g["cy"] + g["r"]]
    elif name == "ellipse":  # axis-aligned bound of the rotated ellipse
        t = g.get("theta", 0.0)
        hx = np.hypot(g["rx"] * np.cos(t), g["ry"] * np.sin(t))
        hy = np.hypot(g["rx"] * np.sin(t), g["ry"] * np.cos(t))
        xs, ys = [g["cx"] - hx, g["cx"] + hx], [g["cy"] - hy, g["cy"] + hy]
    elif name == "point":
        xs, ys = [g["cx"]], [g["cy"]]
    else:
        raise ValueError(f"unknown region shape {name!r}")
    return name, float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def sidecar(path, purpose, expectation, **extra):
    lines = [f'purpose     = "{purpose}"', f'expectation = "{expectation}"',
             f"created     = {datetime.date.today().isoformat()}",
             'produced_by = "scripts/prep/cdd_cesm.py"']
    lines += [f"{k:<11} = {json.dumps(v)}" for k, v in extra.items()]
    Path(str(path) + ".meta.toml").write_text("\n".join(lines) + "\n")


def main():
    root = dataset_dir("cdd_cesm")
    out = PROJECT / "manifests" / "cdd_cesm"
    out.mkdir(parents=True, exist_ok=True)
    sheets = pd.read_excel(root / "metadata" / "Radiology-manual-annotations.xlsx", sheet_name=None)
    for v in sheets.values():
        v["Image_name"] = v["Image_name"].str.strip()

    a = sheets["all"]
    dm = a[a["Type"] == "DM"].copy()
    assert dm["Image_name"].is_unique

    membership = {lab: set(sheets[s]["Image_name"]) for s, lab in FINDING_SHEETS.items()}
    dm["finding_types"] = dm["Image_name"].map(
        lambda n: ";".join(lab for lab, s in membership.items() if n in s))
    dm["n_findings"] = dm["finding_types"].map(lambda s: len(s.split(";")) if s else 0)

    md = sheets["mass_description"].set_index("Image_name")
    assert set(md.index) <= set(dm["Image_name"]) and (md["Type"] == "DM").all()
    dm["is_mass"] = dm["Image_name"].isin(md.index)
    clean = lambda s: s.astype(str).str.strip().replace({"_": "", "nan": ""})  # noqa: E731
    for col, src in [("mass_multiplicity", "Single/Multiple"), ("mass_density", "Mass density/enhancement pattern"),
                     ("mass_shape", "Mass shape"), ("mass_margin", "Mass margin")]:
        dm[col] = dm["Image_name"].map(clean(md[src]))
    dm["mass_is_imln"] = dm["mass_density"].eq("IMLN")

    birads = dm["BIRADS"].astype(str).str.strip()
    dm["is_normal"] = (dm[PATH].eq("Normal") & birads.eq("1") & dm["n_findings"].eq(0))
    assert not (dm["is_mass"] & dm["is_normal"]).any()
    dm["tcdd_label"] = np.where(dm["is_mass"], 1, np.where(dm["is_normal"], 0, -1))

    seg = pd.read_csv(root / "metadata" / "Radiology_hand_drawn_segmentations_v2.csv")
    seg.columns = [c.lstrip("#") for c in seg.columns]
    seg["Image_name"] = seg["filename"].str.strip().str.replace(r"\.jpg$", "", regex=True)
    seg = seg[seg["Image_name"].isin(dm["Image_name"])].copy()
    geo = seg["region_shape_attributes"].map(region_geometry)
    les = pd.DataFrame({"image_name": seg["Image_name"].values, "region_id": seg["region_id"].values,
                        "shape": [g[0] for g in geo], "x0": [g[1] for g in geo], "y0": [g[2] for g in geo],
                        "x1": [g[3] for g in geo], "y1": [g[4] for g in geo],
                        "shape_json": seg["region_shape_attributes"].values})
    dm["n_seg_regions"] = dm["Image_name"].map(les["image_name"].value_counts()).fillna(0).astype(int)

    img_dir = root / "images" / "low_energy"
    t = pd.DataFrame({
        "image_name": dm["Image_name"], "file": "images/low_energy/" + dm["Image_name"] + ".jpg",
        "patient_id": "P" + dm["Patient_ID"].astype(str), "laterality": dm["Side"], "view": dm["View"],
        "age": dm["Age"], "acr_density": clean(dm["Breast density (ACR)"]), "birads": birads,
        "pathology": dm[PATH], "findings": dm["Findings"].astype(str).str.strip(),
        "finding_types": dm["finding_types"], "n_findings": dm["n_findings"],
        "is_mass": dm["is_mass"], "is_normal": dm["is_normal"], "tcdd_label": dm["tcdd_label"],
        "mass_multiplicity": dm["mass_multiplicity"], "mass_density": dm["mass_density"],
        "mass_shape": dm["mass_shape"], "mass_margin": dm["mass_margin"], "mass_is_imln": dm["mass_is_imln"],
        "n_seg_regions": dm["n_seg_regions"], "machine": dm["Machine"],
        "vendor_inferred": dm["Machine"].map(VENDOR), "cropped": "",
        "image_present": [(img_dir / f"{n}.jpg").exists() for n in dm["Image_name"]],
    })
    t["tcdd_label"] = t["tcdd_label"].replace(-1, pd.NA).astype("Int64")

    pat = t.groupby("patient_id").agg(any_mass=("is_mass", "any"), all_normal=("is_normal", "all"))
    pat["stratum"] = np.where(pat["any_mass"], "mass", np.where(pat["all_normal"], "normal", "other"))
    pat = pat.sort_index()
    p_ids, t_ids = train_test_split(pat.index.to_numpy(), test_size=0.5, stratify=pat["stratum"],
                                    random_state=SEED)
    split = {**{p: "test" for p in t_ids}, **{p: "pool" for p in p_ids}}
    t["patient_stratum"] = t["patient_id"].map(pat["stratum"])
    t["split"] = t["patient_id"].map(split)
    assert t["split"].notna().all() and not (set(t_ids) & set(p_ids))

    t = t.sort_values(["split", "patient_id", "laterality", "view", "image_name"]).reset_index(drop=True)
    tt, pp = t[t["split"] == "test"], t[t["split"] == "pool"]
    t.to_csv(out / "images.csv", index=False)
    tt.to_csv(out / "t_cdd.csv", index=False)
    pp.to_csv(out / "p_cdd.csv", index=False)
    les.sort_values(["image_name", "region_id"]).to_csv(out / "lesions.csv", index=False)

    def counts(d):
        lab = d["tcdd_label"]
        return {"images": int(len(d)), "patients": int(d["patient_id"].nunique()),
                "mass_images": int((lab == 1).sum()), "normal_images": int((lab == 0).sum()),
                "excluded_images": int(lab.isna().sum()),
                "mass_images_cc": int(((lab == 1) & (d["view"] == "CC")).sum()),
                "normal_images_cc": int(((lab == 0) & (d["view"] == "CC")).sum()),
                "mass_imln_images": int(d["mass_is_imln"].sum()),
                "mass_images_with_other_findings": int((d["is_mass"] & (d["n_findings"] > 1)).sum()),
                "mass_images_with_seg": int((d["is_mass"] & (d["n_seg_regions"] > 0)).sum()),
                "vendor_inferred": {k: int(v) for k, v in d["vendor_inferred"].value_counts().items()},
                "patient_strata": {k: int(v) for k, v in
                                   d.drop_duplicates("patient_id")["patient_stratum"].value_counts().items()},
                "images_present": int(d["image_present"].sum())}

    summary = {"seed": SEED, "all": counts(t), "test": counts(tt), "pool": counts(pp),
               "lesion_regions_on_dm": int(len(les)),
               "region_shapes": {k: int(v) for k, v in les["shape"].value_counts().items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    common = dict(seed=SEED, source="Radiology-manual-annotations.xlsx (TCIA CDD-CESM v1)")
    sidecar(out / "images.csv", "CDD-CESM low-energy (Type=DM) per-image table with T-CDD label and patient split",
            "1003 images / 326 patients; split by patient, stratified by patient finding type", **common)
    sidecar(out / "t_cdd.csv", "T-CDD: test-patient half of CDD-CESM low-energy; mass (1) vs normal (0) in tcdd_label",
            "never fitted on; rows with empty tcdd_label are not scored", **common)
    sidecar(out / "p_cdd.csv", "P-CDD: adaptation-pool patient half of CDD-CESM low-energy",
            "unlabelled pool: label columns are present for audit only and must not be read by adaptation",
            **common)
    sidecar(out / "lesions.csv", "hand-drawn segmentation regions on CDD-CESM low-energy images (pixel coords)",
            "regions carry no class; bbox x0,y0,x1,y1; full shape in shape_json",
            source="Radiology_hand_drawn_segmentations_v2.csv")
    sidecar(out / "summary.json", "counts of the CDD-CESM low-energy manifests and split", "matches the csv files",
            seed=SEED)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
