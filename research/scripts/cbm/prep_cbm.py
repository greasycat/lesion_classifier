# purpose:     data for the concept-bottleneck experiment: per CBIS image, the breast frame at 0.125 mm (uint8), the
#              breast mask, lesion masks / centroids / BI-RADS labels, and the frozen A1's top-5 candidate peaks with hits
# expectation: none (data prep). Mass-Test A1 top-1 / top-3 image hit should match multimodal_r1 (0.376 / 0.532)
# created:     2026-10-11
"""A1 (models/A1_centre.pt) is run as-is (no training here).

Splits: train = CBIS Mass-Training (manifests/cbis_ddsm/mass_train_lesions.csv, images with a mis-sized/missing mask
dropped); test = T-CBIS Mass-Test (round-2 phase-0 table, mis-sized excluded). Patient-disjoint (checked upstream).
Frame: A's breast frame (0.085 mm, chest wall on top) resized by 0.68 to 0.125 mm, windowed to uint8 over the breast
(1st-99.5th percentile), outside breast 0. Candidates: A1 cell peaks >= 10 mm apart inside the breast, top 5, centres
in 0.125 mm pixels; hit = centre within 4 mm of a lesion mask (as multimodal_r1).
Split cdd = CDD-CESM low-energy mass images (external validation, never trained on): spacing from the machine code,
hand-drawn regions rasterised and kept when equivalent radius is 2-30 mm (regions carry no class); labels per image.
Split tompei = TOMPEI-CMMD (CMMD FFDM, MLO): records from prep_tompei.py, lesion images + normal breasts (no lesions).
Split dmid (added 2026-10-13) = DMID (CR / digitised, CC + MLO): records from prep_dmid.py, lesion images + normals.
Split vindr (added 2026-10-13) = VinDr-Mammo (FFDM, CC + MLO): records from prep_vindr.py (box-inscribed ellipse masks),
mass images + normal exams.
Split msynth (added 2026-10-14) = M-SYNTH held-out test phantoms (manifests/msynth/test.csv, phantom-disjoint from A1's
training): all lesion renders + lesion-free renders deduplicated by pixels; already in A's frame (0.085 mm, chest wall on
top), cropped to the stored breast mask's bounding box, breast mask = the stored one (as the production heatmap).
Split inbreast (added 2026-10-14) = INbreast mass + normal images (manifests/inbreast/images.csv, git-ignored; non-mass
findings left out), cal / holdout halves kept; for the Mammo-FM heatmap calibration only, never a test set. The output
dir is a symlink to <inbreast>/derived/cbm_r1 (licence: INbreast stays in its own folder).
Negatives for training: candidates that hit nothing + 4 random breast points >= 15 mm from every lesion.

Run:  cd research && PYTHONPATH=../third_party/GMIC uv run --project .. --with pydicom --with scikit-learn \\
        --with scipy --with pandas python scripts/cbm/prep_cbm.py --split train|test [--cands 20]
(--cands N, added 2026-10-12: A1's top-N candidates only, to <split>/cands_kN.jsonl; frames and index.jsonl untouched)
Out:  <cbis>/derived/cbm_r1/<split>/ (frames/*.npz, index.jsonl)
"""

import argparse
import json
import re
import sys
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eda"))
import frequency_misses as fm  # noqa: E402
from frequency_misses import core, rc  # noqa: E402

CBIS = fm.dataset_dir("cbis_ddsm")
MAN = fm.RESEARCH / "manifests" / "cbis_ddsm"
P0 = fm.RESEARCH / "experiments" / "mammography-lesion-classification-r2-phase0"
OUT = CBIS / "derived" / "cbm_r1"
PX, OS = fm.PX, fm.OS
PX2 = 0.125
HIT_MM, SEP_MM = 4.0, 15.0


CDD = fm.dataset_dir("cdd_cesm")
DMID = Path("/data/1TB/breasts/dmid")
CDD_SPACING = {1: 0.1, 2: 0.065}   # machine 1 = GE Senographe Essential (max frame 2394x3062 at 0.1 mm), 2 = Hologic
CDD_SHAPE = {"irregular": "IRREGULAR", "round": "ROUND", "rounded": "ROUND", "oval": "OVAL"}
CDD_MARGIN = {"speculated": "SPICULATED", "circumscribed": "CIRCUMSCRIBED", "indistinct": "ILL_DEFINED",
              "microlobulated": "MICROLOBULATED", "obscured": "OBSCURED"}


def cdd_terms(s, vocab):
    """'Round - Oval' -> 'ROUND-OVAL' in CBIS form; unknown words (ulcerating, partially, lobulated) dropped."""
    toks = re.split(r"[\s\-]+", str(s).lower())
    return "-".join(dict.fromkeys(vocab[t] for t in toks if t in vocab)) or "N/A"


def cdd_records():
    D = pd.read_csv(fm.RESEARCH / "manifests" / "cdd_cesm" / "images.csv")
    D = D[D.is_mass & D.image_present]
    R = pd.read_csv(fm.RESEARCH / "manifests" / "cdd_cesm" / "lesions.csv")
    out = []
    for r in D.itertuples():
        regs = R[R.image_name == r.image_name].shape_json.tolist()
        out.append({"image": r.file, "root": "cdd", "patient_id": r.patient_id, "view": r.view,
                    "spacing_mm": CDD_SPACING[int(r.machine)], "multiplicity": r.mass_multiplicity, "split": r.split,
                    "lesions": [{"poly": js, "shape": cdd_terms(r.mass_shape, CDD_SHAPE),
                                 "margins": cdd_terms(r.mass_margin, CDD_MARGIN), "pathology": r.pathology.upper(),
                                 "subtlety": -1, "density": -1} for js in regs]})
    return out


def msynth_records():
    T = pd.read_csv(core.MANIFESTS / "test.csv")
    T = pd.concat([T[T.lesion_present == 1], T[T.lesion_present == 0].drop_duplicates("pixel_sha1")])
    return [{"image": r.image, "root": "msynth", "patient_id": r.phantom_id, "view": "CC", "spacing_mm": core.PX_MM,
             "split": "msynth", "multiplicity": "Single" if r.lesion_present else "Normal",
             "msynth": {"density": r.breast_density, "lesion_density": float(r.lesion_density),
                        "radius_mm": float(r.lesion_radius_mm), "dose_pct": int(r.dose_pct)},
             "lesions": [{"mask": r["mask"], "shape": "N/A", "margins": "N/A", "pathology": "UNKNOWN", "subtlety": -1,
                          "density": -1}] if r.lesion_present else []} for _, r in T.iterrows()]


def inbreast_records():
    ib = fm.dataset_dir("inbreast")
    I = pd.read_csv(fm.RESEARCH / "manifests" / "inbreast" / "images.csv")
    I = I[I.group.isin(["mass", "normal"])]
    return [{"image": str(ib / r.image), "root": "inbreast", "patient_id": r.patient_id, "view": r.view,
             "laterality": r.laterality, "spacing_mm": float(r.spacing_mm), "split": "inbreast", "ib_split": r.split,
             "multiplicity": "Normal" if r.n_mass == 0 else "Single" if r.n_mass == 1 else "Multiple",
             "lesions": [{"mask": str(ib / r["mask"]), "shape": "N/A", "margins": "N/A", "pathology": "UNKNOWN",
                          "subtlety": -1, "density": int(r.acr_density) if r.acr_density == r.acr_density else -1}]
             if r.n_mass else []} for _, r in I.iterrows()]


def records(split):
    if split == "inbreast":
        return inbreast_records()
    if split == "msynth":
        return msynth_records()
    if split == "cdd":
        return cdd_records()
    if split == "dmid":                                # built by prep_dmid.py (grey PNGs, one mask per mass)
        return json.load(open(DMID / "derived_records.json"))
    if split == "vindr":                               # built by prep_vindr.py (DICOM paths, ellipse masks from boxes)
        return json.load(open("/data/1TB/breasts/vindr-mammo/derived/records.json"))
    if split == "tompei":                              # built by prep_tompei.py (annotation-to-DICOM matching, labels)
        return json.load(open("/data/1TB/breasts/tompei-cmmd/derived_records.json"))
    if split == "test":
        P = pd.read_csv(P0 / "per_lesion_tcbis.csv").rename(columns={"mask_file": "mask"})
    else:
        P = pd.read_csv(MAN / "mass_train_lesions.csv")
        bad = set(P.image[P["mask"].isna()])
        P = P[~P.image.isin(bad)]
        sp = pd.read_csv(MAN / "spacing.csv").set_index("image").spacing_mm
        P["spacing_mm"] = sp.loc[P.image].to_numpy()
    P = P[P.spacing_mm.notna()]
    return [{"image": img, "patient_id": g.patient_id.iloc[0], "view": g.view.iloc[0],
             "spacing_mm": float(g.spacing_mm.iloc[0]),
             "lesions": [{"mask": r["mask"], "shape": str(r["mass_shape"]), "margins": str(r["mass_margins"]),
                          "pathology": r["pathology"], "subtlety": int(r["subtlety"]),
                          "density": int(r["breast_density"])} for _, r in g.iterrows()]}
            for img, g in P.groupby("image", sort=True)]


def poly_mask(js, shape):
    g = json.loads(js)
    if g.get("name") == "circle":
        m = np.zeros(shape, np.uint8)
        cv2.circle(m, (int(g["cx"]), int(g["cy"])), int(g["r"]), 1, -1)
    elif g.get("name") == "ellipse":
        m = np.zeros(shape, np.uint8)
        cv2.ellipse(m, (int(g["cx"]), int(g["cy"])), (int(g["rx"]), int(g["ry"])), float(g.get("theta", 0)) * 180 / np.pi,
                    0, 360, 1, -1)
    elif g.get("name") == "rect":
        m = np.zeros(shape, np.uint8)
        m[int(g["y"]):int(g["y"] + g["height"]), int(g["x"]):int(g["x"] + g["width"])] = 1
    else:
        pts = np.stack([g["all_points_x"], g["all_points_y"]], 1).astype(np.int32)
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, [pts], 1)
    return m > 0


def load(r):
    if r.get("root") == "msynth":                      # already A's frame; crop to the stored breast mask's box
        bm = core.load_mask(core.breast_mask_path(r["image"]))
        ys, xs = np.nonzero(bm)
        t, b, l, rr = 0, ys.max() + 1, xs.min(), xs.max() + 1
        les = [core.load_mask(L["mask"])[t:b, l:rr] for L in r["lesions"]]
        return r | {"_bm": bm[t:b, l:rr]}, core.load_msynth(r["image"])[t:b, l:rr], les
    root = {"cdd": CDD, "cmmd": fm.dataset_dir("cmmd"), "dmid": DMID}.get(r.get("root"), CBIS)
    img = rc.read_image(root / r["image"])
    g, crop, _ = rc.frame_geom(img, r["spacing_mm"])
    cr = cv2.resize(crop.astype(np.float32), (g["nw"], g["nh"]),
                    interpolation=cv2.INTER_AREA if g["s"] < 1 else cv2.INTER_LINEAR)
    cr = np.ascontiguousarray(np.rot90(cr, -1))
    les = []
    for L in r["lesions"]:
        if "poly" in L:
            les.append(rc.mask_to_frame(poly_mask(L["poly"], img.shape), g))
            continue
        m = rc.read_image(root / L["mask"]) > 0              # dmid / vindr masks (and vindr images) are absolute paths
        les.append(rc.mask_to_frame(m, g) if m.shape == tuple(g["orig_shape"]) else None)
    return r, cr, les


def peaks(z, bm, k):
    H, W = z.shape
    cov = np.pad(bm.astype(np.float32), ((0, H * OS - bm.shape[0]), (0, W * OS - bm.shape[1])))
    cov = cov.reshape(H, OS, W, OS).mean((1, 3))
    zz = np.where(cov > 0.5, z, -np.inf)
    sep = 10.0 / (OS * PX)
    acc = []
    for o in np.argsort(zz.ravel())[::-1]:
        if not np.isfinite(zz.flat[o]) or len(acc) >= k:
            break
        r, c = divmod(int(o), W)
        if all((r - a) ** 2 + (c - b) ** 2 >= sep ** 2 for a, b, _ in acc):
            acc.append((r, c, float(z[r, c])))
    return acc


def main(split, k=5, cands_only=False):
    out = OUT / split
    (out / "frames").mkdir(parents=True, exist_ok=True)
    extra = []                                    # --cands K: top-K candidates only, frames/index untouched
    net = core.load_model()
    D = records(split)
    rows = []
    s = PX / PX2
    with get_context("spawn").Pool(6) as pool:
        for i, (r, cr, les) in enumerate(pool.imap(load, D, chunksize=2)):
            if min(cr.shape) < fm.PATCH or any(L is None for L in les):
                continue
            if r.get("root") in ("cdd", "cmmd", "dmid", "vindr", "msynth", "inbreast") and les:  # external sets: keep mass-sized regions (2-30 mm radius)
                keep = [k for k, L in enumerate(les) if 2.0 <= np.sqrt(L.sum() / np.pi) * PX <= 30.0]
                r = r | {"lesions": [r["lesions"][k] for k in keep], "n_regions_raw": len(les)}
                les = [les[k] for k in keep]
                if not les:
                    continue
            bm = r.pop("_bm") if "_bm" in r else rc.breast_mask(cr)
            x, bg = core.standardise(cr, bm)
            z = core.cell_logits(net, x, bg)
            hz = [cv2.dilate(L.astype(np.uint8), fm.disk(HIT_MM / PX)).astype(bool) for L in les]
            H, W = cr.shape
            h2, w2 = int(round(H * s)), int(round(W * s))
            v = cr[bm]
            lo, hi = np.percentile(v, [1, 99.5])
            u8 = np.clip((cr - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
            u8[~bm] = 0
            f8 = cv2.resize(u8, (w2, h2), interpolation=cv2.INTER_AREA)
            bm2 = cv2.resize(bm.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST).astype(bool)
            les2 = [cv2.resize(L.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST).astype(bool) for L in les]
            cands = []
            for rr, cc, zv in peaks(z, bm, k):
                ay, ax = min(rr * OS + OS // 2, H - 1), min(cc * OS + OS // 2, W - 1)
                cands.append({"y": round(ay * s, 1), "x": round(ax * s, 1), "z": zv,
                              "hits": [int(h[ay, ax]) for h in hz]})
            if cands_only:
                extra.append({"idx": i, "image": r["image"], "cands": cands})
                if i % 100 == 0:
                    print(f"{i}/{len(D)}", flush=True)
                continue
            far = np.zeros_like(bm2)
            for L in les2:
                far |= L
            far = cv2.dilate(far.astype(np.uint8), fm.disk(SEP_MM / PX2)).astype(bool)
            inner = cv2.erode(bm2.astype(np.uint8), fm.disk(10 / PX2)).astype(bool) & ~far
            ys, xs = np.nonzero(inner)
            rng = np.random.default_rng(i)
            rand = [{"y": int(ys[j]), "x": int(xs[j])} for j in rng.choice(len(ys), min(4, len(ys)), replace=False)] \
                if len(ys) else []
            lrows = []
            for L, L2, meta in zip(les, les2, r["lesions"]):
                yy, xx = np.nonzero(L2)
                lrows.append({k: meta[k] for k in ("shape", "margins", "pathology", "subtlety", "density", "label") if k in meta} |
                             {"r_eq_mm": float(np.sqrt(L.sum() / np.pi) * PX), "cy": float(yy.mean()) if len(yy) else None,
                              "cx": float(xx.mean()) if len(xx) else None,
                              "bbox": [int(yy.min()), int(xx.min()), int(yy.max()), int(xx.max())] if len(yy) else None})
            f = out / "frames" / f"{i:05d}.npz"
            np.savez_compressed(f, img=f8, breast=bm2, lesions=np.stack(les2) if les2 else np.zeros((0, h2, w2), bool))
            rows.append({k: r[k] for k in ("multiplicity", "split", "n_regions_raw", "laterality", "msynth", "ib_split") if k in r} |
                        {"idx": i, "frame": str(f), "image": r["image"], "patient_id": r["patient_id"], "view": r["view"],
                         "hw": [h2, w2], "z_max": cands[0]["z"] if cands else None, "cands": cands, "rand": rand,
                         "lesions": lrows})
            if i % 50 == 0:
                print(f"{i}/{len(D)}", flush=True)
    if cands_only:
        with open(out / f"cands_k{k}.jsonl", "w") as fo:
            for row in extra:
                fo.write(json.dumps(row) + "\n")
        print(f"{split}: wrote top-{k} candidates for {len(extra)} images")
        return
    with open(out / "index.jsonl", "w") as fo:
        for row in rows:
            fo.write(json.dumps(row) + "\n")
    h1 = np.mean([any(r["cands"][0]["hits"]) for r in rows if r["cands"] and r["lesions"]])
    h3 = np.mean([any(any(c["hits"]) for c in r["cands"][:3]) for r in rows if r["lesions"]])
    print(f"{split}: images {len(rows)}, lesions {sum(len(r['lesions']) for r in rows)}; A1 top-1 {h1:.3f}, top-3 {h3:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test", "cdd", "tompei", "dmid", "vindr", "msynth", "inbreast"], default="test")
    ap.add_argument("--cands", type=int, default=0, help="only write <split>/cands_k<N>.jsonl with A1's top N")
    a = ap.parse_args()
    main(a.split, a.cands or 5, bool(a.cands))
