# purpose:     inputs for the first multimodal experiment (frozen A1 + off-the-shelf VLM, no training): per image a
#              display view, A1's top-3 candidate regions (box, logit, crop), decoy and background-control crops,
#              and lesion zones for scoring
# expectation: none (data prep). A1 top-1 / top-3 hit rates should match the slope test's identity arm on T-CBIS
# created:     2026-10-11
"""No training or fitting; A1 (models/A1_centre.pt) is run as-is.

Split test = T-CBIS Mass-Test (round-2 phase-0 lesion table, mis-sized masks excluded): 348 images, 365 masses.
Split dev  = 8 CBIS Mass-Training images, used only to check the prompt/parse loop (no lesion scoring).

Geometry: A1 sees the breast-standardised frame (0.085 mm, chest wall on top). The VLM sees the same frame rotated back
(np.rot90(., 1): chest wall on the left/right as acquired after the content flip), windowed to 8 bit over the breast,
long side 1024 px. Boxes are given in Qwen-style relative coordinates 0..1000 of that view.
Candidates: greedy A1 cell peaks >= 10 mm apart inside the breast (frequency_misses.peaks_rank rule), top 3.
Crops: 24 mm square at native 0.085 mm, resized to 448 px.
Decoys: 3 random breast locations >= 15 mm from every lesion and every A1 candidate (crop >= 90 % breast).
Background control: one more such location, used to replace the crop of a candidate that hits a lesion.
Hit rule (all arms): predicted point within 4 mm of the lesion mask (~ A1's cell-touches-2.7-mm-dilated-zone rule).

Run:  cd research && PYTHONPATH=../third_party/GMIC uv run --project .. --with pydicom --with scikit-learn \\
        --with scipy --with pandas python scripts/mm/prep_inputs.py [--split test|dev]
Out:  <cbis>/derived/multimodal_r1/<split>/ (images, index.jsonl); CBIS is public but images stay on the data drive.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eda"))
import frequency_misses as fm  # noqa: E402
from frequency_misses import core, rc  # noqa: E402

CBIS = fm.dataset_dir("cbis_ddsm")
P0 = fm.RESEARCH / "experiments" / "mammography-lesion-classification-r2-phase0"
OUT = CBIS / "derived" / "multimodal_r1"
PX, OS = fm.PX, fm.OS
LONG = 1024
CROP_MM, CROP_PX = 24.0, 448
HIT_MM = 4.0
SEP_MM = 15.0


def records(split):
    if split == "test":
        P = pd.read_csv(P0 / "per_lesion_tcbis.csv")
        return [{"image": img, "patient_id": g.patient_id.iloc[0], "view": g.view.iloc[0],
                 "laterality": g.laterality.iloc[0], "spacing_mm": float(g.spacing_mm.iloc[0]),
                 "lesions": [{"mask": r.mask_file, "shape": r.mass_shape, "margins": r.mass_margins,
                              "pathology": r.pathology, "subtlety": int(r.subtlety), "density": int(r.breast_density)}
                             for r in g.itertuples()]}
                for img, g in P.groupby("image", sort=True)]
    S = pd.read_csv(fm.RESEARCH / "manifests" / "cbis_ddsm" / "spacing.csv")
    S = S[S.split == "Mass-Training"].sample(8, random_state=0)
    return [{"image": r.image, "patient_id": r.patient_id, "view": r.view, "laterality": r.laterality,
             "spacing_mm": float(r.spacing_mm), "lesions": []} for r in S.itertuples()]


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


def main(split):
    out = OUT / split
    out.mkdir(parents=True, exist_ok=True)
    net = core.load_model()
    D = records(split)
    rows = []
    for i, r in enumerate(D):
        img = rc.read_image(CBIS / r["image"])
        g, crop, _ = rc.frame_geom(img, r["spacing_mm"])
        cr = cv2.resize(crop.astype(np.float32), (g["nw"], g["nh"]),
                        interpolation=cv2.INTER_AREA if g["s"] < 1 else cv2.INTER_LINEAR)
        cr = np.ascontiguousarray(np.rot90(cr, -1))
        if min(cr.shape) < fm.PATCH:
            continue
        bm = rc.breast_mask(cr)
        x, bg = core.standardise(cr, bm)
        z = core.cell_logits(net, x, bg)
        les = []
        for L in r["lesions"]:
            m = rc.read_image(CBIS / L["mask"]) > 0
            les.append(rc.mask_to_frame(m, g))

        # display frame = A frame rotated back; work in display coordinates from here on
        disp = np.ascontiguousarray(np.rot90(cr, 1))
        dbm = np.ascontiguousarray(np.rot90(bm, 1))
        dles = [np.ascontiguousarray(np.rot90(L, 1)) for L in les]
        Hd, Wd = disp.shape
        H = cr.shape[0]

        def to_disp(y, x):          # rot90(a, 1)[i, j] = a[j, W-1-i]  =>  a[y, x] -> (W-1-x, y)
            return cr.shape[1] - 1 - x, y

        v = disp[dbm]
        lo, hi = np.percentile(v, [1, 99.5])
        u8 = np.clip((disp - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        u8[~dbm] = 0
        sc = LONG / max(Hd, Wd)
        full = cv2.resize(u8, (int(round(Wd * sc)), int(round(Hd * sc))), interpolation=cv2.INTER_AREA)
        d = out / f"{i:04d}"
        d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / "full.png"), full)

        half = int(round(CROP_MM / PX / 2))

        def box(cy, cx, hw=half):
            return [round(1000 * max(cx - hw, 0) / Wd), round(1000 * max(cy - hw, 0) / Hd),
                    round(1000 * min(cx + hw, Wd - 1) / Wd), round(1000 * min(cy + hw, Hd - 1) / Hd)]

        def save_crop(cy, cx, name):
            p = np.zeros((2 * half, 2 * half), np.uint8)
            y0, x0 = cy - half, cx - half
            ys, xs = max(y0, 0), max(x0, 0)
            ye, xe = min(y0 + 2 * half, Hd), min(x0 + 2 * half, Wd)
            p[ys - y0:ye - y0, xs - x0:xe - x0] = u8[ys:ye, xs:xe]
            cv2.imwrite(str(d / name), cv2.resize(p, (CROP_PX, CROP_PX), interpolation=cv2.INTER_LINEAR))

        hitzone = [cv2.dilate(L.astype(np.uint8), fm.disk(HIT_MM / PX)).astype(bool) for L in dles]
        avoid = np.zeros_like(dbm)
        for L in dles:
            avoid |= L

        cands = []
        for k, (rr, cc, zv) in enumerate(peaks(z, bm, 3)):
            ay, ax = min(rr * OS + OS // 2, H - 1), min(cc * OS + OS // 2, cr.shape[1] - 1)
            cy, cx = to_disp(ay, ax)
            save_crop(cy, cx, f"cand{k + 1}.png")
            cands.append({"k": k + 1, "cy": int(cy), "cx": int(cx), "z": zv, "box": box(cy, cx),
                          "hits": [int(hz[cy, cx]) for hz in hitzone]})
            avoid[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = True

        # random breast locations clear of lesions and candidates: 3 decoys + 1 background control
        far = cv2.dilate(avoid.astype(np.uint8), fm.disk(SEP_MM / PX)).astype(bool)
        inner = cv2.erode(dbm.astype(np.uint8), np.ones((2 * half, 2 * half), np.uint8)) > 0  # crop fully in breast
        ok = inner & ~far
        if ok.sum() < 4:
            ok = (cv2.erode(dbm.astype(np.uint8), np.ones((half, half), np.uint8)) > 0) & ~far
        rng = np.random.default_rng(i)
        ys, xs = np.nonzero(ok)
        decoys = []
        for _ in range(4000):
            if len(decoys) == 4 or not len(ys):
                break
            j = rng.integers(len(ys))
            cy, cx = int(ys[j]), int(xs[j])
            if all((cy - a) ** 2 + (cx - b) ** 2 >= (SEP_MM / PX) ** 2 for a, b in [(q["cy"], q["cx"]) for q in decoys]):
                decoys.append({"cy": cy, "cx": cx, "box": box(cy, cx)})
        for k, q in enumerate(decoys):
            save_crop(q["cy"], q["cx"], f"decoy{k + 1}.png" if k < 3 else "bgctrl.png")

        # zones for scoring, at full-view resolution
        zones = np.stack([cv2.resize(hz.astype(np.uint8), full.shape[::-1], interpolation=cv2.INTER_NEAREST)
                          for hz in hitzone]) if hitzone else np.zeros((0,) + full.shape, np.uint8)
        lbox = []
        for L in dles:
            yy, xx = np.nonzero(L)
            lbox.append([round(1000 * xx.min() / Wd), round(1000 * yy.min() / Hd),
                         round(1000 * xx.max() / Wd), round(1000 * yy.max() / Hd)])
        np.savez_compressed(d / "zones.npz", zones=zones, breast=cv2.resize(dbm.astype(np.uint8), full.shape[::-1],
                                                                            interpolation=cv2.INTER_NEAREST))
        z_bm = z[np.pad(bm, ((0, z.shape[0] * OS - H), (0, z.shape[1] * OS - cr.shape[1]))).reshape(
            z.shape[0], OS, z.shape[1], OS).mean((1, 3)) > 0.5]
        rows.append({"idx": i, "dir": str(d), "image": r["image"], "patient_id": r["patient_id"], "view": r["view"],
                     "laterality": r["laterality"], "disp_hw": [Hd, Wd], "full_hw": list(full.shape),
                     "mm_per_full_px": PX / sc, "z_max": float(z_bm.max()), "cands": cands, "decoys": decoys[:3],
                     "bgctrl": decoys[3] if len(decoys) > 3 else None,
                     "lesions": [L | {"r_eq_mm": float(np.sqrt(m.sum() / np.pi) * PX), "box": b}
                                 for L, m, b in zip(r["lesions"], dles, lbox)]})
        if i % 25 == 0:
            print(f"{i}/{len(D)}", flush=True)
    with open(out / "index.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    n = sum(bool(r["lesions"]) for r in rows)
    if n:
        h1 = np.mean([any(r["cands"][0]["hits"]) for r in rows if r["lesions"] and r["cands"]])
        h3 = np.mean([any(any(c["hits"]) for c in r["cands"]) for r in rows if r["lesions"]])
        print(f"images {len(rows)}; A1 top-1 image hit {h1:.3f}; top-3 {h3:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    main(ap.parse_args().split)
