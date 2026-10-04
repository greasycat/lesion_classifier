# purpose:     breast (non-air) masks for every deduplicated M-SYNTH image, computed once and shared by
#              round-1 arms A and B (W pixel set = breast pixels; GMIC crop = breast bounding box)
# expectation: the outline of one phantom does not depend on dose or lesion, so its dose-100 masks
#              (one per lesion setting) must agree within 3% in area; a larger spread exits non-zero.
#              Low-dose and dim renders (breast ~30, paddle ~1) threshold less cleanly, which is why
#              every image gets its phantom's dose-100 mask; their own-threshold IoU is logged in qc
# created:     2026-10-03
"""Breast masks for M-SYNTH (round-1 plan, phase 0; design B 'preprocessing').

Image layout (1500 x 3000 uint16, chest wall on the top edge, nipple pointing down): the breast
sits on a near-constant 'paddle' plateau, flanked by noisy direct-exposure bands. Rule:
  1. clip the single 65535 hot pixel to 0;
  2. 15x15 box blur;
  3. paddle level P = mode of the rounded blurred values >= 3 (the plateau is the largest flat
     region; values < 3 are the noise bands);
  4. breast = blurred > P + max(0.5 P, 6), 15x15 opening, largest 8-connected component,
     holes filled.

Mask per phantom: pixelwise majority vote over the phantom's dose-100 masks (6 lesion settings,
high SNR), written for every image of that phantom (all doses). qc also records each image's own
threshold mask IoU with the phantom mask (low-dose renders leak into the noise bands).

Writes <msynth>/breast_masks/<image path minus 'images/' and '/image.png'>.png (uint8 0/255,
image-aligned) and manifests/msynth/breast_masks_qc.csv.
Run:  uv run python scripts/prep/msynth_breast_masks.py [--workers 16]
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402

ROOT = dataset_dir("msynth")
OUT = ROOT / "breast_masks"
TOL = 0.03


def mask_path(image_rel):
    """'images/ld1.0/dose100/r5mm/dense/001/image.png' -> 'breast_masks/ld1.0/dose100/r5mm/dense/001.png'."""
    p = Path(image_rel)
    return Path("breast_masks").joinpath(*p.parent.parts[1:]).with_suffix(".png")


def _mask_at(sm, floor):
    v = np.rint(sm[sm >= floor]).astype(np.int64)
    P = float(np.bincount(v).argmax())
    T = P + max(0.5 * P, 6.0)
    b = cv2.morphologyEx((sm > T).astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n < 2:
        return None, P, T
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return ndimage.binary_fill_holes(lab == k), P, T


def breast_mask(im):
    """Returns (mask, paddle level, threshold, dim_render flag).

    A few renders are dim (breast ~30, paddle ~1): the >=3 mode then lands on the breast and the
    mask is empty or tiny. For those the mode is retaken over all blurred values >= 0.5.
    """
    im = im.astype(np.float32)
    im[im >= 65535] = 0
    sm = cv2.blur(im, (15, 15))
    m, P, T = _mask_at(sm, 3)
    if m is None or m.mean() < 0.05:
        m, P, T = _mask_at(sm, 0.5)
        return m, P, T, True
    return m, P, T, False


def own_mask(rel):
    im = cv2.imread(str(ROOT / rel), cv2.IMREAD_UNCHANGED)
    m, P, T, dim = breast_mask(im)
    return rel, np.packbits(m), P, T, dim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    df = pd.read_csv(PROJECT / "manifests" / "msynth" / "images.csv")
    shape = (1500, 3000)
    with Pool(a.workers) as pool:
        res = pool.map(own_mask, list(df.image), chunksize=8)
    own = {r[0]: r for r in res}
    rows, bad = [], []
    for pid, g in df.groupby("phantom_id"):
        hd = [np.unpackbits(own[x][1])[: shape[0] * shape[1]].reshape(shape) for x in g[g.dose_pct == 100].image]
        areas = [m.sum() for m in hd]
        if max(areas) / min(areas) > 1 + TOL:
            bad.append((pid, max(areas) / min(areas)))
        pm = (np.mean(hd, axis=0) >= 0.5)
        ys, xs = np.nonzero(pm)
        for x in g.image:
            dst = ROOT / mask_path(x)
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), pm.astype(np.uint8) * 255)
            om = np.unpackbits(own[x][1])[: shape[0] * shape[1]].reshape(shape).astype(bool)
            iou = (om & pm).sum() / max((om | pm).sum(), 1)
            rows.append({"image": x, "phantom_id": pid, "breast_mask": str(mask_path(x)),
                         "paddle_level": own[x][2], "threshold": own[x][3], "dim_render": own[x][4],
                         "own_mask_iou": round(float(iou), 4), "area_px": int(pm.sum()),
                         "n_dose100_masks": len(hd), "dose100_area_spread": round(max(areas) / min(areas), 4),
                         "bbox": [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1]})
    qc = pd.DataFrame(rows)
    qc.to_csv(PROJECT / "manifests" / "msynth" / "breast_masks_qc.csv", index=False)
    print(qc.own_mask_iou.describe())
    print("own-threshold IoU < 0.95:", int((qc.own_mask_iou < 0.95).sum()), "dim renders:", int(qc.dim_render.sum()))
    print("dose-100 spread > tol:", bad)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
