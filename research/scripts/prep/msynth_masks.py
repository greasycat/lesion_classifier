"""Binary lesion masks for M-SYNTH from the published segmentation projections.

Purpose: pixel ground truth for map calibration (round-1 plan, phases 2-4).

Why not the official recipe: msynth-release examples/load_segmentation thresholds
frame 0 at > 42 after a mean +/- 2 SD clip inside bounds_<density>.npy. On this
release that gives an empty mask inside the bounds (checked on 16 cases, all
densities and radii) and speckle without them. The seg frames are a noisy projection
of the lesion alone (lesion core ~30, background ~7-9, both frames nearly equal), so
the mask is taken locally instead:

  1. window of +/- 4 lesion radii around the published .loc (row, col);
  2. Gaussian smoothing (sigma 3 px) of frame 0;
  3. threshold halfway between the core median (r < 0.4 R) and an annulus median
     (2R < r < 3.5R);
  4. the connected component containing the .loc point, holes filled.

Validated on 64 cases (8 per density x radius): area 0.90-1.02 of the nominal
disk pi*R^2, centroid within 0.25 mm of .loc, never touching the window edge.
Every mask is re-checked here and written with its QC numbers; a case failing a
check is listed and the script exits non-zero (masks for passing cases are kept).

Reads  <msynth>/masks/<density>/r<R>mm/<case>/{seg.npz, info.json}   (scripts/msynth/download.py --masks)
Writes <msynth>/masks_binary/<density>/r<R>mm/<case:03d>.png        uint8 0/255, 1500 x 3000, image-aligned
       <msynth>/masks_binary/qc.csv
One mask serves every dose and lesion density of that (density, radius, case).
"""

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import dataset_dir  # noqa: E402

PX_MM = 0.085
SIGMA = 3
WINDOW_R = 4            # half-window, in lesion radii
CORE_R = 0.4            # core disk, in lesion radii
ANNULUS = (2.0, 3.5)    # background annulus, in lesion radii
AREA_OK = (0.8, 1.2)    # mask area / (pi R^2)
CENTROID_MAX_MM = 0.5


def lesion_mask(frame, r, c, radius_mm):
    """Binary mask (full frame) and QC numbers for one lesion."""
    rp = int(round(radius_mm / PX_MM))
    w = WINDOW_R * rp
    r0, r1 = max(r - w, 0), min(r + w, frame.shape[0])
    c0, c1 = max(c - w, 0), min(c + w, frame.shape[1])
    win = ndimage.gaussian_filter(frame[r0:r1, c0:c1].astype(np.float32), SIGMA)
    yy, xx = np.mgrid[r0:r1, c0:c1]
    dist = np.hypot(yy - r, xx - c)
    core = float(np.median(win[dist < CORE_R * rp]))
    bg = float(np.median(win[(dist > ANNULUS[0] * rp) & (dist < ANNULUS[1] * rp)]))
    th = bg + 0.5 * (core - bg)
    lab, _ = ndimage.label(win > th)
    comp = lab[r - r0, c - c0]
    m = np.zeros(frame.shape, bool)
    if comp:
        m[r0:r1, c0:c1] = ndimage.binary_fill_holes(lab == comp)
    ys, xs = np.nonzero(m)
    area_ratio = m.sum() / (np.pi * rp ** 2)
    off_mm = float(np.hypot(ys.mean() - r, xs.mean() - c) * PX_MM) if len(ys) else float("inf")
    edge = bool(len(ys)) and (ys.min() == r0 or ys.max() == r1 - 1 or xs.min() == c0 or xs.max() == c1 - 1)
    return m, {"area_px": int(m.sum()), "area_ratio": round(float(area_ratio), 4),
               "centroid_offset_mm": round(off_mm, 4), "touches_window": edge,
               "core": round(core, 3), "background": round(bg, 3), "threshold": round(th, 3)}


def process(src, dst_root):
    info = json.loads((src / "info.json").read_text())
    frame = np.load(src / "seg.npz")["frames"][0]
    r, c = info["lesion_rc"]
    m, qc = lesion_mask(frame, r, c, info["lesion_radius_mm"])
    dst = dst_root / info["breast_density"] / src.parent.name / f"{info['case']:03d}.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    Image.fromarray((m * 255).astype(np.uint8)).save(tmp, format="PNG", optimize=True)
    os.replace(tmp, dst)
    ok = (AREA_OK[0] <= qc["area_ratio"] <= AREA_OK[1] and qc["centroid_offset_mm"] <= CENTROID_MAX_MM
          and not qc["touches_window"])
    return {"mask": str(dst.relative_to(dst_root.parent)), "phantom_id": info["phantom_id"],
            "breast_density": info["breast_density"], "lesion_radius_mm": info["lesion_radius_mm"],
            "case": info["case"], "lesion_r": r, "lesion_c": c, **qc, "pass": ok}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=None, help="M-SYNTH root (default: config)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    root = a.root or dataset_dir("msynth")
    srcs = sorted(d for d in (root / "masks").glob("*/r*mm/*") if (d / "info.json").exists())
    dst_root = root / "masks_binary"
    print(f"{len(srcs)} segmentation projections -> {dst_root}")
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(process, srcs, [dst_root] * len(srcs), chunksize=8))
    with open(dst_root / "qc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ratios = np.array([r["area_ratio"] for r in rows])
    offs = np.array([r["centroid_offset_mm"] for r in rows])
    bad = [r for r in rows if not r["pass"]]
    print(f"area/disk {ratios.min():.2f}-{ratios.max():.2f} (median {np.median(ratios):.2f}); "
          f"centroid offset max {offs.max():.2f} mm; {len(bad)} failing -> {dst_root / 'qc.csv'}")
    if bad:
        for r in bad[:20]:
            print("  FAIL", r["mask"], r["area_ratio"], r["centroid_offset_mm"], r["touches_window"])
        sys.exit(1)


if __name__ == "__main__":
    main()
