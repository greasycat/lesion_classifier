"""Download M-SYNTH (didsr/msynth) mammograms, lesion coordinates and segmentation projections.

Purpose: training/calibration data for the round-1 plan
(research/mammography-lesion-classification/round-1/plan.md). Adapted from
../modeling/ddm/src/fetch_msynth.py (HTTP range reads, resumable, atomic writes),
widened from the lab's stimulus subset to the whole dataset and extended with the
segmentation projections. The display crop/windowing of ddm/src/crop_msynth.py is
deliberately not reproduced: classifier preprocessing belongs in its own step.

Source layout on the Hub (checked 2026-10-03):
    data/device_data_VICTREPhantoms_spic_<lesion density>/<photons>/<density>/2/<radius>/SIM.zip
        SIM/P2_<radius>_<density>.<seed>.<case>/<case>/DICOM_dm/000.dcm    image (uint16)
        .../projection_DM<case>.raw|.mhd                                     same image, float32, 2 frames
        .../projection_DM<case>.loc                                          lesion "row col z" (odd cases only)
    data/segmentation_masks/<density>/2/<radius>/SIM.zip                     lesion-present cases only
        SIM/P2_<radius>_<density>.<case>/seg/<case>/projection_DM<case>.raw  float32, 2 x 1500 x 3000
One segmentation file per (density, radius, case): it is shared by every dose and
lesion density (the .loc files agree across those folders).

Checked facts the layout below relies on:
  - DICOM pixel data == frame 0 of projection_DM<case>.raw (corr 1.0, same
    orientation), so images are taken from the 4x smaller DICOM and stay
    pixel-aligned with the segmentation projections. Nothing is rotated.
  - Images are 1500 rows x 3000 cols, 0.085 mm pixels.
  - The segmentation .raw is NOT a binary mask. The official example
    (msynth-release examples/load_segmentation) takes frame 0, crops it with
    metadata/bounds_<density>.npy, clips at mean +/- 2 SD and thresholds > 42.
    Without the bounds crop that rule gives speckle, not a lesion. Both frames are
    therefore stored losslessly here and binarisation is left to a separate,
    validated script.

Output (<out> defaults to datasets.msynth in config/datasets.yml, i.e. <data_root>/msynth):
    <out>/images/ld<lesion density>/dose<pct>/r<radius>mm/<density>/<case:03d>/image.png   uint16, DICOM values
    <out>/images/.../<case:03d>/info.json                                                  written last
    <out>/masks/<density>/r<radius>mm/<case:03d>/seg.npz       frames float32 (2, 1500, 3000)  (--masks)
    <out>/masks/.../<case:03d>/info.json
    <out>/metadata/bounds/bounds_<density>.npy                 (--masks)
    <out>/manifest_images.csv, <out>/manifest_masks.csv

Every image info.json carries phantom_id = "<density>_<case>" (one simulated breast
recurs across doses, lesion densities and radii: split by it, never by image) and
pixel_sha1 (lesion-absent images may repeat across folders: dedupe on it).

Resumable: files are written to a temp name and renamed, info.json last, so a rerun
skips finished cases and redoes half-written ones. Failed cases are retried, then
listed. Before downloading, the needed space is estimated and checked against free
disk space (--force to override, --dry-run to only print the plan).

Requires: the project uv environment (pyproject.toml); run with `uv run`.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pydicom
from huggingface_hub import HfFileSystem
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import dataset_dir  # noqa: E402

HUB = "datasets/didsr/msynth"
DATA = f"{HUB}/data"
DENSITIES = ("fatty", "scattered", "hetero", "dense")
LESION_DENSITIES = ("1.0", "1.06", "1.1")
RADII = ("5.0", "7.0", "9.0")
DOSE_PCTS = (20, 40, 60, 80, 100)
# Photon counts (folder names) of the five dose levels per density, which are
# 20, 40, 60, 80 and 100 % of the clinically recommended dose.
DOSES = {"fatty": ("4.44e09", "8.88e09", "1.33e10", "1.78e10", "2.22e10"),
         "scattered": ("4.08e09", "8.16e09", "1.22e10", "1.63e10", "2.04e10"),
         "hetero": ("2.04e09", "4.08e09", "6.12e09", "8.16e09", "1.02e10"),
         "dense": ("1.73e09", "3.47e09", "5.20e09", "6.94e09", "8.67e09")}
SHAPE = (1500, 3000)
PIXEL_MM = 0.085
RETRIES = 3
# Rough on-disk sizes for the space check (uint16 PNG of a DICOM; compressed npz of
# two float32 frames). Measured on a handful of cases; refine if they turn out wrong.
EST_IMAGE_MB = 4.5
EST_MASK_MB = 30.0


# --------------------------------------------------------------------- helpers
def photons(density, dose):
    return DOSES[density][DOSE_PCTS.index(dose)]


def image_zip(lesion_density, density, radius, dose):
    return f"{DATA}/device_data_VICTREPhantoms_spic_{lesion_density}/{photons(density, dose)}/{density}/2/{radius}/SIM.zip"


def mask_zip(density, radius):
    return f"{DATA}/segmentation_masks/{density}/2/{radius}/SIM.zip"


def open_remote(path, zip_root):
    """A local copy under zip_root (same paths as the Hub) if given, else the Hub over HTTP."""
    if zip_root:
        return open(Path(zip_root) / path.removeprefix(f"{HUB}/"), "rb")
    return HfFileSystem().open(path, "rb", block_size=1 << 22)


def exists(path, zip_root):
    if zip_root:
        return (Path(zip_root) / path.removeprefix(f"{HUB}/")).exists()
    return HfFileSystem().exists(path)


def write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def png_u16(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def done(d):
    return (d / "info.json").exists()


def index_zip(z):
    """case -> {'folder', 'dcm', 'loc', 'raw'} for every case in an image or mask zip."""
    cases = {}
    for name in z.namelist():
        parts = name.split("/")
        if len(parts) < 4 or name.endswith("/"):
            continue
        case = int(parts[-2]) if parts[-2].isdigit() else int(parts[-3])
        e = cases.setdefault(case, {"folder": parts[1]})
        if name.endswith(".loc"):
            e["loc"] = name
        elif name.endswith("000.dcm"):
            e["dcm"] = name
        elif name.endswith(".raw"):
            e["raw"] = name
    return cases


def parse_loc(z, member):
    vals = [int(v) for v in z.read(member).decode().split()[:3]]
    return vals


# --------------------------------------------------------------------- workers
def save_image(z, job, case, members, out_dir):
    ld, density, radius, dose = job
    ds = pydicom.dcmread(io.BytesIO(z.read(members["dcm"])))
    arr = np.ascontiguousarray(ds.pixel_array)
    if arr.shape != SHAPE:
        raise ValueError(f"unexpected image shape {arr.shape}")
    present = "loc" in members
    loc = parse_loc(z, members["loc"]) if present else None
    d = out_dir
    d.mkdir(parents=True, exist_ok=True)
    (d / "info.json").unlink(missing_ok=True)
    write_atomic(d / "image.png", png_u16(arr))
    info = {"source": "didsr/msynth", "zip": image_zip(ld, density, radius, dose),
            "member": members["dcm"], "sim_folder": members["folder"],
            "phantom_id": f"{density}_{case}", "case": case, "breast_density": density,
            "lesion_present": int(present), "lesion_density": float(ld),
            "lesion_radius_mm": float(radius), "dose_pct": dose,
            "dose_photons": photons(density, dose),
            # .loc as published; read as (row, col, z) in this unrotated frame, the
            # convention ddm/src/fetch_msynth.py validated visually.
            "loc_raw": loc, "lesion_rc": loc[:2] if loc else None,
            "shape_rc": list(arr.shape), "pixel_spacing_mm": PIXEL_MM, "dtype": str(arr.dtype),
            "pixel_sha1": hashlib.sha1(arr.tobytes()).hexdigest(),
            "orientation": "as stored in DICOM; identical to frame 0 of projection_DM*.raw"}
    write_atomic(d / "info.json", json.dumps(info).encode())


def save_mask(z, job, case, members, out_dir):
    density, radius = job
    frames = np.frombuffer(z.read(members["raw"]), "<f4").reshape(2, *SHAPE)
    loc = parse_loc(z, members["loc"]) if "loc" in members else None
    d = out_dir
    d.mkdir(parents=True, exist_ok=True)
    (d / "info.json").unlink(missing_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, frames=frames)
    write_atomic(d / "seg.npz", buf.getvalue())
    info = {"source": "didsr/msynth", "zip": mask_zip(density, radius), "member": members["raw"],
            "phantom_id": f"{density}_{case}", "case": case, "breast_density": density,
            "lesion_radius_mm": float(radius), "loc_raw": loc, "lesion_rc": loc[:2] if loc else None,
            "frames_shape": list(frames.shape), "dtype": "float32",
            "applies_to": "every dose and lesion density of this (density, radius, case)",
            "binarisation": "not applied; official recipe: frame 0, crop with bounds_<density>.npy, "
                            "clip mean +/- 2 SD, > 42 (msynth-release examples/load_segmentation)"}
    write_atomic(d / "info.json", json.dumps(info).encode())


def run_zip(zip_path, jobs, zip_root, workers, writer, label):
    """Run writer(z, job, case, members, out_dir) for each (job, case, out_dir) in jobs, one zip handle per thread."""
    if not jobs:
        return []
    local = threading.local()
    with open_remote(zip_path, zip_root) as f:
        index = index_zip(zipfile.ZipFile(f))

    def work(job, case, out_dir):
        if case not in index:
            raise RuntimeError(f"{label} case {case}: not in zip")
        for attempt in range(1, RETRIES + 1):
            try:
                if getattr(local, "z", None) is None:
                    local.z = zipfile.ZipFile(open_remote(zip_path, zip_root))
                return writer(local.z, job, case, index[case], out_dir)
            except Exception as e:  # network or decode error: retry on a fresh handle
                local.z = None
                if attempt == RETRIES:
                    raise RuntimeError(f"{label} case {case}: {e!r}") from e

    failed = []
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, job, case, out_dir) for job, case, out_dir in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except RuntimeError as e:
                failed.append(str(e))
                print(f"  FAILED {e}", flush=True)
            if n % 50 == 0 or n == len(futs):
                print(f"  {label}: {n}/{len(futs)}", flush=True)
    return failed


def case_ids(zip_path, zip_root, limit, lesion_only=False):
    with open_remote(zip_path, zip_root) as f:
        idx = index_zip(zipfile.ZipFile(f))
    ids = sorted(c for c, m in idx.items() if ("dcm" in m or "raw" in m) and (not lesion_only or "loc" in m))
    return ids[:limit] if limit else ids


# --------------------------------------------------------------------- manifests
def write_manifest(root, path, fields):
    rows = []
    for info_path in sorted(root.rglob("info.json")):
        info = json.loads(info_path.read_text())
        row = {k: info.get(k) for k in fields}
        row["path"] = str(info_path.parent.relative_to(root.parent))
        rows.append(row)
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", *fields])
        w.writeheader()
        for r in rows:
            r = {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()}
            w.writerow(r)
    print(f"manifest: {len(rows)} rows -> {path}")


IMAGE_FIELDS = ("phantom_id", "case", "breast_density", "lesion_present", "lesion_density",
                "lesion_radius_mm", "dose_pct", "lesion_rc", "pixel_sha1")
MASK_FIELDS = ("phantom_id", "case", "breast_density", "lesion_radius_mm", "lesion_rc")


# --------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=None,
                   help="output root (default: datasets.msynth from config/datasets.yml)")
    p.add_argument("--zip-root", type=Path, default=None,
                   help="read zips from a local copy (hf download, same paths as the Hub)")
    p.add_argument("--lesion-density", nargs="+", default=list(LESION_DENSITIES), choices=LESION_DENSITIES)
    p.add_argument("--radius", nargs="+", default=list(RADII), choices=RADII, help="lesion radius, mm")
    p.add_argument("--dose", nargs="+", type=int, default=list(DOSE_PCTS), choices=DOSE_PCTS,
                   help="%% of the clinical dose")
    p.add_argument("--density", nargs="+", default=list(DENSITIES), choices=DENSITIES)
    p.add_argument("--limit", type=int, default=0, help="cases per zip (0 = all 300)")
    p.add_argument("--phantoms", type=Path, default=None,
                   help="CSV with phantom_id (<density>_<case>) [and split]; fetch only these phantoms")
    p.add_argument("--split", default=None, help="with --phantoms: keep only rows of this split (e.g. test)")
    p.add_argument("--masks", action="store_true", help="also fetch segmentation projections + bounds")
    p.add_argument("--no-images", action="store_true", help="skip images (e.g. masks only)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--dry-run", action="store_true", help="print the plan and space estimate, fetch nothing")
    p.add_argument("--force", action="store_true", help="skip the free-space check")
    a = p.parse_args()
    a.out = a.out or dataset_dir("msynth")
    keep = None
    if a.phantoms:
        rows = list(csv.DictReader(open(a.phantoms)))
        keep = {r["phantom_id"] for r in rows if a.split is None or r.get("split") == a.split}
        print(f"phantom filter: {len(keep)} phantoms from {a.phantoms}" + (f" (split={a.split})" if a.split else ""))

    image_root, mask_root = a.out / "images", a.out / "masks"

    # Plan: which zips exist (the grid is ragged: e.g. 9 mm only for some densities).
    image_zips, mask_zips, missing = [], [], []
    if not a.no_images:
        for ld in a.lesion_density:
            for density in a.density:
                for radius in a.radius:
                    for dose in a.dose:
                        zp = image_zip(ld, density, radius, dose)
                        (image_zips if exists(zp, a.zip_root) else missing).append(
                            ((ld, density, radius, dose), zp))
    if a.masks:
        for density in a.density:
            for radius in a.radius:
                zp = mask_zip(density, radius)
                (mask_zips if exists(zp, a.zip_root) else missing).append(((density, radius), zp))

    per_zip = a.limit or 300
    n_img = len(image_zips) * per_zip
    n_mask = len(mask_zips) * (per_zip // 2 if not a.limit else per_zip)
    need_gb = (n_img * EST_IMAGE_MB + n_mask * EST_MASK_MB) / 1024
    a.out.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(a.out).free / 1024**3
    print(f"image zips: {len(image_zips)} (~{n_img} images), mask zips: {len(mask_zips)} (~{n_mask} masks)")
    print(f"estimated size ~{need_gb:.0f} GB (before skipping finished cases); free {free_gb:.0f} GB at {a.out}")
    for key, zp in missing:
        print(f"  not on the Hub, skipped: {key}")
    if a.dry_run:
        return
    if need_gb > free_gb * 0.9 and not a.force:
        sys.exit(f"not enough free space (need ~{need_gb:.0f} GB, have {free_gb:.0f} GB); "
                 "narrow the selection or pass --force")

    failed = []
    for (ld, density, radius, dose), zp in image_zips:
        ids = [c for c in case_ids(zp, a.zip_root, a.limit) if keep is None or f"{density}_{c}" in keep]
        base = image_root / f"ld{ld}" / f"dose{dose}" / f"r{float(radius):g}mm" / density
        jobs = [((ld, density, radius, dose), c, base / f"{c:03d}") for c in ids if not done(base / f"{c:03d}")]
        print(f"images ld{ld} dose{dose} r{radius} {density}: {len(ids)} cases, {len(jobs)} to fetch", flush=True)
        failed += run_zip(zp, jobs, a.zip_root, a.workers, save_image, f"ld{ld}/dose{dose}/r{radius}/{density}")

    if a.masks:
        bounds_dir = a.out / "metadata" / "bounds"
        if not bounds_dir.exists():
            with open_remote(f"{DATA}/metadata/bounds.zip", a.zip_root) as f:
                z = zipfile.ZipFile(f)
                bounds_dir.mkdir(parents=True, exist_ok=True)
                for name in z.namelist():
                    if name.endswith(".npy"):
                        write_atomic(bounds_dir / Path(name).name, z.read(name))
        for (density, radius), zp in mask_zips:
            ids = [c for c in case_ids(zp, a.zip_root, a.limit, lesion_only=True)
                   if keep is None or f"{density}_{c}" in keep]
            base = mask_root / density / f"r{float(radius):g}mm"
            jobs = [((density, radius), c, base / f"{c:03d}") for c in ids if not done(base / f"{c:03d}")]
            print(f"masks {density} r{radius}: {len(ids)} cases, {len(jobs)} to fetch", flush=True)
            failed += run_zip(zp, jobs, a.zip_root, a.workers, save_mask, f"mask/{density}/r{radius}")

    if image_root.exists():
        write_manifest(image_root, a.out / "manifest_images.csv", IMAGE_FIELDS)
    if mask_root.exists():
        write_manifest(mask_root, a.out / "manifest_masks.csv", MASK_FIELDS)
    if failed:
        print(f"{len(failed)} cases failed; rerun to retry them:", *failed, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
