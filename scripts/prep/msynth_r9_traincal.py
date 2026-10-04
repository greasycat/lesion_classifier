# purpose:     manifests of M-SYNTH lesion radius 9 mm renders of TRAIN and CAL phantoms for round-2 carry-over
#              C1b (add r9 to training and calibration; research/mammography-lesion-classification/round-2/plan.md),
#              plus breast masks for the new image paths (shared phantom-mask convention of round 1)
# expectation: every r9_train image belongs to a train-split phantom and every r9_cal image to a cal-split
#              phantom (else abort, nothing written); no test phantom appears (test-phantom r9 stays the unseen
#              set U1); every lesion mask exists and passed scripts/prep/msynth_masks.py QC; lesion-absent r9
#              images are pixel-identical to existing train/cal negatives of the same phantom and dose (reported
#              in the summary, so a union with train.csv/cal.csv must dedupe on pixel_sha1); a render whose own
#              breast mask differs from its phantom mask by > 3% in area is an anomalous render (2026-10-04:
#              scattered_255 r9 ld1.06/ld1.1, ~10x dimmer than ld1.0, same anatomy) and is EXCLUDED and listed in
#              the summary, not silently kept; the existing split
#              files (train.csv, cal.csv, test.csv, phantoms.csv, ...) are not modified
# created:     2026-10-04
"""M-SYNTH r9 manifests for train and cal phantoms (round-2 C1b).

Rows come from <msynth>/manifest_images.csv with lesion_radius_mm == 9 (downloaded with
scripts/msynth/download.py --lesion-density 1.0 1.06 1.1 --radius 9.0 --dose 100
--density fatty scattered --masks --phantoms manifests/msynth/phantoms.csv --split train|cal).
Dedup as in round 1 (msynth_splits.dedupe): one lesion-absent image per (phantom, dose).
Columns are exactly those of manifests/msynth/train.csv; `split` is the phantom split
(train / cal), so the files can be concatenated with train.csv / cal.csv.

Writes manifests/msynth/{r9_train,r9_cal}.csv, r9_traincal_summary.json,
r9_traincal_breast_masks_qc.csv (+ .meta.toml sidecars) and <msynth>/breast_masks/<new path>.png.
Run:  uv run python scripts/prep/msynth_r9_traincal.py [--workers 16]
"""

import argparse
import datetime
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import PROJECT, dataset_dir  # noqa: E402
from msynth_breast_masks import TOL, mask_path  # noqa: E402
from msynth_splits import dedupe  # noqa: E402
from msynth_unseen import COLS, own_mask  # noqa: E402

import cv2  # noqa: E402

ROOT = dataset_dir("msynth")
MAN = PROJECT / "manifests" / "msynth"
SPLITS = ("train", "cal")


def sidecar(path, purpose, expectation):
    Path(str(path) + ".meta.toml").write_text(
        f'purpose     = "{purpose}"\nexpectation = "{expectation}"\n'
        f"created     = {datetime.date.today().isoformat()}\n"
        'produced_by = "scripts/prep/msynth_r9_traincal.py"\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    raw = pd.read_csv(ROOT / "manifest_images.csv")
    ph = pd.read_csv(MAN / "phantoms.csv").set_index("phantom_id").split
    known = pd.read_csv(MAN / "images.csv")
    qc_les = pd.read_csv(ROOT / "masks_binary" / "qc.csv").set_index("mask")

    r9 = raw[raw.lesion_radius_mm == 9].copy()
    r9["phantom_split"] = r9.phantom_id.map(ph)
    summary = {"r9_raw_rows_by_phantom_split": {str(k): int(v) for k, v in
                                                r9.phantom_split.value_counts(dropna=False).items()},
               "sets": {}}
    sets = {}
    for split in SPLITS:
        d = dedupe(r9[r9.phantom_split == split].drop(columns="phantom_split"))
        if not len(d):
            sys.exit(f"ABORT: no r9 images of {split} phantoms in {ROOT / 'manifest_images.csv'}")
        d["image"] = d.path + "/image.png"
        rad = d.lesion_radius_mm.map(lambda r: f"r{r:g}mm")
        m = "masks_binary/" + d.breast_density + "/" + rad + "/" + d.case.map("{:03d}".format) + ".png"
        d["mask"] = m.where(d.lesion_present == 1, "")
        d["split"] = split
        if (d.phantom_id.map(ph) != split).any():
            sys.exit(f"ABORT r9_{split}: phantom split mismatch")
        les = d[d.lesion_present == 1]
        miss = [x for x in les["mask"] if x not in qc_les.index or not bool(qc_les.loc[x, "pass"])]
        if miss:
            sys.exit(f"ABORT r9_{split}: {len(miss)} lesion masks missing or failing QC, e.g. {miss[0]}")
        neg = d[d.lesion_present == 0]
        hit_split = neg.pixel_sha1.map(known.drop_duplicates("pixel_sha1").set_index("pixel_sha1").split)
        sets[split] = d.sort_values("image").reset_index(drop=True)
        summary["sets"][f"r9_{split}"] = {
            "images": len(d), "lesion_present": int(len(les)), "lesion_absent": int(len(neg)),
            "phantoms": int(d.phantom_id.nunique()),
            "lesion_present_phantoms": int(les.phantom_id.nunique()),
            "by_lesion_density": {str(k): int(v) for k, v in les.lesion_density.value_counts().sort_index().items()},
            "by_breast_density": {str(k): int(v) for k, v in d.breast_density.value_counts().items()},
            "lesion_absent_pixel_identical_to_existing": int(hit_split.notna().sum()),
            "lesion_absent_identical_existing_split": {str(k): int(v) for k, v in
                                                       hit_split.value_counts(dropna=False).items()},
            "lesion_present_pixel_identical_to_existing": int(les.pixel_sha1.isin(known.pixel_sha1).sum())}
    assert not (set(sets["train"].phantom_id) & set(sets["cal"].phantom_id))
    assert not (set(pd.concat(sets.values()).phantom_id) & set(ph[ph == "test"].index))

    # breast masks for new paths: copy of the phantom's existing (identical) mask + own-threshold QC
    bqc = pd.read_csv(MAN / "breast_masks_qc.csv")
    ph_mask = bqc.groupby("phantom_id").breast_mask.first().to_dict()
    ph_area = bqc.groupby("phantom_id").area_px.first().to_dict()
    new = pd.concat(sets.values()).drop_duplicates("image")
    with Pool(a.workers) as pool:
        own = {r[0]: r for r in pool.imap_unordered(own_mask, list(new.image), chunksize=4)}
    rows, bad = [], []
    for _, r in new.iterrows():
        src = ROOT / ph_mask[r.phantom_id]
        pm = cv2.imread(str(src), cv2.IMREAD_UNCHANGED) > 0
        dst = ROOT / mask_path(r.image)
        existed = dst.exists()
        if existed:
            if not ((cv2.imread(str(dst), cv2.IMREAD_UNCHANGED) > 0) == pm).all():
                sys.exit(f"ABORT: existing breast mask {dst} differs from its phantom mask {src}")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        om = np.unpackbits(own[r.image][1])[: pm.size].reshape(pm.shape).astype(bool)
        iou = float((om & pm).sum() / max((om | pm).sum(), 1))
        area_ratio = float(om.sum() / pm.sum())
        if abs(area_ratio - 1) > TOL:  # all r9 train/cal renders are dose 100
            bad.append((r.image, round(area_ratio, 4)))
        rows.append({"image": r.image, "phantom_id": r.phantom_id, "breast_mask": str(mask_path(r.image)),
                     "copied_from": ph_mask[r.phantom_id], "existed": existed, "paddle_level": own[r.image][2],
                     "threshold": own[r.image][3], "dim_render": own[r.image][4], "own_mask_iou": round(iou, 4),
                     "own_over_phantom_area": round(area_ratio, 4), "area_px": int(pm.sum()),
                     "phantom_area_px_qc": int(ph_area[r.phantom_id])})
    qc = pd.DataFrame(rows)
    summary["breast_masks"] = {"new_mask_files": int((~qc.existed).sum()), "already_present": int(qc.existed.sum()),
                               "own_iou_median": float(qc.own_mask_iou.median()),
                               "own_iou_min": float(qc.own_mask_iou.min()),
                               "dim_renders": int(qc.dim_render.sum()),
                               "own_over_phantom_area_range": [float(qc.own_over_phantom_area.min()),
                                                               float(qc.own_over_phantom_area.max())],
                               "outside_tol": bad}
    excluded = {img for img, _ in bad}
    for img in excluded:  # do not leave a breast-mask copy for an excluded render
        f = ROOT / mask_path(img)
        if not qc.loc[qc.image == img, "existed"].iloc[0] and f.exists():
            f.unlink()
    summary["breast_masks"]["excluded_images"] = sorted(excluded)
    for split in sets:
        d = sets[split]
        drop = d.image.isin(excluded)
        sets[split] = d[~drop].reset_index(drop=True)
        s_ = summary["sets"][f"r9_{split}"]
        s_["excluded_anomalous_render"] = int(drop.sum())
        s_["images_written"] = int((~drop).sum())
        s_["lesion_present_written"] = int(sets[split].lesion_present.sum())
    qc["excluded"] = qc.image.isin(excluded)
    print(json.dumps(summary, indent=1))

    for split, d in sets.items():
        d[COLS].to_csv(MAN / f"r9_{split}.csv", index=False)
        s = summary["sets"][f"r9_{split}"]
        sidecar(MAN / f"r9_{split}.csv",
                f"C1b: M-SYNTH r9 (ld 1.0/1.06/1.1, dose 100, fatty+scattered) of {split}-split phantoms",
                f"{s['images_written']} images, {s['lesion_present_written']} lesion-present "
                f"({s['excluded_anomalous_render']} anomalous renders excluded); lesion-absent rows duplicate "
                f"existing {split} negatives (dedupe on pixel_sha1 when concatenating)")
    qc.to_csv(MAN / "r9_traincal_breast_masks_qc.csv", index=False)
    sidecar(MAN / "r9_traincal_breast_masks_qc.csv",
            "per-image QC of breast masks for the r9 train/cal paths (copies of the phantom dose-100 majority mask)",
            "own/phantom area within 3%; renders outside it are flagged excluded and left out of r9_*.csv")
    (MAN / "r9_traincal_summary.json").write_text(json.dumps(summary, indent=1))
    sidecar(MAN / "r9_traincal_summary.json", "counts and QC of r9_train.csv / r9_cal.csv", "matches the csv files")


if __name__ == "__main__":
    main()
