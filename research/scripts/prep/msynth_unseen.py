# purpose:     manifests for the two UNSEEN M-SYNTH validation sets of the round-1 models (U1 'r9': lesion
#              radius 9 mm, never in training; U2 'ld11_lowdose': lesion density 1.1 at dose 20/60), their
#              p50/p10 prevalence views, and breast masks for the new image paths (shared-mask convention)
# expectation: every image belongs to a TEST-split phantom (else abort, nothing written); lesion-absent
#              images are pixel-identical to existing test negatives (reported, not hidden); the breast mask
#              of a new path is its phantom's existing dose-100 majority mask, and the 9 mm dose-100 renders'
#              own-threshold masks agree with it within 3% in area (else exit non-zero)
# created:     2026-10-03
"""Unseen M-SYNTH validation manifests (round-1 unseen validation).

Rows come from <msynth>/manifest_images.csv. Selection:
  unseen_r9            lesion_radius_mm == 9 (ld 1.0/1.06/1.1, dose 100, fatty + scattered)
  unseen_ld11_lowdose  lesion_density == 1.1 and dose_pct in {20, 60} (r 5/7 mm, all breast densities)
Dedup: one lesion-absent image per (phantom, dose), first path in sort order (the rule of
scripts/prep/msynth_splits.py). Columns are exactly those of manifests/msynth/test.csv; split is the set name.
Prevalence views at p50 and p10 (seed 0): keep every lesion-absent image, sample lesion-present ones
(msynth_splits.prevalence_view); views with < 30 positives are flagged.

Breast masks (scripts/prep/msynth_breast_masks.py convention): one mask per phantom, the pixelwise
majority of its dose-100 masks; the existing mask files of each phantom are identical, so a new path gets a
copy of its phantom's mask (the existing masks, and hence every existing metric, are left untouched). QC:
own-threshold mask IoU per new image, and for 9 mm dose-100 renders the own/phantom area ratio (tol 3%).

Writes manifests/msynth/{unseen_r9,unseen_ld11_lowdose}{,_p50,_p10}.csv, unseen_summary.json,
unseen_breast_masks_qc.csv and <msynth>/breast_masks/<new path>.png.
Run:  uv run python scripts/prep/msynth_unseen.py [--workers 16]
"""

import argparse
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
from msynth_breast_masks import TOL, breast_mask, mask_path  # noqa: E402
from msynth_splits import MIN_POS, dedupe, prevalence_view  # noqa: E402

import cv2  # noqa: E402

ROOT = dataset_dir("msynth")
MAN = PROJECT / "manifests" / "msynth"
COLS = ["image", "mask", "phantom_id", "case", "breast_density", "lesion_present", "lesion_density",
        "lesion_radius_mm", "dose_pct", "lesion_rc", "pixel_sha1", "dup_group_size", "split"]
SETS = {"unseen_r9": lambda d: d.lesion_radius_mm == 9,
        "unseen_ld11_lowdose": lambda d: (d.lesion_density == 1.1) & d.dose_pct.isin([20, 60])}
VIEWS = {"p50": 0.5, "p10": 0.1}


def own_mask(rel):
    im = cv2.imread(str(ROOT / rel), cv2.IMREAD_UNCHANGED)
    m, P, T, dim = breast_mask(im)
    return rel, np.packbits(m), P, T, dim


def build_set(raw, name, known):
    d = dedupe(raw[SETS[name](raw)])
    d["image"] = d.path + "/image.png"
    rad = d.lesion_radius_mm.map(lambda r: f"r{r:g}mm")
    m = "masks_binary/" + d.breast_density + "/" + rad + "/" + d.case.map("{:03d}".format) + ".png"
    d["mask"] = m.where(d.lesion_present == 1, "")
    d["split"] = name
    # overlap with the existing (deduplicated) manifests: by pixel hash
    neg = d[d.lesion_present == 0]
    pos = d[d.lesion_present == 1]
    hit = neg.pixel_sha1.map(known.set_index("pixel_sha1").image.to_dict())
    hit_split = neg.pixel_sha1.map(known.set_index("pixel_sha1").split.to_dict())
    overlap = {"lesion_absent_images": int(len(neg)),
               "lesion_absent_pixel_identical_to_existing_manifest_image": int(hit.notna().sum()),
               "of_which_in_test_split": int((hit_split == "test").sum()),
               "lesion_present_pixel_identical_to_existing": int(pos.pixel_sha1.isin(known.pixel_sha1).sum()),
               "lesion_present_path_in_existing": int(pos.image.isin(known.image).sum())}
    pairs = pd.DataFrame({"unseen_image": neg.image.to_numpy(), "existing_image": hit.to_numpy(),
                          "existing_split": hit_split.to_numpy()})
    return d.sort_values("image").reset_index(drop=True), overlap, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    raw = pd.read_csv(ROOT / "manifest_images.csv")
    ph = pd.read_csv(MAN / "phantoms.csv").set_index("phantom_id").split
    known = pd.read_csv(MAN / "images.csv")
    qc_les = pd.read_csv(ROOT / "masks_binary" / "qc.csv").set_index("mask")

    sets, summary, pairs_all = {}, {"seed": a.seed, "sets": {}}, []
    for name in SETS:
        d, overlap, pairs = build_set(raw, name, known)
        bad = d[d.phantom_id.map(ph) != "test"]
        if len(bad):
            sys.exit(f"ABORT {name}: {len(bad)} images from non-test phantoms, e.g. {bad.image.iloc[0]} "
                     f"({bad.phantom_id.iloc[0]} -> {ph.get(bad.phantom_id.iloc[0])})")
        les = d[d.lesion_present == 1]
        miss = [m for m in les["mask"] if m not in qc_les.index or not bool(qc_les.loc[m, "pass"])]
        if miss:
            sys.exit(f"ABORT {name}: {len(miss)} lesion masks missing or failing QC, e.g. {miss[0]}")
        sets[name] = d
        n_raw = int(SETS[name](raw).sum())
        summary["sets"][name] = {"raw_rows": n_raw, "raw_lesion_present": int(raw[SETS[name](raw)].lesion_present.sum()),
                                 "images": len(d), "lesion_present": int(d.lesion_present.sum()),
                                 "phantoms": int(d.phantom_id.nunique()), "all_phantoms_split_test": True,
                                 "prevalence": round(float(d.lesion_present.mean()), 4), "overlap": overlap,
                                 "views": {}}
        d[COLS].to_csv(MAN / f"{name}.csv", index=False)
        pairs_all.append(pairs.assign(set=name))
        for v, p in VIEWS.items():
            vw = prevalence_view(d.assign(path=d.image), p, a.seed)
            vw[COLS].to_csv(MAN / f"{name}_{v}.csv", index=False)
            n_pos = int(vw.lesion_present.sum())
            summary["sets"][name]["views"][f"{name}_{v}"] = {
                "images": len(vw), "lesion_present": n_pos, "prevalence": round(float(vw.lesion_present.mean()), 4),
                "phantoms": int(vw.phantom_id.nunique()), "flag_few_positives": n_pos < MIN_POS}
    pd.concat(pairs_all).to_csv(MAN / "unseen_negative_overlap.csv", index=False)

    # ---- breast masks for new paths: copy of the phantom's existing (identical) mask + own-threshold QC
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
            same = bool(((cv2.imread(str(dst), cv2.IMREAD_UNCHANGED) > 0) == pm).all())
            if not same:
                sys.exit(f"ABORT: existing breast mask {dst} differs from its phantom mask {src}")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        om = np.unpackbits(own[r.image][1])[: pm.size].reshape(pm.shape).astype(bool)
        iou = float((om & pm).sum() / max((om | pm).sum(), 1))
        area_ratio = float(om.sum() / pm.sum())
        if r.dose_pct == 100 and abs(area_ratio - 1) > TOL:
            bad.append((r.image, area_ratio))
        ys, xs = np.nonzero(pm)
        rows.append({"image": r.image, "phantom_id": r.phantom_id, "breast_mask": str(mask_path(r.image)),
                     "copied_from": ph_mask[r.phantom_id], "existed": existed, "paddle_level": own[r.image][2],
                     "threshold": own[r.image][3], "dim_render": own[r.image][4], "own_mask_iou": round(iou, 4),
                     "own_over_phantom_area": round(area_ratio, 4), "area_px": int(pm.sum()),
                     "phantom_area_px_qc": int(ph_area[r.phantom_id]),
                     "bbox": [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1]})
    qc = pd.DataFrame(rows)
    assert (qc.area_px == qc.phantom_area_px_qc).all()
    qc.to_csv(MAN / "unseen_breast_masks_qc.csv", index=False)
    d100 = qc[qc.image.str.contains("/dose100/")]
    summary["breast_masks"] = {"new_mask_files": int((~qc.existed).sum()), "already_present": int(qc.existed.sum()),
                               "own_iou_median": float(qc.own_mask_iou.median()),
                               "own_iou_min": float(qc.own_mask_iou.min()),
                               "own_iou_lt_0.95": int((qc.own_mask_iou < 0.95).sum()),
                               "dim_renders": int(qc.dim_render.sum()),
                               "dose100_own_over_phantom_area_range": [float(d100.own_over_phantom_area.min()),
                                                                       float(d100.own_over_phantom_area.max())]
                               if len(d100) else None,
                               "dose100_outside_tol": bad}
    (MAN / "unseen_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
