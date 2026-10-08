"""Deduplicate M-SYNTH and split it by phantom, with prevalence-controlled views.

Purpose: leak-free train / calibration / test sets for the round-1 plan.

Facts this relies on (checked on the downloaded subset, see plan.md):
  - a phantom (<density>_<case>) recurs across lesion density, radius and dose;
    odd cases carry the mass, even cases do not;
  - a lesion-absent image is the same image across lesion density and radius
    (600 groups x 6 identical copies at dose 100, one with a near-duplicate), so
    hashes alone miss one; the rule here is one lesion-absent image per
    (phantom, dose), keeping the copy in the first folder in sort order.

Split: phantoms are assigned to train / cal / test (default 70/10/20) by a seeded
shuffle within each (breast density, lesion present) stratum. All images of a
phantom go to its split.

Prevalence views (--prevalence): for cal and test, image lists at a declared
lesion prevalence p, keeping every lesion-absent image and sampling lesion-present
images (seeded), or the reverse when p is above the split's natural prevalence.
Lesion-absent images are the scarce side (one per phantom and dose), so low p
leaves few positives; views with < 30 positives are written but flagged.

Writes <project>/manifests/msynth/
    images.csv            deduplicated image list with split, mask path, dedup group size
    phantoms.csv          phantom -> split
    {train,cal,test}.csv
    {cal,test}_p<pct>.csv prevalence views
    summary.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402

MIN_POS = 30


def dedupe(df):
    df = df.sort_values("path").copy()
    df["dup_group_size"] = df.groupby("pixel_sha1")["path"].transform("size")
    pos = df[df.lesion_present == 1]
    neg = df[df.lesion_present == 0]
    neg_counts = neg.groupby(["phantom_id", "dose_pct"])["path"].transform("size")
    neg = neg.assign(dup_group_size=neg_counts).drop_duplicates(["phantom_id", "dose_pct"], keep="first")
    return pd.concat([pos, neg]).sort_values("path").reset_index(drop=True)


def split_phantoms(df, fracs, seed):
    ph = df.groupby("phantom_id").agg(breast_density=("breast_density", "first"),
                                      lesion_present=("lesion_present", "max")).reset_index()
    rng = random.Random(seed)
    out = {}
    for _, g in ph.groupby(["breast_density", "lesion_present"]):
        ids = sorted(g.phantom_id)
        rng.shuffle(ids)
        n_tr = round(fracs[0] * len(ids))
        n_cal = round(fracs[1] * len(ids))
        for i, pid in enumerate(ids):
            out[pid] = "train" if i < n_tr else "cal" if i < n_tr + n_cal else "test"
    ph["split"] = ph.phantom_id.map(out)
    return ph


def prevalence_view(d, p, seed):
    pos, neg = d[d.lesion_present == 1], d[d.lesion_present == 0]
    natural = len(pos) / len(d)
    if p <= natural:  # keep all negatives, sample positives
        n_pos = min(len(pos), round(p / (1 - p) * len(neg)))
        view = pd.concat([neg, pos.sample(n=n_pos, random_state=seed)])
    else:             # keep all positives, sample negatives
        n_neg = min(len(neg), round((1 - p) / p * len(pos)))
        view = pd.concat([pos, neg.sample(n=n_neg, random_state=seed)])
    return view.sort_values("path")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=None, help="M-SYNTH root (default: config)")
    ap.add_argument("--out", type=Path, default=PROJECT / "manifests" / "msynth")
    ap.add_argument("--fracs", type=float, nargs=3, default=(0.7, 0.1, 0.2), metavar=("TRAIN", "CAL", "TEST"))
    ap.add_argument("--prevalence", type=float, nargs="*", default=[0.5, 0.2, 0.1, 0.05])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = a.root or dataset_dir("msynth")
    a.out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(root / "manifest_images.csv")
    df = dedupe(raw)
    df["image"] = df.path + "/image.png"
    rad = df.lesion_radius_mm.map(lambda r: f"r{r:g}mm")
    mask = "masks_binary/" + df.breast_density + "/" + rad + "/" + df.case.map("{:03d}".format) + ".png"
    df["mask"] = mask.where(df.lesion_present == 1, "")
    missing = [m for m in df["mask"] if m and not (root / m).exists()]
    if missing:
        print(f"warning: {len(missing)} masks missing (run scripts/prep/msynth_masks.py first), e.g. {missing[0]}")

    ph = split_phantoms(df, a.fracs, a.seed)
    df = df.merge(ph[["phantom_id", "split"]], on="phantom_id")
    leak = df.groupby("phantom_id").split.nunique().max()
    assert leak == 1, "a phantom spans splits"
    assert df.pixel_sha1.duplicated().sum() == 0 or (df[df.pixel_sha1.duplicated(keep=False)].lesion_present == 1).all(), \
        "duplicate lesion-absent pixels survived dedup"

    cols = ["image", "mask", "phantom_id", "case", "breast_density", "lesion_present", "lesion_density",
            "lesion_radius_mm", "dose_pct", "lesion_rc", "pixel_sha1", "dup_group_size", "split"]
    df[cols].to_csv(a.out / "images.csv", index=False)
    ph.to_csv(a.out / "phantoms.csv", index=False)
    summary = {"source_rows": len(raw), "dedup_rows": len(df), "seed": a.seed, "fracs": a.fracs, "splits": {},
               "views": {}}
    for s in ("train", "cal", "test"):
        d = df[df.split == s]
        d[cols].to_csv(a.out / f"{s}.csv", index=False)
        summary["splits"][s] = {"images": len(d), "phantoms": int(d.phantom_id.nunique()),
                                "lesion_present": int(d.lesion_present.sum()),
                                "prevalence": round(float(d.lesion_present.mean()), 4)}
        if s == "train":
            continue
        for p in a.prevalence:
            v = prevalence_view(d, p, a.seed)
            name = f"{s}_p{round(p * 100):02d}"
            v[cols].to_csv(a.out / f"{name}.csv", index=False)
            n_pos = int(v.lesion_present.sum())
            summary["views"][name] = {"images": len(v), "lesion_present": n_pos,
                                      "prevalence": round(float(v.lesion_present.mean()), 4),
                                      "flag_few_positives": n_pos < MIN_POS}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
