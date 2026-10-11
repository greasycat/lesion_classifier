# purpose:     round-2 Phase C manifests for A2: (1) the train_val selection slice = the 40 train phantoms of arm B's
#              5% hold-out rule (split_train_val, seed 0, stratified by breast density x lesion presence), (2) A2 train =
#              train.csv minus train_val phantoms, plus r9_train (C1b) minus train_val phantoms, deduplicated on pixel_sha1,
#              (3) A2 train_val = every r5/r7/r9 image of the 40 phantoms, (4) A2 calibration pool = cal.csv + r9_cal.csv
#              (deduplicated) with prevalence views rebuilt by the round-1 rule (msynth_splits.prevalence_view, seed 0),
#              (5) per-image mask counts for the r9 images (index_masks convention) for the samplers
# expectation: the train_val phantom set equals arm B's train_val (r1B train_val_split_main.csv), 40 phantoms; no phantom
#              is in two of {A2 train, train_val, cal, test}; every r9 lesion-absent image is pixel-identical to an
#              image already present (dropped by the dedupe); r9 lesion pixels lie inside the breast. Any failure aborts
#              before anything is written. Round-1 manifests and experiment dirs are only read
# created:     2026-10-04
"""Writes
  manifests/msynth/a2_train.csv, a2_train_val.csv, a2_cal.csv, a2_cal_p05/p10/p20/p50.csv (+ .meta.toml)
  experiments/mammography-lesion-classification-r2C/index_masks_a2.csv (r1A index rows for train/cal/test + new rows for
  r9 images; same columns) (+ .meta.toml), splits_summary.json (+ .meta.toml)
Run:  uv run python scripts/r2c/c_splits.py [--workers 16]
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
for d in ("patch_msynth", "gmic_msynth", "prep"):
    sys.path.insert(0, str(PROJECT / "scripts" / d))
sys.path.insert(0, str(PROJECT / "scripts"))
import acore  # noqa: E402
from index_masks import one as index_one  # noqa: E402
from msynth_splits import prevalence_view  # noqa: E402

MAN = PROJECT / "manifests" / "msynth"
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
CREATED = "2026-10-04"
PREVS = {"p05": 0.05, "p10": 0.10, "p20": 0.20, "p50": 0.50}


def split_train_val(df, frac=0.05, seed=0):
    """Verbatim copy of scripts/gmic_msynth/train.py split_train_val (arm B's 5% phantom hold-out)."""
    ph = df.groupby("phantom_id").agg(breast_density=("breast_density", "first"),
                                      present=("lesion_present", "max")).reset_index()
    rng = np.random.default_rng(seed)
    val = []
    for _, g in ph.groupby(["breast_density", "present"]):
        k = max(1, int(round(frac * len(g))))
        val += list(rng.choice(g.phantom_id.to_numpy(), size=k, replace=False))
    return set(val)


def dedupe_sha(df):
    return df.drop_duplicates("pixel_sha1", keep="first").reset_index(drop=True)


def sidecar(path, purpose, expectation):
    Path(str(path) + ".meta.toml").write_text(
        f'purpose     = "{purpose}"\nexpectation = "{expectation}"\ncreated     = {CREATED}\n'
        f'produced_by = "scripts/r2c/c_splits.py"\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    tr = pd.read_csv(MAN / "train.csv")
    cal = pd.read_csv(MAN / "cal.csv")
    test = pd.read_csv(MAN / "test.csv")
    r9t = pd.read_csv(MAN / "r9_train.csv")
    r9c = pd.read_csv(MAN / "r9_cal.csv")
    tv_ph = split_train_val(tr)
    b = pd.read_csv(PROJECT / "experiments" / "mammography-lesion-classification-r1B" / "train_val_split_main.csv")
    b_ph = set(b[b.subset == "train_val"].phantom_id)
    assert tv_ph == b_ph and len(tv_ph) == 40, (len(tv_ph), len(b_ph), len(tv_ph ^ b_ph))
    assert set(r9t.phantom_id) <= set(tr.phantom_id) and set(r9c.phantom_id) <= set(cal.phantom_id)

    allt = pd.concat([tr, r9t], ignore_index=True)
    n_before = len(allt)
    allt = dedupe_sha(allt)
    n_r9_dup = n_before - len(allt)
    assert n_r9_dup == int((r9t.lesion_present == 0).sum()), n_r9_dup  # only the r9 lesion-absent twins drop
    a2_train = allt[~allt.phantom_id.isin(tv_ph)].reset_index(drop=True)
    a2_tv = allt[allt.phantom_id.isin(tv_ph)].reset_index(drop=True)
    pool = pd.concat([cal, r9c], ignore_index=True)
    n_before = len(pool)
    pool = dedupe_sha(pool)
    assert n_before - len(pool) == int((r9c.lesion_present == 0).sum())
    sets = {"train": set(a2_train.phantom_id), "train_val": set(a2_tv.phantom_id), "cal": set(pool.phantom_id),
            "test": set(test.phantom_id)}
    ks = list(sets)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert not (sets[ks[i]] & sets[ks[j]]), (ks[i], ks[j])

    # mask counts for r9 images (index_masks.one), appended to the round-1 index (read only)
    idx1 = pd.read_csv(acore.EXP / "index_masks.csv")
    jobs = [("train", r) for r in r9t.to_dict("records")] + [("cal", r) for r in r9c.to_dict("records")]
    jobs = [(s, r) for s, r in jobs if r["image"] not in set(idx1.image)]
    with Pool(a.workers) as p:
        rows = p.map(index_one, jobs, chunksize=8)
    new = pd.DataFrame(rows)
    assert int(new.lesion_outside_breast.sum()) == 0, int(new.lesion_outside_breast.sum())
    assert (new[new.lesion_present == 1].n_lat_pos > 0).all()
    index = pd.concat([idx1, new], ignore_index=True)
    assert index.image.is_unique

    EXP.mkdir(parents=True, exist_ok=True)
    cols = list(tr.columns)
    a2_train[cols].to_csv(MAN / "a2_train.csv", index=False)
    sidecar(MAN / "a2_train.csv", "A2 training images: train.csv + r9_train.csv (C1b), deduplicated on pixel_sha1, minus the 40 "
            "train_val phantoms", "no train_val/cal/test phantom; the lesion-absent r9 twins are dropped by the dedupe")
    a2_tv[cols].to_csv(MAN / "a2_train_val.csv", index=False)
    sidecar(MAN / "a2_train_val.csv", "A2 checkpoint-selection slice (C2): every r5/r7/r9 image of the 40 train phantoms of arm B's "
            "5% hold-out rule (split_train_val seed 0)", "phantom set identical to r1B train_val_split_main.csv; never trained on")
    pool[cols].to_csv(MAN / "a2_cal.csv", index=False)
    sidecar(MAN / "a2_cal.csv", "A2 calibration pool (C1b): cal.csv + r9_cal.csv deduplicated on pixel_sha1 (the 'full' view)",
            "cal phantoms only; used only to fit calibrators, never for selection")
    summ = {"train_val_phantoms": sorted(tv_ph), "train_val_equals_armB": True,
            "a2_train": {"images": len(a2_train), "lesion_present": int(a2_train.lesion_present.sum()),
                         "phantoms": int(a2_train.phantom_id.nunique()),
                         "by_radius_lesion_images": a2_train[a2_train.lesion_present == 1].lesion_radius_mm.value_counts().sort_index().to_dict()},
            "a2_train_val": {"images": len(a2_tv), "lesion_present": int(a2_tv.lesion_present.sum()),
                             "phantoms": int(a2_tv.phantom_id.nunique()),
                             "by_radius_lesion_images": a2_tv[a2_tv.lesion_present == 1].lesion_radius_mm.value_counts().sort_index().to_dict()},
            "a2_cal": {"images": len(pool), "lesion_present": int(pool.lesion_present.sum()),
                       "prevalence": float(pool.lesion_present.mean())},
            "r9_duplicates_dropped": {"train": n_r9_dup, "cal": int((r9c.lesion_present == 0).sum())}, "views": {}}
    for v, p in PREVS.items():
        vw = prevalence_view(pool.assign(path=pool.image), p, 0)[cols]
        vw.to_csv(MAN / f"a2_cal_{v}.csv", index=False)
        sidecar(MAN / f"a2_cal_{v}.csv", f"A2 calibration view at declared prevalence {p} (msynth_splits.prevalence_view on a2_cal, seed 0)",
                "keeps every lesion-absent cal image and samples lesion-present ones (r5/r7/r9) at the declared prevalence")
        summ["views"][v] = {"images": len(vw), "lesion_present": int(vw.lesion_present.sum()),
                            "r9_lesion_present": int(((vw.lesion_present == 1) & (vw.lesion_radius_mm == 9)).sum())}
    index.to_csv(EXP / "index_masks_a2.csv", index=False)
    sidecar(EXP / "index_masks_a2.csv", "per-image breast/lesion/window counts (r1A index_masks.csv rows + r9 train/cal rows computed "
            "with scripts/patch_msynth/index_masks.py one())", "lesion_outside_breast = 0 for every r9 row")
    summ = json.loads(json.dumps(summ, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (EXP / "splits_summary.json").write_text(json.dumps(summ, indent=1))
    sidecar(EXP / "splits_summary.json", "counts of the A2 train / train_val / calibration manifests and views",
            "train_val = arm B's 40 phantoms; r9 duplicates dropped")
    print(json.dumps({k: v for k, v in summ.items() if k != "train_val_phantoms"}, indent=1))


if __name__ == "__main__":
    main()
