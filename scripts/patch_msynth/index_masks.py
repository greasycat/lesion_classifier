# purpose:     per-image counts behind arm A's class-conditionally uniform samplers and declared priors:
#              breast/lesion pixel counts (centre-pixel net), positive/negative window-centre counts
#              (Wu net), and positive/population counts on the 128-px inference lattice (pi_t_win)
# expectation: every lesion pixel lies inside the breast mask (lesion_outside_breast = 0) and every
#              lesion image has >= 1 positive lattice window; otherwise the samplers or priors are wrong
# created:     2026-10-03
"""Writes experiments/mammography-lesion-classification-r1A/index_masks.csv for train, cal and test.
Run:  uv run python scripts/patch_msynth/index_masks.py [--workers 16]"""

import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from acore import EXP, MAN, breast_mask_path, lattice, load_mask, window_sets


def one(args):
    split, r = args
    bm = load_mask(breast_mask_path(r["image"]))
    lm_raw = load_mask(r["mask"]) if isinstance(r["mask"], str) else np.zeros_like(bm)
    lm = lm_raw & bm
    pop, pos = window_sets(bm, lm)
    rr, cc = lattice(bm.shape)
    lp, lq = pop[np.ix_(rr, cc)], pos[np.ix_(rr, cc)]
    return {"image": r["image"], "split": split, "phantom_id": r["phantom_id"],
            "lesion_present": int(r["lesion_present"]), "breast_area": int(bm.sum()), "lesion_area": int(lm.sum()),
            "lesion_outside_breast": int((lm_raw & ~bm).sum()), "n_bg": int(bm.sum() - lm.sum()),
            "n_win_pop": int(pop.sum()), "n_win_pos": int(pos.sum()), "n_win_neg": int((pop & ~pos).sum()),
            "n_lat_pop": int(lp.sum()), "n_lat_pos": int(lq.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    EXP.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in ("train", "cal", "test"):
        df = pd.read_csv(MAN / f"{s}.csv")
        jobs += [(s, r) for r in df.to_dict("records")]
    with Pool(a.workers) as p:
        rows = p.map(one, jobs, chunksize=16)
    out = pd.DataFrame(rows)
    out.to_csv(EXP / "index_masks.csv", index=False)
    les = out[out.lesion_present == 1]
    print(out.groupby("split")[["breast_area", "lesion_area", "n_lat_pop", "n_lat_pos"]].mean())
    print("lesion px outside breast:", int(out.lesion_outside_breast.sum()),
          "lesion images with 0 positive lattice windows:", int((les.n_lat_pos == 0).sum()))


if __name__ == "__main__":
    main()
