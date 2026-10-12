# purpose:     chance baseline for the human-in-the-loop top-k sweep: k random breast points (>= 10 mm apart, as A1's
#              candidates) instead of A1's peaks; share of masses with a point within 4 mm of the mask
# expectation: well below A1 at small k; the gap narrows at k = 20 as the points cover more of the breast
# created:     2026-10-12
"""Frames and masks at 0.125 mm from prep_cbm.py (frames/*.npz: breast, lesions); hit = point inside the lesion mask
dilated by 4 mm (prep_cbm.py dilates at 0.085 mm; close enough for a baseline). 5 draws per image, greedy rejection.
Mass sets as hitl_topk.py: CBIS Mass-Test all masses, TOMPEI clean single-mass images.

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/cbm/random_topk.py
Out:  experiments/cbm_r1/random_topk.json
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cbm as T  # noqa: E402

KS, DRAWS, PX2 = (1, 3, 5, 8, 10, 15, 20), 5, 0.125
OUT = Path(__file__).resolve().parents[2] / "experiments" / "cbm_r1"


def disk(r):
    r = int(round(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def points(bm, k, rng, sep=10 / PX2):
    ys, xs = np.nonzero(bm)
    acc = []
    for j in rng.permutation(len(ys))[:5000]:
        if all((ys[j] - a) ** 2 + (xs[j] - b) ** 2 >= sep ** 2 for a, b in acc):
            acc.append((ys[j], xs[j]))
            if len(acc) == k:
                break
    return acc


res = {}
for ds in ("test", "tompei"):
    R = [json.loads(l) for l in open(T.ROOT / ds / "index.jsonl")]
    R = [r for r in R if r["lesions"] and (ds == "test" or (r.get("multiplicity") == "Single" and len(r["lesions"]) == 1))]
    rng = np.random.default_rng(0)
    caught = {k: [] for k in KS}
    area = []
    for r in R:
        z = np.load(r["frame"])
        bm, les = z["breast"], z["lesions"]
        hz = [cv2.dilate(L.astype(np.uint8), disk(4 / PX2)).astype(bool) for L in les]
        area.append(float(np.mean([h[bm].mean() for h in hz])))
        for _ in range(DRAWS):
            P = points(bm, max(KS), rng)
            for j, h in enumerate(hz):
                first = next((n + 1 for n, (y, x) in enumerate(P) if h[y, x]), 99)
                for k in KS:
                    caught[k].append(first <= k)
    res["cbis_test" if ds == "test" else "tompei_clean"] = {
        "n_masses": sum(len(r["lesions"]) for r in R), "draws": DRAWS,
        "hit_zone_share_of_breast_median": float(np.median(area)),
        "random_caught": {k: round(float(np.mean(v)), 3) for k, v in caught.items()}}
json.dump(res, open(OUT / "random_topk.json", "w"), indent=1)
print(json.dumps(res, indent=1))
