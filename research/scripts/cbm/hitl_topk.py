# purpose:     human-in-the-loop reading of the pipeline: A1 shows its top k candidates, the expert picks the one on
#              the mass, the concept model describes that candidate. Measures P(caught in top k) and the concept /
#              malignancy performance given caught, on crops centred on A1's candidate (not the oracle lesion centre)
# expectation: caught rises with k (CBIS 0.38 / 0.53 / 0.61 at k = 1/3/5 by image); performance given caught close to
#              the lesion-centred numbers for the same masses (A1 peaks land within 4 mm), a little lower for k 2-5
# created:     2026-10-12
"""Per mass: the expert's pick = A1's highest-ranked candidate among the top k that hits it (hit = peak within 4 mm of
the mask, as prep_cbm.py). The concept model, the task head and the black box are fixed on CBIS; nothing is fitted.
Mass sets: CBIS Mass-Test (all masses), TOMPEI clean single-mass images. Metrics as strata_a1.py; 'lesion-centred'
gives the same masses cropped at the true centre, to show what A1's off-centre placement costs.

k > 5 uses <split>/cands_k20.jsonl (prep_cbm.py --cands 20; its first 5 are checked against index.jsonl). Caught share
is also given by mass radius (<= 5, 5-8, > 8 mm), and the number of candidates A1 actually yields (peaks >= 10 mm apart
inside the breast can run out before k).

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/cbm/hitl_topk.py
Out:  experiments/cbm_r1/hitl_topk.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_cbm as E  # noqa: E402
import strata_a1 as S  # noqa: E402
import train_cbm as T  # noqa: E402

KS = (1, 3, 5, 8, 10, 15, 20)


def frame(items, o, ob, head):
    C = E.cvec(o)
    Cs = C.copy()
    Cs[:, :12] = E.truevec(items)[:, :12]
    return pd.DataFrame({"pid": [p["pid"] for p in items], "r_mm": [p["r_eq_mm"] for p in items],
                         "size_mm": np.exp(o["size"]), "y": [p["malig"] for p in items],
                         "subtlety": [p["subtlety"] for p in items],
                         "m_shape": [p["m_shape"] > 0 for p in items], "m_margin": [p["m_margin"] > 0 for p in items],
                         "t_shape": [p["shape"] for p in items], "t_margin": [p["margin"] for p in items],
                         "c_shape": list(C[:, :7]), "c_margin": list(C[:, 7:12]),
                         "p_cbm": head.predict_proba(C)[:, 1], "p_bb": 1 / (1 + np.exp(-ob["malig"])),
                         "p_true": head.predict_proba(Cs)[:, 1], "rank": [p.get("rank", -1) for p in items]})


def main():
    cbm, ck = E.load("cbm")
    bb, _ = E.load("bb")
    val_p = set(ck["val_patients"])
    Rtr, _ = T.load_split("train")
    pos_tr, _ = T.samples(Rtr)
    fit = [p for p in pos_tr if p["pid"] not in val_p]
    head = LogisticRegression(C=1.0, max_iter=2000).fit(E.truevec(fit), [p["malig"] for p in fit])
    rng = np.random.default_rng(0)
    res = {"note": "expert picks A1's highest-ranked top-k candidate on the mass; crops centred on that candidate"}
    for ds in ("test", "tompei"):
        Rall, Fx = T.load_split(ds)
        Rx = [r for r in Rall if r["lesions"]]
        if ds == "tompei":
            Rx = [r for r in Rx if r.get("multiplicity") == "Single" and len(r["lesions"]) == 1]
        k20 = {json.loads(l)["idx"]: json.loads(l)["cands"] for l in open(T.ROOT / ds / "cands_k20.jsonl")}
        bad = 0
        for r in Rx:
            c20 = k20[r["idx"]]
            bad += any(abs(a["y"] - b["y"]) > 0.11 or abs(a["x"] - b["x"]) > 0.11 or a["hits"] != b["hits"]
                       for a, b in zip(r["cands"], c20[:5]))
            r["cands"] = c20
        assert bad == 0, f"{bad} images: top-5 of cands_k20 differ from index.jsonl"
        byidx = {r["idx"]: r for r in Rx}
        pos, _ = T.samples(Rx)
        for p in pos:
            p["subtlety"] = byidx[p["idx"]]["lesions"][p["j"]].get("subtlety", -1)
        # expert's pick per mass among the top 5
        cand = []
        for p in pos:
            ks = [k for k, c in enumerate(byidx[p["idx"]]["cands"]) if c["hits"][p["j"]]]   # all 20
            if ks:
                c = byidx[p["idx"]]["cands"][ks[0]]
                cand.append(p | {"y": c["y"], "x": c["x"], "rank": ks[0] + 1})
        Dc = frame(cand, T.predict(cbm, cand, Fx), T.predict(bb, cand, Fx), head)
        caught = {(p["idx"], p["j"]) for p in cand}
        same = [p | {"rank": c["rank"]} for p, c in zip([q for q in pos if (q["idx"], q["j"]) in caught], cand)]
        Dl = frame(same, T.predict(cbm, same, Fx), T.predict(bb, same, Fx), head)
        out = {"n_masses": len(pos), "candidates_available_median": float(np.median([len(r["cands"]) for r in Rx])),
               "images_with_fewer_than_20": int(sum(len(r["cands"]) < 20 for r in Rx))}
        rad = np.array([p["r_eq_mm"] for p in pos])
        rank = {(p["idx"], p["j"]): p["rank"] for p in cand}
        rk = np.array([rank.get((p["idx"], p["j"]), 99) for p in pos])
        bins = {"<=5": rad <= 5, "5-8": (rad > 5) & (rad <= 8), ">8": rad > 8}
        out["caught_by_k_and_size"] = {k: {b: round(float((rk[m] <= k).mean()), 3) for b, m in bins.items()}
                                       for k in KS}
        out["n_by_size"] = {b: int(m.sum()) for b, m in bins.items()}
        for k in KS:
            m = Dc["rank"] <= k
            out[f"top{k}"] = {"caught_share": float(m.sum() / len(pos)),
                              "at_A1_candidate": S.lesion_metrics(Dc[m], rng),
                              "lesion_centred_same_masses": S.lesion_metrics(Dl[m], rng)}
        out["all_masses_lesion_centred"] = S.lesion_metrics(frame(pos, T.predict(cbm, pos, Fx), T.predict(bb, pos, Fx), head), rng)
        res["cbis_test" if ds == "test" else "tompei_clean"] = out
    json.dump(res, open(E.OUT / "hitl_topk.json", "w"), indent=1, default=float)
    print("done")


if __name__ == "__main__":
    main()
