# purpose:     concept-bottleneck performance split by what A1 did with the mass: caught (A1's top-1 peak on it), in
#              A1's top 2-5 only, or missed (not in A1's top 5). Concepts, size and malignancy on lesion-centred crops
#              per stratum, and what the re-rank does to images in each stratum
# expectation: A1-missed masses are smaller / subtler, so concepts and malignancy weaker there; the re-rank rescues part
#              of the top 2-5 stratum and loses a little of the caught one
# created:     2026-10-12
"""Lesion strata use A1's candidate hits per lesion (prep_cbm.py: a candidate hits a lesion when its peak falls inside
the lesion mask, dilated as in prep). Lesion sets: CBIS Mass-Test, all lesions; TOMPEI, the clean single-mass images
(as eval_external.py). Settings fixed on CBIS (models, task head, re-rank weight and scales). Concept AUROC is the mean
over shape/margin concepts with at least 5 positives and 5 negatives in the stratum; top-1 is scored as in
eval_external.py (shape among the 4 BI-RADS shapes; TOMPEI round/oval accepts round or oval). CIs: 2,000 patient
bootstrap replicates. Image strata for the re-rank: caught = A1's top-1 hits any lesion.

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/cbm/strata_a1.py
Out:  experiments/cbm_r1/strata_a1.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_cbm as E  # noqa: E402
import eval_external as X  # noqa: E402
import train_cbm as T  # noqa: E402

STRATA = ("caught", "top2-5", "missed")


def stratum(r, j):
    h = [c["hits"][j] for c in r["cands"]]
    return "caught" if h and h[0] else "top2-5" if any(h) else "missed"


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def lesion_metrics(D, rng):
    """D: rows of one stratum with concept probs, labels, size, malignancy scores"""
    m = {"n": len(D), "n_patients": int(D.pid.nunique()), "radius_mm_median": float(D.r_mm.median()),
         "malignant_share": float(D.y.mean())}
    if "subtlety" in D and (D.subtlety > 0).any():
        m["subtlety_mean"] = float(D.subtlety[D.subtlety > 0].mean())
    aucs = {}
    for g, vocab, ks in (("shape", T.SHAPES, range(4)), ("margin", T.MARGINS, range(5))):
        S = D[D[f"m_{g}"]]
        for k in ks:
            yy = np.array([v[k] for v in S[f"t_{g}"]])
            if 5 <= yy.sum() <= len(yy) - 5:
                aucs[f"{g}:{vocab[k]}"] = round(auc(yy, np.array([v[k] for v in S[f"c_{g}"]])), 3)
    m["concept_auroc"] = aucs
    m["concept_auroc_mean"] = float(np.mean(list(aucs.values()))) if aucs else np.nan
    for g, n in (("shape", 4), ("margin", 5)):
        S = D[D[f"m_{g}"]]
        m[f"{g}_top1"] = float(np.mean([t[np.argmax(c[:n])] > 0 for t, c in zip(S[f"t_{g}"], S[f"c_{g}"])])) if len(S) else np.nan
    B = D[D.m_shape & D.m_margin]
    m["both_top1"] = float(np.mean([ts[np.argmax(cs[:4])] > 0 and tm[np.argmax(cm)] > 0 for ts, cs, tm, cm in
                                    zip(B.t_shape, B.c_shape, B.t_margin, B.c_margin)])) if len(B) else np.nan
    m["size_r_log"] = float(np.corrcoef(np.log(D.r_mm), np.log(D.size_mm))[0, 1])
    m["size_pred_over_true_median"] = float(np.median(D.size_mm / D.r_mm))
    pids = D.pid.to_numpy()
    for k in ("p_cbm", "p_bb", "p_true"):
        if k in D and D[k].notna().all():
            y, s = D.y.to_numpy(), D[k].to_numpy()
            m[f"malig_auroc_{k}"] = {"value": round(auc(y, s), 4),
                                     "ci": X.boot_ci(pids, lambda ix: auc(y[ix], s[ix]), rng)}
    return m


def main():
    cbm, ck = E.load("cbm")
    bb, _ = E.load("bb")
    val_p = set(ck["val_patients"])
    Rtr, Ftr = T.load_split("train")
    pos_tr, _ = T.samples(Rtr)
    fit = [p for p in pos_tr if p["pid"] not in val_p]
    head = LogisticRegression(C=1.0, max_iter=2000).fit(E.truevec(fit), [p["malig"] for p in fit])
    alpha = json.load(open(E.OUT / "results.json"))["rerank_A1_top5"]["alpha"]["pc"]
    itv = E.cand_items([r for r in Rtr if r["patient_id"] in val_p])
    ov = T.predict(cbm, itv, Ftr)
    sd = {"z": np.std([q["z"] for q in itv], ddof=1), "pc": ov["present"].std(ddof=1)}
    rng = np.random.default_rng(0)
    res = {"note": "strata by A1 on each mass: caught = A1 top-1 on it; top2-5 = in A1's top 5 but not first; "
                   "missed = not in A1's top 5"}

    for ds in ("test", "tompei"):
        Rall, Fx = T.load_split(ds)
        Rx = [r for r in Rall if r["lesions"]]
        if ds == "tompei":
            Rx = [r for r in Rx if r.get("multiplicity") == "Single" and len(r["lesions"]) == 1]
        byidx = {r["idx"]: r for r in Rx}
        pos, _ = T.samples(Rx)
        o, ob = T.predict(cbm, pos, Fx), T.predict(bb, pos, Fx)
        C, Ct = E.cvec(o), E.truevec(pos)
        Cs = C.copy()
        Cs[:, :12] = Ct[:, :12]                       # readers' descriptors, predicted size (as eval_external.py)
        D = pd.DataFrame({"pid": [p["pid"] for p in pos], "stratum": [stratum(byidx[p["idx"]], p["j"]) for p in pos],
                          "r_mm": [p["r_eq_mm"] for p in pos], "size_mm": np.exp(o["size"]),
                          "y": [p["malig"] for p in pos],
                          "subtlety": [byidx[p["idx"]]["lesions"][p["j"]].get("subtlety", -1) for p in pos],
                          "m_shape": [p["m_shape"] > 0 for p in pos], "m_margin": [p["m_margin"] > 0 for p in pos],
                          "t_shape": [p["shape"] for p in pos], "t_margin": [p["margin"] for p in pos],
                          "c_shape": list(C[:, :7]), "c_margin": list(C[:, 7:12]),
                          "p_cbm": head.predict_proba(C)[:, 1], "p_bb": 1 / (1 + np.exp(-ob["malig"])),
                          "p_true": head.predict_proba(Cs)[:, 1]})
        out = {s: lesion_metrics(D[D.stratum == s], rng) for s in STRATA if (D.stratum == s).sum() >= 10}
        out["all"] = lesion_metrics(D, rng)

        # re-rank by image stratum
        it = E.cand_items(Rx)
        oc = T.predict(cbm, it, Fx)
        Q = pd.DataFrame({"idx": [q["idx"] for q in it], "k": [q["k"] for q in it], "hit": [q["hit"] for q in it],
                          "s": np.array([q["z"] for q in it]) / sd["z"] + alpha * oc["present"] / sd["pc"]})
        pick = Q.loc[Q.groupby("idx").s.idxmax()].set_index("idx")
        top = Q[Q.k == 0].set_index("idx")
        anyh = Q.groupby("idx").hit.max()
        img = pd.DataFrame({"a1": top.hit, "rerank": pick.hit, "any": anyh})
        img["stratum"] = np.where(img.a1 == 1, "caught", np.where(img["any"] == 1, "top2-5", "missed"))
        out["rerank_by_image_stratum"] = {s: {"n": int((img.stratum == s).sum()),
                                              "rerank_top1_hit": float(img.rerank[img.stratum == s].mean())}
                                          for s in STRATA}
        out["rerank_by_image_stratum"]["all"] = {"n": len(img), "a1_top1_hit": float(img.a1.mean()),
                                                 "rerank_top1_hit": float(img.rerank.mean())}
        res["cbis_test" if ds == "test" else "tompei_clean"] = out

    json.dump(res, open(E.OUT / "strata_a1.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
