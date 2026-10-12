# purpose:     per-site concept recalibration for the CBIS-trained concept-bottleneck model: fit a small map from the
#              frozen model's concept logits to the site's descriptor labels on half of the site's patients, test on
#              the other half. Asks whether the miscalibrated top-1 descriptors (and so the report words) become right
# expectation: TOMPEI top-1 shape/margin rise from below majority to at or above majority; concept AUROC unchanged by
#              per-concept monotone maps; malignancy from the fixed CBIS head about unchanged; gains already with ~50
#              labelled patients
# created:     2026-10-12
"""Nothing in the network is trained; only logistic maps on its outputs are fitted, on the site's calibration half.
Maps (shape scored on ROUND, OVAL, LOBULATED, IRREGULAR; margin on the 5 CBIS margins):
- none:      CBIS probabilities as-is;
- intercept: per-concept logit offset (slope fixed at 1), i.e. a prior-shift correction;
- platt:     per-concept slope + offset on its own logit;
- multinom:  multinomial logistic regression from all 12 shape+margin logits to the site's label (shape classes as the
             site labels them, e.g. TOMPEI round/oval is one class; multi-label margins enter as weighted rows).
Top-1 is the argmax of the mapped probabilities; it is right when it is among the site's labels (round/oval accepts
round or oval). 'both' = shape and margin right on images where both are scored, i.e. the report's descriptor words.
Inputs: lesion-centred crops of the clean subset (as eval_external.py section 2), and the region the re-rank picks
(what an end-to-end report describes; scored on images where that region hits the lesion).
Splits: patients halved at random, NSPLIT times (mean and 2.5/97.5 percentiles over splits); a learning curve uses
smaller calibration samples drawn from the calibration half, scored on the same test half.

Run:  cd research && uv run --project .. --with scikit-learn --with pandas --with scipy python scripts/cbm/recal_external.py --dataset tompei|cdd
Out:  experiments/cbm_r1/recal_<dataset>.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_cbm as E  # noqa: E402
import train_cbm as T  # noqa: E402

NSPLIT = 50
SH = [0, 1, 2, 3]                                       # ROUND, OVAL, LOBULATED, IRREGULAR (indices into T.SHAPES)
MG = [0, 1, 2, 3, 4]


def sig(x):
    return 1 / (1 + np.exp(-x))


def ece(y, p, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(nb) if (b == k).any()))


class Maps:
    """Fit on calibration rows (logits L, multi-hot Y, mask M) for one concept group."""

    def __init__(self, kind, L=None, Y=None, M=None, Lall=None):
        self.kind = kind
        if kind == "none":
            return
        L, Y, Lall = L[M], Y[M], (None if Lall is None else Lall[M])
        if kind == "intercept":
            self.b = []
            for c in range(L.shape[1]):
                y, x = Y[:, c], L[:, c]
                nll = lambda b, x=x, y=y: -np.mean(y * np.log(sig(x + b) + 1e-9) + (1 - y) * np.log(1 - sig(x + b) + 1e-9))  # noqa: E731
                self.b.append(minimize_scalar(nll, bounds=(-15, 15), method="bounded").x)
        elif kind == "platt":
            self.m = []
            for c in range(L.shape[1]):
                y = Y[:, c]
                self.m.append(LogisticRegression(C=1.0).fit(L[:, [c]], y) if 0 < y.sum() < len(y) else float(y.mean()))
        elif kind == "multinom":
            # each label combination is a class; a row with k labels -> k rows of weight 1/k when combos are rare
            combos = pd.Series(["-".join(map(str, np.flatnonzero(y))) for y in Y])
            keep = combos.map(combos.value_counts()) >= 5
            rows, cls, w = [], [], []
            for i, (y, ok) in enumerate(zip(Y, keep)):
                if ok:
                    rows.append(i), cls.append(combos[i]), w.append(1.0)
                else:
                    for c in np.flatnonzero(y):
                        rows.append(i), cls.append(str(c)), w.append(1 / y.sum())
            self.m = LogisticRegression(C=1.0, max_iter=3000).fit(Lall[rows], cls, sample_weight=w)

    def top1_hits(self, L, Y, Lall):
        """per row: is the top-1 prediction among the labels"""
        if self.kind == "multinom":
            pred = self.m.classes_[self.m.predict_proba(Lall).argmax(1)]
            return np.array([all(y[int(c)] for c in s.split("-")) for s, y in zip(pred, Y)]), pred
        a = self.prob(L).argmax(1)
        return Y[np.arange(len(Y)), a] > 0, a.astype(str)

    def prob(self, L):
        if self.kind == "none":
            return sig(L)
        if self.kind == "intercept":
            return sig(L + np.array(self.b))
        return np.stack([m.predict_proba(L[:, [c]])[:, 1] if not isinstance(m, float) else np.full(len(L), m)
                         for c, m in enumerate(self.m)], 1)


def evaluate(cal, tst, D, head):
    """cal/tst: boolean row masks. D: dict of arrays. Returns metrics on tst for each map."""
    out = {}
    Lall = np.c_[D["ls"], D["lm"]]
    for kind in ("none", "intercept", "platt", "multinom"):
        r = {}
        hs = hm = None
        for g, L, Y, M in (("shape", D["ls"], D["ys"], D["ms"]), ("margin", D["lm"], D["ym"], D["mm"])):
            mp = Maps(kind, L[cal], Y[cal], M[cal], Lall[cal])
            t = tst & M
            hit, pred = mp.top1_hits(L[t], Y[t], Lall[t])
            r[f"{g}_acc"] = float(hit.mean())
            r[f"{g}_top_pred_share"] = float(pd.Series(pred).value_counts(normalize=True).iloc[0])   # 1 = one label always
            full = np.zeros(len(M), bool)
            full[t] = hit
            if g == "shape":
                hs = full
            else:
                hm = full
            if kind != "multinom":
                P = mp.prob(L)
                e = [ece(Y[t][:, c], P[t][:, c]) for c in range(Y.shape[1]) if 3 <= Y[t][:, c].sum() <= t.sum() - 3]
                r[f"{g}_ece"] = float(np.mean(e))
                D[f"p_{g}"] = P
        both = tst & D["ms"] & D["mm"]
        r["both_acc"] = float((hs & hm)[both].mean())
        if kind != "multinom" and head is not None:
            C = D["C"].copy()
            C[:, SH] = D["p_shape"]
            C[:, 7:12] = D["p_margin"]
            r["malig_auroc_cbis_head"] = float(roc_auc_score(D["y"][tst], head.predict_proba(C[tst])[:, 1]))
        out[kind] = r
    # majority labels from the calibration half; paired differences against it
    mh = {}
    for g, Y, M in (("shape", D["ys"], D["ms"]), ("margin", D["ym"], D["mm"])):
        c = Y[cal & M].sum(0).argmax()
        out.setdefault("majority", {})[f"{g}_acc"] = float(Y[tst & M][:, c].mean())
        mh[g] = (Y[:, c] > 0) & M
    both = tst & D["ms"] & D["mm"]
    out["majority"]["both_acc"] = float((mh["shape"] & mh["margin"])[both].mean())
    for kind in ("intercept", "platt", "multinom"):
        out[f"{kind}_minus_majority"] = {k: out[kind][k] - out["majority"][k] for k in ("shape_acc", "margin_acc", "both_acc")}
    return out


def gather(ds):
    cbm, ck = E.load("cbm")
    val_p = set(ck["val_patients"])
    Rtr, Ftr = T.load_split("train")
    Rall, Fx = T.load_split(ds)
    Rx = [r for r in Rall if r["lesions"]]
    clean = [r for r in Rx if r.get("multiplicity") == "Single" and len(r["lesions"]) == 1]

    pos_tr, _ = T.samples(Rtr)
    fit = [p for p in pos_tr if p["pid"] not in val_p]
    head = LogisticRegression(C=1.0, max_iter=2000).fit(E.truevec(fit), [p["malig"] for p in fit])

    def pack(o, items, labels):
        return {"ls": o["shape"][:, SH], "lm": o["margin"][:, MG], "C": E.cvec(o), "pid": np.array([q["pid"] for q in items]),
                "ys": np.stack([p["shape"][SH] for p in labels]), "ms": np.array([p["m_shape"] for p in labels]) > 0,
                "ym": np.stack([p["margin"] for p in labels]), "mm": np.array([p["m_margin"] for p in labels]) > 0,
                "y": np.array([p["malig"] for p in labels])}

    pos, _ = T.samples(clean)
    centred = pack(T.predict(cbm, pos, Fx), pos, pos)

    # region chosen by the CBIS re-rank (as eval_external.py), clean images only; scored where it hits the lesion
    alpha = json.load(open(E.OUT / "results.json"))["rerank_A1_top5"]["alpha"]["pc"]
    sd_e = json.load(open(E.OUT / f"external_{ds}.json"))["fixed_from_cbis"]["sd"]
    it = E.cand_items(clean)
    oc = T.predict(cbm, it, Fx)
    s = np.array([q["z"] for q in it]) / sd_e["z"] + alpha * oc["present"] / sd_e["pc"]
    best = pd.DataFrame({"idx": [q["idx"] for q in it], "s": s}).groupby("idx").s.idxmax()
    lab = {p["idx"]: p for p in pos}
    sel = [int(best[r["idx"]]) for r in clean if it[int(best[r["idx"]])]["hit"] and r["idx"] in lab]
    chosen = pack({k: v[sel] for k, v in oc.items()}, [it[i] for i in sel], [lab[it[i]["idx"]] for i in sel])
    return centred, chosen, head


def summarize(runs):
    keys = runs[0].keys()
    return {k: {m: {"mean": round(float(np.mean([r[k][m] for r in runs])), 4),
                    "pi95": np.percentile([r[k][m] for r in runs], [2.5, 97.5]).round(4).tolist()}
                for m in runs[0][k]} for k in keys}


def main(ds):
    centred, chosen, head = gather(ds)
    rng = np.random.default_rng(0)
    pts = np.unique(centred["pid"])
    res = {"dataset": ds, "n_centred": len(centred["pid"]), "n_patients": len(pts), "n_chosen_hit": len(chosen["pid"]),
           "nsplit": NSPLIT}
    splits = []
    for _ in range(NSPLIT):
        p = rng.permutation(pts)
        splits.append(set(p[: len(p) // 2]))
    for name, D in (("lesion_centred", centred), ("rerank_region_hit", chosen)):
        runs = []
        for cal_p in splits:
            cal = np.isin(D["pid"], list(cal_p))
            runs.append(evaluate(cal, ~cal, dict(D), head if name == "lesion_centred" else None))
        res[name] = summarize(runs)
    # learning curve: n calibration patients drawn from the calibration half, same test half
    curve = {}
    for n in (10, 25, 50, 100, 200):
        if n > len(pts) // 2:
            continue
        runs = []
        for cal_p in splits:
            sub = rng.choice(sorted(cal_p), n, replace=False)
            cal = np.isin(centred["pid"], sub)
            tst = ~np.isin(centred["pid"], list(cal_p))
            runs.append(evaluate(cal, tst, dict(centred), None))
        curve[n] = summarize(runs)
    res["learning_curve_lesion_centred"] = curve
    json.dump(res, open(E.OUT / f"recal_{ds}.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("lesion_centred", "rerank_region_hit")}, indent=1))
    print(json.dumps({n: {k: v[k] for k in ("none", "platt", "multinom", "majority")} for n, v in curve.items()}, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cdd", "tompei"], default="tompei")
    main(ap.parse_args().dataset)
