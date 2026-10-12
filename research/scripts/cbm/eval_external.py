# purpose:     external validation of the concept-bottleneck region model on CDD-CESM low-energy (digital) mammograms:
#              localization re-rank of A1's top 5, concepts, malignancy from concepts vs black box, end to end.
#              Everything (models, task head, re-rank weight and scales) is fixed on CBIS; nothing is tuned on CDD
# expectation: drop from CBIS Mass-Test (film -> digital, different readers/vocabulary); concept AUROCs above 0.5 and
#              malignancy above A1; re-rank gain over A1 smaller than on CBIS if the present head is film-specific
# created:     2026-10-11
"""Subsets: 'clean' = images labelled Single mass with exactly one hand-drawn region of mass size (2-30 mm radius) after
prep (labels are per image, regions carry no class, so only here is a label tied to one region); 'all' = every mass
image kept by prep (a hit on any region counts). Vocabulary: CDD uses BI-RADS 2013 (no 'lobulated'); CBIS 'ill-defined'
= CDD 'indistinct'. Shape top-1 is scored among the 4 CBIS shapes (lobulated is never right on CDD) and, secondarily,
among round/oval/irregular. Size truth = equivalent radius of the hand-drawn region (often a loose ellipse).

TOMPEI-CMMD (--dataset tompei): CMMD FFDM MLO, TOMPEI polygons and per-breast labels; shape 'round/oval' counts as
either round or oval, 'polygonal' is unscored; normal breasts give an image-level mass-vs-normal AUROC.

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/cbm/eval_external.py --dataset cdd|tompei
Out:  experiments/cbm_r1/external_<dataset>.json, external_<dataset>_per_image.csv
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
import train_cbm as T  # noqa: E402

NBOOT = 2000


def boot_ci(pids, fn, rng):
    pts = np.unique(pids)
    G = {p: np.flatnonzero(pids == p) for p in pts}
    vals = []
    for _ in range(NBOOT):
        ix = np.concatenate([G[p] for p in rng.choice(pts, len(pts))])
        vals.append(fn(ix))
    return np.nanpercentile(vals, [2.5, 97.5]).round(4).tolist()


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan


def main(ds):
    cbm, ck = E.load("cbm")
    bb, _ = E.load("bb")
    val_p = set(ck["val_patients"])
    Rtr, Ftr = T.load_split("train")
    Rall, Fx = T.load_split(ds)
    Rx = [r for r in Rall if r["lesions"]]
    Rn = [r for r in Rall if not r["lesions"]]          # normal breasts (TOMPEI only)
    rng = np.random.default_rng(0)

    # fixed on CBIS: task head (true concepts of training patients), re-rank weight and scales (validation patients)
    pos_tr, _ = T.samples(Rtr)
    fit = [p for p in pos_tr if p["pid"] not in val_p]
    ind = LogisticRegression(C=1.0, max_iter=2000).fit(E.truevec(fit), [p["malig"] for p in fit])
    alpha = json.load(open(E.OUT / "results.json"))["rerank_A1_top5"]["alpha"]
    Rva = [r for r in Rtr if r["patient_id"] in val_p]
    itv = E.cand_items(Rva)
    ov, ovb = T.predict(cbm, itv, Ftr), T.predict(bb, itv, Ftr)
    sd = {"z": np.std([q["z"] for q in itv], ddof=1), "pc": ov["present"].std(ddof=1), "pb": ovb["present"].std(ddof=1)}

    clean = {r["idx"] for r in Rx if r.get("multiplicity") == "Single" and len(r["lesions"]) == 1}
    res = {"dataset": ds, "n_images_all": len(Rx), "n_images_clean": len(clean), "n_normals": len(Rn),
           "n_patients_all": len({r["patient_id"] for r in Rx}),
           "n_patients_clean": len({r["patient_id"] for r in Rx if r["idx"] in clean}),
           "fixed_from_cbis": {"alpha": alpha, "sd": {k: float(v) for k, v in sd.items()}}}

    # 1. localization: re-rank A1's top 5
    it = E.cand_items(Rall)
    oc, ob = T.predict(cbm, it, Fx), T.predict(bb, it, Fx)
    D = pd.DataFrame({"idx": [q["idx"] for q in it], "pid": [q["pid"] for q in it], "k": [q["k"] for q in it],
                      "z": [q["z"] for q in it], "hit": [q["hit"] for q in it], "pc": oc["present"], "pb": ob["present"]})
    D["s_cbm"] = D.z / sd["z"] + alpha["pc"] * D.pc / sd["pc"]
    D["s_bb"] = D.z / sd["z"] + alpha["pb"] * D.pb / sd["pb"]
    lesion_idx = {r["idx"] for r in Rx}
    loc = {}
    for name, keep in (("all", lesion_idx), ("clean", clean)):
        d = D[D.idx.isin(keep)]
        sel = {c: d.loc[d.groupby("idx")[c].idxmax()].set_index("idx") for c in ["z", "pc", "s_cbm", "s_bb"]}
        pids = sel["z"].pid.to_numpy()
        L = {"n": int(len(sel["z"])), "ceiling_top5": float(d.groupby("idx").hit.max().mean()),
             "ceiling_top3": float(d[d.k < 3].groupby("idx").hit.max().mean())}
        for c in sel:
            L[c] = float(sel[c].hit.mean())
        for c in ["pc", "s_cbm", "s_bb"]:
            a, b = sel["z"].hit.to_numpy(), sel[c].hit.to_numpy()
            L[f"{c}_minus_A1"] = {"diff": float((b - a).mean()), "ci": boot_ci(pids, lambda ix: (b[ix] - a[ix]).mean(), rng)}
        loc[name] = L
        if name == "all":
            chosen = sel["s_cbm"]
    res["localization_top1_hit"] = loc
    if Rn:                                              # image-level mass vs normal, score = best candidate
        G = D.groupby("idx").agg(z=("z", "max"), pc=("pc", "max"), s_cbm=("s_cbm", "max"), pid=("pid", "first")).reset_index()
        G["y"] = G.idx.isin(lesion_idx).astype(int)
        yv, pv = G.y.to_numpy(), G.pid.to_numpy()
        det = {"n_mass": int(yv.sum()), "n_normal": int((1 - yv).sum())}
        for c in ["z", "pc", "s_cbm"]:
            v = G[c].to_numpy()
            det[c] = {"auroc": round(auc(yv, v), 4), "ci": boot_ci(pv, lambda ix, v=v: auc(yv[ix], v[ix]), rng)}
        a, b2 = G.z.to_numpy(), G.s_cbm.to_numpy()
        det["s_cbm_minus_z"] = {"diff": round(auc(yv, b2) - auc(yv, a), 4),
                                "ci": boot_ci(pv, lambda ix: auc(yv[ix], b2[ix]) - auc(yv[ix], a[ix]), rng)}
        res["detection_mass_vs_normal_auroc"] = det

    # 2. lesion-centred, clean subset
    pos, _ = T.samples([r for r in Rx if r["idx"] in clean])
    o, obl = T.predict(cbm, pos, Fx), T.predict(bb, pos, Fx)
    C, Ct = E.cvec(o), E.truevec(pos)
    y = np.array([p["malig"] for p in pos])
    pids = np.array([p["pid"] for p in pos])
    conc = {}
    for key, vocab, off in (("shape", T.SHAPES, 0), ("margin", T.MARGINS, 7)):
        msk = np.array([p["m_" + key] for p in pos]) > 0
        Tm = np.stack([p[key] for p in pos])
        conc[key] = {"n_labelled": int(msk.sum())}
        for c, v in enumerate(vocab):
            yy = Tm[msk, c]
            if 3 <= yy.sum() <= len(yy) - 3:
                conc[key][v] = {"auroc": round(auc(yy, C[msk, off + c]), 3), "prevalence": round(float(yy.mean()), 3)}
    tok = [set(p_l["shape"].split("-")) for p_l in [r["lesions"][0] for r in Rx if r["idx"] in clean]]
    tokm = [set(p_l["margins"].split("-")) for p_l in [r["lesions"][0] for r in Rx if r["idx"] in clean]]
    sh4 = np.array(E.MAIN_SHAPES)[C[:, :4].argmax(1)]
    sh3 = np.array(["ROUND", "OVAL", "IRREGULAR"])[C[:, [0, 1, 3]].argmax(1)]
    mg = np.array(T.MARGINS)[C[:, 7:12].argmax(1)]
    hs = np.array([t != {"N/A"} for t in tok])            # unscored labels (N/A, TOMPEI 'polygonal') left out
    hm = np.array([t != {"N/A"} for t in tokm])
    ok = lambda pred, labs, m: float(np.mean([p in t for p, t, k in zip(pred, labs, m) if k]))  # noqa: E731
    vals_s = pd.Series([t for ts in tok for t in ts if t != "N/A"]).value_counts()
    vals_m = pd.Series([t for ts in tokm for t in ts if t != "N/A"]).value_counts()
    conc["top1"] = {"n": len(pos), "n_shape_scored": int(hs.sum()), "n_margin_scored": int(hm.sum()),
                    "shape_acc_4": ok(sh4, tok, hs), "shape_acc_3": ok(sh3, tok, hs), "margin_acc": ok(mg, tokm, hm),
                    "majority_shape": vals_s.index[0], "majority_shape_acc": ok([vals_s.index[0]] * len(tok), tok, hs),
                    "majority_margin": vals_m.index[0], "majority_margin_acc": ok([vals_m.index[0]] * len(tokm), tokm, hm),
                    "pred_shape_dist": pd.Series(sh4).value_counts().to_dict(), "pred_margin_dist": pd.Series(mg).value_counts().to_dict()}
    conc["size_r_log"] = float(np.corrcoef(o["size"], [p["size"] for p in pos])[0, 1])
    conc["size_pred_over_true_median"] = float(np.median(np.exp(o["size"]) / np.exp([p["size"] for p in pos])))
    res["concepts_clean"] = conc

    # true concepts here lack 'lobulated' and use the region radius: only the descriptor parts are swapped in
    Cs = C.copy()
    Cs[:, :12] = Ct[:, :12]
    P = {"p_ind": ind.predict_proba(C)[:, 1], "p_bb": 1 / (1 + np.exp(-obl["malig"])), "p_true_desc": ind.predict_proba(Cs)[:, 1]}
    mal = {"n": len(y), "n_malignant": int(y.sum())}
    for k, v in P.items():
        mal[k] = {"auroc": round(auc(y, v), 4), "ci": boot_ci(pids, lambda ix, v=v: auc(y[ix], v[ix]), rng)}
    mal["bb_minus_ind"] = {"diff": round(auc(y, P["p_bb"]) - auc(y, P["p_ind"]), 4),
                           "ci": boot_ci(pids, lambda ix: auc(y[ix], P["p_bb"][ix]) - auc(y[ix], P["p_ind"][ix]), rng)}
    res["malignancy_lesion_centred_clean"] = mal

    # 3. end to end, all images: region chosen by s_cbm -> concepts -> head
    key = {(q["idx"], q["k"]): n for n, q in enumerate(it)}
    rows = []
    for r in Rx:
        ch = chosen.loc[r["idx"]]
        c = E.cvec(oc, key[(r["idx"], int(ch.k))])
        rows.append({"idx": r["idx"], "patient_id": r["patient_id"], "image": r["image"], "clean": r["idx"] in clean,
                     "hit": int(ch.hit), "p_malig": float(ind.predict_proba(c[None])[0, 1]),
                     "y_malig": int(r["lesions"][0]["pathology"] == "MALIGNANT"), "a1_top1_hit": int(r["cands"][0]["hits"] and any(r["cands"][0]["hits"]))})
    Pi = pd.DataFrame(rows)
    yy, pp, pid = Pi.y_malig.to_numpy(), Pi.p_malig.to_numpy(), Pi.patient_id.to_numpy()
    res["end_to_end_all"] = {"n": len(Pi), "top1_hit": float(Pi.hit.mean()),
                             "malignancy_auroc": {"value": round(auc(yy, pp), 4), "ci": boot_ci(pid, lambda ix: auc(yy[ix], pp[ix]), rng)},
                             "malignancy_auroc_when_hit": round(auc(Pi[Pi.hit == 1].y_malig, Pi[Pi.hit == 1].p_malig), 4)}
    res["cbis_reference"] = "Mass-Test: top-1 A1 0.376 -> 0.511; shape/margin top-1 0.50/0.52; malignancy CBM 0.826, bb 0.819"

    json.dump(res, open(E.OUT / f"external_{ds}.json", "w"), indent=1, default=float)
    Pi.to_csv(E.OUT / f"external_{ds}_per_image.csv", index=False)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cdd", "tompei"], default="cdd")
    main(ap.parse_args().dataset)
