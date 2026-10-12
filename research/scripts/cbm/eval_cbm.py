# purpose:     concept-bottleneck experiment, evaluation on T-CBIS Mass-Test: concept accuracy, malignancy from
#              concepts (independent / sequential CBM) vs the black-box twin, concept interventions, re-ranking A1's
#              top-5 candidates with the region model's mass-present score, and template reports whose numbers are
#              the model's actual computation
# expectation: concepts well above majority and the VLM; CBM malignancy AUROC a little below black-box; true concepts
#              raise it (intervention works); re-ranking may lift A1 top-1 (0.376) but not the small-mass misses that
#              never reach A1's top 5
# created:     2026-10-11
"""Models from train_cbm.py (frozen here). Task heads are logistic regressions (sklearn, C=1):
- independent: fitted on the TRUE concepts of the training patients (not val), applied to predicted concept probabilities;
- sequential: fitted on PREDICTED concepts of the validation patients.
Concept vector = shape probs (7) + margin probs (5) + predicted log radius. Re-rank weight alpha (score = A1 z/sd +
alpha * present logit/sd) chosen on validation images. Paired CIs: 2,000 patient bootstrap replicates.

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/cbm/eval_cbm.py
Out:  experiments/cbm_r1/results.json, per_lesion.csv, per_image.csv (reports); CBIS is public
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cbm as T  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "experiments" / "cbm_r1"
NBOOT = 2000
MAIN_SHAPES = T.SHAPES[:4]
SHORT = {"ARCHITECTURAL_DISTORTION": "architectural distortion", "ILL_DEFINED": "ill-defined", "LYMPH_NODE": "lymph node"}


def nice(s):
    return SHORT.get(s, s.lower())


def load(mode):
    ck = torch.load(T.ART / f"{mode}.pt", map_location="cpu", weights_only=False)
    net = T.Net(mode)
    net.load_state_dict(ck["model"])
    return net.cuda().eval(), ck


def cvec(o, k=None):
    s = 1 / (1 + np.exp(-o["shape"])) if k is None else 1 / (1 + np.exp(-o["shape"][k]))
    m = 1 / (1 + np.exp(-o["margin"])) if k is None else 1 / (1 + np.exp(-o["margin"][k]))
    z = o["size"] if k is None else o["size"][k]
    return np.c_[s, m, z] if k is None else np.r_[s, m, z]


def truevec(items):
    return np.c_[np.stack([p["shape"] for p in items]), np.stack([p["margin"] for p in items]),
                 [p["size"] for p in items]]


def cand_items(R):
    return [{"idx": r["idx"], "pid": r["patient_id"], "y": c["y"], "x": c["x"], "k": k, "z": c["z"],
             "hit": int(any(c["hits"])), "hits": c["hits"], "present": 0.0, "shape": np.zeros(7, np.float32),
             "m_shape": 0.0, "margin": np.zeros(5, np.float32), "m_margin": 0.0, "size": 0.0, "malig": 0.0}
            for r in R for k, c in enumerate(r["cands"])]


def main():
    cbm, ck = load("cbm")
    bb, ckb = load("bb")
    val_p = set(ck["val_patients"])
    Rtr, Ftr = T.load_split("train")
    Rte, Fte = T.load_split("test")
    pos_tr, _ = T.samples(Rtr)
    pos_te, _ = T.samples(Rte)
    fit = [p for p in pos_tr if p["pid"] not in val_p]
    val = [p for p in pos_tr if p["pid"] in val_p]

    # task heads
    ind = LogisticRegression(C=1.0, max_iter=2000).fit(truevec(fit), [p["malig"] for p in fit])
    o_val = T.predict(cbm, val, Ftr)
    seq = LogisticRegression(C=1.0, max_iter=2000).fit(cvec(o_val), [p["malig"] for p in val])

    # test, lesion-centred crops
    o = T.predict(cbm, pos_te, Fte)
    ob = T.predict(bb, pos_te, Fte)
    C = cvec(o)
    Ct = truevec(pos_te)
    y = np.array([p["malig"] for p in pos_te])
    L = pd.DataFrame({"idx": [p["idx"] for p in pos_te], "patient_id": [p["pid"] for p in pos_te],
                      "j": [p["j"] for p in pos_te], "r_eq_mm": [p["r_eq_mm"] for p in pos_te], "malig": y,
                      "p_ind": ind.predict_proba(C)[:, 1], "p_seq": seq.predict_proba(C)[:, 1],
                      "p_bb": 1 / (1 + np.exp(-ob["malig"])), "p_true": ind.predict_proba(Ct)[:, 1],
                      "present_cbm": o["present"], "present_bb": ob["present"],
                      "size_pred_mm": np.exp(o["size"])})
    for name, cols in (("true_shape", slice(0, 7)), ("true_margin", slice(7, 12)), ("true_size", slice(12, 13))):
        Cx = C.copy()
        has = np.array([p["m_shape"] if name == "true_shape" else p["m_margin"] if name == "true_margin" else 1
                        for p in pos_te]) > 0
        Cx[has, cols] = Ct[has, cols]
        L["p_" + name] = ind.predict_proba(Cx)[:, 1]
    res = {"n_test_lesions": len(L), "n_test_images": len(Rte), "checkpoint_epochs": {"cbm": ck["epoch"], "bb": ckb["epoch"]},
           "val": {"cbm": {k: v for k, v in ck["val"].items() if not k.startswith(("shape_", "margin_"))},
                   "bb": ckb["val"]}}

    # concepts
    conc = {}
    for key, vocab, off in (("shape", T.SHAPES, 0), ("margin", T.MARGINS, 7)):
        msk = np.array([p["m_" + key] for p in pos_te]) > 0
        Tm = np.stack([p[key] for p in pos_te])
        conc[key] = {"n_labelled": int(msk.sum())}
        for c, v in enumerate(vocab):
            yy = Tm[msk, c]
            if 3 <= yy.sum() <= len(yy) - 3:
                conc[key][v] = {"auroc": round(float(roc_auc_score(yy, C[msk, off + c])), 3), "prevalence": round(float(yy.mean()), 3)}
    conc["size_r_log"] = float(np.corrcoef(o["size"], [p["size"] for p in pos_te])[0, 1])
    # top-1 accuracy, same rule as multimodal_r1 (prediction among the BI-RADS options; correct if in the label tokens)
    single = {r["idx"] for r in Rte if len(r["lesions"]) == 1}
    sel = np.array([p["idx"] in single for p in pos_te])
    tok = lambda s: set(str(s).upper().split("-"))  # noqa: E731
    lab = {(r["idx"], j): L_ for r in Rte for j, L_ in enumerate(r["lesions"])}
    sh_pred = np.array(MAIN_SHAPES)[C[:, :4].argmax(1)]
    mg_pred = np.array(T.MARGINS)[C[:, 7:12].argmax(1)]
    sh_ok = np.array([sh_pred[k] in tok(lab[(p["idx"], p["j"])]["shape"]) for k, p in enumerate(pos_te)])
    mg_ok = np.array([mg_pred[k] in tok(lab[(p["idx"], p["j"])]["margins"]) for k, p in enumerate(pos_te)])
    conc["top1_single_mass"] = {"n": int(sel.sum()), "shape_acc": float(sh_ok[sel].mean()), "margin_acc": float(mg_ok[sel].mean()),
                                "reference": "multimodal_r1: VLM image-only shape 0.26 / margin 0.27; majority 0.35 / 0.33"}
    res["concepts"] = conc
    L["shape_pred"], L["margin_pred"], L["shape_ok"], L["margin_ok"] = sh_pred, mg_pred, sh_ok, mg_ok

    # malignancy + interventions, with patient bootstrap
    rng = np.random.default_rng(0)
    pts = L.patient_id.unique()
    picks = [rng.choice(pts, len(pts)) for _ in range(NBOOT)]
    G = {p: np.flatnonzero(L.patient_id.to_numpy() == p) for p in pts}

    def auc_ci(a, b=None):
        def f(ix):
            yy = y[ix]
            if yy.min() == yy.max():
                return np.nan
            return roc_auc_score(yy, L[a].to_numpy()[ix]) - (roc_auc_score(yy, L[b].to_numpy()[ix]) if b else 0)
        bs = [f(np.concatenate([G[p] for p in pk])) for pk in picks]
        return {"value": round(float(f(np.arange(len(L)))), 4), "ci": np.nanpercentile(bs, [2.5, 97.5]).round(4).tolist()}

    mal = {k: auc_ci(k) for k in ["p_ind", "p_seq", "p_bb", "p_true", "p_true_shape", "p_true_margin", "p_true_size"]}
    mal["bb_minus_ind"] = auc_ci("p_bb", "p_ind")
    mal["true_minus_ind"] = auc_ci("p_true", "p_ind")
    mal["reference"] = "multimodal_r1: A1 max logit 0.55, VLM 0.48-0.51 (image level)"
    L["size_bin"] = pd.cut(L.r_eq_mm, [0, 5, 8, 100], labels=["<=5", "5-8", ">8"]).astype(str)
    mal["by_size"] = {b: {k: round(float(roc_auc_score(g.malig, g[k])), 3) for k in ["p_ind", "p_bb", "p_true"]} | {"n": int(len(g))}
                      for b, g in L.groupby("size_bin") if g.malig.nunique() == 2}
    res["malignancy_auroc_lesion_centred"] = mal
    res["task_head_weights"] = {n: round(float(w), 3) for n, w in
                                zip([f"shape:{s}" for s in T.SHAPES] + [f"margin:{m}" for m in T.MARGINS] + ["log_radius"],
                                    ind.coef_[0])} | {"intercept": round(float(ind.intercept_[0]), 3)}

    # re-rank A1 top-5 candidates
    def cand_scores(R, F):
        it = cand_items(R)
        oc, obc = T.predict(cbm, it, F), T.predict(bb, it, F)
        D = pd.DataFrame({"idx": [q["idx"] for q in it], "pid": [q["pid"] for q in it], "k": [q["k"] for q in it],
                          "z": [q["z"] for q in it], "hit": [q["hit"] for q in it], "hits": [q["hits"] for q in it],
                          "pc": oc["present"], "pb": obc["present"]})
        return D, oc, it
    Rva = [r for r in Rtr if r["patient_id"] in val_p]
    Dv, _, _ = cand_scores(Rva, Ftr)
    Dt, oct_, itt = cand_scores(Rte, Fte)
    sd = {c: Dv[c].std() for c in ["z", "pc", "pb"]}

    def top1(D, col):
        return D.loc[D.groupby("idx")[col].idxmax()]

    alphas = np.r_[0, np.geomspace(0.05, 20, 40)]
    best = {}
    for pc in ["pc", "pb"]:
        sc = [(top1(Dv.assign(s=Dv.z / sd["z"] + a * Dv[pc] / sd[pc]), "s").hit.mean(), a) for a in alphas]
        best[pc] = max(sc)[1]
    for D in (Dv, Dt):
        D["s_cbm"] = D.z / sd["z"] + best["pc"] * D.pc / sd["pc"]
        D["s_bb"] = D.z / sd["z"] + best["pb"] * D.pb / sd["pb"]
    rr = {"alpha": best, "ceiling_any_top5": float(Dt.groupby("idx").hit.max().mean()),
          "ceiling_any_top3": float(Dt[Dt.k < 3].groupby("idx").hit.max().mean())}
    sel_t = {}
    for col in ["z", "pc", "pb", "s_cbm", "s_bb"]:
        t1 = top1(Dt, col)
        sel_t[col] = t1.set_index("idx")
        rr[col] = {"test_top1_hit": float(t1.hit.mean()), "val_top1_hit": float(top1(Dv, col).hit.mean())}
    pid_of = {r["idx"]: r["patient_id"] for r in Rte}
    for col in ["pc", "s_cbm", "s_bb"]:
        a, b = sel_t["z"].hit, sel_t[col].hit
        dd = (b - a).groupby(a.index.map(pid_of)).sum()
        nn = a.groupby(a.index.map(pid_of)).size()
        bs = [dd.reindex(pk).sum() / nn.reindex(pk).sum() for pk in picks]
        rr[col]["minus_A1"] = {"diff": float((b - a).mean()), "ci": np.percentile(bs, [2.5, 97.5]).round(4).tolist()}
    les_rows = []
    for r in Rte:
        for j, L_ in enumerate(r["lesions"]):
            row = {"idx": r["idx"], "r_eq_mm": L_["r_eq_mm"]}
            for col in ["z", "s_cbm"]:
                row[col] = int(sel_t[col].loc[r["idx"], "hits"][j]) if r["idx"] in sel_t[col].index else 0
            row["in_top5"] = int(any(c["hits"][j] for c in r["cands"]))
            les_rows.append(row)
    LR = pd.DataFrame(les_rows)
    LR["size_bin"] = pd.cut(LR.r_eq_mm, [0, 5, 8, 100], labels=["<=5", "5-8", ">8"]).astype(str)
    rr["lesion_found_by_size"] = LR.groupby("size_bin")[["z", "s_cbm", "in_top5"]].mean().round(3).to_dict("index")
    res["rerank_A1_top5"] = rr

    # end-to-end: region chosen by s_cbm -> concepts -> malignancy (image level) + template reports
    key = {(q["idx"], q["k"]): n for n, q in enumerate(itt)}
    w, b0 = ind.coef_[0], ind.intercept_[0]
    names = [f"{nice(s)} shape" for s in T.SHAPES] + [f"{nice(m)} margin" for m in T.MARGINS] + ["size"]
    rows, gap = [], 0.0
    for r in Rte:
        if r["idx"] not in sel_t["s_cbm"].index:
            continue
        ch = sel_t["s_cbm"].loc[r["idx"]]
        n = key[(r["idx"], int(ch.k))]
        c = cvec(oct_, n)
        pm = float(ind.predict_proba(c[None])[0, 1])
        contrib = w * c
        gap = max(gap, abs(1 / (1 + math.exp(-(b0 + contrib.sum()))) - pm))
        top = np.argsort(-np.abs(contrib))[:3]
        shp = np.argsort(-c[:4])[:2]
        mg = np.argsort(-c[7:12])[:2]
        rep = (f"Region {int(ch.k) + 1} of A1's top 5 (A1 score {ch.z:.2f}); mass-present probability "
               f"{1 / (1 + math.exp(-ch.pc)):.2f}. Shape: {nice(MAIN_SHAPES[shp[0]])} ({c[shp[0]]:.2f}), "
               f"then {nice(MAIN_SHAPES[shp[1]])} ({c[shp[1]]:.2f}). Margin: {nice(T.MARGINS[mg[0]])} ({c[7 + mg[0]]:.2f}), "
               f"then {nice(T.MARGINS[mg[1]])} ({c[7 + mg[1]]:.2f}). Radius about {math.exp(c[12]):.1f} mm. "
               f"Malignancy {pm:.2f} = sigmoid({b0:+.2f} " + " ".join(f"{contrib[k]:+.2f} [{names[k]}]" for k in top) +
               f" {contrib.sum() - contrib[top].sum():+.2f} [other])")
        rows.append({"idx": r["idx"], "patient_id": r["patient_id"], "image": r["image"], "region_k": int(ch.k) + 1,
                     "hit": int(ch.hit), "p_malig": pm,
                     "y_malig": int(any(L_["pathology"] == "MALIGNANT" for L_ in r["lesions"])), "report": rep,
                     "a1_z": float(ch.z), "p_present": float(1 / (1 + math.exp(-ch.pc)))}
                    | {f"c_{n}": float(v) for n, v in zip([f"shape:{s}" for s in T.SHAPES] +
                                                          [f"margin:{m}" for m in T.MARGINS] + ["log_radius"], c)})
    P = pd.DataFrame(rows)
    res["end_to_end_image"] = {"n": len(P), "top1_hit": float(P.hit.mean()),
                               "malignancy_auroc_all": float(roc_auc_score(P.y_malig, P.p_malig)),
                               "malignancy_auroc_when_hit": float(roc_auc_score(P[P.hit == 1].y_malig, P[P.hit == 1].p_malig))}
    # faithfulness check: the reported decomposition reproduces the reported probability
    res["report_decomposition_max_abs_error"] = gap

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=float)
    L.to_csv(OUT / "per_lesion.csv", index=False)
    P.to_csv(OUT / "per_image.csv", index=False)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
