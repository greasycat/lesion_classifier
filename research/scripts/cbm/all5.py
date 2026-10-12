# purpose:     keep all 5 of A1's candidates instead of the re-rank's single pick: what is caught, how many false
#              regions come with it, and how image-level malignancy behaves when it is pooled over the 5 regions;
#              plus filtering the 5 by the concept model's mass-present probability (a threshold instead of a ranker)
# expectation: catch = the top-5 ceiling (CBIS 0.61, TOMPEI 0.87) at the price of ~4 false regions per image; a
#              mass-present threshold removes most false regions while keeping most caught masses; pooled malignancy
#              (max over regions) about as good as the single pick
# created:     2026-10-12
"""Everything fixed on CBIS (models, task head). Images: CBIS Mass-Test (348), TOMPEI lesion images (997) and normal
breasts (1051). Per candidate: p_present = sigmoid(mass-present logit), p_malig = CBIS head on its concepts.
Image malignancy pooled over the candidates: max p_malig; max p_present * p_malig; present-weighted mean; and the
re-rank pick for reference. Threshold sweep: keep candidates with p_present >= t; caught = a kept candidate hits a
lesion; false regions = kept candidates that hit nothing (per lesion image, and per normal image on TOMPEI).

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/cbm/all5.py
Out:  experiments/cbm_r1/all5.json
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

THRESH = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99)


def main():
    cbm, ck = E.load("cbm")
    val_p = set(ck["val_patients"])
    Rtr, Ftr = T.load_split("train")
    pos_tr, _ = T.samples(Rtr)
    fit = [p for p in pos_tr if p["pid"] not in val_p]
    head = LogisticRegression(C=1.0, max_iter=2000).fit(E.truevec(fit), [p["malig"] for p in fit])
    alpha = json.load(open(E.OUT / "results.json"))["rerank_A1_top5"]["alpha"]["pc"]
    itv = E.cand_items([r for r in Rtr if r["patient_id"] in val_p])
    ov = T.predict(cbm, itv, Ftr)
    sd = {"z": np.std([q["z"] for q in itv], ddof=1), "pc": ov["present"].std(ddof=1)}
    res = {}
    for ds in ("test", "tompei"):
        Rall, Fx = T.load_split(ds)
        it = E.cand_items(Rall)
        o = T.predict(cbm, it, Fx)
        lesion = {r["idx"]: bool(r["lesions"]) for r in Rall}
        ymal = {r["idx"]: int(any(L["pathology"] == "MALIGNANT" for L in r["lesions"])) for r in Rall}
        Q = pd.DataFrame({"idx": [q["idx"] for q in it], "pid": [q["pid"] for q in it], "k": [q["k"] for q in it],
                          "hit": [q["hit"] for q in it], "pp": 1 / (1 + np.exp(-o["present"])),
                          "pm": head.predict_proba(E.cvec(o))[:, 1],
                          "s": np.array([q["z"] for q in it]) / sd["z"] + alpha * o["present"] / sd["pc"]})
        Q["les"] = Q.idx.map(lesion)
        L, N = Q[Q.les], Q[~Q.les]
        out = {"n_lesion_images": int(L.idx.nunique()), "n_normal_images": int(N.idx.nunique()),
               "candidates_per_image_mean": float(Q.groupby("idx").size().mean())}

        # what is caught: single pick vs all 5
        g = L.groupby("idx")
        pick = L.loc[g.s.idxmax()]
        out["caught"] = {"a1_top1": float(L[L.k == 0].hit.mean()), "rerank_pick": float(pick.hit.mean()),
                         "all5": float(g.hit.max().mean())}

        # threshold on mass-present instead of a ranker
        sweep = []
        for t in THRESH:
            K = L[L.pp >= t]
            kept = K.groupby("idx")
            row = {"t": t, "caught": float(K.groupby("idx").hit.max().reindex(L.idx.unique(), fill_value=0).mean()),
                   "kept_per_lesion_image": float(kept.size().reindex(L.idx.unique(), fill_value=0).mean()),
                   "false_per_lesion_image": float((1 - K.hit).groupby(K.idx).sum().reindex(L.idx.unique(), fill_value=0).mean())}
            if len(N):
                row["false_per_normal_image"] = float((N.pp >= t).groupby(N.idx).sum().mean())
                row["normal_images_with_any_region"] = float((N.pp >= t).groupby(N.idx).any().mean())
            sweep.append(row)
        out["present_threshold_sweep"] = sweep

        # image-level malignancy, lesion images
        img = pd.DataFrame({"pick": pick.set_index("idx").pm, "max": g.pm.max(),
                            "max_pp_x_pm": (L.pp * L.pm).groupby(L.idx).max(),
                            "wmean": (L.pp * L.pm).groupby(L.idx).sum() / L.pp.groupby(L.idx).sum()})
        img["y"] = img.index.map(ymal)
        out["image_malignancy_auroc"] = {c: round(float(roc_auc_score(img.y, img[c])), 4) for c in ("pick", "max", "max_pp_x_pm", "wmean")}
        out["image_malignancy_auroc"]["n"] = len(img)
        out["image_malignancy_auroc"]["n_malignant"] = int(img.y.sum())
        # how often the highest-malignancy region is a false region
        top_m = L.loc[g.pm.idxmax()]
        out["max_malig_region_is_false"] = float(1 - top_m.hit.mean())
        res["cbis_test" if ds == "test" else "tompei"] = out
    json.dump(res, open(E.OUT / "all5.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
