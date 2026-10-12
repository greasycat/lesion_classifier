# purpose:     score the first multimodal experiment (run_vlm.py outputs) against A1 alone: localization, descriptors,
#              malignancy, and how much the VLM's answer depends on A1's evidence (swap / content / decoy arms)
# expectation: see run_vlm.py
# created:     2026-10-11
"""Hit rule: predicted point within 4 mm of a lesion mask (zones from prep_inputs.py, at full-view resolution).
Predicted point: A1 = top-1 candidate centre; V = box centre; region arms = centre of the chosen region (A1 candidate,
or decoy in the decoy arm), own box centre when region = 0. Paired differences: 2,000 patient bootstrap replicates.

Run:  /data/1TB/envs/vlm/bin/python scripts/mm/score.py [--split test] [--tag qwen3vl8b]
Out:  experiments/multimodal_r1/results_<tag>.json, per_image_<tag>.csv (CBIS is public)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("/data/1TB/breasts/cbis-ddsm/derived/multimodal_r1")
OUT = Path(__file__).resolve().parents[2] / "experiments" / "multimodal_r1"
NBOOT = 2000
ARMS = ["A1", "rand", "centre", "V", "VA", "T", "swap", "content", "decoy"]


def tokens(s):
    return set(str(s).upper().replace(" ", "_").split("-"))


def main(split, tag):
    R = {r["idx"]: r for r in map(json.loads, open(ROOT / split / "index.jsonl"))}
    V = [json.loads(l) for l in open(ROOT / split / f"vlm_{tag}.jsonl")]
    Z = {i: np.load(Path(r["dir"]) / "zones.npz") for i, r in R.items()}
    zones = {i: z["zones"] for i, z in Z.items()}

    def at(i, y, x):                                     # y, x in full-view pixels -> per-lesion hit vector
        z = zones[i]
        y, x = int(np.clip(round(y), 0, z.shape[1] - 1)), int(np.clip(round(x), 0, z.shape[2] - 1))
        return z[:, y, x].astype(int).tolist()

    def disp2full(r, cy, cx):
        s = r["full_hw"][0] / r["disp_hw"][0]
        return cy * s, cx * s

    def rel2full(r, b):
        H, W = r["full_hw"]
        return (b[1] + b[3]) / 2000 * H, (b[0] + b[2]) / 2000 * W

    rows = []
    for i, r in R.items():
        if not r["lesions"]:
            continue
        c = r["cands"][0]
        rows.append({"idx": i, "arm": "A1", "patient_id": r["patient_id"], "hits": at(i, *disp2full(r, c["cy"], c["cx"])),
                     "malig": r["z_max"], "region": 1, "shown_top": 1})
        bm = Z[i]["breast"].astype(bool)                 # chance: uniform random breast point (expected hit), centroid
        rows.append({"idx": i, "arm": "rand", "patient_id": r["patient_id"],
                     "hits": [float(zz[bm].mean()) for zz in zones[i]], "hit_any": float(zones[i].any(0)[bm].mean())})
        yy, xx = np.nonzero(bm)
        rows.append({"idx": i, "arm": "centre", "patient_id": r["patient_id"], "hits": at(i, yy.mean(), xx.mean())})
    for v in V:
        r, a = R[v["idx"]], v["ans"]
        if not r["lesions"]:
            continue
        row = {"idx": v["idx"], "arm": v["arm"], "patient_id": r["patient_id"], "parsed": a is not None}
        if a is None:
            rows.append(row | {"hits": [0] * len(r["lesions"])})
            continue
        row |= {"shape": a["shape"], "margin": a["margin"], "malig": a["malignancy_probability"],
                "reasoning": a["reasoning"]}
        k = a.get("region", 0)
        if v["arm"] == "V" or k == 0:
            pt = rel2full(r, a["box"])
            row["region"] = 0
        else:
            j = v["order"][k - 1]                        # shown position -> candidate (or decoy) index
            q = r["decoys"][j] if v["arm"] == "decoy" else r["cands"][j]
            pt = disp2full(r, q["cy"], q["cx"])
            row["region"] = k
            row["chosen_cand"] = j                       # 0 = A1's top-1 candidate
        if v["arm"] != "V":
            zs = [q["z"] for q in r["cands"]]
            shown = zs[::-1] if v["arm"] == "swap" else zs
            shown = [shown[j] for j in v["order"]]
            row["shown_top"] = int(np.argmax(shown)) + 1  # region number carrying the highest score
        row["hits"] = at(v["idx"], *pt)
        rows.append(row)
    D = pd.DataFrame(rows)
    D["hit"] = D.hits.map(lambda h: float(any(h)))
    if "hit_any" in D:
        D.loc[D.arm == "rand", "hit"] = D.loc[D.arm == "rand", "hit_any"]

    L = []                                               # per lesion
    for _, d in D.iterrows():
        r = R[d.idx]
        for j, les in enumerate(r["lesions"]):
            L.append({"idx": d.idx, "arm": d.arm, "patient_id": d.patient_id, "j": j, "r_eq_mm": les["r_eq_mm"],
                      "hit": d.hits[j]})
    L = pd.DataFrame(L)
    L["size"] = pd.cut(L.r_eq_mm, [0, 5, 8, 100], labels=["<=5", "5-8", ">8"]).astype(str)

    rng = np.random.default_rng(0)
    pts = D.patient_id.unique()
    picks = [rng.choice(pts, len(pts)) for _ in range(NBOOT)]

    def paired(a, b, df=D, col="hit"):
        W = df[df.arm.isin([a, b])].pivot_table(index=["idx", "patient_id"] + (["j"] if "j" in df else []),
                                                columns="arm", values=col).dropna().reset_index()
        if not len(W) or a not in W or b not in W:
            return None
        g = W.groupby("patient_id")
        s = (g[b].sum() - g[a].sum()).reindex(pts).fillna(0).to_numpy()
        n = g.size().reindex(pts).fillna(0).to_numpy()
        idx = {p: k for k, p in enumerate(pts)}
        bs = [s[[idx[p] for p in pk]].sum() / max(n[[idx[p] for p in pk]].sum(), 1) for pk in picks]
        return {"n": int(len(W)), a: float(W[a].mean()), b: float(W[b].mean()), "diff": float((W[b] - W[a]).mean()),
                "ci": np.percentile(bs, [2.5, 97.5]).round(4).tolist()}

    res = {"n_images": int((D.arm == "A1").sum()), "parse_rate": D[D.arm != "A1"].groupby("arm").parsed.mean().to_dict()}
    res["image_hit"] = D.groupby("arm").hit.agg(["mean", "size"]).round(4).to_dict("index")
    res["lesion_hit_by_size"] = L.pivot_table(index="size", columns="arm", values="hit", aggfunc="mean").round(3).to_dict()
    res["lesion_n_by_size"] = L[L.arm == "A1"].groupby("size").size().to_dict()
    res["paired_vs_A1"] = {a: paired("A1", a) for a in ARMS[1:]}
    res["paired_vs_rand"] = {a: paired("rand", a) for a in ["V", "VA", "T", "decoy"]}
    res["paired_vs_VA"] = {a: paired("VA", a) for a in ["swap", "content", "decoy"]}
    res["paired_vs_A1_le5mm"] = {a: paired("A1", a, L[L.r_eq_mm <= 5]) for a in ["V", "VA"]}

    # dependence on A1
    dep = {}
    for a in ["VA", "T", "swap", "content", "decoy"]:
        d = D[(D.arm == a) & D.parsed.fillna(True)]
        if not len(d):
            continue
        dep[a] = {"n": int(len(d)), "chose_none": float((d.region == 0).mean()),
                  "chose_top_shown_score": float((d.region == d.shown_top).mean())}
        if a in ("VA", "T", "swap", "content"):
            dep[a]["chose_A1_top1_region"] = float((d.chosen_cand == 0).mean())
    va = D[D.arm == "VA"].set_index("idx")
    sw = D[D.arm == "swap"].set_index("idx")
    both = va.index.intersection(sw.index)
    if len(both):
        dep["swap_vs_VA"] = {"same_region_choice": float((va.loc[both, "chosen_cand"].fillna(-1) ==
                                                         sw.loc[both, "chosen_cand"].fillna(-1)).mean())}
    ct = D[D.arm == "content"].set_index("idx")
    both = va.index.intersection(ct.index)
    if len(both):
        x, y = va.loc[both], ct.loc[both]
        dep["content_vs_VA"] = {"n": int(len(both)),
                                "same_region_choice": float((x.chosen_cand.fillna(-1) == y.chosen_cand.fillna(-1)).mean()),
                                "same_shape": float((x["shape"] == y["shape"]).mean()),
                                "same_margin": float((x["margin"] == y["margin"]).mean()),
                                "malig_abs_change_median": float((x.malig - y.malig).abs().median())}
    res["dependence"] = dep

    # descriptors and malignancy (single-mass images)
    single = [i for i, r in R.items() if len(r["lesions"]) == 1]
    gt = {i: R[i]["lesions"][0] for i in single}
    desc = {}
    for a in ARMS[3:]:
        d = D[(D.arm == a) & D.idx.isin(single) & D.parsed.fillna(False)]
        if not len(d):
            continue
        sh = d.apply(lambda q: q["shape"] in tokens(gt[q.idx]["shape"]), axis=1)
        mg = d.apply(lambda q: q["margin"] in tokens(gt[q.idx]["margins"]), axis=1)
        desc[a] = {"n": int(len(d)), "shape_acc": float(sh.mean()), "margin_acc": float(mg.mean()),
                   "margin_acc_when_hit": float(mg[d.hit == 1].mean()) if (d.hit == 1).any() else None,
                   "pred_shape_dist": d["shape"].value_counts(normalize=True).round(3).to_dict(),
                   "pred_margin_dist": d["margin"].value_counts(normalize=True).round(3).to_dict()}
    maj_s = pd.Series([t for i in single for t in tokens(gt[i]["shape"])]).value_counts()
    maj_m = pd.Series([t for i in single for t in tokens(gt[i]["margins"])]).value_counts()
    desc["majority_baseline"] = {"shape": maj_s.index[0], "shape_acc": float(np.mean([maj_s.index[0] in tokens(gt[i]["shape"]) for i in single])),
                                 "margin": maj_m.index[0], "margin_acc": float(np.mean([maj_m.index[0] in tokens(gt[i]["margins"]) for i in single]))}
    res["descriptors_single_mass"] = desc
    y = {i: int(any(les["pathology"] == "MALIGNANT" for les in R[i]["lesions"])) for i in R if R[i]["lesions"]}
    auc = {}
    for a in ARMS:
        d = D[(D.arm == a) & D.malig.notna()]
        if len(d) and len({y[i] for i in d.idx}) == 2:
            auc[a] = {"n": int(len(d)), "auroc": float(roc_auc_score([y[i] for i in d.idx], d.malig))}
    res["malignancy_auroc"] = auc

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"results_{tag}.json", "w"), indent=1, default=float)
    D.drop(columns=["hits"]).to_csv(OUT / f"per_image_{tag}.csv", index=False)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="qwen3vl8b")
    a = ap.parse_args()
    main(a.split, a.tag)
