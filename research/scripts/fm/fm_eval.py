# purpose:     is a frozen mammography CLIP model (Mammo-CLIP B5, Mammo-FM) a useful second opinion on A1's top-20
#              candidates: zero-shot "mass" score alone and fused with A1's score (vs the concept model's mass-present
#              head as the in-house second opinion), recall at k per mass, FROC, image mass vs normal (TOMPEI), and
#              zero-shot shape / margin / malignancy on lesion-centred regions against the concept model
# expectation: as a detector it adds little to A1 (whole-image models localise poorly); fused, it may lift TOMPEI
#              recall@5 by a few points and cut false regions; zero-shot concepts near chance (screening reports with
#              BI-RADS 0-2 rarely describe suspicious masses). Kill rule (set before scoring): drop the idea if fusion
#              lifts TOMPEI recall@5 by < 0.05 and does not cut false regions at fixed sensitivity
# created:     2026-10-12
"""Embeddings from fm_extract.py. Zero-shot score of a binary task = cos(region, positive prompt) - cos(region,
negative prompt) (the authors' softmax over the pair is monotone in it); 4 shapes / 5 margins: argmax cosine, and
one-vs-rest cosine minus the mean of the others for concept AUROC. Primary prompts = the authors' ("no mass" / "mass",
"no malignancy" / "malignancy"); "_alt" prompts are a fixed sensitivity check. Exploratory, added after the first
scoring showed Mammo-CLIP's mass score inverted: "signed:" fusions let the CBIS validation grid pick the sign too.

Fusion as the existing re-rank (eval_cbm.py): score = z / sd_z + a * f / sd_f (+ b * present / sd_pc), weights from
a grid chosen to maximise top-1 hit on CBIS validation patients' top-5 candidates (CBIS Mass-Training, held out from
the concept model), sds from those candidates; then fixed. Recall at k per mass = some candidate among the top k (by
the score) hits the mass. Sets as a1_detection.py: CBIS Mass-Test all images; TOMPEI clean single-mass images +
normal breasts (FROC false regions and image AUROC include normals). Paired CIs: 2,000 patient bootstrap replicates.

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/fm/fm_eval.py
Out:  experiments/fm_r1/fm_eval.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cbm"))
import eval_cbm as E  # noqa: E402
import eval_external as X  # noqa: E402
import strata_a1 as S  # noqa: E402
import train_cbm as T  # noqa: E402

FMD = Path("/data/1TB/breasts/cbis-ddsm/derived/fm_r1")
OUT = Path(__file__).resolve().parents[2] / "experiments" / "fm_r1"
MODELS, BOXES = ("mammoclip", "mammofm"), (20, 40)
KS, FP = (1, 3, 5, 10, 20), (0.5, 1, 2, 4)
ALPHAS = np.r_[0, np.geomspace(0.05, 20, 40)]
SIGNED = np.r_[-ALPHAS[:0:-1], ALPHAS]     # exploratory (added after the first scoring): validation also picks the sign


def unit(e):
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def binary(e, t):
    return e @ t[1] - e @ t[0]


def load_fm(split):
    """per model: text dict, table of points with zero-shot scores, image-level scores"""
    out = {}
    for m in MODELS:
        tx = np.load(FMD / m / "text.npz")
        z = np.load(FMD / m / f"{split}.npz")
        P = pd.DataFrame({"idx": z["idx"], "kind": z["kind"], "k": z["k"]})
        for b in BOXES:
            e = unit(z[f"emb{b}"])
            for task in ("mass", "mass_alt", "malignancy", "malignancy_alt"):
                P[f"{task}_{b}"] = binary(e, tx[task])
            P[f"shape_{b}"] = list(e @ tx["shape"].T)
            P[f"margin_{b}"] = list(e @ tx["margin"].T)
        ie = unit(z["img_emb"])
        I = pd.DataFrame({"idx": z["img_idx"], "mass": binary(ie, tx["mass"]), "mass_alt": binary(ie, tx["mass_alt"]),
                          "malignancy": binary(ie, tx["malignancy"]),
                          "malignancy_alt": binary(ie, tx["malignancy_alt"])})
        out[m] = (P, I)
    return out


def cand_table(split, R, Fx, cbm, fm, k20=None):
    rs = [r | {"cands": k20[r["idx"]]} if k20 else r for r in R]
    it = E.cand_items(rs)
    pc = T.predict(cbm, it, Fx)["present"]
    D = pd.DataFrame({"idx": [q["idx"] for q in it], "pid": [q["pid"] for q in it], "k": [q["k"] for q in it],
                      "z": [q["z"] for q in it], "hit": [q["hit"] for q in it], "hits": [q["hits"] for q in it],
                      "pc": pc})
    for m, (P, _) in fm.items():
        C = P[P.kind == "cand"].set_index(["idx", "k"])
        for b in BOXES:
            for task in ("mass", "mass_alt"):
                D[f"{m}_{task}_{b}"] = C.loc[list(zip(D.idx, D.k)), f"{task}_{b}"].to_numpy()
    return D


def top1(D, col):
    return D.loc[D.groupby("idx")[col].idxmax()]


def choose(V, cols, grids=None):
    """grid weights on validation (top-1 hit); score = z/sd + sum a_c * c/sd_c"""
    sd = {c: V[c].std(ddof=1) for c in ["z"] + cols}
    grids = np.array(np.meshgrid(*(grids or [ALPHAS] * len(cols)))).reshape(len(cols), -1).T
    best = max(((top1(V.assign(s=V.z / sd["z"] + sum(a * V[c] / sd[c] for a, c in zip(w, cols))), "s").hit.mean(),
                 -sum(abs(w)), tuple(w)) for w in grids))
    return {"weights": dict(zip(cols, map(float, best[2]))), "val_top1": float(best[0]), "sd": {k: float(v) for k, v in sd.items()}}


def fused(D, fit):
    sd, w = fit["sd"], fit["weights"]
    return D.z / sd["z"] + sum(a * D[c] / sd[c] for c, a in w.items())


def mass_ranks(D, col, R):
    """per mass (image idx, lesion j): rank (1-based) of the first candidate hitting it under score col, else 99"""
    rows = []
    for i, g in D.sort_values(col, ascending=False).groupby("idx", sort=False):
        H = np.array(list(g.hits))
        for j in range(len(R[i]["lesions"])):
            h = np.flatnonzero(H[:, j]) if len(H) else []
            rows.append({"idx": i, "pid": g.pid.iloc[0], "j": j, "rank": int(h[0]) + 1 if len(h) else 99})
    return pd.DataFrame(rows)


def froc(D, col, R, n_img, n_mass):
    s = np.sort(D[col].unique())[::-1]
    out = []
    for fp in FP:
        thr = s[0]
        for t in s:
            if ((D[col] >= t) & (D.hit == 0)).sum() / n_img > fp:
                break
            thr = t
        kept = D[D[col] >= thr]
        found = sum(any(h[j] for h in kept[kept.idx == i].hits) for i in kept.idx.unique() for j in range(len(R[i]["lesions"])))
        out.append({"false_per_image": fp, "mass_sensitivity": round(found / n_mass, 3)})
    return out


def concept_frame(pos, P, b, o_size=None):
    L = P[P.kind == "lesion"].set_index(["idx", "k"])
    rows = L.loc[[(p["idx"], p["j"]) for p in pos]]
    pad = lambda v: np.r_[v, np.full(3, -np.inf)]                    # 4 shapes -> the 7-slot layout of lesion_metrics
    ovr = lambda M: [v - (v.sum() - v) / (len(v) - 1) for v in M]   # one vs rest
    return pd.DataFrame({"pid": [p["pid"] for p in pos], "r_mm": [p["r_eq_mm"] for p in pos],
                         "size_mm": np.full(len(pos), np.nan), "y": [p["malig"] for p in pos],
                         "subtlety": -1, "m_shape": [p["m_shape"] > 0 for p in pos],
                         "m_margin": [p["m_margin"] > 0 for p in pos], "t_shape": [p["shape"] for p in pos],
                         "t_margin": [p["margin"] for p in pos],
                         "c_shape": [pad(v) for v in ovr(np.stack(rows[f"shape_{b}"]))],
                         "c_margin": ovr(np.stack(rows[f"margin_{b}"])),
                         "p_cbm": rows[f"malignancy_{b}"].to_numpy(), "p_bb": rows[f"malignancy_alt_{b}"].to_numpy()})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cbm, ck = E.load("cbm")
    val_p = set(ck["val_patients"])
    Rtr, Ftr = T.load_split("train")
    Vr = [r for r in Rtr if r["patient_id"] in val_p]
    V = cand_table("train", Vr, Ftr, cbm, load_fm("train"))
    variants = [f"{m}_mass_{b}" for m in MODELS for b in BOXES]
    fits = {"A1+CBM": choose(V, ["pc"])}
    for v in variants:
        fits[f"A1+{v}"] = choose(V, [v])
        fits[f"A1+CBM+{v}"] = choose(V, ["pc", v])
    for v in variants + [f"{m}_mass_alt_{b}" for m in MODELS for b in BOXES]:
        fits[f"signed:A1+CBM+{v}"] = choose(V, ["pc", v], [ALPHAS, SIGNED])
    res = {"n_val_images": int(V.idx.nunique()), "fusion_fits": fits}

    for ds in ("test", "tompei", "dmid", "vindr", "msynth"):
        Rall, Fx = T.load_split(ds)
        keep = [r for r in Rall if ds == "test" or (not r["lesions"] and r.get("multiplicity", "Normal") == "Normal") or
                (r.get("multiplicity") == "Single" and len(r["lesions"]) == 1)]
        R = {r["idx"]: r for r in keep}
        k20 = {json.loads(l)["idx"]: json.loads(l)["cands"] for l in open(T.ROOT / ds / "cands_k20.jsonl")}
        fm = load_fm(ds)
        D = cand_table(ds, keep, Fx, cbm, fm, k20)
        D["les"] = D.idx.map(lambda i: bool(R[i]["lesions"]))
        for name, fit in fits.items():
            D[name] = fused(D, fit)
        M = D[D.les]
        n_img, n_mass = len(keep), sum(len(r["lesions"]) for r in keep)
        scorers = ["z", "pc"] + variants + [f"{m}_mass_alt_{b}" for m in MODELS for b in BOXES] + list(fits)
        out = {"n_images": n_img, "n_mass_images": int(M.idx.nunique()), "n_masses": n_mass, "scorers": {}}
        base = mass_ranks(M, "z", R)
        for s in scorers:
            mr = mass_ranks(M, s, R)
            row = {"candidate_auroc": round(float(roc_auc_score(M.hit, M[s])), 4),
                   "recall_at": {k: round(float((mr["rank"] <= k).mean()), 3) for k in KS}}
            if s != "z" and not s.startswith(("mammoclip_mass_alt", "mammofm_mass_alt")):
                a = (mr["rank"] <= 5).to_numpy(float) - (base["rank"] <= 5).to_numpy(float)
                a1 = (mr["rank"] <= 1).to_numpy(float) - (base["rank"] <= 1).to_numpy(float)
                pids = mr.pid.to_numpy()
                row["delta_vs_A1"] = {"recall@1": [round(float(a1.mean()), 3), X.boot_ci(pids, lambda ix: a1[ix].mean(), rng)],
                                      "recall@5": [round(float(a.mean()), 3), X.boot_ci(pids, lambda ix: a[ix].mean(), rng)]}
            row["froc"] = froc(D, s, R, n_img, n_mass)
            if (~D.les).any():
                G = D.groupby("idx").agg(s=(s, "max"), les=("les", "first"))
                row["image_mass_vs_normal_auroc_max"] = round(float(roc_auc_score(G.les, G.s)), 4)
            out["scorers"][s] = row
        if (~D.les).any():
            lab = pd.Series({i: bool(r["lesions"]) for i, r in R.items()})
            out["image_embedding_mass_vs_normal_auroc"] = {
                m: {t: round(float(roc_auc_score(lab.loc[I.idx[I.idx.isin(R)]], I.set_index("idx").loc[I.idx[I.idx.isin(R)], t])), 4)
                    for t in ("mass", "mass_alt")} for m, (_, I) in fm.items()}

        # lesion-centred zero-shot concepts and malignancy (masses as strata_a1.py)
        Rx = [r for r in keep if r["lesions"]]
        pos, _ = T.samples(Rx)
        con = {}
        for m, (P, I) in fm.items():
            for b in BOXES:
                met = S.lesion_metrics(concept_frame(pos, P, b), rng)
                met["malig_auroc_fm"] = met.pop("malig_auroc_p_cbm")
                met["malig_auroc_fm_alt"] = met.pop("malig_auroc_p_bb")
                for k in ("size_r_log", "size_pred_over_true_median", "subtlety_mean"):
                    met.pop(k, None)
                con[f"{m}_{b}"] = met
            Ii = I.set_index("idx")
            ym = pd.Series({r["idx"]: int(any(L["pathology"] == "MALIGNANT" for L in r["lesions"])) for r in Rx})
            if ym.nunique() < 2:                       # M-SYNTH: simulated lesions carry no malignancy
                continue
            con[f"{m}_image_malignancy_auroc"] = {t: round(float(roc_auc_score(ym, Ii.loc[ym.index, t])), 4)
                                                  for t in ("malignancy", "malignancy_alt")}
        out["lesion_centred_zero_shot"] = con
        res[{"test": "cbis_test", "tompei": "tompei_clean", "dmid": "dmid_clean", "vindr": "vindr_clean", "msynth": "msynth_test"}[ds]] = out
        print(ds, "done", flush=True)

    json.dump(res, open(OUT / "fm_eval.json", "w"), indent=1, default=float)
    print("done")


if __name__ == "__main__":
    main()
