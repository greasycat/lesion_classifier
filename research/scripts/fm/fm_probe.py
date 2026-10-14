# purpose:     logistic / ridge probes on frozen Mammo-CLIP and Mammo-FM region embeddings, fitted on CBIS
#              Mass-Training: mass-present (as a second opinion on A1's candidates), shape (7) and margin (5) one vs
#              rest, log radius, malignancy direct; scored on CBIS Mass-Test and TOMPEI against the concept model
# expectation: mass-present probe at or above the concept model's head off-site (zero-shot Mammo-FM already 0.74 on
#              TOMPEI) and fusing it lifts TOMPEI recall@5 past +0.05; concept probes below the concept model on CBIS
#              (frozen 512-d, coarse map) and maybe level with it on TOMPEI; malignancy below it
# created:     2026-10-13
"""Training go: user, 2026-10-13 (probes on frozen embeddings only). Features (fixed before fitting): the L2-normalised
20 mm and 40 mm region embeddings concatenated (1,024-d), standardised on the fitting rows. Fitting rows = CBIS
Mass-Training patients outside the concept model's validation split; that split (same patients) picks each probe's
C / alpha from a grid, then the fusion weights (as fm_eval.py), and is otherwise held out.
- present: positives = lesion centres + A1 candidates hitting a lesion; negatives = candidates hitting nothing + random
  breast points (as the concept model's negatives).
- shape / margin: one logistic per slot on lesions with a label (N/A masked, as the concept model); slots with < 10
  positives get the training prevalence.
- size: ridge on log equivalent radius. malignancy: logistic on lesions ("direct", the black-box analogue); also the
  CBIS task head (true-concept logistic, as hitl_topk.py) applied to the probe concepts ("bottleneck").
Lesion-centred metrics as strata_a1.py; the concept model on the same lesions for paired bootstrap deltas.

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/fm/fm_probe.py
Out:  experiments/fm_r1/fm_probe.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cbm"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_cbm as E  # noqa: E402
import eval_external as X  # noqa: E402
import fm_eval as F  # noqa: E402
import strata_a1 as S  # noqa: E402
import train_cbm as T  # noqa: E402

CS = (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0)
ALPHAS_R = (1, 10, 100, 1000, 1e4)


def feats(model, split):
    z = np.load(F.FMD / model / f"{split}.npz")
    Xf = np.c_[F.unit(z["emb20"]), F.unit(z["emb40"])]
    key = pd.MultiIndex.from_arrays([z["idx"], z["kind"], z["k"]])
    return pd.DataFrame(Xf, index=key)


def rows_for(Fm, keys):
    return Fm.loc[keys].to_numpy()


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else np.nan


def fit_logit(Xa, ya, Xv, yv):
    best = max(((auc(yv, LogisticRegression(C=c, max_iter=3000).fit(Xa, ya).decision_function(Xv)), c) for c in CS),
               key=lambda t: (np.nan_to_num(t[0]), -t[1]))
    return LogisticRegression(C=best[1], max_iter=3000).fit(Xa, ya), {"C": best[1], "val_auroc": round(best[0], 4)}


class Probes:
    def __init__(self, model, Rtr, val_p):
        Fm = feats(model, "train")
        self.sc = StandardScaler().fit(Fm.to_numpy())
        pos, _ = T.samples(Rtr)
        self.info = {}
        # present
        P, y, g = [], [], []
        for r in Rtr:
            v = r["patient_id"] in val_p
            for j, L in enumerate(r["lesions"]):
                if L["cy"] is not None:
                    P.append((r["idx"], "lesion", j)), y.append(1), g.append(v)
            for k, c in enumerate(r["cands"]):
                P.append((r["idx"], "cand", k)), y.append(int(any(c["hits"]))), g.append(v)
            for k in range(len(r.get("rand", []))):
                P.append((r["idx"], "rand", k)), y.append(0), g.append(v)
        Xp, y, g = self.x(Fm, P), np.array(y), np.array(g)
        self.present, self.info["present"] = fit_logit(Xp[~g], y[~g], Xp[g], y[g])
        # lesion-level probes
        Xl = self.x(Fm, [(p["idx"], "lesion", p["j"]) for p in pos])
        gv = np.array([p["pid"] in val_p for p in pos])
        self.slots = {}
        for key, vocab, mk in (("shape", T.SHAPES, "m_shape"), ("margin", T.MARGINS, "m_margin")):
            m = np.array([p[mk] > 0 for p in pos])
            Y = np.stack([p[key] for p in pos])
            for s, name in enumerate(vocab):
                ya, yv = Y[m & ~gv, s], Y[m & gv, s]
                if ya.sum() < 10 or yv.sum() < 1 or yv.sum() == len(yv):
                    self.slots[(key, s)] = float(ya.mean())
                    self.info[f"{key}:{name}"] = {"prevalence_only": True, "n_pos": int(ya.sum())}
                    continue
                self.slots[(key, s)], self.info[f"{key}:{name}"] = fit_logit(Xl[m & ~gv], ya, Xl[m & gv], yv)
        ls = np.array([p["size"] for p in pos])
        best = max(((np.corrcoef(Ridge(alpha=a).fit(Xl[~gv], ls[~gv]).predict(Xl[gv]), ls[gv])[0, 1], a) for a in ALPHAS_R))
        self.size = Ridge(alpha=best[1]).fit(Xl[~gv], ls[~gv])
        self.info["size"] = {"alpha": best[1], "val_r_log": round(float(best[0]), 4)}
        ym = np.array([p["malig"] for p in pos])
        self.malig, self.info["malignancy_direct"] = fit_logit(Xl[~gv], ym[~gv], Xl[gv], ym[gv])

    def x(self, Fm, keys):
        return self.sc.transform(rows_for(Fm, keys))

    def concepts(self, Xl):
        out = {}
        for key, n in (("shape", 7), ("margin", 5)):
            cols = []
            for s in range(n):
                m = self.slots[(key, s)]
                cols.append(np.full(len(Xl), m) if isinstance(m, float) else m.predict_proba(Xl)[:, 1])
            out[key] = np.stack(cols, 1)
        out["size"] = self.size.predict(Xl)
        return out


def main():
    rng = np.random.default_rng(0)
    cbm, ck = E.load("cbm")
    val_p = set(ck["val_patients"])
    Rtr, Ftr = T.load_split("train")
    pos_tr, _ = T.samples(Rtr)
    fit = [p for p in pos_tr if p["pid"] not in val_p]
    head = LogisticRegression(C=1.0, max_iter=2000).fit(E.truevec(fit), [p["malig"] for p in fit])
    Vr = [r for r in Rtr if r["patient_id"] in val_p]
    V = F.cand_table("train", Vr, Ftr, cbm, F.load_fm("train"))
    probes, res = {}, {"probe_fits": {}, "fusion_fits": {}}
    for m in F.MODELS:
        probes[m] = Probes(m, Rtr, val_p)
        res["probe_fits"][m] = probes[m].info
        Fv = feats(m, "train")
        V[f"probe_{m}"] = probes[m].present.decision_function(probes[m].x(Fv, list(zip(V.idx, ["cand"] * len(V), V.k))))
    fits = {"A1+CBM": F.choose(V, ["pc"]), "A1+CBM+mammofm_mass_20": F.choose(V, ["pc", "mammofm_mass_20"])}
    for m in F.MODELS:
        fits[f"A1+probe_{m}"] = F.choose(V, [f"probe_{m}"])
        fits[f"A1+CBM+probe_{m}"] = F.choose(V, ["pc", f"probe_{m}"])
    res["fusion_fits"] = fits

    for ds in ("test", "tompei", "dmid", "vindr", "msynth"):
        Rall, Fx = T.load_split(ds)
        keep = [r for r in Rall if ds == "test" or (not r["lesions"] and r.get("multiplicity", "Normal") == "Normal") or
                (r.get("multiplicity") == "Single" and len(r["lesions"]) == 1)]
        R = {r["idx"]: r for r in keep}
        k20 = {json.loads(l)["idx"]: json.loads(l)["cands"] for l in open(T.ROOT / ds / "cands_k20.jsonl")}
        D = F.cand_table(ds, keep, Fx, cbm, F.load_fm(ds), k20)
        D["les"] = D.idx.map(lambda i: bool(R[i]["lesions"]))
        Fms = {m: feats(m, ds) for m in F.MODELS}
        for m in F.MODELS:
            D[f"probe_{m}"] = probes[m].present.decision_function(probes[m].x(Fms[m], list(zip(D.idx, ["cand"] * len(D), D.k))))
        for name, f in fits.items():
            D[name] = F.fused(D, f)
        M = D[D.les]
        n_img, n_mass = len(keep), sum(len(r["lesions"]) for r in keep)
        out = {"n_images": n_img, "n_masses": n_mass, "scorers": {}}
        base = F.mass_ranks(M, "z", R)
        for s in ["z", "pc", "mammofm_mass_20"] + [f"probe_{m}" for m in F.MODELS] + list(fits):
            mr = F.mass_ranks(M, s, R)
            row = {"candidate_auroc": round(float(roc_auc_score(M.hit, M[s])), 4),
                   "recall_at": {k: round(float((mr["rank"] <= k).mean()), 3) for k in F.KS}, "froc": F.froc(D, s, R, n_img, n_mass)}
            if s != "z":
                pids = mr.pid.to_numpy()
                row["delta_vs_A1"] = {}
                for k in (1, 5):
                    a = (mr["rank"] <= k).to_numpy(float) - (base["rank"] <= k).to_numpy(float)
                    row["delta_vs_A1"][f"recall@{k}"] = [round(float(a.mean()), 3), X.boot_ci(pids, lambda ix: a[ix].mean(), rng)]
            if (~D.les).any():
                G = D.groupby("idx").agg(s=(s, "max"), les=("les", "first"))
                row["image_mass_vs_normal_auroc_max"] = round(float(roc_auc_score(G.les, G.s)), 4)
            out["scorers"][s] = row

        # lesion-centred concepts, size, malignancy: probes vs the concept model on the same masses
        pos, _ = T.samples([r for r in keep if r["lesions"]])
        o = T.predict(cbm, pos, Fx)
        Cc = E.cvec(o)
        base_df = lambda C, pdirect: pd.DataFrame({
            "pid": [p["pid"] for p in pos], "r_mm": [p["r_eq_mm"] for p in pos], "size_mm": np.exp(C[:, 12]),
            "y": [p["malig"] for p in pos], "subtlety": -1, "m_shape": [p["m_shape"] > 0 for p in pos],
            "m_margin": [p["m_margin"] > 0 for p in pos], "t_shape": [p["shape"] for p in pos],
            "t_margin": [p["margin"] for p in pos], "c_shape": list(C[:, :7]), "c_margin": list(C[:, 7:12]),
            "p_cbm": head.predict_proba(C)[:, 1], "p_bb": pdirect})
        Dc = base_df(Cc, 1 / (1 + np.exp(-T.predict(E.load("bb")[0], pos, Fx)["malig"])))
        con = {"concept_model": S.lesion_metrics(Dc, rng)}
        for m in F.MODELS:
            Xl = probes[m].x(Fms[m], [(p["idx"], "lesion", p["j"]) for p in pos])
            c = probes[m].concepts(Xl)
            Cp = np.c_[c["shape"], c["margin"], c["size"]]
            Dp = base_df(Cp, probes[m].malig.predict_proba(Xl)[:, 1])
            met = S.lesion_metrics(Dp, rng)
            # paired deltas vs the concept model (same masses): concept AUROC mean, both top-1, malignancy (bottleneck)
            pids = Dp.pid.to_numpy()
            yb = np.array([ts[np.argmax(cs[:4])] > 0 and tm[np.argmax(cm)] > 0 if (a and b) else np.nan
                           for ts, cs, tm, cm, a, b in zip(Dp.t_shape, Dp.c_shape, Dp.t_margin, Dp.c_margin, Dp.m_shape, Dp.m_margin)], float)
            yc = np.array([ts[np.argmax(cs[:4])] > 0 and tm[np.argmax(cm)] > 0 if (a and b) else np.nan
                           for ts, cs, tm, cm, a, b in zip(Dc.t_shape, Dc.c_shape, Dc.t_margin, Dc.c_margin, Dc.m_shape, Dc.m_margin)], float)
            d = yb - yc
            y = Dp.y.to_numpy()
            met["delta_vs_concept_model"] = {
                "both_top1": [round(float(np.nanmean(d)), 3), X.boot_ci(pids, lambda ix: np.nanmean(d[ix]), rng)],
                "malig_auroc_bottleneck": [round(auc(y, Dp.p_cbm) - auc(y, Dc.p_cbm), 4),
                                           X.boot_ci(pids, lambda ix: auc(y[ix], Dp.p_cbm.to_numpy()[ix]) - auc(y[ix], Dc.p_cbm.to_numpy()[ix]), rng)]}
            met["malig_auroc_direct"] = met.pop("malig_auroc_p_bb")
            met["malig_auroc_bottleneck"] = met.pop("malig_auroc_p_cbm")
            con[f"probe_{m}"] = met
        con["concept_model"]["malig_auroc_blackbox"] = con["concept_model"].pop("malig_auroc_p_bb")
        con["concept_model"]["malig_auroc_bottleneck"] = con["concept_model"].pop("malig_auroc_p_cbm")
        out["lesion_centred"] = con
        res[{"test": "cbis_test", "tompei": "tompei_clean", "dmid": "dmid_clean", "vindr": "vindr_clean", "msynth": "msynth_test"}[ds]] = out
        print(ds, "done", flush=True)

    json.dump(res, open(F.OUT / "fm_probe.json", "w"), indent=1, default=float)
    print("done")


if __name__ == "__main__":
    main()
