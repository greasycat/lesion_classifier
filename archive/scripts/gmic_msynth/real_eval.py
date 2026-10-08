# purpose:     arm B real-data transfer: image-level AUROC/AUPRC (2,000 patient-level bootstrap), paired DeLong
#              and paired patient bootstrap for retrained GMIC vs GMIC zero-shot (top-1 and 5-ensemble) vs
#              Shen 2019 End2end on CBIS-DDSM Mass-Test CC and CMMD mass CC; sens/spec at an operating point
#              fixed on M-SYNTH cal. Real data is scored only, never fitted
# expectation: P7 in designs/B.toml: retrained GMIC < zero-shot on CMMD mass CC (dAUROC <= -0.03, DeLong
#              p<0.05); End2end weakest on CMMD; no separation on CBIS. Retrained >= zero-shot on CMMD
#              with p<0.05 would refute P7
# created:     2026-10-03
"""Run:  uv run python scripts/gmic_msynth/real_eval.py
Reads preds/<tag>/real_<set>.csv (this experiment), experiments/gmic_zeroshot/predictions_<set>.csv,
preds/end2end/real_<set>.csv (if present). Writes results/real_results.json and
results/real_predictions_<set>.csv (all models side by side, one row per image)."""

import json

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from bcore import EXP, PROJECT

SETS = ["cbis_ddsm", "cmmd"]
NBOOT, SEED = 2000, 0


def delong_cov(y, scores):
    """Fast DeLong (Sun & Xu 2014): AUCs and their covariance for k correlated score vectors."""
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    aucs, V10, V01 = np.zeros(k), np.zeros((k, m)), np.zeros((k, n))
    for r in range(k):
        # psi(x, y) = 1 if x>y, .5 if equal
        cmp = (pos[r][:, None] > neg[r][None, :]) + 0.5 * (pos[r][:, None] == neg[r][None, :])
        V10[r], V01[r] = cmp.mean(1), cmp.mean(0)
        aucs[r] = cmp.mean()
    S = np.cov(V10) / m + np.cov(V01) / n
    return aucs, np.atleast_2d(S)


def delong_test(y, a, b):
    aucs, S = delong_cov(y, np.vstack([a, b]))
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else np.nan
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": float(aucs[0] - aucs[1]),
            "z": float(z), "p_two_sided": float(2 * norm.sf(abs(z))) if np.isfinite(z) else None}


def patient_boot(df, cols, n=NBOOT, seed=SEED):
    """Same resampling as scripts/gmic/eval_zeroshot.py (rng.choice of patients, seed 0)."""
    rng = np.random.default_rng(seed)
    g = df.patient_id.astype(str).to_numpy()
    uniq = np.unique(g)
    rows = {u: np.flatnonzero(g == u) for u in uniq}
    y = df.malignant.to_numpy().astype(int)
    out = {c: {"auroc": [], "auprc": []} for c in cols}
    skipped = 0
    for _ in range(n):
        ix = np.concatenate([rows[u] for u in rng.choice(uniq, size=len(uniq), replace=True)])
        if y[ix].min() == y[ix].max():
            skipped += 1
            continue
        for c in cols:
            s = df[c].to_numpy()[ix]
            out[c]["auroc"].append(roc_auc_score(y[ix], s))
            out[c]["auprc"].append(average_precision_score(y[ix], s))
    return {c: {k: np.array(v) for k, v in d.items()} for c, d in out.items()}, skipped


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def msynth_operating_point(tag):
    """Youden-optimal threshold on the raw fusion probability over full M-SYNTH cal (fixed before real data)."""
    m = pd.read_csv(EXP / "preds" / tag / "msynth.csv")
    cal = set(pd.read_csv(PROJECT / "manifests" / "msynth" / "cal.csv").image)
    c = m[m.image.isin(cal)]
    fpr, tpr, th = roc_curve(c.lesion_present, c.fusion_prob)
    j = np.argmax(tpr - fpr)
    return float(th[j]), {"cal_sens": float(tpr[j]), "cal_spec": float(1 - fpr[j])}


def main():
    out = EXP / "results"
    out.mkdir(parents=True, exist_ok=True)
    shen = set(l.strip() for l in open(EXP / "shen2019_ddsm_test_patients.txt") if l.startswith("P_"))
    R = {"bootstrap": {"n": NBOOT, "unit": "patient_id", "seed": SEED, "ci": "percentile 2.5/97.5"},
         "level": "image, CC only", "sets": {}}
    thr, thr_info = msynth_operating_point("main")
    R["operating_point"] = {"source": "M-SYNTH full cal, raw fusion prob, Youden", "threshold": thr, **thr_info}
    for s in SETS:
        df = pd.read_csv(EXP / "preds" / "main" / f"real_{s}.csv").rename(
            columns={"prob": "retrained", "fit_prob": "retrained_fit"})[["image", "patient_id", "malignant", "retrained", "retrained_fit"]]
        ho = EXP / "preds" / "holdout_ld1" / f"real_{s}.csv"
        if ho.exists():
            df = df.merge(pd.read_csv(ho)[["image", "prob"]].rename(columns={"prob": "retrained_holdout_ld1"}), on="image")
        zs = pd.read_csv(PROJECT / "experiments" / "gmic_zeroshot" / f"predictions_{s}.csv")
        df = df.merge(zs[["image", "malignant_pred_m1", "malignant_pred"]].rename(
            columns={"malignant_pred_m1": "zeroshot_top1", "malignant_pred": "zeroshot_ens5"}), on="image")
        e2e = EXP / "preds" / "end2end" / f"real_{s}.csv"
        if e2e.exists():
            df = df.merge(pd.read_csv(e2e)[["image", "prob"]].rename(columns={"prob": "end2end"}), on="image")
        df.to_csv(out / f"real_predictions_{s}.csv", index=False, float_format="%.6g")
        models = [c for c in ["retrained", "retrained_fit", "retrained_holdout_ld1", "zeroshot_top1", "zeroshot_ens5", "end2end"] if c in df]
        y = df.malignant.to_numpy().astype(int)
        boots, skipped = patient_boot(df, models)
        r = {"n_images": len(df), "n_patients": int(df.patient_id.nunique()), "n_malignant": int(y.sum()),
             "n_boot_skipped": skipped, "models": {}, "paired": {}}
        for c in models:
            sc = df[c].to_numpy()
            pred = sc >= thr
            r["models"][c] = {"auroc": float(roc_auc_score(y, sc)), "auroc_ci95": ci(boots[c]["auroc"]),
                              "auprc": float(average_precision_score(y, sc)), "auprc_ci95": ci(boots[c]["auprc"])}
            if c.startswith("retrained"):
                r["models"][c].update({"sens_at_msynth_op": float(pred[y == 1].mean()),
                                       "spec_at_msynth_op": float(1 - pred[y == 0].mean())})
        pairs = [("retrained", "zeroshot_top1"), ("retrained", "zeroshot_ens5"), ("retrained", "end2end"),
                 ("zeroshot_top1", "end2end"), ("zeroshot_ens5", "end2end"), ("retrained_holdout_ld1", "retrained")]
        for a, b in pairs:
            if a in df and b in df:
                d = delong_test(y, df[a].to_numpy(), df[b].to_numpy())
                bd = boots[a]["auroc"] - boots[b]["auroc"]
                d["boot_diff_ci95"] = ci(bd)
                r["paired"][f"{a}_vs_{b}"] = d
        if s == "cbis_ddsm":
            sub = df[df.patient_id.isin(shen)]
            r["shen_test_patient_restriction"] = {
                "n_images": len(sub), "n_patients": int(sub.patient_id.nunique()), "n_malignant": int(sub.malignant.sum()),
                "note": "Shen 2019 test patients (meta-repo Supp. Table S1, 188 IDs) cover this many CBIS Mass-Test CC images; "
                        "too few for an AUROC, so the restricted analysis cannot be run"}
        R["sets"][s] = r
        print(s, json.dumps(r, indent=1), flush=True)
    (out / "real_results.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
