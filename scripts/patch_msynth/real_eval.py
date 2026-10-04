# purpose:     arm A real-data transfer: image-level AUROC/AUPRC (2,000 patient-level bootstrap) of the arm A
#              map scores (mean of the top-N pixels, N = 5 mm disc, of L5 / L4 / L3 / L2 at the 'full' declared
#              prevalence, isotonic maps fit on M-SYNTH full cal only) and paired DeLong vs GMIC zero-shot
#              (top-1, 5-ensemble), Shen 2019 End2end and arm B's retrained GMIC on CBIS-DDSM Mass-Test CC and
#              CMMD mass CC. Real data is scored only, never fitted
# expectation: pre-registered (designs/A.toml): A's malignancy AUROC is below GMIC zero-shot on CMMD mass CC
#              (paired DeLong p<0.05); whether A's CBIS lower CI bound clears 0.5 is reported, not predicted
# created:     2026-10-03
"""Run:  uv run python scripts/patch_msynth/real_eval.py
Reads preds/real_<set>.npz (this experiment), results/msynth_results.json (isotonic_full_fit),
experiments/gmic_zeroshot/predictions_<set>.csv, arm B preds (end2end, retrained main).
Writes results/real_results.json and results/real_predictions_<set>.csv."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from acore import EXP, EXP_B, PROJECT

sys.path.insert(0, str(PROJECT / "scripts" / "gmic_msynth"))
from real_eval import ci, delong_test, patient_boot  # noqa: E402  (arm B's implementations, reused)

sys.path.insert(0, str(PROJECT / "scripts" / "gmic"))
import eval_zeroshot as ez  # noqa: E402

SETS = ["cbis_ddsm", "cmmd"]
EPS = 1e-7


def iso_np(iso, p):
    x, y = np.asarray(iso["x"]), np.asarray(iso["y"])
    p = np.clip(p, EPS, 1 - EPS)
    L = np.log(p) - np.log1p(-p)
    return np.clip(np.interp(L, x, y), EPS, 1 - EPS)


def main():
    R_m = json.loads((EXP / "results" / "msynth_results.json").read_text())
    isof = R_m["isotonic_full_fit"]
    out = EXP / "results"
    R = {"score": "mean of the top-N breast-pixel probabilities, N = round(pi (5/0.085)^2) = 10,871 px",
         "maps": {"A_L5": "isotonic(L4), fit on M-SYNTH full cal (primary arm A)", "A_L4": "centre net + analytic shift to the full-view prior, no fit",
                  "A_L3": "isotonic(L2), fit on M-SYNTH full cal", "A_L2": "Wu net + analytic window shift, Hann stitch"},
         "bootstrap": {"n": 2000, "unit": "patient_id", "seed": 0}, "level": "image, CC only", "sets": {}}
    for s in SETS:
        d = np.load(EXP / "preds" / f"real_{s}.npz", allow_pickle=True)
        man = pd.read_csv(ez.SETS[s])
        assert (man.image.to_numpy() == d["image"]).all()
        df = man[["image", "patient_id", "malignant"]].copy()
        df["A_L4"] = [float(np.mean(t)) for t in d["topN_L4"]]
        df["A_L5"] = [float(np.mean(iso_np(isof["L4"], t))) for t in d["topN_L4"]]
        df["A_L2"] = [float(np.mean(t)) for t in d["topN_L2"]]
        df["A_L3"] = [float(np.mean(iso_np(isof["L2"], t))) for t in d["topN_L2"]]
        df["breast_frac"] = d["breast_frac"].astype(float)
        zs = pd.read_csv(PROJECT / "experiments" / "gmic_zeroshot" / f"predictions_{s}.csv")
        df = df.merge(zs[["image", "malignant_pred_m1", "malignant_pred"]].rename(
            columns={"malignant_pred_m1": "zeroshot_top1", "malignant_pred": "zeroshot_ens5"}), on="image", how="left")
        for name, f in (("end2end", EXP_B / "preds" / "end2end" / f"real_{s}.csv"),
                        ("B_retrained", EXP_B / "preds" / "main" / f"real_{s}.csv")):
            if f.exists():
                df = df.merge(pd.read_csv(f)[["image", "prob"]].rename(columns={"prob": name}), on="image", how="left")
        df.to_csv(out / f"real_predictions_{s}.csv", index=False, float_format="%.8g")
        models = [c for c in ["A_L5", "A_L4", "A_L3", "A_L2", "zeroshot_top1", "zeroshot_ens5", "end2end", "B_retrained"] if c in df]
        assert not df[models].isna().any().any(), df[models].isna().sum()
        y = df.malignant.to_numpy().astype(int)
        boots, skipped = patient_boot(df, models)
        r = {"n_images": len(df), "n_patients": int(df.patient_id.nunique()), "n_malignant": int(y.sum()),
             "n_boot_skipped": skipped, "breast_frac_median": float(df.breast_frac.median()), "models": {}, "paired": {}}
        for c in models:
            sc = df[c].to_numpy()
            r["models"][c] = {"auroc": float(roc_auc_score(y, sc)), "auroc_ci95": ci(boots[c]["auroc"]),
                              "auprc": float(average_precision_score(y, sc)), "auprc_ci95": ci(boots[c]["auprc"])}
        for a_ in ("A_L5", "A_L4", "A_L2"):
            for b_ in ("zeroshot_top1", "zeroshot_ens5", "end2end", "B_retrained"):
                if b_ in df:
                    t = delong_test(y, df[a_].to_numpy(), df[b_].to_numpy())
                    t["boot_diff_ci95"] = ci(boots[a_]["auroc"] - boots[b_]["auroc"])
                    r["paired"][f"{a_}_vs_{b_}"] = t
        t = delong_test(y, df.A_L4.to_numpy(), df.A_L2.to_numpy())
        r["paired"]["A_L4_vs_A_L2"] = t
        R["sets"][s] = r
        print(s, json.dumps(r["models"], indent=1), flush=True)
    (out / "real_results.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
