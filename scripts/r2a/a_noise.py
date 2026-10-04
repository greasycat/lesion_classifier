# purpose:     round-2 arm A, design risk 1 check + noise gain: estimate how M-SYNTH quantum noise scales with the stored
#              value and with dose, from M-SYNTH dose pairs only (same train phantom, same lesion setting, dose 20/40/60/80
#              vs 100; the per-image linear scale between doses is removed by a breast-pixel regression). The local
#              variance of the scale-normalised dose difference D = n_d - n_100 is binned by the local mean m (values
#              normalised by the image's breast median) and fitted as var(D) = c_pair * m^alpha on the bins where
#              integer quantisation is negligible; the dose law var_d = c100 * m^alpha * (100/d) gives
#              c100 = c_pair / (100/d + 1). No real data, no train_val / cal / test phantom
# expectation: design A.toml risk 1: if alpha is close to 1 (variance linear in mean) the stored value is linear in
#              detector signal and DR-phys injects noise with variance k*v*(1/d - 1) as written; if alpha is far from 1
#              the linear model is mis-placed and DR-phys injects noise with the measured power law
#              c100 * v'^alpha * (1/d - 1) (v' = v / breast median), i.e. after the variance-stabilising transform
#              implied by alpha, which is logged as a deviation. The dose law is checked by the spread of c100 across
#              the four dose pairs (pre-declared tolerance: median c100 of the 4 doses within a factor 2 of each other)
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2A/noise_model.json (+ .meta.toml).
Run:  uv run python scripts/r2a/a_noise.py [--phantoms 40]
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "patch_msynth"))
import acore  # noqa: E402

MAN = PROJECT / "manifests" / "msynth"
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2A"
DOSES = (20, 40, 60, 80)


def one(ph_rows):
    ph, rows = ph_rows
    ims = {int(r["dose_pct"]): acore.load_msynth(r["image"]).astype(np.float64) for r in rows}
    bm = acore.load_mask(acore.breast_mask_path(rows[0]["image"]))
    er = cv2.erode(bm.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    ref = ims[100]
    med = float(np.median(ref[er]))
    refn = ref / med
    out = {"phantom": ph, "breast_density": rows[0]["breast_density"], "median_dose100": med, "pairs": {}}
    for d in DOSES:
        a, b = np.polyfit(refn[er], ims[d][er], 1)
        n = (ims[d] - b) / a
        D = n - refn
        m = cv2.GaussianBlur((n + refn) / 2, (0, 0), 3)
        lm = np.log(np.maximum(m[er], 1e-9))
        Dv = D[er]
        # integer quantisation variance of D in normalised units (both images): 1/12 * (1/med^2 + 1/(a med)^2)
        qv = (1 / 12) * (1 / med ** 2 + 1 / (a * med) ** 2)
        edges = np.quantile(lm, np.linspace(0.01, 0.99, 25))
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (lm >= lo) & (lm < hi)
            if k.sum() < 500:
                continue
            x = Dv[k]
            v = (np.median(np.abs(x - np.median(x))) * 1.4826) ** 2
            bins.append((float(np.exp(lm[k].mean())), float(v)))
        bins = np.array(bins)
        ok = (bins[:, 0] >= 1.0) & (bins[:, 1] > 10 * qv)
        rec = {"scale_a": float(a), "offset_b_over_a": float(b / a), "quant_var": qv, "n_bins_fit": int(ok.sum()),
               "bins_m": bins[:, 0].tolist(), "bins_var": bins[:, 1].tolist()}
        if ok.sum() >= 4:
            al, lc = np.polyfit(np.log(bins[ok, 0]), np.log(bins[ok, 1]), 1)
            rec.update(alpha=float(al), c_pair=float(np.exp(lc)), c100_at_alpha=float(np.exp(lc) / (100 / d + 1)))
        out["pairs"][str(d)] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phantoms", type=int, default=40)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    tr = pd.read_csv(MAN / "a2_train.csv")
    tr = tr[(tr.lesion_density == 1.0) & (tr.lesion_radius_mm == 5.0)]
    g = tr.groupby("phantom_id").dose_pct.nunique()
    full = sorted(g[g == 5].index)
    rng = np.random.default_rng(0)
    # stratified by breast density: an equal number of phantoms per density class
    dens = tr.drop_duplicates("phantom_id").set_index("phantom_id").breast_density
    pick = []
    for dname in sorted(dens.unique()):
        cand = [p for p in full if dens[p] == dname]
        pick += list(rng.choice(cand, size=min(a.phantoms // 4, len(cand)), replace=False))
    jobs = [(p, tr[tr.phantom_id == p].to_dict("records")) for p in pick]
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs)
    # global fit: pool the per-pair alphas with dose; then refit c100 at the common alpha per pair
    alphas = [r["pairs"][str(d)]["alpha"] for r in res for d in DOSES if "alpha" in r["pairs"][str(d)]]
    alpha = float(np.median(alphas))
    c100 = {str(d): [] for d in DOSES}
    by_density = {}
    for r in res:
        for d in DOSES:
            p = r["pairs"][str(d)]
            m, v = np.array(p["bins_m"]), np.array(p["bins_var"])
            ok = (m >= 1.0) & (v > 10 * p["quant_var"])
            if ok.sum() >= 4:
                c = float(np.exp(np.median(np.log(v[ok]) - alpha * np.log(m[ok]))) / (100 / d + 1))
                c100[str(d)].append(c)
                by_density.setdefault(r["breast_density"], []).append(c)
    med_by_dose = {d: float(np.median(v)) for d, v in c100.items()}
    c_all = float(np.median([c for v in c100.values() for c in v]))
    dose_law_ok = bool(max(med_by_dose.values()) / min(med_by_dose.values()) <= 2.0)
    linear = bool(abs(alpha - 1.0) <= 0.25)
    R = {"n_phantoms": len(res), "phantoms": [r["phantom"] for r in res],
         "alpha_median": alpha, "alpha_iqr": [float(np.percentile(alphas, 25)), float(np.percentile(alphas, 75))],
         "n_pair_fits": len(alphas),
         "c100_median": c_all, "c100_iqr": [float(np.percentile(sum(c100.values(), []), 25)), float(np.percentile(sum(c100.values(), []), 75))],
         "c100_median_by_dose": med_by_dose, "c100_median_by_density": {k: float(np.median(v)) for k, v in by_density.items()},
         "dose_law_ok": dose_law_ok, "variance_linear_in_mean": linear,
         "units": "stored value normalised by the image's breast median (dose 100 scale); var(noise at relative dose d) = c100 * v'^alpha / d",
         "decision": ("linear-in-mean variance: inject k*v*(1/d-1) as written in the design" if linear else
                      "variance NOT linear in mean (alpha far from 1): DR-phys injects the measured power law c100*v'^alpha*(1/d-1) "
                      "(equivalent to Gaussian noise after the variance-stabilising transform v'^(1-alpha/2)); logged as a deviation"),
         "per_phantom": res}
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "noise_model.json").write_text(json.dumps(R, indent=1))
    Path(str(EXP / "noise_model.json") + ".meta.toml").write_text(
        'purpose     = "M-SYNTH quantum-noise model from train dose pairs (design risk 1 check): exponent alpha of variance vs '
        'stored value, gain c100, dose-law check"\n'
        'expectation = "alpha near 1 confirms the linear domain; otherwise DR-phys uses the measured power law (logged deviation)"\n'
        'created     = 2026-10-04\nproduced_by = "scripts/r2a/a_noise.py"\n')
    print(json.dumps({k: v for k, v in R.items() if k not in ("per_phantom", "phantoms")}, indent=1))


if __name__ == "__main__":
    main()
