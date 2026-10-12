# purpose:     analyse the per-lesion tables from frequency_misses.py: missed vs found masses per frequency feature
#              (unadjusted, then adjusted for lesion size and view), where INbreast lesions sit relative to the M-SYNTH
#              training distribution, and aggregate figures
# expectation: exploratory; size is the dominant known driver of misses (real masses are larger than M-SYNTH's 5-7 mm),
#              so only associations that survive size adjustment are worth a hypothesis
# created:     2026-10-11
"""Aggregates only go to experiments/frequency_eda/ (INbreast per-lesion rows stay on the data drive).

Run:  cd research && uv run --project .. --with scikit-learn --with scipy --with pandas --with statsmodels \\
        python scripts/eda/frequency_misses_analyze.py
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
RESEARCH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RESEARCH / "scripts"))
from common.config import dataset_dir  # noqa: E402

IB = dataset_dir("inbreast")
TAB = IB / "derived" / "frequency_eda"
OUT = RESEARCH / "experiments" / "frequency_eda"
PX = 0.085
SIGMAS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
BAND_MM = np.array([s * PX for s in SIGMAS[:-1]])
PATCH = 256
FBINS = np.geomspace(1 / (PATCH * PX), 0.5 / PX, 25)
FMID = np.sqrt(FBINS[:-1] * FBINS[1:])
NB = 8
NBOOT = 1000


def derive(d):
    snr = d[[f"snr_b{k}" for k in range(NB)]].to_numpy()
    d["peak_band_mm"] = BAND_MM[np.nanargmax(np.nan_to_num(snr, nan=-9), 1)]
    d["peak_over_r"] = d.peak_band_mm / d.r_eq_mm
    d["snr_max"] = np.nanmax(snr, 1)
    # share of positive blob contrast carried by fine (<= 0.68 mm) vs coarse (>= 2.7 mm) scales
    pos = np.clip(snr, 0, None)
    tot = pos.sum(1) + 1e-9
    d["fine_share"] = pos[:, :4].sum(1) / tot
    d["coarse_share"] = pos[:, 5:].sum(1) / tot
    d["log_r"] = np.log(d.r_eq_mm)
    return d


FEATS = (["r_eq_mm", "contrast_raw", "snr_max", "peak_band_mm", "peak_over_r", "fine_share", "coarse_share"]
         + [f"snr_b{k}" for k in range(NB)] + [f"erat_b{k}" for k in range(NB)]
         + ["beta_les", "beta_bg", "hf_les", "hf_bg", "edge_frac"])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def adj_fit(d, f, covs, cluster):
    """Logistic missed ~ z(feature) + covariates; patient-cluster bootstrap CI for the feature coefficient."""
    X = d[[f] + covs].astype(float)
    X[f] = (X[f] - X[f].mean()) / X[f].std()
    y = 1 - d.found3.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            b = sm.Logit(y, sm.add_constant(X)).fit(disp=0).params[f]
        except Exception:  # noqa: BLE001
            return np.nan, np.nan, np.nan
        rng = np.random.default_rng(0)
        g = d[cluster].to_numpy()
        ug = np.unique(g)
        idx = {u: np.flatnonzero(g == u) for u in ug}
        bs = []
        for _ in range(NBOOT):
            ii = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
            try:
                bs.append(sm.Logit(y[ii], sm.add_constant(X.iloc[ii])).fit(disp=0).params[f])
            except Exception:  # noqa: BLE001
                pass
    bs = np.array(bs)
    bs = bs[np.isfinite(bs) & (np.abs(bs) < 20)]
    return float(b), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def compare(d, covs, cluster):
    rows = []
    for f in FEATS:
        dd = d[[f, "found3", "log_r", cluster] + [c for c in covs if c != "log_r"]].dropna()
        if dd[f].nunique() < 3 or dd.found3.nunique() < 2:
            continue
        fo, mi = dd[dd.found3 == 1][f], dd[dd.found3 == 0][f]
        rows.append({"feature": f, "n_found": len(fo), "n_missed": len(mi), "median_found": fo.median(),
                     "median_missed": mi.median(), "auc_missed": roc_auc_score(1 - dd.found3, dd[f]),
                     "p_mwu": mannwhitneyu(fo, mi).pvalue})
        if f not in covs:
            b, lo, hi = adj_fit(dd, f, covs, cluster)
            rows[-1].update(b_adj=b, b_lo=lo, b_hi=hi)
    R = pd.DataFrame(rows)
    R["p_holm"] = holm(R.p_mwu)
    return R


def spectra(d, col):
    """Stack per-lesion radial PSDs; bins below the patch's frequency spacing are empty (0) and become NaN."""
    a = np.array([np.asarray(v, float) for v in d[col] if isinstance(v, list)])
    if len(a):
        a[:, (a == 0).all(0)] = np.nan
    return a


def main():
    ib = derive(pd.read_json(TAB / "inbreast_lesions.json"))
    ms = derive(pd.read_json(OUT / "msynth_lesions.json"))
    ib["mlo"] = (ib.view == "MLO").astype(int)
    ib["acr"] = ib.acr_density.fillna(ib.acr_density.median())
    res = {"n": {"inbreast_lesions": len(ib), "inbreast_images": int(ib.file_id.nunique()),
                 "inbreast_missed": int((ib.found3 == 0).sum()), "msynth_lesions": len(ms),
                 "msynth_missed": int((ms.found3 == 0).sum())}}

    # sanity: largest component per image vs score_inbreast place_rank
    P = pd.read_csv(IB / "derived" / "a1_scoring" / "per_image_pooled.csv").set_index("file_id")
    big = ib.sort_values("r_eq_mm").groupby("file_id").tail(1).set_index("file_id")
    j = big.join(P[["place_rank"]], how="inner")
    res["sanity"] = {"images": len(j), "found3_agree": float(((j.place_rank <= 3) == (j.found3 == 1)).mean()),
                     "top3_rate_mine": float(j.found3.mean()), "top3_rate_score_inbreast": float((j.place_rank <= 3).mean())}

    R_ib = compare(ib, ["log_r", "mlo"], "patient_id")
    R_ib_cc = compare(ib[ib.view == "CC"], ["log_r"], "patient_id")
    R_ms = compare(ms, ["log_r"], "phantom_id")
    for name, R in (("inbreast", R_ib), ("inbreast_cc", R_ib_cc), ("msynth", R_ms)):
        R.to_csv(OUT / f"compare_{name}.csv", index=False)
        res[f"compare_{name}"] = R.round(4).to_dict("records")

    # where INbreast lesions sit in the M-SYNTH distribution (percentile of each feature)
    pct = {}
    for f in (["r_eq_mm", "snr_max", "peak_band_mm", "coarse_share", "fine_share", "beta_bg", "hf_bg", "contrast_raw"]
              + [f"snr_b{k}" for k in range(NB)] + [f"erat_b{k}" for k in range(NB)]):
        ref = np.sort(ms[f].dropna().to_numpy())
        q = lambda v: float(np.searchsorted(ref, v) / len(ref))  # noqa: E731
        pct[f] = {g: float(np.nanmedian([q(v) for v in ib[ib.found3 == k][f].dropna()]))
                  for g, k in (("found", 1), ("missed", 0))}
        pct[f]["msynth_median"] = float(np.median(ref))
        pct[f]["ib_found_median"] = float(ib[ib.found3 == 1][f].median())
        pct[f]["ib_missed_median"] = float(ib[ib.found3 == 0][f].median())
    res["inbreast_in_msynth_percentiles"] = pct

    # size strata
    ib["size_bin"] = pd.cut(ib.r_eq_mm, [0, 5, 8, 12, 100], labels=["<=5", "5-8", "8-12", ">12"])
    res["inbreast_found3_by_size"] = {str(k): {"n": int(len(g)), "found3": float(g.found3.mean())}
                                      for k, g in ib.groupby("size_bin", observed=True)}
    res["inbreast_found3_by_view"] = {k: {"n": int(len(g)), "found3": float(g.found3.mean())} for k, g in ib.groupby("view")}
    ms["size_bin"] = ms.lesion_radius_mm.astype(str)
    res["msynth_found3_by"] = {c: {str(k): {"n": int(len(g)), "found3": float(g.found3.mean())} for k, g in ms.groupby(c)}
                               for c in ["lesion_radius_mm", "breast_density", "lesion_density", "dose_pct"]}

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=float)
    plots(ib, ms)
    show = ["feature", "n_found", "n_missed", "median_found", "median_missed", "auc_missed", "p_mwu", "p_holm",
            "b_adj", "b_lo", "b_hi"]
    pd.set_option("display.width", 250)
    for name, R in (("INBREAST", R_ib), ("INBREAST CC", R_ib_cc), ("MSYNTH", R_ms)):
        print(f"\n== {name}\n", R[show].round(3).to_string(index=False))
    print(json.dumps({k: res[k] for k in ["n", "sanity", "inbreast_found3_by_size", "inbreast_found3_by_view",
                                          "msynth_found3_by"]}, indent=1))
    print(pd.DataFrame(pct).T.round(3).to_string())


def band_panel(ax, groups, prefix, ylabel):
    for lab, d, col, ls in groups:
        a = d[[f"{prefix}_b{k}" for k in range(NB)]].to_numpy()
        med = np.nanmedian(a, 0)
        lo, hi = np.nanpercentile(a, 25, 0), np.nanpercentile(a, 75, 0)
        ax.plot(BAND_MM, med, color=col, ls=ls, marker="o", ms=3, label=f"{lab} (n={len(d)})")
        ax.fill_between(BAND_MM, lo, hi, color=col, alpha=0.12)
    ax.set_xscale("log")
    ax.set_xlabel("band scale (inner Gaussian sigma, mm)")
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="0.6", lw=0.6)


def plots(ib, ms):
    groups = [("INbreast found", ib[ib.found3 == 1], "#1f77b4", "-"), ("INbreast missed", ib[ib.found3 == 0], "#d62728", "-"),
              ("M-SYNTH found", ms[ms.found3 == 1], "#1f77b4", "--"), ("M-SYNTH missed", ms[ms.found3 == 0], "#d62728", "--")]
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    band_panel(axs[0, 0], groups, "snr", "lesion - ring band contrast / ring SD")
    axs[0, 0].set_title("Blob contrast by scale (median, IQR)")
    axs[0, 0].legend(fontsize=8)
    band_panel(axs[0, 1], groups, "erat", "log var(lesion+1mm) / var(ring)")
    axs[0, 1].set_title("Texture energy by scale")
    for lab, d, col, ls in groups:
        b, l_ = spectra(d, "psd_bg"), spectra(d, "psd_les")
        if len(b):
            nb = b / b[:, [np.argmin(np.abs(FMID - 0.5))]]
            axs[1, 0].plot(FMID, np.exp(np.nanmedian(np.log(nb), 0)), color=col, ls=ls, label=lab)
        if len(l_) and len(b):
            k = [isinstance(u, list) and isinstance(v, list) for u, v in zip(d.psd_les, d.psd_bg)]
            ex = np.log(spectra(d[k], "psd_les") / spectra(d[k], "psd_bg"))
            axs[1, 1].plot(FMID, np.nanmedian(ex, 0), color=col, ls=ls, label=lab)
    axs[1, 0].set(xscale="log", yscale="log", xlabel="cycles / mm", ylabel="background PSD (norm. at 0.5 cyc/mm)",
                  title="Background power spectrum (median)")
    axs[1, 1].set(xscale="log", xlabel="cycles / mm", ylabel="log PSD lesion patch / background",
                  title="Lesion spectral excess (median)")
    axs[1, 1].axhline(0, color="0.6", lw=0.6)
    for a in axs[1]:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "frequency_profiles.png", dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for lab, d, col, ls in groups:
        mk = "o" if lab.startswith("INbreast") else "."
        al = 0.8 if lab.startswith("INbreast") else 0.15
        axs[0].scatter(d.r_eq_mm, d.snr_max, s=14, c=col, marker=mk, alpha=al, label=lab)
        axs[1].scatter(d.r_eq_mm, d.coarse_share, s=14, c=col, marker=mk, alpha=al)
        axs[2].scatter(d.r_eq_mm, d.beta_bg, s=14, c=col, marker=mk, alpha=al)
    axs[0].set(xscale="log", xlabel="lesion radius (mm)", ylabel="max band SNR", title="Size vs peak contrast")
    axs[1].set(xscale="log", xlabel="lesion radius (mm)", ylabel="share of contrast at >= 2.7 mm scales",
               title="Size vs coarse-scale share")
    axs[2].set(xscale="log", xlabel="lesion radius (mm)", ylabel="background spectral slope beta",
               title="Size vs background beta")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "frequency_scatter.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
