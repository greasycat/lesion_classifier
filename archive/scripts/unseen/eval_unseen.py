# purpose:     round-1 unseen validation: score arm A (L5 best map; L3 Wu map secondary) and arm B (B1) on the
#              two unseen M-SYNTH sets (U1 r9, U2 ld1.1 low dose) with calibrators refit ONLY on the existing
#              cal views (cal_p50 / cal_p10, exactly as each arm's calib_eval), side by side with the
#              in-distribution test_p50/test_p10 numbers re-read from the arms' saved results; strata; paired
#              A L5 vs B B1 (phantom bootstrap)
# expectation: the refit calibrators reproduce the saved fits (A isotonic pixel counts/steps, B B1 parameters)
#              and the unseen lesion-absent images, pixel-identical to existing test negatives, reproduce those
#              images' saved per-image statistics; if either check fails the script stops (numbers would not
#              be comparable). Unseen data is never used for fitting.
# created:     2026-10-03
"""Round-1 unseen validation scoring.

Reads experiments/mammography-lesion-classification-r1A/preds/{main,unseen}.npz and
experiments/mammography-lesion-classification-r1B/preds/{main,unseen}/msynth.{npz,csv}, the unseen manifests
(scripts/prep/msynth_unseen.py) and both arms' saved M-SYNTH results. Every metric function is imported from the
arm's own calib_eval.py (A: 4,096 fine logit bins, 10-bin p<0.1 reliability; B: 1,000 fine bins, 20-bin
p<0.1 reliability), so the unseen numbers are computed the same way as the in-distribution ones.

Views: <set>_p50 / <set>_p10 (calibrator fit on cal_p50 / cal_p10, declared prevalence 0.5 / 0.1), and
<set>_all (every image of the set, cal_p50 calibrator) used only for strata. Per-image statistics depend only
on the calibrator, so a view is a subset of the per-image table.

Writes experiments/round1_unseen_validation/{results.json, per_image.csv, strata.csv}.
Run:  uv run python scripts/unseen/eval_unseen.py
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[2]
for d in ("patch_msynth", "gmic_msynth"):
    sys.path.insert(0, str(PROJECT / "scripts" / d))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CA = _load("calib_eval_A", PROJECT / "scripts" / "patch_msynth" / "calib_eval.py")
CB = _load("calib_eval_B", PROJECT / "scripts" / "gmic_msynth" / "calib_eval.py")
import acore  # noqa: E402

MAN = PROJECT / "manifests" / "msynth"
OUT = PROJECT / "experiments" / "round1_unseen_validation"
EXP_A, EXP_B = acore.EXP, acore.EXP_B
DEV = "cuda"
SETS = ["unseen_r9", "unseen_ld11_lowdose"]
CALV = ["p50", "p10"]
PX_MM = acore.PX_MM
NBOOT, SEED = 2000, 0
STRATA = ["lesion_radius_mm", "lesion_density", "dose_pct", "breast_density"]
LESION_ATTR = {"lesion_radius_mm", "lesion_density"}


class Masks(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        bm = acore.load_mask(acore.breast_mask_path(r.image))
        lm = acore.load_mask(r["mask"]) if isinstance(r["mask"], str) else None
        return i, bm, lm


def loader(df):
    return DataLoader(Masks(df), batch_size=None, num_workers=12, collate_fn=lambda x: x, prefetch_factor=4)


def unseen_meta():
    m = pd.concat([pd.read_csv(MAN / f"{s}.csv") for s in SETS], ignore_index=True)
    return m.drop_duplicates("image").reset_index(drop=True)


# ----------------------------------------------------------------------------- arm A
def fit_arm_a(RA):
    meta, P = CA.load_preds("main")
    f_pix, f_win = acore.declared_priors(pd.read_csv(EXP_A / "index_masks.csv"))
    assert abs(f_pix - RA["f_pix"]) < 1e-12 and abs(f_win - RA["f_win"]) < 1e-12
    lad = CA.Ladder(f_pix, f_win, P)
    cal_sets = {v: CA.view_images(f"cal_{v}") for v in CALV}
    hists, _, _ = CA.cal_pass(meta, P, lad, cal_sets)
    check = {}
    for (n, v), h in hists.items():
        lad.iso[(n, v)] = CA.iso_from_hist(h)
        saved = RA["isotonic"][f"{n}_{v}"]
        mine = {"n_steps": lad.iso[(n, v)]["n_steps"], "n_px": float(h[0].sum()), "n_lesion_px": float(h[1].sum())}
        check[f"{n}_{v}"] = {"saved": saved, "refit": mine, "match": mine == saved}
        assert mine == saved, (n, v, mine, saved)
    return lad, f_pix, f_win, check


def score_arm_a(lad_fit, f_pix, f_win, um):
    d = np.load(EXP_A / "preds" / "unseen.npz")
    assert (d["image"] == um.image.to_numpy()).all()
    P = {"centre": d["centre"], "wu": d["wu"], "wu_pop": d["wu_pop"]}
    lad = CA.Ladder(f_pix, f_win, P)
    lad.iso = lad_fit.iso
    rows, hist = [], {}
    t0 = time.time()
    for n_done, (i, bm, lm) in enumerate(loader(um)):
        r = um.iloc[i]
        b = torch.from_numpy(bm).to(DEV)
        y = (torch.from_numpy(lm).to(DEV) & b) if lm is not None else torch.zeros_like(b)
        sets = {"W": b}
        if lm is not None:
            r0, r1, c0, c1 = CA.lesion_box(lm & bm)
            bx = torch.zeros_like(b)
            bx[r0:r1, c0:c1] = True
            sets["Bx"] = bx & b
        for v in CALV:
            M = lad.build(i, v, ["L3", "L5"])
            for n, p in M.items():
                rec = {"arm": "A", "map": n, "cal": v, "image": r.image}
                for s, msk in sets.items():
                    st, h = CA.pixel_stats(p[msk], y[msk])
                    rec.update({f"{s}_{k}": st[k] for k in ("n", "n_les", "nll", "brier", "psum", "psum_les", "pmax")})
                    hist[("A", n, v, s, r.image)] = h.astype(np.float32)
                top = torch.topk(p[b], min(CA.TOPN, int(b.sum()))).values
                rec["score"] = float(top.mean())
                rows.append(rec)
        if (n_done + 1) % 200 == 0:
            print(f"  A {n_done + 1}/{len(um)} {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), hist


# ----------------------------------------------------------------------------- arm B
def fit_arm_b(RB):
    meta, sal, geoms = CB.load_preds("main")
    z = meta.z.to_numpy()
    imgs = set().union(*[CB.view_images(f"cal_{v}") for v in CALV])
    S = CB.collect_fit_samples(meta, sal, geoms, imgs, z)
    calibs, check = {}, {}
    for v in CALV:
        keep = meta.index[meta.image.isin(CB.view_images(f"cal_{v}"))].to_numpy()
        fit, iso = CB.fit_map_calibrators(S, z, keep)
        calibs[v] = CB.Calib(fit, iso)
        sv = RB["map_fits"][v]["B1"]
        diff = max(abs(fit["B1"][k] - sv[k]) for k in ("a", "b", "c"))
        check[v] = {"saved_B1": sv, "refit_B1": fit["B1"], "max_abs_diff": diff,
                    "n_samples_saved": RB["map_fits"][v]["n_samples"], "n_samples_refit": fit["n_samples"]}
        assert diff < 1e-4 and fit["n_samples"] == RB["map_fits"][v]["n_samples"], check[v]
    return calibs, check


def score_arm_b(calibs, um):
    meta, sal, geoms = CB.load_preds("unseen")
    assert (meta.image.to_numpy() == um.image.to_numpy()).all()
    rows, hist = [], {}
    t0 = time.time()
    for n_done, (i, bm, lm) in enumerate(loader(um)):
        r = um.iloc[i]
        L = CB.native_logit(sal[i], geoms[i])
        b = torch.from_numpy(bm).to(DEV)
        y = (torch.from_numpy(lm).to(DEV) & b) if lm is not None else torch.zeros_like(b)
        sets = {"W": b}
        if lm is not None:
            r0, r1, c0, c1 = CB.lesion_box(lm)
            bx = torch.zeros_like(b)
            bx[r0:r1, c0:c1] = True
            sets["Bx"] = bx & b
        zf = float(meta.z.iloc[i])
        for v in CALV:
            rec = {"arm": "B", "map": "B1", "cal": v, "image": r.image}
            for s, msk in sets.items():
                st, h = CB.pixel_stats(calibs[v].logit("B1", L[msk], zf), y[msk])
                rec.update({f"{s}_{k}": st[k] for k in ("n", "n_les", "nll", "brier", "psum", "psum_les", "pmax")})
                hist[("B", "B1", v, s, r.image)] = h.astype(np.float32)
            rec["score"] = zf
            rows.append(rec)
        if (n_done + 1) % 200 == 0:
            print(f"  B {n_done + 1}/{len(um)} {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), hist


# ----------------------------------------------------------------------------- checks against saved test stats
def overlap_check(per):
    """Unseen lesion-absent images are pixel-identical to test negatives: their per-image W statistics under the
    p50/p10 calibrators must equal the arms' saved test_p50/test_p10 statistics of the twin image."""
    pairs = pd.read_csv(MAN / "unseen_negative_overlap.csv")
    twin = dict(zip(pairs.unseen_image, pairs.existing_image))
    SA = pd.read_csv(EXP_A / "results" / "map_per_image_stats.csv")
    SB = pd.read_csv(EXP_B / "results" / "map_per_image_stats.csv")
    out = {}
    for arm, mp, S, col in (("A", "L5", SA, "map"), ("B", "B1", SB, "cal")):
        for v in CALV:
            s = S[(S.view == v) & (S[col] == mp) & (S.set == "W")].set_index("image")
            u = per[(per.arm == arm) & (per["map"] == mp) & (per.cal == v) & per.image.isin(twin)].copy()
            u["twin"] = u.image.map(twin)
            u = u[u.twin.isin(s.index)]
            rel_nll = np.abs(u.W_nll.to_numpy() / s.loc[u.twin, "nll"].to_numpy() - 1)
            rel_br = np.abs(u.W_brier.to_numpy() / s.loc[u.twin, "brier"].to_numpy() - 1)
            npx = (u.W_n.to_numpy() == s.loc[u.twin, "n"].to_numpy()).all()
            out[f"{arm}_{mp}_{v}"] = {"n_images_compared": int(len(u)), "pixel_counts_equal": bool(npx),
                                      "max_rel_diff_nll": float(rel_nll.max()), "max_rel_diff_brier": float(rel_br.max())}
    return out


# ----------------------------------------------------------------------------- summaries
def boot_rows(ph):
    return CB.phantom_boot_index(ph, n=NBOOT, seed=SEED)


def summarise(per, hist, um, arm, mp, v, imgs):
    """Metrics for one (arm, map, view): view images `imgs`, calibrator v."""
    ace_f = CA.ace_aece if arm == "A" else CB.ace_aece
    s = per[(per.arm == arm) & (per["map"] == mp) & (per.cal == v) & per.image.isin(imgs)]
    s = s.merge(um[["image", "phantom_id", "lesion_present", "mask"]], on="image")
    s["lesion_area"] = s.W_n_les
    y = s.lesion_present.to_numpy()
    Wb = boot_rows(s.phantom_id.to_numpy())
    o = {"n_images": int(len(s)), "n_lesion_present": int(y.sum()), "n_phantoms": int(s.phantom_id.nunique())}
    if 0 < y.sum() < len(y):
        o["auroc"] = float(roc_auc_score(y, s.score))
        o["auroc_ci95"] = CB.ci_from(CB.boot_auc(y, s.score.to_numpy(), Wb))
    for st in ("W", "Bx"):
        S = s[s[f"{st}_n"].notna()] if f"{st}_n" in s else s.iloc[:0]
        if not len(S):
            continue
        Wst = Wb if st == "W" else boot_rows(S.phantom_id.to_numpy())
        n = S[f"{st}_n"].to_numpy()
        r = {"n_px": int(n.sum()), "n_lesion_px": int(S[f"{st}_n_les"].sum()),
             "nll": float(S[f"{st}_nll"].sum() / n.sum()), "brier": float(S[f"{st}_brier"].sum() / n.sum()),
             "nll_ci95": CB.ci_from((Wst @ S[f"{st}_nll"].to_numpy()) / (Wst @ n)),
             "brier_ci95": CB.ci_from((Wst @ S[f"{st}_brier"].to_numpy()) / (Wst @ n))}
        H = sum(hist[(arm, mp, v, st, im)].astype(np.float64) for im in S.image)
        ace, aece, nbe = ace_f(H, 15)
        r.update(ace15=ace, aece15=aece, ace_effective_bins=nbe)
        o[st] = r
    les, free = s[s.lesion_present == 1], s[s.lesion_present == 0]
    if len(les):
        lr = np.log(les.W_psum / les.lesion_area)
        o["area_ratio"] = {"n_images": int(len(les)), "median_ratio": float(np.exp(np.median(lr))),
                           "iqr_ratio": [float(np.exp(np.percentile(lr, 25))), float(np.exp(np.percentile(lr, 75)))],
                           "median_abs_log_ratio": float(np.median(np.abs(lr)))}
    if len(free):
        fa = free.W_psum * PX_MM ** 2
        o["lesion_free"] = {"n_images": int(len(free)), "false_area_mm2_mean": float(fa.mean()),
                            "false_area_mm2_median": float(fa.median()),
                            "frac_max_p_ge_0.5": float((free.W_pmax >= 0.5).mean()),
                            "mean_true_lesion_area_mm2": float(les.lesion_area.mean() * PX_MM ** 2) if len(les) else None}
    # p<0.1 reliability with each arm's own binning and bootstrap band
    phs = sorted(s.phantom_id.unique())
    H_ph = np.stack([sum(hist[(arm, mp, v, "W", im)].astype(np.float64) for im in s.image[s.phantom_id == p_]) for p_ in phs])
    if arm == "A":
        rel = CA.low_p_reliability(H_ph, CA.phantom_weights(len(phs)))
        o["reliability_p_lt_0.1"] = {"n_inside": rel.get("n_inside", 0), "n_bins_effective": rel.get("n_bins_effective", 0),
                                     "bins_rule": "10 equal-mass bins (arm A)", "detail": rel}
    else:
        Wb_ph = np.random.default_rng(SEED).multinomial(len(phs), np.full(len(phs), 1 / len(phs)), size=NBOOT).astype(float)
        rel = CB.low_p_reliability(H_ph, Wb=Wb_ph)
        o["reliability_p_lt_0.1"] = {"n_inside": int(sum(rel["inside_band"])), "n_bins_effective": rel["n_bins_effective"],
                                     "bins_rule": "20 equal-mass bins (arm B)", "detail": rel}
    return o


def paired_ab(per, um, v, imgs):
    """A L5 vs B B1, same images and pixel sets, phantom bootstrap of pooled ratios (as calib_eval A a_vs_b)."""
    A = per[(per.arm == "A") & (per["map"] == "L5") & (per.cal == v) & per.image.isin(imgs)].set_index("image")
    B = per[(per.arm == "B") & (per.cal == v) & per.image.isin(imgs)].set_index("image").loc[A.index]
    ph = um.set_index("image").loc[A.index, "phantom_id"].to_numpy()
    out = {"n_images": int(len(A))}
    for st in ("W", "Bx"):
        m = A[f"{st}_n"].notna().to_numpy()
        a, b = A[m], B[m]
        Wb = boot_rows(ph[m])
        mism = int((a[f"{st}_n"].to_numpy() != b[f"{st}_n"].to_numpy()).sum())
        n = a[f"{st}_n"].to_numpy()
        r = {"n_images": int(m.sum()), "pixel_count_mismatch_images": mism}
        for col in ("nll", "brier"):
            xa, xb = a[f"{st}_{col}"].to_numpy(), b[f"{st}_{col}"].to_numpy()
            ba, bb = (Wb @ xa) / (Wb @ n), (Wb @ xb) / (Wb @ n)
            pa, pb = xa.sum() / n.sum(), xb.sum() / n.sum()
            d = ba - bb
            r[col] = {"A_L5": float(pa), "B_B1": float(pb), "rel_reduction_A_vs_B": float(1 - pa / pb),
                      "rel_reduction_ci95": CB.ci_from(1 - ba / bb), "diff_ci95": CB.ci_from(d),
                      "p_boot": CB.boot_p(d), "p_normal": float(2 * norm.sf(abs((pa - pb) / d.std()))) if d.std() > 0 else 0.0}
        out[st] = r
    return out


# ----------------------------------------------------------------------------- in-distribution (re-read)
def in_dist(RA, RB):
    out = {}
    scA = pd.read_csv(EXP_A / "results" / "image_scores_msynth.csv")
    for v in CALV:
        a = RA["maps"][v]["L5"]
        sc = scA[(scA.view == v) & (scA["map"] == "L5")]
        Wb = boot_rows(sc.phantom_id.to_numpy())
        ra = a["reliability_p_lt_0.1"]
        out[f"A_L5_test_{v}"] = {
            "source": "r1A results/msynth_results.json maps.%s.L5 (+ AUROC CI from results/image_scores_msynth.csv)" % v,
            "n_images": int(len(sc)), "n_lesion_present": int(sc.lesion_present.sum()),
            "auroc": a["image_auroc_topN"],
            "auroc_recomputed": float(roc_auc_score(sc.lesion_present, sc.topN_mean)),
            "auroc_ci95": CB.ci_from(CB.boot_auc(sc.lesion_present.to_numpy(), sc.topN_mean.to_numpy(), Wb)),
            "W": {k: a["W"][k] for k in ("nll", "brier", "nll_ci95", "brier_ci95", "ace15")},
            "Bx": {k: a["Bx"][k] for k in ("nll", "brier", "ace15")},
            "area_ratio": {"median_ratio": a["area_ratio"]["median_ratio"]},
            "lesion_free": {"false_area_mm2_mean": a["lesion_free"]["false_area_mm2_mean"]},
            "reliability_p_lt_0.1": {"n_inside": ra["n_inside"], "n_bins_effective": ra["n_bins_effective"]}}
        b = RB["maps"][v]["B1"]
        il = RB["image_level"][v]
        rb = b["reliability_p_lt_0.1"]
        out[f"B_B1_test_{v}"] = {
            "source": "r1B results/msynth_results_main.json maps.%s.B1, image_level.%s" % (v, v),
            "n_images": il["n_test"], "n_lesion_present": il["n_test_pos"],
            "auroc": il["auroc"], "auroc_ci95": il["auroc_ci95"],
            "W": {k: b["W"][k] for k in ("nll", "brier", "nll_ci95", "brier_ci95", "ace15")},
            "Bx": {k: b["Bx"][k] for k in ("nll", "brier", "ace15")},
            "area_ratio": {"median_ratio": b["area_ratio"]["median_ratio"]},
            "lesion_free": {"false_area_mm2_mean": b["lesion_free"]["false_area_mm2_mean"]},
            "reliability_p_lt_0.1": {"n_inside": int(sum(rb["inside_band"])), "n_bins_effective": rb["n_bins_effective"]}}
        pab = RA["a_vs_b"][v]
        out[f"paired_A_L5_vs_B_B1_test_{v}"] = {k: pab[f"{k}_vs_B_B1"] for k in ("W", "Bx")}
    return out


# ----------------------------------------------------------------------------- strata
def strata_rows(df, dataset, arm, mp):
    """df: per-image rows (one calibrator) with manifest attributes, score, W/Bx sums."""
    rows = []
    neg_all = df[df.lesion_present == 0]
    for f in STRATA:
        for lev, g in df[df.lesion_present == 1].groupby(f):
            neg = neg_all if f in LESION_ATTR else neg_all[neg_all[f] == lev]
            les = g
            allimg = pd.concat([les, neg])
            lr = np.log(les.W_psum / les.W_n_les)
            r = {"dataset": dataset, "arm": arm, "map": mp, "factor": f, "level": lev, "n_pos": len(les),
                 "n_neg": len(neg),
                 "negatives": "all negatives of the dataset" if f in LESION_ATTR else f"negatives with {f}={lev}",
                 "auroc": float(roc_auc_score(allimg.lesion_present, allimg.score)) if len(neg) else np.nan,
                 "W_nll_lesion_imgs": float(les.W_nll.sum() / les.W_n.sum()),
                 "W_brier_lesion_imgs": float(les.W_brier.sum() / les.W_n.sum()),
                 "Bx_nll": float(les.Bx_nll.sum() / les.Bx_n.sum()), "Bx_brier": float(les.Bx_brier.sum() / les.Bx_n.sum()),
                 "mean_lesion_px_p": float(les.W_psum_les.sum() / les.W_n_les.sum()),
                 "median_area_ratio": float(np.exp(np.median(lr))),
                 "W_nll_all_imgs": float(allimg.W_nll.sum() / allimg.W_n.sum()),
                 "false_area_mm2_mean": float((neg.W_psum * PX_MM ** 2).mean()) if len(neg) else np.nan}
            rows.append(r)
    return rows


def in_dist_per_image(v):
    """Saved test per-image W/Bx stats for A L5 and B B1 at view v, in the unseen per-image column layout."""
    test = pd.read_csv(MAN / "test.csv")
    out = {}
    for arm, f, mp, col in (("A", EXP_A / "results" / "map_per_image_stats.csv", "L5", "map"),
                            ("B", EXP_B / "results" / "map_per_image_stats.csv", "B1", "cal")):
        S = pd.read_csv(f)
        S = S[(S.view == v) & (S[col] == mp)]
        wide = None
        for st in ("W", "Bx"):
            x = S[S.set == st].set_index("image")[["n", "n_les", "nll", "brier", "psum", "psum_les", "pmax"]]
            x.columns = [f"{st}_{c}" for c in x.columns]
            wide = x if wide is None else wide.join(x, how="left")
        if arm == "A":
            sc = pd.read_csv(EXP_A / "results" / "image_scores_msynth.csv")
            sc = sc[(sc.view == v) & (sc["map"] == "L5")].set_index("image").topN_mean
        else:
            sc = pd.read_csv(EXP_B / "results" / "image_level_predictions.csv")
            sc = sc[sc.view == v].set_index("image").z
        wide["score"] = sc
        out[arm] = wide.reset_index().merge(test, on="image")
    return out


# matched comparisons: unseen lesion images vs the closest in-distribution test_p50 lesion images; negatives
# are those of the same dose(s) and breast densities in the same dataset
MATCHED = [
    ("U1 r9 (fatty+scattered, dose 100, ld all)", "unseen_r9_all",
     dict(lesion_radius_mm=[9.0], dose_pct=[100], breast_density=["fatty", "scattered"])),
    ("test r7 (fatty+scattered, dose 100, ld all)", "test_p50",
     dict(lesion_radius_mm=[7.0], dose_pct=[100], breast_density=["fatty", "scattered"])),
    ("test r5 (fatty+scattered, dose 100, ld all)", "test_p50",
     dict(lesion_radius_mm=[5.0], dose_pct=[100], breast_density=["fatty", "scattered"])),
    ("U2 ld1.1 r5 dose 20", "unseen_ld11_lowdose_all", dict(lesion_density=[1.1], lesion_radius_mm=[5.0], dose_pct=[20])),
    ("test ld1.0 r5 dose 20 (training had ld1.0 r5 low dose)", "test_p50",
     dict(lesion_density=[1.0], lesion_radius_mm=[5.0], dose_pct=[20])),
    ("U2 ld1.1 r5 dose 60", "unseen_ld11_lowdose_all", dict(lesion_density=[1.1], lesion_radius_mm=[5.0], dose_pct=[60])),
    ("test ld1.0 r5 dose 60", "test_p50", dict(lesion_density=[1.0], lesion_radius_mm=[5.0], dose_pct=[60])),
    ("U2 ld1.1 r7 dose 20", "unseen_ld11_lowdose_all", dict(lesion_density=[1.1], lesion_radius_mm=[7.0], dose_pct=[20])),
    ("U2 ld1.1 r7 dose 60", "unseen_ld11_lowdose_all", dict(lesion_density=[1.1], lesion_radius_mm=[7.0], dose_pct=[60])),
    ("test ld1.1 r5 dose 100", "test_p50", dict(lesion_density=[1.1], lesion_radius_mm=[5.0], dose_pct=[100])),
    ("test ld1.1 r7 dose 100", "test_p50", dict(lesion_density=[1.1], lesion_radius_mm=[7.0], dose_pct=[100])),
]


def matched_rows(tables):
    rows = []
    for label, ds, flt in MATCHED:
        for (arm, mp), d in tables[ds].items():
            les = d[d.lesion_present == 1]
            for k, vals in flt.items():
                les = les[les[k].isin(vals)]
            neg = d[(d.lesion_present == 0) & d.dose_pct.isin(flt["dose_pct"])]
            if "breast_density" in flt:
                neg = neg[neg.breast_density.isin(flt["breast_density"])]
            allimg = pd.concat([les, neg])
            lr = np.log(les.W_psum / les.W_n_les)
            rows.append({"dataset": ds, "arm": arm, "map": mp, "factor": "matched", "level": label,
                         "n_pos": len(les), "n_neg": len(neg), "negatives": "same dose (and breast densities) as the cell",
                         "auroc": float(roc_auc_score(allimg.lesion_present, allimg.score)),
                         "W_nll_lesion_imgs": float(les.W_nll.sum() / les.W_n.sum()),
                         "W_brier_lesion_imgs": float(les.W_brier.sum() / les.W_n.sum()),
                         "Bx_nll": float(les.Bx_nll.sum() / les.Bx_n.sum()), "Bx_brier": float(les.Bx_brier.sum() / les.Bx_n.sum()),
                         "mean_lesion_px_p": float(les.W_psum_les.sum() / les.W_n_les.sum()),
                         "median_area_ratio": float(np.exp(np.median(lr))),
                         "W_nll_all_imgs": float(allimg.W_nll.sum() / allimg.W_n.sum()),
                         "false_area_mm2_mean": float((neg.W_psum * PX_MM ** 2).mean())})
    return rows


# ----------------------------------------------------------------------------- driver
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RA = json.loads((EXP_A / "results" / "msynth_results.json").read_text())
    RB = json.loads((EXP_B / "results" / "msynth_results_main.json").read_text())
    um = unseen_meta()
    R = {"calibration_source": "existing cal split only: cal_p50 / cal_p10 (refit from saved cal predictions as each "
                               "arm's calib_eval does); no unseen image is used in any fit",
         "manifest_summary": json.loads((MAN / "unseen_summary.json").read_text())}

    t0 = time.time()
    lad, f_pix, f_win, chkA = fit_arm_a(RA)
    print(f"A refit {time.time() - t0:.0f}s", json.dumps({k: v["match"] for k, v in chkA.items()}), flush=True)
    calibs, chkB = fit_arm_b(RB)
    print(f"B refit {time.time() - t0:.0f}s", json.dumps({k: v["max_abs_diff"] for k, v in chkB.items()}), flush=True)
    R["refit_checks"] = {"A_isotonic": chkA, "B_B1": chkB}

    perA, hA = score_arm_a(lad, f_pix, f_win, um)
    perB, hB = score_arm_b(calibs, um)
    per = pd.concat([perA, perB], ignore_index=True)
    hist = {**hA, **hB}
    R["negative_overlap_check"] = overlap_check(per)
    print(json.dumps(R["negative_overlap_check"], indent=1), flush=True)
    for k, c in R["negative_overlap_check"].items():
        assert c["pixel_counts_equal"] and c["max_rel_diff_nll"] < 1e-4 and c["max_rel_diff_brier"] < 1e-4, (k, c)

    # per-image table
    attrs = um[["image", "phantom_id", "breast_density", "lesion_present", "lesion_density", "lesion_radius_mm",
                "dose_pct", "split"]].rename(columns={"split": "set"})
    pi = per.merge(attrs, on="image")
    for v in CALV:
        for s_ in SETS:
            pi[f"in_{s_}_{v}"] = pi.image.isin(set(pd.read_csv(MAN / f"{s_}_{v}.csv").image))
    pi["lesion_area_px"] = pi.W_n_les
    pi.to_csv(OUT / "per_image.csv", index=False, float_format="%.8g")

    # view metrics
    R["in_distribution"] = in_dist(RA, RB)
    R["unseen"] = {}
    for s_ in SETS:
        for v in CALV:
            imgs = set(pd.read_csv(MAN / f"{s_}_{v}.csv").image)
            key = f"{s_}_{v}"
            R["unseen"][key] = {}
            for arm, mp in (("A", "L5"), ("B", "B1"), ("A", "L3")):
                R["unseen"][key][f"{arm}_{mp}"] = summarise(per, hist, um, arm, mp, v, imgs)
            R["unseen"][key]["paired_A_L5_vs_B_B1"] = paired_ab(per, um, v, imgs)
            print(key, {k: (round(x["W"]["nll"], 6), round(x.get("auroc", np.nan), 4)) for k, x in R["unseen"][key].items()
                        if "W" in x and "auroc" in x}, flush=True)
        # whole set (natural prevalence) under the p50 calibrator: AUROC only depends weakly on it
        R["unseen"][f"{s_}_all_calp50"] = {f"{a}_{m}": summarise(per, hist, um, a, m, "p50", set(um.image[um.split == s_]))
                                           for a, m in (("A", "L5"), ("B", "B1"))}

    # strata: unseen sets (all images, p50 calibrator) vs in-distribution test_p50 (saved per-image stats)
    rows, tables = [], {f"{s_}_all": {} for s_ in SETS} | {"test_p50": {}}
    for arm, mp in (("A", "L5"), ("B", "B1")):
        for s_ in SETS:
            d = pi[(pi.arm == arm) & (pi["map"] == mp) & (pi.cal == "p50") & (pi.set == s_)]
            tables[f"{s_}_all"][(arm, mp)] = d
            rows += strata_rows(d, f"{s_}_all", arm, mp)
    for arm, d in in_dist_per_image("p50").items():
        mp = "L5" if arm == "A" else "B1"
        tables["test_p50"][(arm, mp)] = d
        rows += strata_rows(d, "test_p50", arm, mp)
    rows += matched_rows(tables)
    st = pd.DataFrame(rows)
    st.to_csv(OUT / "strata.csv", index=False, float_format="%.6g")
    R["strata"] = {"file": "strata.csv", "calibrator": "cal_p50 for every dataset",
                   "rule": "lesion attributes (radius, lesion density): stratum lesion images vs all negatives; "
                           "dose / breast density: positives and negatives of the stratum; factor 'matched': unseen "
                           "cells vs the closest in-distribution test_p50 cells (negatives of the same dose/breast densities)",
                   "matched": st[st.factor == "matched"].to_dict("records")}
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
