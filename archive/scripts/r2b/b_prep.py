# purpose:     round-2 arm B data preparation (CPU), in the design's frozen order before any training:
#              (1) patient splits of the pools (P-CBIS bg 60 / hval 10 / cal4c 30, stratified by the patient's view set;
#              P-CMMD bg 90 / hval 10; seed 0) with the contamination asserts (P-CBIS vs Mass-Test, P-CMMD vs T-CMMD);
#              (2) the pool frame cache on the frozen Phase-0 frame (uint16 + packed breast mask, and for P-CBIS images
#              whose every mass has a binary mask the framed Mass-Train lesion union and per-lesion centroid / area);
#              (3) gamma_site per pool: fixed grid, chosen by matching the breast-pixel skewness of the H3-domain pool
#              (u = x^(1/gamma), mean/sd matched per image by the affine) to M-SYNTH train log(v + 1);
#              (4) M-SYNTH lesion templates: s_unit = [log(I_ld1.1 + 1) - log(I_ld1.0 + 1)] / 0.1 for the same phantom,
#              radius and dose (M-SYNTH has no lesion-absent twin of a lesion phantom: odd cases carry the lesion, even
#              cases are different phantoms), and the replaced-tissue density d0 estimated from the ld1.0 images
# expectation: P-CBIS / Mass-Test and P-CMMD / T-CMMD patient sets are disjoint (asserted, else stop); the cached frame
#              equals the Phase-0 frame (c_infer.prep_real) on a checked sample; s_unit is concentrated inside the template
#              window (> 90% of its absolute mass) and positive on the lesion; d0 lies in (0, 1). Nothing here reads a
#              test image or a pathology label
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2B/splits.json, insertion.json (+ sidecars) and, on
/data/1TB/breasts/artifacts/r2B/, frames/<pid>.npz, pool_table.csv, templates_{train,val}.npz.
Run:  uv run python scripts/r2b/b_prep.py [--stages splits cache gamma templates]
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bshared as B  # noqa: E402
from bshared import acore, rc  # noqa: E402

PB = "scripts/r2b/b_prep.py"
GRID = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]          # arm A's H3 grid (h3.json), reused as the fixed grid
LD_HI = 1.1
LD_STEP = 0.1


# ----------------------------------------------------------------------------- splits
def split_patients(pats, fracs, seed, strata=None):
    """Patient split by fixed fractions, seed 0, optionally within strata (each stratum split separately)."""
    rng = np.random.default_rng(seed)
    out = {}
    groups = {"all": list(pats)} if strata is None else {s: [p for p in pats if strata[p] == s] for s in sorted(set(strata.values()))}
    for _, g in groups.items():
        g = sorted(g)
        rng.shuffle(g)
        n = len(g)
        cuts = np.round(np.cumsum([f for _, f in fracs]) * n).astype(int)
        lo = 0
        for (name, _), hi in zip(fracs, cuts):
            for p in g[lo:hi]:
                out[p] = name
            lo = hi
    return out


def run_splits():
    t = B.pool_table()
    mt = pd.read_csv(B.MAN / "cbis_ddsm" / "mass_test.csv")
    tc = pd.read_csv(B.MAN / "cmmd" / "t_cmmd.csv")
    cb, cm = t[t.site == "cbis"], t[t.site == "cmmd"]
    ov_c = sorted(set(cb.patient_id) & set(mt.patient_id))
    ov_m = sorted(set(cm.patient_id) & set(tc.patient_id))
    assert not ov_c and not ov_m, (ov_c[:5], ov_m[:5])
    # complete = every mass of the image has a binary full-size mask (the 65 problem rows have none)
    nmask = cb.masks.fillna("").map(lambda s: len([m for m in s.split(";") if m]))
    t.loc[cb.index, "complete"] = (nmask == cb.n_masses).to_numpy()
    t.loc[cm.index, "complete"] = False
    vs = cb.groupby("patient_id").view.agg(lambda v: "+".join(sorted(set(v))))
    sp_c = split_patients(vs.index, [("bg", 0.6), ("hval", 0.1), ("cal4c", 0.3)], 0, strata=vs.to_dict())
    sp_m = split_patients(sorted(cm.patient_id.unique()), [("bg", 0.9), ("hval", 0.1)], 0)
    t["role"] = [sp_c[p] if s == "cbis" else sp_m[p] for s, p in zip(t.site, t.patient_id)]
    # images that cannot serve a labelled / background role: no spacing (cannot be framed) or incomplete masks
    t["usable_bg"] = t.has_spacing & ((t.site == "cmmd") | t.complete.astype(bool))
    B.ART.mkdir(parents=True, exist_ok=True)
    t.to_csv(B.ART / "pool_table.csv", index=False)
    summ = {"contamination": {"pcbis_vs_mass_test_patient_overlap": ov_c, "pcmmd_vs_tcmmd_patient_overlap": ov_m,
                              "asserted_disjoint": True},
            "rule": {"cbis": "patients split bg 0.6 / hval 0.1 / cal4c 0.3, seed 0, within strata of the patient's view set "
                             "(CC, MLO, CC+MLO)", "cmmd": "patients split bg 0.9 / hval 0.1, seed 0 (no labels read)"},
            "excluded_from_bg_hval_cal4c": {"no_spacing": int((~t.has_spacing).sum()),
                                            "incomplete_masks_images": int(((t.site == "cbis") & ~t.complete.astype(bool)).sum())},
            "counts": {}}
    for (s, r), g in t.groupby(["site", "role"]):
        summ["counts"][f"{s}_{r}"] = {"patients": int(g.patient_id.nunique()), "images": int(len(g)),
                                      "images_usable": int(g.usable_bg.sum()), "cc_images": int((g.view == "CC").sum())}
    summ["pool_images_for_adabn_tent_em"] = {s: int(((t.site == s) & t.has_spacing).sum()) for s in ("cbis", "cmmd")}
    B.jdump(B.EXP / "splits.json", summ)
    B.sidecar(B.EXP / "splits.json", "arm B pool patient splits (P-CBIS bg/hval/cal4c, P-CMMD bg/hval) and contamination asserts",
              "pools patient-disjoint from the test sets (asserted); split before any model is run", PB)
    print(json.dumps(summ, indent=1))


# ----------------------------------------------------------------------------- frame cache
def cache_one(job):
    pid, site, path, spacing, masks = job
    out = B.cache_path(pid)
    if out.exists():
        return pid, None
    cr, bm, g = B.frame(path, spacing)
    k = float(min(256.0, 65535.0 / max(float(cr.max()), 1e-6)))
    q = np.round(cr * k).clip(0, 65535).astype(np.uint16)
    meta = {"geom": g, "lesions": []}
    les = np.zeros((0,), np.uint8)
    if masks:
        u = np.zeros_like(bm)
        for mp in masks.split(";"):
            m = rc.ez.read_dicom(str(Path(path).parents[3] / mp))[0] > 0
            assert tuple(m.shape) == tuple(g["orig_shape"]), (m.shape, g["orig_shape"])
            fm = rc.mask_to_frame(m, g)
            u |= fm
            if fm.any():
                ys, xs = np.nonzero(fm)
                meta["lesions"].append({"r": float(ys.mean()), "c": float(xs.mean()), "area_px": int(fm.sum()),
                                        "eq_radius_mm": float(np.sqrt(fm.sum() / np.pi) * acore.PX_MM)})
        les = rc.pack(u)["bits"]
    pk = rc.pack(bm)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, q=q, k=k, bm_bits=pk["bits"], shape=np.array(bm.shape), les_bits=les, meta=json.dumps(meta))
    tmp.replace(out)
    return pid, None


def run_cache(workers):
    t = pd.read_csv(B.ART / "pool_table.csv")
    (B.ART / "frames").mkdir(parents=True, exist_ok=True)
    jobs = [(int(r.pid), r.site, r.path, float(r.spacing_mm), r.masks if (r.site == "cbis" and bool(r.complete)) else "")
            for r in t[t.has_spacing].itertuples()]
    t0 = time.time()
    with Pool(workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(cache_one, jobs, chunksize=2)):
            if (n + 1) % 200 == 0:
                print(f"  cache {n + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    # frame check: the cached frame equals the Phase-0 frame (c_infer.prep_real) on 6 images per site
    import c_infer as CI
    chk = []
    for s in ("cbis", "cmmd"):
        for r in t[(t.site == s) & t.has_spacing].sample(6, random_state=0).itertuples():
            _, cr0, bm0 = CI.prep_real((0, r.path, float(r.spacing_mm)))
            cr, bm, _, _ = B.load_frame(int(r.pid))
            rel = float(np.abs(cr - cr0).max() / max(cr0.max(), 1))
            chk.append({"pid": int(r.pid), "site": s, "bm_equal": bool(np.array_equal(bm, bm0)), "max_rel_quant_err": rel})
    assert all(c["bm_equal"] and c["max_rel_quant_err"] < 1e-3 for c in chk), chk
    print("frame check", chk, flush=True)
    return chk


# ----------------------------------------------------------------------------- gamma_site
def skew_u(job):
    pid, grid = job
    cr, bm, _, _ = B.load_frame(pid)
    v = cr[bm][:: max(1, int(bm.sum()) // 200000)]
    lo, hi = np.percentile(v, [0.5, 99.5])
    return [float(stats.skew(B.to_u(v, float(lo), float(max(hi - lo, 1e-6)), g))) for g in grid]


def msynth_ref(job):
    raw, bm, _ = acore.load_row(job)
    lv = np.log(raw[bm] + 1)[::5]
    return float(lv.std()), float(stats.skew(lv)), float(lv.mean())


def run_gamma(workers):
    t = pd.read_csv(B.ART / "pool_table.csv")
    ms = pd.read_csv(B.MAN / "msynth" / "a2_train.csv").sample(200, random_state=0)
    with Pool(workers) as pool:
        ref = np.array(pool.map(msynth_ref, [r for _, r in ms.iterrows()]))
        out = {"grid": GRID, "reference_msynth_train": {
            "n_images": len(ms), "sigma_log_median": float(np.median(ref[:, 0])), "skew_mean": float(ref[:, 1].mean()),
            "skew_sd": float(ref[:, 1].std()), "mean_log_median": float(np.median(ref[:, 2]))}, "sites": {}}
        for s in ("cbis", "cmmd"):
            sel = t[(t.site == s) & t.has_spacing].sample(300, random_state=0)
            sk = np.array(pool.map(skew_u, [(int(p), GRID) for p in sel.pid]))
            d = np.abs(sk.mean(0) - out["reference_msynth_train"]["skew_mean"]) / out["reference_msynth_train"]["skew_sd"]
            out["sites"][s] = {"n_images": len(sel), "mean_skew_by_gamma": sk.mean(0).tolist(), "distance_by_gamma": d.tolist(),
                               "gamma": GRID[int(np.argmin(d))], "at_grid_edge": bool(int(np.argmin(d)) in (0, len(GRID) - 1))}
    print(json.dumps(out, indent=1), flush=True)
    return out


# ----------------------------------------------------------------------------- lesion templates
def ring(m, r_in_mm, r_out_mm):
    k = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(mm / acore.PX_MM)) + 1,) * 2)  # noqa: E731
    mu = m.astype(np.uint8)
    return (cv2.dilate(mu, k(r_out_mm)) > 0) & ~(cv2.dilate(mu, k(r_in_mm)) > 0)


def template(row):
    p10 = row["image"]
    p11 = p10.replace("/ld1.0/", f"/ld{LD_HI}/")
    raw10 = acore.load_msynth(p10)
    raw11 = acore.load_msynth(p11)
    bm = acore.load_mask(acore.breast_mask_path(p10))
    m = acore.load_mask(row["mask"]) & bm
    l10 = np.log(raw10.astype(np.float64) + 1)
    s_full = (np.log(raw11.astype(np.float64) + 1) - l10) / LD_STEP
    ys, xs = np.nonzero(m)
    rc_, cc_ = int(round(ys.mean())), int(round(xs.mean()))
    h = int(round((row["lesion_radius_mm"] + 10) / acore.PX_MM))
    win = np.zeros_like(bm)
    win[max(rc_ - h, 0):rc_ + h + 1, max(cc_ - h, 0):cc_ + h + 1] = True
    # some ld1.1 / ld1.0 pairs differ by a global log offset (a stored-value scale); remove the local DC, i.e. the median of
    # s over window breast pixels more than 3 mm outside the mask, so s is the lesion's own signal
    far = win & bm & ~(cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71))) > 0)
    dc = float(np.median(s_full[far]))
    s_full = s_full - dc
    S2 = 2 * h + 1
    s_c = np.zeros((S2, S2), np.float32)
    m_c = np.zeros((S2, S2), bool)
    r0, c0 = rc_ - h, cc_ - h
    a0, a1, b0, b1 = max(r0, 0), min(r0 + S2, bm.shape[0]), max(c0, 0), min(c0 + S2, bm.shape[1])
    s_c[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = s_full[a0:a1, b0:b1]
    m_c[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = m[a0:a1, b0:b1]
    rg = ring(m, 3, 6) & bm
    tot = float(np.abs(s_full[bm]).sum())
    return {"image": p10, "phantom_id": row["phantom_id"], "radius_mm": float(row["lesion_radius_mm"]), "dc_removed": dc,
            "breast_density": row["breast_density"], "s": s_c.astype(np.float16), "m": m_c,
            "frac_abs_inside_window": float(np.abs(s_full[win & bm]).sum() / max(tot, 1e-12)),
            "s_unit_mean_on_mask": float(s_full[m].mean()), "s_unit_mean_ring": float(s_full[rg].mean()),
            "c_obs": float(l10[m].mean() - l10[rg].mean()), "c_unit": float(s_full[m].mean() - s_full[rg].mean()),
            "mask_px": int(m.sum())}


def run_templates(workers):
    ms = B.MAN / "msynth"
    root = acore.MSYNTH
    out = {}
    for name, man in (("train", "a2_train.csv"), ("val", "a2_train_val.csv")):
        d = pd.read_csv(ms / man)
        d = d[(d.lesion_present == 1) & (d.dose_pct == 100) & (d.lesion_density == 1.0)].copy()
        has = d.image.str.replace("/ld1.0/", f"/ld{LD_HI}/").map(lambda p: (root / p).exists())
        print(f"  {name}: {len(d)} ld1.0 dose-100 lesion images, {int(has.sum())} with an ld{LD_HI} twin", flush=True)
        d = d[has].reset_index(drop=True)
        t0 = time.time()
        with Pool(workers) as pool:
            T = pool.map(template, [r for _, r in d.iterrows()], chunksize=4)
        print(f"  templates {name}: {len(T)} in {time.time() - t0:.0f}s", flush=True)
        np.savez(B.ART / f"templates_{name}.npz", s=np.array([t["s"] for t in T], dtype=object),
                 m=np.array([t["m"] for t in T], dtype=object), radius_mm=np.array([t["radius_mm"] for t in T]),
                 phantom_id=np.array([t["phantom_id"] for t in T]), image=np.array([t["image"] for t in T]))
        meta = pd.DataFrame([{k: v for k, v in t.items() if k not in ("s", "m")} for t in T])
        meta.to_csv(B.ART / f"templates_{name}.csv", index=False)
        out[name] = meta
    tr = out["train"]
    ratio = tr.c_obs / tr.c_unit
    k = float(np.median(ratio))
    res = {"ld_pair": [1.0, LD_HI], "n_templates": {n: int(len(v)) for n, v in out.items()},
           "n_by_radius_train": {str(r): int(n) for r, n in tr.radius_mm.value_counts().sort_index().items()},
           "frac_abs_inside_window_median": float(tr.frac_abs_inside_window.median()),
           "frac_abs_inside_window_p05": float(tr.frac_abs_inside_window.quantile(0.05)),
           "s_unit_mean_on_mask_median": float(tr.s_unit_mean_on_mask.median()),
           "s_unit_on_mask_positive_frac": float((tr.s_unit_mean_on_mask > 0).mean()),
           "contrast_ratio_c_obs_over_c_unit": {"median": k, "iqr": [float(ratio.quantile(.25)), float(ratio.quantile(.75))]},
           "d0": 1.0 - k,
           "dc_removed_abs_median": float(tr.dc_removed.abs().median()), "dc_removed_abs_max": float(tr.dc_removed.abs().max()),
           "rule": "s_unit has its local DC (median over window breast pixels > 3 mm outside the mask) removed; s(ld) = s_unit * (ld - d0); d0 = 1 - median over train templates of (ld1.0 lesion-minus-ring log contrast) / "
                   "(s_unit lesion-minus-ring contrast), ring = 3-6 mm annulus around the mask, inside the breast"}
    print(json.dumps(res, indent=1), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["splits", "cache", "gamma", "templates"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    info_f = B.EXP / "insertion.json"
    info = json.loads(info_f.read_text()) if info_f.exists() else {}
    for s in a.stages:
        if s == "splits":
            run_splits()
        elif s == "cache":
            info["frame_cache_check"] = run_cache(a.workers)
        elif s == "gamma":
            info["gamma"] = run_gamma(a.workers)
        elif s == "templates":
            info["templates"] = run_templates(a.workers)
        if s != "splits":
            B.jdump(info_f, info)
            B.sidecar(info_f, "arm B insertion inputs: frame-cache check, gamma_site per pool (fixed grid, skew matched to M-SYNTH "
                      "train), M-SYNTH lesion templates and d0, hybrid bank composition (b_bank.py)",
                      "pools only, no test image; templates from train / train_val phantoms only", "scripts/r2b/b_prep.py, b_bank.py")


if __name__ == "__main__":
    main()
