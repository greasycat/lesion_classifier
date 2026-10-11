# purpose:     round-2 arm A in-silico scoring with the round-1 M-SYNTH protocol: calibrators (L5 = isotonic on the
#              unperturbed a2_cal view at the test view's prevalence; L5full = unperturbed full-view isotonic shifted to the
#              view; 4b = isotonic on the pooled full-view histogram of identity + 8 Phi_theta draws, shifted to the view)
#              for A2, DR-reg s0, DR-phys s0, DR-phys s1 (and A1_L5 for context), on test_p10 (guard) and test_p50
#              (context); W / Bx NLL, Brier, PxAP, median area ratio, top-N AUROC; paired phantom bootstrap (2,000, seed 0)
#              vs A2_L5 (guard) and vs A1_L5; writes the full-view fits the real-data maps use
# expectation: A2_L5 reproduces Phase C test_p10 (W NLL 0.003287, PxAP 0.645) within 1% and A1_L5 reproduces round 1
#              (0.003141, 0.684) within 1%, else the script stops. Pre-registered guard (design A.toml): every net and
#              calibrator has test_p10 W NLL <= 1.10 x A2_L5 and PxAP >= A2_L5 - 0.02 (point estimates); risk 4 expects
#              DR-phys to cost some W NLL; 4b must keep the W NLL guard to count for C4
# created:     2026-10-04
"""Reads r2C preds/msynth.npz (A1, A2 logits; read only), r2A preds/msynth_r2a.npz and preds/cal4b_hist.npz.
Writes results_msynth.json, per_image_msynth.csv, iso_fits_r2a.json (+ .meta.toml).
Run:  uv run python scripts/r2a/a_msynth_eval.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "r2a"))
import aeval as E  # noqa: E402
from aeval import CA, acore  # noqa: E402

EXP = E.EXP
PB = "scripts/r2a/a_msynth_eval.py"
NETS = ["A2", "DRreg", "DRphys", "DRphys1"]
TAG = {"DRreg": "drreg_s0", "DRphys": "drphys_s0", "DRphys1": "drphys_s1"}
VIEWS = {"test_p10": "p10", "test_p50": "p50"}
A1_CAL = {"p10": "cal_p10", "p50": "cal_p50"}
MAPS = ["A1_L5", "A2_L5", "DRreg_L5", "DRphys_L5", "DRphys1_L5", "A2_L5full", "DRphys_L5full", "A2_4b", "DRphys_4b"]
NEW = [m for m in MAPS if m not in ("A1_L5", "A2_L5")]


def main():
    t0 = time.time()
    rc2 = E.load_r2c_logits()
    d = np.load(EXP / "preds" / "msynth_r2a.npz")
    Z = {"A1": (rc2["A1"], {im: k for k, im in enumerate(rc2["image"])}),
         "A2": (rc2["A2"], {im: k for k, im in enumerate(rc2["image"])})}
    pos = {im: k for k, im in enumerate(d["image"])}
    for n, t in TAG.items():
        Z[n] = (d[t], pos)

    def z_of(net, im):
        arr, p = Z[net]
        return arr[p[im]]

    # ---- isotonic fits from unperturbed cal views
    iso = {}
    for lv in ("p10", "p50", "full"):
        view = pd.read_csv(E.MAN / f"{E.CAL_VIEW[lv]}.csv")
        h = {n: 0 for n in NETS}
        for i, bm, lm, *_ in CA.mask_loader(view):
            b = torch.from_numpy(bm).to(E.DEV)
            y = torch.from_numpy(lm).to(E.DEV)[b]
            for n in NETS:
                h[n] = h[n] + CA.logit_hist(E.l4_map(z_of(n, view.image[i]), lv, acore.SHAPE)[b], y)
        for n in NETS:
            iso[(n, lv)] = E.fit_iso(h[n])
        print(f"  iso {lv} ({len(view)} images) {time.time() - t0:.0f}s", flush=True)
    for lv in ("p10", "p50"):     # A1 on the round-1 cal views (round-1 protocol)
        view = pd.read_csv(E.MAN / f"{A1_CAL[lv]}.csv")
        h = 0
        for i, bm, lm, *_ in CA.mask_loader(view):
            b = torch.from_numpy(bm).to(E.DEV)
            h = h + CA.logit_hist(E.l4_map(z_of("A1", view.image[i]), lv, acore.SHAPE)[b], torch.from_numpy(lm).to(E.DEV)[b])
        iso[("A1", lv)] = E.fit_iso(h)
    # ---- 4b fits (pooled identity + 8 draws, full view)
    c4 = np.load(EXP / "preds" / "cal4b_hist.npz")
    for n, key in (("A2", "A2"), ("DRphys", "drphys_s0")):
        iso[(n, "4b")] = E.fit_iso(c4[key].sum(0))
    iso_info = {f"{n}_{lv}": {"n_steps": it["n_steps"], "n_px": it["n_px"], "n_lesion_px": it["n_lesion_px"]} for (n, lv), it in iso.items()}
    sh_full = {lv: E.lg(E.F_PIX * E.PREV[lv]) - E.lg(E.F_PIX * E.PREV["full"]) for lv in ("p10", "p50")}

    def build(im, lv):
        out = {}
        for n in ["A1"] + NETS:
            if n == "A1":
                l4 = E.l4_map(z_of("A1", im), lv, acore.SHAPE)
                out["A1_L5"] = CA.iso_apply(iso[("A1", lv)], l4)
                continue
            z = z_of(n, im)
            out[f"{n}_L5"] = CA.iso_apply(iso[(n, lv)], E.l4_map(z, lv, acore.SHAPE))
            if f"{n}_L5full" in MAPS or f"{n}_4b" in MAPS:
                l4f = E.l4_map(z, "full", acore.SHAPE)
                if f"{n}_L5full" in MAPS:
                    out[f"{n}_L5full"] = CA.shift_p(CA.iso_apply(iso[(n, "full")], l4f), sh_full[lv])
                if f"{n}_4b" in MAPS:
                    out[f"{n}_4b"] = CA.shift_p(CA.iso_apply(iso[(n, "4b")], l4f), sh_full[lv])
        return {k: out[k] for k in MAPS}

    # ---- per-image pass
    vimg = {v: pd.read_csv(E.MAN / f"{v}.csv") for v in VIEWS}
    meta = pd.concat(list(vimg.values())).drop_duplicates("image").reset_index(drop=True)
    phs = {v: {p: j for j, p in enumerate(sorted(vimg[v].phantom_id.unique()))} for v in VIEWS}
    inview = {v: set(vimg[v].image) for v in VIEWS}
    phist = {(v, m): np.zeros((len(phs[v]), 3, E.NB), np.float32) for v in VIEWS for m in MAPS}
    rows = []
    for i, bm, lm, *_ in CA.mask_loader(meta):
        r = meta.iloc[i]
        for v, lv in VIEWS.items():
            if r.image not in inview[v]:
                continue
            M = build(r.image, lv)
            for m, p in M.items():
                rec, h = E.score(p, bm, lm)
                rec.update(view=v, map=m, image=r.image, phantom_id=r.phantom_id, lesion_present=int(r.lesion_present),
                           lesion_radius_mm=r.lesion_radius_mm, breast_density=r.breast_density)
                rows.append(rec)
                phist[(v, m)][phs[v][r.phantom_id]] += h.astype(np.float32)
    per = pd.DataFrame(rows)
    per.to_csv(EXP / "per_image_msynth.csv", index=False, float_format="%.8g")
    E.sidecar(EXP / "per_image_msynth.csv", "arm A M-SYNTH per image x view x map: W/Bx pixel counts, NLL/Brier sums, p sums, top-N mean",
              "test_p10 (guard) and test_p50 (context)", PB)

    R = {"f_pix": E.F_PIX, "p_full_a2_cal": E.P_FULL_A2, "maps": {
        "A1_L5": "round-1 net, isotonic on round-1 cal view (round-1 protocol)",
        "<net>_L5": "isotonic on the unperturbed a2_cal view at the test prevalence (A2 protocol)",
        "<net>_L5full": "unperturbed a2_cal full-view isotonic, analytic shift to the test prevalence (= real-data L5 rule)",
        "<net>_4b": "isotonic on the pooled a2_cal full-view histogram under identity + 8 Phi_theta draws, analytic shift"},
        "calibrators": iso_info, "n_boot": CA.NBOOT, "results": {}, "paired": {}}
    reps = {}
    for v in VIEWS:
        Wb = CA.phantom_weights(len(phs[v]))
        s = per[per.view == v]
        R["results"][v] = {"n_images": int(s.image.nunique()), "n_lesion_images": int(s[s["map"] == "A2_L5"].lesion_present.sum()),
                           "n_phantoms": len(phs[v]), "maps": {}}
        for m in MAPS:
            S = s[s["map"] == m]
            M = {}
            for sn in ("W", "Bx"):
                T = S.dropna(subset=[f"{sn}_n"])
                pt, b = E.ratio_reps(T, phs[v], Wb, f"{sn}_nll", f"{sn}_n")
                M[f"{sn}_nll"], M[f"{sn}_nll_ci95"] = pt, CA.ci_from(b)
                reps[(v, m, f"{sn}_nll")] = b
                M[f"{sn}_mean_p_on_lesion_px"] = float(T[f"{sn}_psum_les"].sum() / max(T[f"{sn}_n_les"].sum(), 1))
            pt, b = E.pxap_boot(phist[(v, m)].astype(np.float64), Wb)
            M["pxap"], M["pxap_ci95"] = pt, CA.ci_from(b)
            reps[(v, m, "pxap")] = b
            M["area_ratio_median"] = E.area_ratio_median(S)
            M["image_auroc_topN"] = float(roc_auc_score(S.lesion_present, S.topN_mean))
            R["results"][v]["maps"][m] = M
        R["paired"][v] = {}
        for m in MAPS:
            for ref in ("A2_L5", "A1_L5"):
                if m == ref:
                    continue
                for met in ("W_nll", "Bx_nll", "pxap"):
                    dlt = reps[(v, m, met)] - reps[(v, ref, met)]
                    o = {"diff_ci95": CA.ci_from(dlt), "p_boot": CA.boot_p(dlt)}
                    if met != "pxap":
                        o["ratio_ci95"] = CA.ci_from(reps[(v, m, met)] / reps[(v, ref, met)])
                    R["paired"][v][f"{m}_vs_{ref}_{met}"] = o
        for a, b in (("DRphys_4b", "DRphys_L5full"), ("A2_4b", "A2_L5full")):
            for met in ("W_nll", "Bx_nll", "pxap"):
                dlt = reps[(v, a, met)] - reps[(v, b, met)]
                R["paired"][v][f"{a}_vs_{b}_{met}"] = {"diff_ci95": CA.ci_from(dlt), "p_boot": CA.boot_p(dlt)}
        print(v, {m: (round(R["results"][v]["maps"][m]["W_nll"], 6), round(R["results"][v]["maps"][m]["pxap"], 3)) for m in MAPS}, flush=True)

    # ---- reproduction
    sc = json.loads((E.EXP_C / "results_msynth.json").read_text())["results"]["test_p10"]["maps"]
    t10 = R["results"]["test_p10"]["maps"]
    rep = {"A2_L5_W_nll": [t10["A2_L5"]["W_nll"], sc["A2_L5"]["W"]["nll"]], "A2_L5_pxap": [t10["A2_L5"]["pxap"], sc["A2_L5"]["pxap"]],
           "A1_L5_W_nll": [t10["A1_L5"]["W_nll"], sc["A1_L5"]["W"]["nll"]], "A1_L5_pxap": [t10["A1_L5"]["pxap"], sc["A1_L5"]["pxap"]]}
    R["reproduction"] = {k: {"r2a": a, "phase_c": b, "rel_diff": abs(a - b) / abs(b)} for k, (a, b) in rep.items()}
    # ---- guard vs A2_L5 (test_p10, point estimates)
    G = {}
    for m in NEW:
        wr = t10[m]["W_nll"] / t10["A2_L5"]["W_nll"]
        dp = t10[m]["pxap"] - t10["A2_L5"]["pxap"]
        pp = R["paired"]["test_p10"]
        G[m] = {"W_nll": t10[m]["W_nll"], "W_nll_ratio": wr, "W_nll_ratio_ci95": pp[f"{m}_vs_A2_L5_W_nll"]["ratio_ci95"],
                "pxap": t10[m]["pxap"], "pxap_diff": dp, "pxap_diff_ci95": pp[f"{m}_vs_A2_L5_pxap"]["diff_ci95"],
                "Bx_nll": t10[m]["Bx_nll"], "area_ratio_median": t10[m]["area_ratio_median"],
                "pass_W_nll": bool(wr <= 1.10), "pass_pxap": bool(dp >= -0.02)}
        G[m]["pass"] = G[m]["pass_W_nll"] and G[m]["pass_pxap"]
    R["guard"] = {"rule": "test_p10 point estimates vs A2_L5: W NLL <= 1.10x and PxAP >= A2_L5 - 0.02", "reference": {
        "A2_L5_W_nll": t10["A2_L5"]["W_nll"], "A2_L5_pxap": t10["A2_L5"]["pxap"], "A2_L5_Bx_nll": t10["A2_L5"]["Bx_nll"]}, "maps": G}
    # ---- full-view fits for the real-data maps
    fits = {f"{n}_L5full": {**E.iso_jsonable(iso[(n, "full")]), "p_full": E.P_FULL_A2} for n in NETS}
    fits.update({f"{n}_4b": {**E.iso_jsonable(iso[(n, "4b")]), "p_full": E.P_FULL_A2} for n in ("A2", "DRphys")})
    (EXP / "iso_fits_r2a.json").write_text(json.dumps({"f_pix": E.F_PIX, "fits": fits}))
    E.sidecar(EXP / "iso_fits_r2a.json", "full-view isotonic fits (unperturbed L5full per net; 4b for A2 and DR-phys s0) for the real-data maps",
              "fit on M-SYNTH a2_cal only (4b: identity + 8 fixed Phi_theta draws)", PB)
    R["minutes"] = (time.time() - t0) / 60
    (EXP / "results_msynth.json").write_text(json.dumps(R, indent=1, default=float))
    E.sidecar(EXP / "results_msynth.json", "arm A in-silico results (round-1 protocol): every map on test_p10 / test_p50, paired phantom "
              "bootstrap vs A2_L5 and A1_L5, in-silico guard vs A2_L5, reproduction of Phase C",
              "guard as pre-registered in design A.toml; A2_L5 / A1_L5 reproduce Phase C within 1%", PB)
    print(json.dumps({"reproduction": R["reproduction"], "guard": G}, indent=1, default=float))
    bad = [k for k, x in R["reproduction"].items() if x["rel_diff"] > 0.01]
    if bad:
        raise SystemExit(f"reproduction failed: {bad}")


if __name__ == "__main__":
    main()
