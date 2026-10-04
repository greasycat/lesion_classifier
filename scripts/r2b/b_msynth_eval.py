# purpose:     round-2 arm B in-silico scoring with the round-1 M-SYNTH protocol (as arm A, scripts/r2a/a_msynth_eval.py):
#              L5 = isotonic on the a2_cal view at the test view's prevalence, for A2 (r2C logits), B3a s0-s2 (own base BN)
#              and A1_L5 (context); test_p10 (guard) and test_p50 (context); W / Bx NLL, Brier, PxAP, median area ratio,
#              top-N AUROC; paired phantom bootstrap (2,000, seed 0) vs A2_L5 and A1_L5. Also fits what the real maps need
#              from M-SYNTH cal only: full-view isotonic per B3a net (L5 / decl rule) and BCTS on a2_cal_p50 breast cells
#              for A2 and B3a s0 (4a, round-1 L4em recipe). --stress scores the site deployment states on test_p10 (stress
#              rows, not gated)
# expectation: A2_L5 reproduces Phase C test_p10 (W NLL 0.003287, PxAP 0.645) and A1_L5 reproduces round 1 (0.003141,
#              0.684) within 1%, else the script stops. Pre-registered guard (design B): B3a s0 test_p10 W NLL <= 1.10 x A2_L5
#              and PxAP >= A2_L5 - 0.02 (point estimates); failure = R4 and B* is not deliverable
# created:     2026-10-04
"""Reads r2C preds/msynth.npz (read only), r2B preds/msynth_r2b.npz (+ stress_r2b.npz). Writes results_msynth.json,
per_image_msynth.csv, iso_fits_r2b.json (+ sidecars).
Run:  uv run python scripts/r2b/b_msynth_eval.py [--stress]
"""

import argparse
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
import aeval as E  # noqa: E402  (arm A in-silico helpers, read only)
from aeval import CA, acore  # noqa: E402

sys.path.insert(0, str(PROJECT / "scripts" / "r2b"))
import bshared as B  # noqa: E402

EXP = B.EXP
PB = "scripts/r2b/b_msynth_eval.py"
NETS = ["A2", "B3a", "B3a1", "B3a2"]
VIEWS = {"test_p10": "p10", "test_p50": "p50"}
A1_CAL = {"p10": "cal_p10", "p50": "cal_p50"}
MAPS = ["A1_L5", "A2_L5", "B3a_L5", "B3a1_L5", "B3a2_L5"]
NEW = ["B3a_L5", "B3a1_L5", "B3a2_L5"]
STRESS = {"Bstar_cbis_L5": ("Bstar_cbis", "B3a"), "Bstar_cmmd_L5": ("Bstar_cmmd", "B3a"),
          "B1cSite_cbis_L5": ("B1cSite_cbis", "A2"), "B1cMS_L5": ("B1cMS", "A2")}


def loaders():
    rc2 = E.load_r2c_logits()
    d = np.load(EXP / "preds" / "msynth_r2b.npz")
    pc = {im: k for k, im in enumerate(rc2["image"])}
    pb = {im: k for k, im in enumerate(d["image"])}
    Z = {"A1": (rc2["A1"], pc), "A2": (rc2["A2"], pc)}
    for n in ("B3a", "B3a1", "B3a2"):
        Z[n] = (d[n], pb)
    return Z


def bcts_cells(view_csv, z_of, nets):
    """BCTS (a, b) on the breast cells of a cal view (cell label = lesion at the cell-centre pixel), pi_src = cell prevalence."""
    view = pd.read_csv(B.MAN / "msynth" / view_csv)
    Zs, Ys = {n: [] for n in nets}, []
    for i, bm, lm, _pos, cell_in, cell_y in CA.mask_loader(view):
        Ys.append(cell_y[cell_in])
        for n in nets:
            Zs[n].append(np.asarray(z_of(n, view.image[i]))[cell_in])
    y = torch.tensor(np.concatenate(Ys).astype(np.float64), device=B.DEV)
    out = {}
    for n in nets:
        z = torch.tensor(np.concatenate(Zs[n]), device=B.DEV)
        th = CA.fit_bcts_torch(z, y)[0].cpu().numpy()
        q = torch.sigmoid(float(th[0]) * z + float(th[1]))
        yb = y > 0.5
        out[n] = {"a": float(th[0]), "b": float(th[1]), "pi_src": float(y.mean()), "n_cells": int(len(y)),
                  "bbse_tpr": float((q[yb] >= 0.5).double().mean()), "bbse_fpr": float((q[~yb] >= 0.5).double().mean()),
                  "view": view_csv}
    return out


def score_view(per_rows, phist, phs, v, lv, meta, build):
    inview = set(pd.read_csv(B.MAN / "msynth" / f"{v}.csv").image)
    for i, bm, lm, *_ in CA.mask_loader(meta):
        r = meta.iloc[i]
        if r.image not in inview:
            continue
        for m, p in build(r.image, lv).items():
            rec, h = E.score(p, bm, lm)
            rec.update(view=v, map=m, image=r.image, phantom_id=r.phantom_id, lesion_present=int(r.lesion_present),
                       lesion_radius_mm=r.lesion_radius_mm, breast_density=r.breast_density)
            per_rows.append(rec)
            phist.setdefault((v, m), np.zeros((len(phs[v]), 3, E.NB), np.float32))
            phist[(v, m)][phs[v][r.phantom_id]] += h.astype(np.float32)


def summarise(per, phist, phs, views, maps, refs, reps, R):
    for v in views:
        Wb = CA.phantom_weights(len(phs[v]))
        s = per[per.view == v]
        R["results"].setdefault(v, {"n_images": int(s.image.nunique()), "n_phantoms": len(phs[v]), "maps": {}})
        for m in maps:
            S = s[s["map"] == m]
            if not len(S):
                continue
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
        R["paired"].setdefault(v, {})
        for m in maps:
            for ref in refs:
                if m == ref or (v, m, "pxap") not in reps:
                    continue
                for met in ("W_nll", "Bx_nll", "pxap"):
                    dlt = reps[(v, m, met)] - reps[(v, ref, met)]
                    o = {"diff_ci95": CA.ci_from(dlt), "p_boot": CA.boot_p(dlt)}
                    if met != "pxap":
                        o["ratio_ci95"] = CA.ci_from(reps[(v, m, met)] / reps[(v, ref, met)])
                    R["paired"][v][f"{m}_vs_{ref}_{met}"] = o


def main_eval():
    t0 = time.time()
    Z = loaders()

    def z_of(net, im):
        arr, p = Z[net]
        return arr[p[im]]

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
    for lv in ("p10", "p50"):
        view = pd.read_csv(E.MAN / f"{A1_CAL[lv]}.csv")
        h = 0
        for i, bm, lm, *_ in CA.mask_loader(view):
            b = torch.from_numpy(bm).to(E.DEV)
            h = h + CA.logit_hist(E.l4_map(z_of("A1", view.image[i]), lv, acore.SHAPE)[b], torch.from_numpy(lm).to(E.DEV)[b])
        iso[("A1", lv)] = E.fit_iso(h)
    bcts = bcts_cells("a2_cal_p50.csv", z_of, ["A2", "B3a"])
    print("  BCTS", bcts, flush=True)

    def build(im, lv):
        out = {"A1_L5": CA.iso_apply(iso[("A1", lv)], E.l4_map(z_of("A1", im), lv, acore.SHAPE))}
        for n in NETS:
            out[f"{n}_L5"] = CA.iso_apply(iso[(n, lv)], E.l4_map(z_of(n, im), lv, acore.SHAPE))
        return out

    vimg = {v: pd.read_csv(E.MAN / f"{v}.csv") for v in VIEWS}
    meta = pd.concat(list(vimg.values())).drop_duplicates("image").reset_index(drop=True)
    phs = {v: {p: j for j, p in enumerate(sorted(vimg[v].phantom_id.unique()))} for v in VIEWS}
    rows, phist = [], {}
    for v, lv in VIEWS.items():
        score_view(rows, phist, phs, v, lv, meta, build)
    per = pd.DataFrame(rows)
    per.to_csv(EXP / "per_image_msynth.csv", index=False, float_format="%.8g")
    B.sidecar(EXP / "per_image_msynth.csv", "arm B M-SYNTH per image x view x map: W/Bx pixel counts, NLL/Brier sums, p sums, top-N mean",
              "test_p10 (guard) and test_p50 (context)", PB)
    R = {"f_pix": E.F_PIX, "p_full_a2_cal": E.P_FULL_A2,
         "maps": {"A1_L5": "round-1 net, isotonic on round-1 cal view (round-1 protocol)",
                  "<net>_L5": "isotonic on the a2_cal view at the test prevalence (A2 protocol); B3a nets with their own base BN"},
         "calibrators": {f"{n}_{lv}": {"n_steps": it["n_steps"], "n_px": it["n_px"], "n_lesion_px": it["n_lesion_px"]} for (n, lv), it in iso.items()},
         "bcts_a2_cal_p50_cells": bcts, "n_boot": CA.NBOOT, "results": {}, "paired": {}}
    reps = {}
    summarise(per, phist, phs, VIEWS, MAPS, ("A2_L5", "A1_L5"), reps, R)
    sc = json.loads((B.EXP_C / "results_msynth.json").read_text())["results"]["test_p10"]["maps"]
    t10 = R["results"]["test_p10"]["maps"]
    rep = {"A2_L5_W_nll": [t10["A2_L5"]["W_nll"], sc["A2_L5"]["W"]["nll"]], "A2_L5_pxap": [t10["A2_L5"]["pxap"], sc["A2_L5"]["pxap"]],
           "A1_L5_W_nll": [t10["A1_L5"]["W_nll"], sc["A1_L5"]["W"]["nll"]], "A1_L5_pxap": [t10["A1_L5"]["pxap"], sc["A1_L5"]["pxap"]]}
    R["reproduction"] = {k: {"r2b": a, "phase_c": b, "rel_diff": abs(a - b) / abs(b)} for k, (a, b) in rep.items()}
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
    R["guard"] = {"rule": "test_p10 point estimates vs A2_L5: W NLL <= 1.10x and PxAP >= A2_L5 - 0.02; declared variant B3a_L5 (seed 0)",
                  "reference": {"A2_L5_W_nll": t10["A2_L5"]["W_nll"], "A2_L5_pxap": t10["A2_L5"]["pxap"]}, "maps": G,
                  "R4_triggered": not G["B3a_L5"]["pass"]}
    fits = {f"{n}_L5full": {**E.iso_jsonable(iso[(n, "full")]), "p_full": E.P_FULL_A2} for n in NETS}
    fits.update({f"{n}_L5p10": {**E.iso_jsonable(iso[(n, "p10")])} for n in NETS})
    B.jdump(EXP / "iso_fits_r2b.json", {"f_pix": E.F_PIX, "fits": fits, "bcts": bcts})
    B.sidecar(EXP / "iso_fits_r2b.json", "M-SYNTH cal fits used by the real maps: full-view isotonic per net (decl rule), p10 isotonic "
              "(stress rows), BCTS on a2_cal_p50 cells for A2 and B3a s0 (4a)", "fit on M-SYNTH a2_cal only, base BN", PB)
    R["minutes"] = (time.time() - t0) / 60
    B.jdump(EXP / "results_msynth.json", R)
    B.sidecar(EXP / "results_msynth.json", "arm B in-silico results (round-1 protocol): A1/A2/B3a s0-s2 on test_p10 / test_p50, paired "
              "phantom bootstrap vs A2_L5 and A1_L5, in-silico guard vs A2_L5, reproduction of Phase C; stress rows (site BN on "
              "M-SYNTH, not gated)", "guard as pre-registered in design B.toml; A2_L5 / A1_L5 reproduce Phase C within 1%", PB)
    print(json.dumps({"reproduction": R["reproduction"], "guard": G}, indent=1, default=float))
    bad = [k for k, x in R["reproduction"].items() if x["rel_diff"] > 0.01]
    if bad:
        raise SystemExit(f"reproduction failed: {bad}")


def stress_eval():
    R = json.loads((EXP / "results_msynth.json").read_text())
    fits = json.loads((EXP / "iso_fits_r2b.json").read_text())["fits"]
    Z = loaders()
    d = np.load(EXP / "preds" / "stress_r2b.npz")
    ps = {im: k for k, im in enumerate(d["image"])}

    def iso_of(n):
        f = fits[f"{n}_L5p10"]
        return {"x": np.asarray(f["x"]), "y": np.asarray(f["y"])}

    def build(im, lv):
        out = {}
        for m, (key, fitnet) in STRESS.items():
            out[m] = CA.iso_apply(iso_of(fitnet), E.l4_map(d[key][ps[im]], lv, acore.SHAPE))
        for n in ("A2", "B3a"):
            out[f"{n}_L5"] = CA.iso_apply(iso_of(n), E.l4_map(Z[n][0][Z[n][1][im]], lv, acore.SHAPE))
        return out

    v = "test_p10"
    vimg = pd.read_csv(E.MAN / f"{v}.csv")
    phs = {v: {p: j for j, p in enumerate(sorted(vimg.phantom_id.unique()))}}
    rows, phist = [], {}
    score_view(rows, phist, phs, v, "p10", vimg, build)
    per = pd.DataFrame(rows)
    S = {"results": {}, "paired": {}}
    reps = {}
    summarise(per, phist, phs, [v], list(STRESS) + ["A2_L5", "B3a_L5"], ("A2_L5", "B3a_L5"), reps, S)
    chk = {m: abs(S["results"][v]["maps"][m]["W_nll"] - R["results"][v]["maps"][m]["W_nll"]) for m in ("A2_L5", "B3a_L5")}
    R["stress"] = {"note": "site deployment states applied to M-SYNTH test_p10 with the base-BN p10 isotonic of the net; reported, not gated",
                   "results": S["results"][v]["maps"], "paired": S["paired"][v], "base_reproduction_abs_diff_W_nll": chk}
    B.jdump(EXP / "results_msynth.json", R)
    print(json.dumps({m: (x["W_nll"], x["pxap"]) for m, x in S["results"][v]["maps"].items()}, indent=1), chk)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stress", action="store_true")
    a = ap.parse_args()
    stress_eval() if a.stress else main_eval()
