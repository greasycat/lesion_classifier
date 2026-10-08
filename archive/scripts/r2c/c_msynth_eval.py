# purpose:     round-2 Phase C in-silico scoring with the round-1 M-SYNTH protocol (r1A calib_eval metric functions):
#              maps A1_L4 / A1_L5 (round-1 net, round-1 cal views), A1MS_L5 (C1a: A1 at scales {1, 0.75, 0.5}, per-pixel
#              max of the analytic-shifted probabilities, isotonic refit on cal), A2_L4 / A2_L5 (C1b + C2 net, calibrators
#              on the A2 cal pool = cal + r9 cal) and A2MS_L5; views test_p10 (guard), test_p50, unseen U1 r9 and U2 ld1.1
#              low dose (p10 / p50 / all), and the A2 train_val slice (C1a inclusion rule). Pixel NLL / Brier on W and
#              Bx, PxAP, median area ratio, top-N AUROC, paired phantom bootstrap (2,000, seed 0)
# expectation: A1_L5 reproduces the saved round-1 numbers (test_p10 W NLL 0.00314, Bx NLL 0.256, PxAP 0.684; U1 cal_p50
#              area ratio 0.452) within 1% (else the script stops); pre-registered (README): C1 predicts U1 median area
#              ratio in [0.7, 1.4] and U1 Bx NLL at least 30% lower than A1 with test r5/r7 Bx NLL no more than 10% worse;
#              the guard requires A2 test_p10 W NLL <= 1.10 x A1 and PxAP >= A1 - 0.02
# created:     2026-10-04
"""Reads experiments/mammography-lesion-classification-r2C/preds/msynth.npz (scripts/r2c/c_infer.py), the M-SYNTH and A2
manifests, r1A results/msynth_results.json (f_pix, saved numbers) and round1_unseen_validation/results.json.
Writes results_msynth.json, per_image_msynth.csv, iso_full_fits.json (full-view isotonic fits for real-data L5 maps),
each with a .meta.toml sidecar.
Run:  uv run python scripts/r2c/c_msynth_eval.py
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "patch_msynth"))
import acore  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CA = _load("calib_eval_A", PROJECT / "scripts" / "patch_msynth" / "calib_eval.py")
MAN = PROJECT / "manifests" / "msynth"
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
DEV = "cuda"
EPS = CA.EPS
NB = CA.NB
SHAPE = acore.SHAPE
RA = json.loads((acore.EXP / "results" / "msynth_results.json").read_text())
RU = json.loads((PROJECT / "experiments" / "round1_unseen_validation" / "results.json").read_text())
F_PIX = float(RA["f_pix"])
SCALES = {"s100": 1.0, "s075": 0.75, "s050": 0.5}
NETS = {"A1": {"cal": {"p10": "cal_p10", "p50": "cal_p50", "full": "cal"}},
        "A2": {"cal": {"p10": "a2_cal_p10", "p50": "a2_cal_p50", "full": "a2_cal"}}}
MAPS = ["A1_L4", "A1_L5", "A1MS_L5", "A2_L4", "A2_L5", "A2MS_L5"]
VIEWS = {"test_p10": ("test_p10", "p10"), "test_p50": ("test_p50", "p50"),
         "U1_p10": ("unseen_r9_p10", "p10"), "U1_p50": ("unseen_r9_p50", "p50"), "U1_all": ("unseen_r9", "p50"),
         "U2_p10": ("unseen_ld11_lowdose_p10", "p10"), "U2_p50": ("unseen_ld11_lowdose_p50", "p50"),
         "U2_all": ("unseen_ld11_lowdose", "p50"), "train_val": ("a2_train_val", "full")}


def lg(p):
    return float(np.log(p) - np.log1p(-p))


def prev_of(net, level):
    if level == "full":
        d = pd.read_csv(MAN / f"{NETS[net]['cal']['full']}.csv")
        return float(d.lesion_present.mean())
    return {"p10": 0.1, "p50": 0.5}[level]


PREV = {(n, lv): prev_of(n, lv) for n in NETS for lv in ("p10", "p50", "full")}


def sidecar(path, purpose, expectation):
    Path(str(path) + ".meta.toml").write_text(
        f'purpose     = "{purpose}"\nexpectation = "{expectation}"\ncreated     = 2026-10-04\n'
        f'produced_by = "scripts/r2c/c_msynth_eval.py"\n')


# ----------------------------------------------------------------------------- maps
class Maps:
    def __init__(self, P, pos):
        self.P, self.pos, self.iso = P, pos, {}

    def l4(self, net, image, level, ms):
        k = self.pos[image]
        sh = lg(F_PIX * PREV[(net, level)]) - lg(0.5)
        z = torch.from_numpy(self.P[f"{net}_s100"][k]).to(DEV).double()
        p = acore.upsample_cells(torch.sigmoid(z + sh), SHAPE)
        if ms:
            for sk, s in SCALES.items():
                if s == 1.0:
                    continue
                zs = torch.from_numpy(self.P[f"{net}_{sk}"][k]).to(DEV).double()
                shp = (int(round(SHAPE[0] * s)), int(round(SHAPE[1] * s)))
                q = acore.upsample_cells(torch.sigmoid(zs + sh), shp)
                q = F.interpolate(q[None, None], size=SHAPE, mode="bilinear", align_corners=False)[0, 0]
                p = torch.maximum(p, q)
        return p.clamp(EPS, 1 - EPS)

    def build(self, image, level, names):
        out = {}
        for nm in names:
            net = nm[:2]
            ms = nm[2:4] == "MS"
            p = self.l4(net, image, level, ms)
            if nm.endswith("_L4"):
                out[nm] = p
            else:
                out[nm] = CA.iso_apply(self.iso[(net, ms, level)], p)
        return out


def cal_pass(mp, meta):
    for net, spec in NETS.items():
        for level, vname in spec["cal"].items():
            df = meta[meta.image.isin(set(pd.read_csv(MAN / f"{vname}.csv").image))]
            hs = {False: 0, True: 0}
            for i, bm, lm, *_ in CA.mask_loader(df):
                im = df.iloc[i].image
                b = torch.from_numpy(bm).to(DEV)
                y = torch.from_numpy(lm).to(DEV)[b]
                for ms in (False, True):
                    hs[ms] = hs[ms] + CA.logit_hist(mp.l4(net, im, level, ms)[b], y)
            for ms in (False, True):
                mp.iso[(net, ms, level)] = CA.iso_from_hist(hs[ms])
                mp.iso[(net, ms, level)]["n_px"] = float(hs[ms][0].sum())
                mp.iso[(net, ms, level)]["n_lesion_px"] = float(hs[ms][1].sum())
            print(f"  cal {net} {level} ({vname}, {len(df)} images) done", flush=True)


# ----------------------------------------------------------------------------- per-image pass
def image_pass(mp, meta, view_imgs):
    need = {}
    for v, (_, level) in VIEWS.items():
        for im in view_imgs[v]:
            need.setdefault(im, set()).add(level)
    df = meta[meta.image.isin(set(need))]
    ph_index = {v: {p: j for j, p in enumerate(sorted(meta[meta.image.isin(view_imgs[v])].phantom_id.unique()))} for v in VIEWS}
    phist = {(v, n): np.zeros((len(ph_index[v]), 3, NB), np.float32) for v in VIEWS for n in MAPS}
    rows = []
    t0 = time.time()
    for nd, (i, bm, lm, *_) in enumerate(CA.mask_loader(df)):
        r = df.iloc[i]
        b = torch.from_numpy(bm).to(DEV)
        yfull = torch.from_numpy(lm).to(DEV)
        sets = {"W": b}
        if lm.any():
            r0, r1, c0, c1 = CA.lesion_box(lm)
            bx = torch.zeros_like(b)
            bx[r0:r1, c0:c1] = True
            sets["Bx"] = bx & b
        for level in sorted(need[r.image]):
            M = mp.build(r.image, level, MAPS)
            for nm, p in M.items():
                rec = {"image": r.image, "level": level, "map": nm, "phantom_id": r.phantom_id,
                       "lesion_present": int(r.lesion_present), "lesion_radius_mm": r.lesion_radius_mm,
                       "lesion_density": r.lesion_density, "dose_pct": r.dose_pct, "breast_density": r.breast_density,
                       "lesion_area_px": int(lm.sum())}
                for sname, msk in sets.items():
                    st, h = CA.pixel_stats(p[msk], yfull[msk], hist=sname == "W")
                    rec.update({f"{sname}_{k}": st[k] for k in ("n", "n_les", "nll", "brier", "psum", "psum_les")})
                    if sname == "W":
                        for v, (_, lv) in VIEWS.items():
                            if lv == level and r.image in view_imgs[v]:
                                phist[(v, nm)][ph_index[v][r.phantom_id]] += h.astype(np.float32)
                pw = p[b]
                rec["topN_mean"] = float(torch.topk(pw, min(CA.TOPN, len(pw))).values.mean())
                rows.append(rec)
        if (nd + 1) % 200 == 0:
            print(f"  images {nd + 1}/{len(df)} {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), phist, ph_index


# ----------------------------------------------------------------------------- summaries
def pxap_boot(H, Wb):
    point = CA.pxap(H.sum(0))
    n = Wb @ H[:, 0, :]
    pos = Wb @ H[:, 2, :]
    o = np.arange(NB)[::-1]
    tp, nn = np.cumsum(pos[:, o], 1), np.cumsum(n[:, o], 1)
    P = tp / np.maximum(nn, 1)
    R = tp / np.maximum(pos.sum(1, keepdims=True), 1)
    dR = np.diff(np.concatenate([np.zeros((len(R), 1)), R], 1), axis=1)
    return point, (dR * P).sum(1)


def view_rows(per, v, view_imgs):
    lv = VIEWS[v][1]
    return per[(per.level == lv) & per.image.isin(view_imgs[v])]


def summarise_view(per, phist, ph_index, v, view_imgs, Wb):
    s = view_rows(per, v, view_imgs)
    phs = ph_index[v]
    out, reps = {"n_images": int(s.image.nunique()), "n_lesion_images": int(s[s["map"] == MAPS[0]].lesion_present.sum()),
                 "n_phantoms": len(phs), "calibrator_level": VIEWS[v][1], "maps": {}}, {}
    for nm in MAPS:
        S = s[s["map"] == nm]
        M = {}
        for sname in ("W", "Bx"):
            T = S.dropna(subset=[f"{sname}_n"]) if f"{sname}_n" in S else S.iloc[:0]
            if not len(T):
                continue
            ag = np.zeros((len(phs), 3))
            for p_, g in T.groupby("phantom_id"):
                ag[phs[p_]] = [g[f"{sname}_n"].sum(), g[f"{sname}_nll"].sum(), g[f"{sname}_brier"].sum()]
            nll_b = (Wb @ ag[:, 1]) / (Wb @ ag[:, 0])
            br_b = (Wb @ ag[:, 2]) / (Wb @ ag[:, 0])
            M[sname] = {"nll": ag[:, 1].sum() / ag[:, 0].sum(), "nll_ci95": CA.ci_from(nll_b),
                        "brier": ag[:, 2].sum() / ag[:, 0].sum(), "brier_ci95": CA.ci_from(br_b),
                        "mean_p_on_lesion_px": float(T[f"{sname}_psum_les"].sum() / max(T[f"{sname}_n_les"].sum(), 1)),
                        "n_images": int(len(T))}
            reps[(nm, f"{sname}_nll")], reps[(nm, f"{sname}_brier")] = nll_b, br_b
        H = phist[(v, nm)].astype(np.float64)
        pt, bt = pxap_boot(H, Wb)
        M["pxap"], M["pxap_ci95"] = pt, CA.ci_from(bt)
        reps[(nm, "pxap")] = bt
        les = S[S.lesion_present == 1]
        if len(les):
            lr = np.log(les.W_psum / les.W_n_les)
            M["area_ratio_median"] = float(np.exp(np.median(lr)))
            M["area_ratio_iqr"] = [float(np.exp(np.percentile(lr, 25))), float(np.exp(np.percentile(lr, 75)))]
        if S.lesion_present.nunique() == 2:
            M["image_auroc_topN"] = float(roc_auc_score(S.lesion_present, S.topN_mean))
        M["reliability_p_lt_0.1"] = {k: CA.low_p_reliability(phist[(v, nm)].astype(np.float64), Wb)[k] for k in ("n_inside", "n_bins_effective")}
        # strata by lesion radius (Bx NLL, area ratio) on lesion images
        if len(les):
            M["by_radius"] = {}
            for rad, g in les.groupby("lesion_radius_mm"):
                lr = np.log(g.W_psum / g.W_n_les)
                M["by_radius"][str(rad)] = {"n_images": int(len(g)), "Bx_nll": float(g.Bx_nll.sum() / g.Bx_n.sum()),
                                            "area_ratio_median": float(np.exp(np.median(lr))),
                                            "mean_p_on_lesion_px": float(g.W_psum_les.sum() / g.W_n_les.sum())}
        out["maps"][nm] = M
    return out, reps


def paired(reps, a, b, metric, relative=True):
    xa, xb = reps[(a, metric)], reps[(b, metric)]
    d = xa - xb
    o = {"a": a, "b": b, "metric": metric, "diff_ci95": CA.ci_from(d), "p_boot": CA.boot_p(d)}
    if relative:
        o["ratio_a_over_b_ci95"] = CA.ci_from(xa / xb)
    return o


def main():
    t0 = time.time()
    d = np.load(EXP / "preds" / "msynth.npz")
    P = {k: d[k] for k in d.files if k != "image"}
    images = d["image"]
    pos = {im: j for j, im in enumerate(images)}
    meta = pd.concat([pd.read_csv(MAN / f) for f in ("cal.csv", "r9_cal.csv", "test.csv", "unseen_r9.csv",
                                                     "unseen_ld11_lowdose.csv", "a2_train_val.csv")], ignore_index=True)
    meta = meta.drop_duplicates("image").reset_index(drop=True)
    assert set(meta.image) == set(images)
    mp = Maps(P, pos)
    cal_pass(mp, meta)
    view_imgs = {v: set(pd.read_csv(MAN / f"{m}.csv").image) for v, (m, _) in VIEWS.items()}
    per, phist, ph_index = image_pass(mp, meta, view_imgs)
    per.to_csv(EXP / "per_image_msynth.csv", index=False, float_format="%.8g")
    sidecar(EXP / "per_image_msynth.csv", "M-SYNTH per image x calibrator level x map: W/Bx pixel counts, NLL/Brier sums, p sums, "
            "top-N mean (Phase C maps)", "views are subsets of these rows (see results_msynth.json VIEWS)")
    R = {"f_pix": F_PIX, "declared_prevalence": {f"{n}_{lv}": PREV[(n, lv)] for n, lv in PREV}, "scales": SCALES,
         "views": {v: {"manifest": m, "calibrator_level": lv} for v, (m, lv) in VIEWS.items()},
         "calibrators": {f"{n}_{'MS' if ms else 'SS'}_{lv}": {"cal_view": NETS[n]["cal"][lv], "n_steps": it["n_steps"],
                                                              "n_px": it["n_px"], "n_lesion_px": it["n_lesion_px"]}
                         for (n, ms, lv), it in mp.iso.items()},
         "n_boot": CA.NBOOT, "results": {}, "paired": {}}
    allreps = {}
    for v in VIEWS:
        Wb = CA.phantom_weights(len(ph_index[v]))
        R["results"][v], allreps[v] = summarise_view(per, phist, ph_index, v, view_imgs, Wb)
        print(v, {n: (round(R["results"][v]["maps"][n]["W"]["nll"], 6), round(R["results"][v]["maps"][n]["pxap"], 3))
                  for n in MAPS}, flush=True)
    for v in VIEWS:
        rp = allreps[v]
        R["paired"][v] = {}
        for a, b in (("A2_L5", "A1_L5"), ("A1MS_L5", "A1_L5"), ("A2MS_L5", "A1_L5"), ("A2MS_L5", "A2_L5"), ("A2_L4", "A1_L4")):
            for m in ("W_nll", "W_brier", "Bx_nll", "pxap"):
                if (a, m) in rp and (b, m) in rp:
                    R["paired"][v][f"{a}_vs_{b}_{m}"] = paired(rp, a, b, m, relative=m != "pxap")

    # ---- reproduction of round-1 saved numbers (A1_L5)
    sv = RA["maps"]["p10"]["L5"]
    mine = R["results"]["test_p10"]["maps"]["A1_L5"]
    u1 = R["results"]["U1_all"]["maps"]["A1_L5"]
    rep = {"test_p10_W_nll": [mine["W"]["nll"], sv["W"]["nll"]], "test_p10_Bx_nll": [mine["Bx"]["nll"], sv["Bx"]["nll"]],
           "test_p10_pxap": [mine["pxap"], sv["W"]["pxap"]],
           "U1_p50_W_nll": [R["results"]["U1_p50"]["maps"]["A1_L5"]["W"]["nll"], 0.01764],
           "U1_all_area_ratio_median": [u1["area_ratio_median"], 0.452], "U1_all_Bx_nll": [u1["Bx"]["nll"], 0.287]}
    rep = {k: {"phase_c": a, "round1_saved": b, "rel_diff": abs(a - b) / abs(b)} for k, (a, b) in rep.items()}
    R["reproduction_A1_L5"] = rep
    print("reproduction", json.dumps(rep, indent=1), flush=True)
    bad = {k: x for k, x in rep.items() if x["rel_diff"] > (0.01 if k.startswith("test") else 0.02)}
    R["reproduction_ok"] = not bad

    # ---- C1a inclusion rule (pre-registered, train_val only)
    tv = R["results"]["train_val"]["maps"]
    rule = {"A2MS_Bx_nll": tv["A2MS_L5"]["Bx"]["nll"], "A2_Bx_nll": tv["A2_L5"]["Bx"]["nll"],
            "A2MS_W_nll": tv["A2MS_L5"]["W"]["nll"], "A2_W_nll": tv["A2_L5"]["W"]["nll"]}
    rule["include_C1a"] = bool(rule["A2MS_Bx_nll"] < rule["A2_Bx_nll"] and rule["A2MS_W_nll"] <= 1.05 * rule["A2_W_nll"])
    rule["rule"] = "C1a enters A2 iff on train_val (full-view calibrator) A2MS_L5 Bx NLL < A2_L5 Bx NLL and A2MS_L5 W NLL <= 1.05 x A2_L5"
    R["c1a_inclusion"] = rule
    a2 = "A2MS_L5" if rule["include_C1a"] else "A2_L5"
    R["A2_primary_map"] = a2

    # ---- in-silico guard vs A1 (test_p10)
    t10 = R["results"]["test_p10"]["maps"]
    guard = {}
    for cand in ("A2_L5", "A2MS_L5"):
        wr = t10[cand]["W"]["nll"] / t10["A1_L5"]["W"]["nll"]
        dp = t10[cand]["pxap"] - t10["A1_L5"]["pxap"]
        guard[cand] = {"W_nll": t10[cand]["W"]["nll"], "A1_W_nll": t10["A1_L5"]["W"]["nll"], "W_nll_ratio": wr,
                       "W_nll_ratio_ci95": R["paired"]["test_p10"][f"{cand}_vs_A1_L5_W_nll"]["ratio_a_over_b_ci95"],
                       "Bx_nll": t10[cand]["Bx"]["nll"], "A1_Bx_nll": t10["A1_L5"]["Bx"]["nll"],
                       "pxap": t10[cand]["pxap"], "A1_pxap": t10["A1_L5"]["pxap"], "pxap_diff": dp,
                       "pxap_diff_ci95": R["paired"]["test_p10"][f"{cand}_vs_A1_L5_pxap"]["diff_ci95"],
                       "pass_W_nll": bool(wr <= 1.10), "pass_pxap": bool(dp >= -0.02)}
        guard[cand]["pass"] = guard[cand]["pass_W_nll"] and guard[cand]["pass_pxap"]
    R["guard"] = {"rule": "point estimates on test_p10: W NLL <= 1.10 x A1_L5 and PxAP >= A1_L5 - 0.02", "maps": guard,
                  "A2_primary_pass": guard[a2]["pass"]}

    # ---- C1 predictions (plan Phase C), for every candidate
    preds = {}
    for cand in ("A1MS_L5", "A2_L5", "A2MS_L5"):
        u = R["results"]["U1_all"]["maps"][cand]
        pu = R["paired"]["U1_all"][f"{cand}_vs_A1_L5_Bx_nll"]
        t50 = R["results"]["test_p50"]["maps"]
        rr = {rad: t50[cand]["by_radius"][rad]["Bx_nll"] / t50["A1_L5"]["by_radius"][rad]["Bx_nll"] for rad in ("5.0", "7.0")}
        bx10 = R["paired"]["test_p10"][f"{cand}_vs_A1_L5_Bx_nll"]
        preds[cand] = {
            "U1_area_ratio_median": u["area_ratio_median"], "A1_U1_area_ratio_median": R["results"]["U1_all"]["maps"]["A1_L5"]["area_ratio_median"],
            "area_ratio_in_0.7_1.4": bool(0.7 <= u["area_ratio_median"] <= 1.4),
            "U1_Bx_nll": u["Bx"]["nll"], "A1_U1_Bx_nll": R["results"]["U1_all"]["maps"]["A1_L5"]["Bx"]["nll"],
            "U1_Bx_nll_ratio_ci95": pu["ratio_a_over_b_ci95"], "U1_Bx_nll_p_boot": pu["p_boot"],
            "U1_Bx_nll_reduction": 1 - u["Bx"]["nll"] / R["results"]["U1_all"]["maps"]["A1_L5"]["Bx"]["nll"],
            "Bx_reduction_ge_30pct": bool(u["Bx"]["nll"] <= 0.7 * R["results"]["U1_all"]["maps"]["A1_L5"]["Bx"]["nll"] and pu["p_boot"] < 0.05),
            "test_p50_Bx_nll_ratio_by_radius": rr, "test_p10_Bx_nll_ratio": bx10,
            "test_r5_r7_not_worse_10pct": bool(all(x <= 1.10 for x in rr.values()))}
        preds[cand]["C1_holds"] = preds[cand]["area_ratio_in_0.7_1.4"] and preds[cand]["Bx_reduction_ge_30pct"] and preds[cand]["test_r5_r7_not_worse_10pct"]
    R["c1_predictions"] = preds

    # ---- full-view isotonic fits for the real-data L5 maps
    fits = {f"{n}_{'MS' if ms else 'SS'}": {"x": mp.iso[(n, ms, "full")]["x"].tolist(), "y": mp.iso[(n, ms, "full")]["y"].tolist(),
                                            "p_full": PREV[(n, "full")], "cal_view": NETS[n]["cal"]["full"]}
            for n in NETS for ms in (False, True)}
    (EXP / "iso_full_fits.json").write_text(json.dumps({"f_pix": F_PIX, "fits": fits}))
    sidecar(EXP / "iso_full_fits.json", "full-view (whole cal pool) isotonic fits of the L4 / multi-scale L4 maps per net, used by "
            "the real-data L5 maps with the analytic shift from p_full to the real prevalence", "fit on M-SYNTH cal only")
    R["minutes"] = (time.time() - t0) / 60
    (EXP / "results_msynth.json").write_text(json.dumps(R, indent=1, default=float))
    sidecar(EXP / "results_msynth.json", "Phase C in-silico results: every map x view (round-1 protocol), paired phantom bootstrap vs "
            "A1, C1a inclusion rule (train_val), in-silico guard (test_p10), C1 predictions, A1 reproduction check",
            "A1 reproduces round 1 within 1-2%; guard and predictions as pre-registered in README")
    print(json.dumps({"guard": R["guard"], "c1a": rule, "c1": preds, "reproduction_ok": R["reproduction_ok"]}, indent=1, default=float))
    if bad:
        raise SystemExit(f"reproduction failed: {bad}")


if __name__ == "__main__":
    main()
