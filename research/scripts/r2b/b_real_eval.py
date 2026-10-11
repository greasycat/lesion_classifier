# purpose:     round-2 arm B real-data scoring with the FROZEN Phase-0 protocol (protocol.toml v1): the Phase-0 functions
#              (scripts/r2/p0_eval.py _run_tcbis / summarise_tcbis / paired / holm / run_presence; DeLong and patient
#              bootstrap from scripts/gmic_msynth/real_eval.py) are imported unchanged and only the map builder is swapped
#              (as Phase C and arm A did). Maps on identical frames, masks and patients: A1_L5 (Phase 0), A2_L5 = B0 decl
#              (Phase C), B0_4a, B0_4c, B1cMS_L5, B1cSite_L5, B1cTent_L5 (A2's full-view isotonic + shift), B3a_L5 / B3a1_L5 /
#              B3a2_L5 (own base-BN full-view isotonic + shift), Bstar_L5 = B* decl (B3a s0 + site BN, B3a's isotonic),
#              Bstar_4a, Bstar_4c, arm A's deliverable DR-phys s0 L5 (cross-arm reference, read only) and the blob floor.
#              Pre-registered Holm family on T-CBIS CC: C1 Bstar_L5 vs A2_L5 PxAP, C3 Bstar_4a vs Bstar_L5 Bx NLL, C4 Bstar_4c
#              vs Bstar_L5 Bx NLL (C2 needs T-CDD: not run). Secondary: decomposition contrasts, density
#              difference-in-differences, strata, MLO / all views, T-CMMD (DeLong)
# expectation: A1_L5 reproduces Phase 0 (T-CBIS CC PxAP 0.2652, CPM 0.4918, Bx NLL 1.0138) and A2_L5 reproduces Phase C
#              (PxAP 0.2704, CPM 0.480, Bx NLL 0.891) to within 1e-5, else the script stops. Predictions P1-P7 / R1-R7 as in
#              design B.toml (copied in the README). Nothing is fitted on real test data: every calibrator comes from M-SYNTH cal
#              or the P-pools (pool.json)
# created:     2026-10-04
"""Reads Phase-0 preds (read only), r2C preds + iso_full_fits.json (read only), r2A preds/<set>_real_r2a.npz + iso_fits_r2a.json
(read only, cross-arm reference), r2B preds/<set>_real_r2b.npz, iso_fits_r2b.json, pool.json.
Writes results_real.json, per_image_tcbis.csv, per_image_tcmmd.csv (+ sidecars).
Run:  uv run python scripts/r2b/b_real_eval.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "r2"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P0 = _load("p0_eval", PROJECT / "scripts" / "r2" / "p0_eval.py")
rc, acore, CA, RB = P0.rc, P0.acore, P0.CA, P0.RB
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2B"
EXP_C = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
EXP_A = PROJECT / "experiments" / "mammography-lesion-classification-r2A"
DEV, EPS, lg = P0.DEV, P0.EPS, P0.lg
F_PIX = P0.F_PIX
FC = json.loads((EXP_C / "iso_full_fits.json").read_text())["fits"]
FB = json.loads((EXP / "iso_fits_r2b.json").read_text())
assert abs(FB["f_pix"] - F_PIX) < 1e-12
FA = json.loads((EXP_A / "iso_fits_r2a.json").read_text())["fits"]
POOL = json.loads((EXP / "pool.json").read_text())
BC = FB["bcts"]
FB = FB["fits"]
PB = "scripts/r2b/b_real_eval.py"
PROB_CBIS = ["A1_L5", "A2_L5", "B0_4a", "B0_4c", "B1cMS_L5", "B1cSite_L5", "B1cTent_L5", "B3a_L5", "B3a1_L5", "B3a2_L5",
             "Bstar_L5", "Bstar_4a", "Bstar_4c", "A_DRphys_L5"]
PROB_CMMD = ["A1_L5", "A2_L5", "B1cMS_L5", "B1cSite_L5", "B1cTent_L5", "B3a_L5", "B3a1_L5", "B3a2_L5", "Bstar_L5"]
SET = {"name": "tcbis"}
P0_load_set = P0.load_set


def sidecar(path, purpose, expectation):
    Path(str(path) + ".meta.toml").write_text(
        f'purpose     = "{purpose}"\nexpectation = "{expectation}"\ncreated     = 2026-10-04\nproduced_by = "{PB}"\n')


def load_set(name):
    recs = P0_load_set(name)
    if recs is None:
        return None
    c = np.load(EXP_C / "preds" / f"{name}_real.npz", allow_pickle=True)
    b = np.load(EXP / "preds" / f"{name}_real_r2b.npz", allow_pickle=True)
    srcs = [(c, ("A2_s100", "frame_shape")), (b, ("B1cMS", "B1cSite", "B1cTent", "B3a", "B3a1", "B3a2", "Bstar"))]
    if name == "tcbis":
        srcs.append((np.load(EXP_A / "preds" / f"{name}_real_r2a.npz", allow_pickle=True), ("drphys_s0",)))
    for d, keys in srcs:
        for j, i in enumerate(d["idx"]):
            r = recs[int(i)]
            assert r["image"] == str(d["image"][j])
            for k in keys:
                r[k] = d[k][j]
    return recs


def l5(fit, z, prev, shape):
    """full-view isotonic at p_full then analytic shift to the declared prevalence (Phase-C real L5 rule = decl)."""
    pf = fit["p_full"]
    zt = torch.from_numpy(np.asarray(z, np.float32)).to(DEV).double()
    l4 = acore.upsample_cells(torch.sigmoid(zt + lg(F_PIX * pf) - lg(0.5)), shape).clamp(EPS, 1 - EPS)
    it = {"x": np.asarray(fit["x"]), "y": np.asarray(fit["y"])}
    return CA.shift_p(CA.iso_apply(it, l4), lg(F_PIX * prev) - lg(F_PIX * pf))


def m4a(model, z, prev, shape):
    """4a: BCTS(a2_cal_p50 cells) then the analytic shift from pi_src to f_pix_site (P-CBIS EM) x the declared prevalence."""
    f = BC["A2" if model == "B0" else "B3a"]
    em = POOL["em"]["cbis"][model]
    d = lg(em["f_pix_site"] * prev) - lg(f["pi_src"])
    zt = torch.from_numpy(np.asarray(z, np.float32)).to(DEV).double()
    return acore.upsample_cells(torch.sigmoid(f["a"] * zt + f["b"] + d), shape).clamp(EPS, 1 - EPS)


def m4c(model, p):
    f = POOL["fit4c"][model]
    return torch.sigmoid(f["a"] * (torch.log(p) - torch.log1p(-p)) + f["b"]).clamp(EPS, 1 - EPS)


def build_maps(r, prev, zs_variants):
    g = json.loads(r["geom"])
    shape = tuple(g["frame_shape"])
    assert list(shape) == list(r["frame_shape"])
    out = {}
    z = torch.from_numpy(r["A_centre"]).to(DEV).double()
    l4_full = acore.upsample_cells(torch.sigmoid(z + lg(F_PIX * P0.P_FULL) - lg(0.5)), shape).clamp(EPS, 1 - EPS)
    out["A1_L5"] = CA.shift_p(CA.iso_apply(P0.ISO_L4, l4_full), lg(F_PIX * prev) - lg(F_PIX * P0.P_FULL))
    out["A2_L5"] = l5(FC["A2_SS"], r["A2_s100"], prev, shape)
    for k in ("B1cMS", "B1cSite", "B1cTent"):
        out[f"{k}_L5"] = l5(FC["A2_SS"], r[k], prev, shape)
    out["B3a_L5"] = l5(FB["B3a_L5full"], r["B3a"], prev, shape)
    out["B3a1_L5"] = l5(FB["B3a1_L5full"], r["B3a1"], prev, shape)
    out["B3a2_L5"] = l5(FB["B3a2_L5full"], r["B3a2"], prev, shape)
    out["Bstar_L5"] = l5(FB["B3a_L5full"], r["Bstar"], prev, shape)
    if SET["name"] == "tcbis":
        out["B0_4a"] = m4a("B0", r["A2_s100"], prev, shape)
        out["B0_4c"] = m4c("B0", out["A2_L5"])
        out["Bstar_4a"] = m4a("Bstar", r["Bstar"], prev, shape)
        out["Bstar_4c"] = m4c("Bstar", out["Bstar_L5"])
        out["A_DRphys_L5"] = l5(FA["DRphys_L5full"], r["drphys_s0"], prev, shape)
    out["blob"] = rc.blob_to_frame(r["blob"].astype(np.float32), shape).double()
    return out, g


def presence(df, cols, views=("CC", "MLO", "all")):
    out = {}
    pairs = [("Bstar_L5", "A2_L5"), ("B3a_L5", "A2_L5"), ("B1cSite_L5", "A2_L5"), ("B1cSite_L5", "B1cMS_L5"),
             ("B1cTent_L5", "B1cSite_L5"), ("Bstar_L5", "B3a_L5"), ("B1cMS_L5", "A2_L5"), ("Bstar_L5", "A1_L5"), ("A2_L5", "A1_L5")]
    for view in views:
        d = (df if view == "all" else df[df.view == view]).reset_index(drop=True).copy()
        d["malignant"] = d.label
        y = d.label.to_numpy()
        boots, skipped = RB.patient_boot(d, cols)
        V = {"n_images": int(len(d)), "n_patients": int(d.patient_id.nunique()), "n_pos": int(y.sum()),
             "n_neg": int((1 - y).sum()), "n_boot_skipped": skipped, "scores": {}, "paired_delong": {}}
        for c in cols:
            V["scores"][c] = {"auroc": float(roc_auc_score(y, d[c])), "auroc_ci95": RB.ci(boots[c]["auroc"])}
        for a_, b_ in pairs:
            V["paired_delong"][f"{a_}_topN_vs_{b_}_topN"] = RB.delong_test(y, d[f"{a_}_topN"].to_numpy(), d[f"{b_}_topN"].to_numpy())
        out[view] = V
    return out


def subset_pxap(H, idx, Wimg, maps, sub):
    """Pooled PxAP point and replicates over a subset of the view's images (positions `sub` in idx)."""
    o = {}
    for nm in maps:
        Hm = np.stack([H[(nm, "W", idx[k])] for k in sub]).astype(np.float64)
        o[nm] = P0.pxap_boot(Hm, Wimg[:, sub])
    return o


def density_did(per, H, man, les):
    """(Bstar_L5 - A2_L5) PxAP on density 3-4 CC images minus that on density 1-2 CC images (pooled within each group),
    on the same patient-bootstrap replicates as summarise_tcbis (seed 0, missized excluded)."""
    sel = man[man.view == "CC"]
    bad = set(les.image[les.image_has_missized_mask == 1])
    keep = sel[~sel.image.isin(bad)]
    idx = keep.index.to_numpy()
    Wp, inv, _ = P0.patient_weights(keep.patient_id.to_numpy())
    Wimg = Wp[:, inv]
    dens = P0.img_strata(les).loc[keep.image, "density"].to_numpy()
    g34 = np.flatnonzero(np.isin(dens, ["3", "4"]))
    g12 = np.flatnonzero(np.isin(dens, ["1", "2"]))
    a = subset_pxap(H, idx, Wimg, ("Bstar_L5", "A2_L5", "B3a_L5"), g34)
    b = subset_pxap(H, idx, Wimg, ("Bstar_L5", "A2_L5", "B3a_L5"), g12)
    out = {"n_images_34": int(len(g34)), "n_images_12": int(len(g12)),
           "definition": "pooled PxAP within density 3-4 and within 1-2 CC images (missized excluded), paired patient bootstrap"}
    for m in ("Bstar_L5", "B3a_L5"):
        d34 = a[m][1] - a["A2_L5"][1]
        d12 = b[m][1] - b["A2_L5"][1]
        out[m] = {"pxap_34": a[m][0], "pxap_12": b[m][0], "A2_pxap_34": a["A2_L5"][0], "A2_pxap_12": b["A2_L5"][0],
                  "gain_34": a[m][0] - a["A2_L5"][0], "gain_12": b[m][0] - b["A2_L5"][0],
                  "did": (a[m][0] - a["A2_L5"][0]) - (b[m][0] - b["A2_L5"][0]),
                  "did_ci95": RB.ci(d34 - d12), "p_boot": CA.boot_p(d34 - d12),
                  "gain_34_ci95": RB.ci(d34), "gain_12_ci95": RB.ci(d12)}
    return out


def gt10_area(per, man, les, maps):
    sel = man[man.view == "CC"]
    bad = set(les.image[les.image_has_missized_mask == 1])
    keep = sel[~sel.image.isin(bad)]
    st = P0.img_strata(les)
    ims = set(keep.image[st.loc[keep.image, "radius"].to_numpy() == "gt10"])
    o = {"n_images": len(ims)}
    for m in maps:
        d = per[(per["map"] == m) & per.image.isin(ims)]
        o[m] = float((d.W_psum / d.W_n_les).median())
    return o


def main():
    P0.build_maps = build_maps
    P0.load_set = load_set
    R = {"protocol": "experiments/mammography-lesion-classification-r2-phase0/protocol.toml (version 1), scored with "
                     "scripts/r2/p0_eval.py functions; only the map builder differs",
         "maps": {"A1_L5": "Phase-0 A1 L5 (saved round-1 isotonic), re-scored",
                  "A2_L5": "B0 decl = Phase-C A2: full-view isotonic (r2C A2_SS) + shift to prevalence",
                  "B0_4a / Bstar_4a": "BCTS on a2_cal_p50 cells, analytic shift from pi_src to the P-CBIS EM f_pix_site x prevalence",
                  "B0_4c / Bstar_4c": "per-site affine a * logit(decl) + b fit on P-CBIS cal4c (pool.json)",
                  "B1cMS_L5 / B1cSite_L5 / B1cTent_L5": "A2 with M-SYNTH whole-image BN / site BN / site BN + Tent affine, A2's isotonic",
                  "B3a_L5 / B3a1_L5 / B3a2_L5": "B3a seed 0 / 1 / 2 with base BN, own full-view isotonic + shift",
                  "Bstar_L5": "B* decl: B3a seed 0 with the site BN statistics, B3a's base-BN isotonic + shift",
                  "A_DRphys_L5": "arm A deliverable (DR-phys s0 L5), read only, cross-arm reference (R7)",
                  "blob": "Phase-0 non-learned floor"},
         "declared": {"f_pix": F_PIX, "em_cbis": POOL["em"]["cbis"], "fit4c": POOL["fit4c"]}}
    # ---------------------------------------------------------------- T-CBIS
    SET["name"] = "tcbis"
    P0.PROB_MAPS = PROB_CBIS
    maps = PROB_CBIS + ["blob"]
    per, H, C, man, les = P0._run_tcbis("tcbis", ())
    S = P0.summarise_tcbis(per, H, C, man, les, maps=maps)
    p0r = json.loads((P0.EXP / "results.json").read_text())["tcbis"]["views"]["CC"]["maps"]["A1_L5"]
    pcr = json.loads((EXP_C / "results_real.json").read_text())["tcbis"]["views"]["CC"]["maps"]["A2_L5"]
    cc = S["CC"]["maps"]
    rep = {}
    for nm, ref in (("A1_L5", p0r), ("A2_L5", pcr)):
        for k, a_, b_ in (("pxap", cc[nm]["pxap"], ref["pxap"]), ("cpm", cc[nm]["froc"]["cpm"], ref["froc"]["cpm"]),
                          ("Bx_nll", cc[nm]["Bx"]["nll"], ref["Bx"]["nll"]), ("top1_hit", cc[nm]["top1_hit"], ref["top1_hit"])):
            rep[f"{nm}_{k}"] = {"r2b": a_, "reference": b_, "abs_diff": abs(a_ - b_)}
    R["reproduction_tcbis_cc"] = rep
    print("reproduction", rep, flush=True)
    rp = S["CC"]["_reps"]
    fam = {"C1": P0.paired(rp, "Bstar_L5", "A2_L5", "pxap"), "C3": P0.paired(rp, "Bstar_4a", "Bstar_L5", "Bx_nll"),
           "C4": P0.paired(rp, "Bstar_4c", "Bstar_L5", "Bx_nll"),
           "C2": {"status": "not run: T-CDD images absent (manifests/cdd_cesm/t_cdd.csv image_present all False); Holm over C1, C3, C4"}}
    adj = P0.holm([fam[k]["p_boot"] for k in ("C1", "C3", "C4")])
    for k, a_ in zip(("C1", "C3", "C4"), adj):
        fam[k]["p_holm"] = a_
    px = {m: cc[m]["pxap"] for m in maps}
    sec = {}
    for view in ("CC", "MLO", "all"):
        rpv = S[view]["_reps"]
        sec[view] = {}
        for a_, b_ in (("Bstar_L5", "A2_L5"), ("B1cSite_L5", "B1cMS_L5"), ("B1cSite_L5", "A2_L5"), ("B1cMS_L5", "A2_L5"),
                       ("B3a_L5", "A2_L5"), ("Bstar_L5", "B3a_L5"), ("B1cTent_L5", "B1cSite_L5"), ("B3a1_L5", "A2_L5"),
                       ("B3a2_L5", "A2_L5"), ("Bstar_L5", "A1_L5"), ("A2_L5", "A1_L5"), ("B3a_L5", "A1_L5"),
                       ("B0_4a", "A2_L5"), ("B0_4c", "A2_L5"), ("Bstar_4a", "Bstar_L5"), ("Bstar_4c", "Bstar_L5"),
                       ("Bstar_L5", "A_DRphys_L5"), ("Bstar_L5", "blob"), ("B3a_L5", "B3a1_L5"), ("B3a_L5", "B3a2_L5")):
            for m in ("pxap", "cpm") + (("Bx_nll", "W_nll") if b_ != "blob" else ()):
                sec[view][f"{a_}_vs_{b_}_{m}"] = P0.paired(rpv, a_, b_, m)
        for st in ("radius_gt10", "radius_7.5-10", "radius_le7.5", "margin_spiculated", "margin_other",
                   "density_1", "density_2", "density_3", "density_4"):
            for a_, b_ in (("Bstar_L5", "A2_L5"), ("B3a_L5", "A2_L5"), ("B1cSite_L5", "A2_L5"), ("Bstar_L5", "blob")):
                ka, kb = (a_, f"pxap_{st}"), (b_, f"pxap_{st}")
                if ka in rpv and kb in rpv:
                    dd = rpv[ka] - rpv[kb]
                    sec[view][f"{a_}_vs_{b_}_pxap_{st}"] = {"diff_ci95": RB.ci(dd), "p_boot": CA.boot_p(dd)}
    did = density_did(per, H, man, les)
    sec["density_did_CC"] = did
    sec["gt10_area_ratio_median_CC"] = gt10_area(per, man, les, ("A2_L5", "Bstar_L5", "Bstar_4c", "B3a_L5"))
    sec["monotone_check_CC"] = {"Bstar_pxap_decl_4a_4c": [px["Bstar_L5"], px["Bstar_4a"], px["Bstar_4c"]],
                                "B0_pxap_decl_4a_4c": [px["A2_L5"], px["B0_4a"], px["B0_4c"]],
                                "Bstar_cpm_decl_4c": [cc["Bstar_L5"]["froc"]["cpm"], cc["Bstar_4c"]["froc"]["cpm"]],
                                "note": "4c is monotone in decl (a > 0): PxAP / CPM equal up to binning; 4a is affine in z while decl is "
                                        "isotonic (ties), so 4a can differ slightly"}
    ccm = lambda m, s, k: cc[m][s][k]  # noqa: E731
    sp = sec["CC"]
    em = POOL["em"]["cbis"]
    pred = {
        "P1": {"pxap_Bstar": px["Bstar_L5"], "pxap_B0": px["A2_L5"], "rel_gain": px["Bstar_L5"] / px["A2_L5"] - 1, **fam["C1"],
               "cpm_Bstar": cc["Bstar_L5"]["froc"]["cpm"], "cpm_B0": cc["A2_L5"]["froc"]["cpm"], "cpm_paired": sp["Bstar_L5_vs_A2_L5_cpm"],
               "holds": bool(px["Bstar_L5"] >= 1.15 * px["A2_L5"] and fam["C1"]["diff_ci95"][0] > 0 and fam["C1"]["p_holm"] < 0.05)},
        "P2": {"site_vs_ms": sp["B1cSite_L5_vs_B1cMS_L5_pxap"], "b3a_vs_b0": sp["B3a_L5_vs_A2_L5_pxap"],
               "pxap_site": px["B1cSite_L5"], "pxap_ms": px["B1cMS_L5"], "pxap_b3a": px["B3a_L5"],
               "holds": bool(sp["B1cSite_L5_vs_B1cMS_L5_pxap"]["diff_ci95"][0] > 0 and sp["B3a_L5_vs_A2_L5_pxap"]["diff_ci95"][0] > 0)},
        "P3": {**did["Bstar_L5"], "holds": bool(did["Bstar_L5"]["did"] > 0 and did["Bstar_L5"]["did_ci95"][0] > 0),
               "direction_only": bool(did["Bstar_L5"]["did"] > 0)},
        "P4": {"status": "not run (T-CDD absent)"},
        "P5": {"Bx_nll_decl": ccm("Bstar_L5", "Bx", "nll"), "Bx_nll_4c": ccm("Bstar_4c", "Bx", "nll"),
               "rel_change": ccm("Bstar_4c", "Bx", "nll") / ccm("Bstar_L5", "Bx", "nll") - 1, **fam["C4"],
               "area_ratio_decl": ccm("Bstar_L5", "W", "area_ratio_median"), "area_ratio_4c": ccm("Bstar_4c", "W", "area_ratio_median"),
               "holds": bool(ccm("Bstar_4c", "Bx", "nll") <= 0.7 * ccm("Bstar_L5", "Bx", "nll") and fam["C4"]["p_holm"] < 0.05
                             and fam["C4"]["diff_ci95"][1] < 0 and 0.5 <= ccm("Bstar_4c", "W", "area_ratio_median") <= 2)},
        "P6": {"Bx_nll_decl": ccm("Bstar_L5", "Bx", "nll"), "Bx_nll_4a": ccm("Bstar_4a", "Bx", "nll"), **fam["C3"],
               "area_ratio_4a": ccm("Bstar_4a", "W", "area_ratio_median"),
               "em_ratio_B0": em["B0"]["em_ratio"], "em_ratio_Bstar": em["Bstar"]["em_ratio"],
               "holds": bool(not (fam["C3"]["diff_ci95"][1] < 0 and fam["C3"]["p_holm"] < 0.05) and em["B0"]["em_ratio"] <= 0.6
                             and em["B0"]["em_ratio"] < em["Bstar"]["em_ratio"] < 0.8)},
        "P7": {"tent_vs_site_pxap": sp["B1cTent_L5_vs_B1cSite_L5_pxap"], "tent_vs_site_Bx_nll": sp["B1cTent_L5_vs_B1cSite_L5_Bx_nll"],
               "Bx_nll_tent": ccm("B1cTent_L5", "Bx", "nll"), "Bx_nll_site": ccm("B1cSite_L5", "Bx", "nll"),
               "mean_p_lesion_tent": ccm("B1cTent_L5", "Bx", "mean_p_on_lesion_px"), "mean_p_lesion_site": ccm("B1cSite_L5", "Bx", "mean_p_on_lesion_px"),
               "holds": bool(sp["B1cTent_L5_vs_B1cSite_L5_pxap"]["diff_ci95"][0] <= 0 <= sp["B1cTent_L5_vs_B1cSite_L5_pxap"]["diff_ci95"][1]
                             and ccm("B1cTent_L5", "Bx", "nll") > ccm("B1cSite_L5", "Bx", "nll"))},
        "R1": bool(fam["C1"]["diff_ci95"][0] <= 0 or px["Bstar_L5"] < 1.15 * px["A2_L5"]),
        "R2": bool(sp["B1cSite_L5_vs_B1cMS_L5_pxap"]["diff_ci95"][0] <= 0),
        "R3": bool(sp["B3a_L5_vs_A2_L5_pxap"]["diff_ci95"][0] <= 0 and did["Bstar_L5"]["did_ci95"][0] <= 0 <= did["Bstar_L5"]["did_ci95"][1]),
        "R5": bool(fam["C3"]["diff_ci95"][1] < 0 and fam["C3"]["p_boot"] < 0.05 and 0.67 <= em["Bstar"]["em_ratio"] <= 1.5),
        "R6": bool(not (0.5 <= ccm("Bstar_4c", "W", "area_ratio_median") <= 2)
                   or ccm("Bstar_4c", "Bx", "nll") > 0.7 * ccm("Bstar_L5", "Bx", "nll")),
        "R7_cross_arm": {"Bstar_vs_armA_DRphys_pxap": sp["Bstar_L5_vs_A_DRphys_L5_pxap"], "pxap_armA": px["A_DRphys_L5"],
                         "triggered": bool(sp["Bstar_L5_vs_A_DRphys_L5_pxap"]["diff_ci95"][0] <= 0)}}
    R["tcbis"] = {"views": S, "holm_family": fam, "predictions": pred, "secondary": sec}
    per.to_csv(EXP / "per_image_tcbis.csv", index=False, float_format="%.6g")
    sidecar(EXP / "per_image_tcbis.csv", "T-CBIS per image x map (Phase-0 columns) for the arm B maps",
            "scored only; missized images excluded from the primary pixel metrics in results_real.json")
    # ---------------------------------------------------------------- T-CMMD
    SET["name"] = "tcmmd"
    P0.PROB_MAPS = PROB_CMMD
    dm, prev = P0.run_presence("tcmmd", PROJECT / "manifests" / "cmmd" / "t_cmmd.csv", "mass_present")
    cols = [f"{m}_{s}" for m in PROB_CMMD + ["blob"] for s in ("topN", "max")]
    R["tcmmd"] = {"declared_prevalence": prev, "site_states": "P-CMMD", "label": "mass breast (1) vs calcification-only breast (0): "
                  "mass vs calcification preference, not presence (Phase-0 post hoc)", "views": presence(dm, cols)}
    dm.to_csv(EXP / "per_image_tcmmd.csv", index=False, float_format="%.6g")
    sidecar(EXP / "per_image_tcmmd.csv", "T-CMMD per image: top-N mean and max of the arm B maps (P-CMMD site states)", "scored only")
    R["tcdd"] = {"status": "not run: CDD-CESM low-energy JPEGs still absent (manifests/cdd_cesm/t_cdd.csv image_present all False, "
                           "2026-10-04); C2 / P4 stay open"}
    (EXP / "results_real.json").write_text(json.dumps(P0.clean(R), indent=1))
    sidecar(EXP / "results_real.json", "arm B real-data results under the frozen Phase-0 protocol: Holm family C1, C3, C4 on T-CBIS CC, "
            "decomposition / density / strata / views / T-CMMD, reproduction of Phase 0 (A1) and Phase C (A2)",
            "A1 and A2 reproduce exactly; nothing fitted on real test data")
    if max(x["abs_diff"] for x in rep.values()) > 1e-5:
        raise SystemExit(f"reproduction failed: {rep}")
    print(json.dumps(P0.clean({"holm": fam, "pred": pred, "pxap_cc": px}), indent=1))


if __name__ == "__main__":
    main()
