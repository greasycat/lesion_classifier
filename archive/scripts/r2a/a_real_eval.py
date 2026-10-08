# purpose:     round-2 arm A real-data scoring with the FROZEN Phase-0 protocol (protocol.toml v1): the Phase-0 functions
#              (scripts/r2/p0_eval.py _run_tcbis / summarise_tcbis / paired / holm / run_presence; DeLong and patient
#              bootstrap from scripts/gmic_msynth/real_eval.py) are imported unchanged and only the map builder is swapped
#              (as Phase C did). Maps on identical frames, masks and patients: A1_L5 (Phase 0), A2_L5 (Phase C), DRreg_L5,
#              DRphys_L5, DRphys1_L5 (each net's full-view M-SYNTH isotonic + shift to prevalence 1), DRphys_4b, A2_4b
#              (shift-aware isotonic), A2H3_L5 (A2 on the H3 input, site gamma), A2H3pi_L5 (per-image gamma, sensitivity),
#              blob. Pre-registered Holm family on T-CBIS CC: C1 DRphys_L5 vs A2_L5 PxAP, C2 DRphys_L5 vs DRreg_L5 PxAP,
#              C3 A2H3_L5 vs A2_L5 PxAP, C4 DRphys_4b vs DRphys_L5 Bx NLL; secondary: density interaction, strata, MLO /
#              all-view, T-CMMD (DeLong), seed spread, comparisons vs A1
# expectation: A1_L5 reproduces Phase 0 (T-CBIS CC PxAP 0.2652, CPM 0.4918, Bx NLL 1.0138) and A2_L5 reproduces Phase C
#              (PxAP 0.270, CPM 0.480, Bx NLL 0.891) to within 1e-6, else the script stops. Predictions (design A.toml):
#              P1 C1 gain +0.03..+0.08 Holm p < 0.05; P2 C2 DR-phys > DR-reg Holm p < 0.05 and DR-reg within +/-0.02 of A2;
#              P3 C3 >= +15% relative; P4 C4 Bx NLL >= 15% lower, area ratio up but < 0.5. Nothing is fitted on real data
# created:     2026-10-04
"""Reads Phase-0 preds (read only), r2C preds/<set>_real.npz + iso_full_fits.json (read only), r2A preds/<set>_real_r2a.npz
+ iso_fits_r2a.json. Writes results_real.json, per_image_tcbis.csv, per_image_tcmmd.csv (+ sidecars).
Run:  uv run python scripts/r2a/a_real_eval.py
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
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
EXP = Path(os.environ.get("R2A_EXP", PROJECT / "experiments" / "mammography-lesion-classification-r2A"))  # env override = smoke tests only
EXP_C = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
DEV, EPS, lg = P0.DEV, P0.EPS, P0.lg
F_PIX = P0.F_PIX
FC = json.loads((EXP_C / "iso_full_fits.json").read_text())["fits"]
FA = json.loads((EXP / "iso_fits_r2a.json").read_text())
assert abs(FA["f_pix"] - F_PIX) < 1e-12
FA = FA["fits"]
PROB = ["A1_L5", "A2_L5", "DRreg_L5", "DRphys_L5", "DRphys1_L5", "DRphys_4b", "A2_4b", "A2H3_L5", "A2H3pi_L5"]
MAPS = PROB + ["blob"]
PB = "scripts/r2a/a_real_eval.py"
P0_load_set = P0.load_set


def sidecar(path, purpose, expectation):
    Path(str(path) + ".meta.toml").write_text(
        f'purpose     = "{purpose}"\nexpectation = "{expectation}"\ncreated     = 2026-10-04\nproduced_by = "{PB}"\n')


def load_set(name):
    recs = P0_load_set(name)
    if recs is None:
        return None
    c = np.load(EXP_C / "preds" / f"{name}_real.npz", allow_pickle=True)
    a = np.load(EXP / "preds" / f"{name}_real_r2a.npz", allow_pickle=True)
    for d, keys in ((c, ("A2_s100", "frame_shape")), (a, ("drreg_s0", "drphys_s0", "drphys_s1", "A2H3", "A2H3pi"))):
        for j, i in enumerate(d["idx"]):
            r = recs[int(i)]
            assert r["image"] == str(d["image"][j])
            for k in keys:
                r[k] = d[k][j]
    return recs


def l5(fit, z, prev, shape):
    """full-view isotonic at p_full then analytic shift to the declared prevalence (Phase-C real L5 rule)."""
    pf = fit["p_full"]
    zt = torch.from_numpy(np.asarray(z, np.float32)).to(DEV).double()
    l4 = acore.upsample_cells(torch.sigmoid(zt + lg(F_PIX * pf) - lg(0.5)), shape).clamp(EPS, 1 - EPS)
    it = {"x": np.asarray(fit["x"]), "y": np.asarray(fit["y"])}
    return CA.shift_p(CA.iso_apply(it, l4), lg(F_PIX * prev) - lg(F_PIX * pf))


def build_maps(r, prev, zs_variants):
    g = json.loads(r["geom"])
    shape = tuple(g["frame_shape"])
    assert list(shape) == list(r["frame_shape"])
    out = {}
    z = torch.from_numpy(r["A_centre"]).to(DEV).double()
    l4_full = acore.upsample_cells(torch.sigmoid(z + lg(F_PIX * P0.P_FULL) - lg(0.5)), shape).clamp(EPS, 1 - EPS)
    out["A1_L5"] = CA.shift_p(CA.iso_apply(P0.ISO_L4, l4_full), lg(F_PIX * prev) - lg(F_PIX * P0.P_FULL))
    out["A2_L5"] = l5(FC["A2_SS"], r["A2_s100"], prev, shape)
    out["DRreg_L5"] = l5(FA["DRreg_L5full"], r["drreg_s0"], prev, shape)
    out["DRphys_L5"] = l5(FA["DRphys_L5full"], r["drphys_s0"], prev, shape)
    out["DRphys1_L5"] = l5(FA["DRphys1_L5full"], r["drphys_s1"], prev, shape)
    out["DRphys_4b"] = l5(FA["DRphys_4b"], r["drphys_s0"], prev, shape)
    out["A2_4b"] = l5(FA["A2_4b"], r["A2_s100"], prev, shape)
    out["A2H3_L5"] = l5(FC["A2_SS"], r["A2H3"], prev, shape)
    out["A2H3pi_L5"] = l5(FC["A2_SS"], r["A2H3pi"], prev, shape)
    out["blob"] = rc.blob_to_frame(r["blob"].astype(np.float32), shape).double()
    return out, g


def presence(df, cols, views=("CC", "MLO", "all")):
    out = {}
    for view in views:
        d = (df if view == "all" else df[df.view == view]).reset_index(drop=True).copy()
        d["malignant"] = d.label
        y = d.label.to_numpy()
        boots, skipped = RB.patient_boot(d, cols)
        V = {"n_images": int(len(d)), "n_patients": int(d.patient_id.nunique()), "n_pos": int(y.sum()),
             "n_neg": int((1 - y).sum()), "n_boot_skipped": skipped, "scores": {}, "paired_delong": {}}
        for c in cols:
            V["scores"][c] = {"auroc": float(roc_auc_score(y, d[c])), "auroc_ci95": RB.ci(boots[c]["auroc"])}
        for a in ("DRphys_L5", "DRreg_L5", "DRphys1_L5", "A2H3_L5", "DRphys_4b"):
            V["paired_delong"][f"{a}_topN_vs_A2_L5_topN"] = RB.delong_test(y, d[f"{a}_topN"].to_numpy(), d["A2_L5_topN"].to_numpy())
        for a in ("A2_L5", "DRphys_L5", "A2H3_L5"):
            V["paired_delong"][f"{a}_topN_vs_A1_L5_topN"] = RB.delong_test(y, d[f"{a}_topN"].to_numpy(), d["A1_L5_topN"].to_numpy())
        out[view] = V
    return out


def main():
    P0.build_maps = build_maps
    P0.PROB_MAPS = PROB
    P0.load_set = load_set
    R = {"protocol": "experiments/mammography-lesion-classification-r2-phase0/protocol.toml (version 1), scored with "
                     "scripts/r2/p0_eval.py functions; only the map builder differs",
         "maps": {"A1_L5": "Phase-0 A1 L5 (saved round-1 isotonic), re-scored",
                  "A2_L5": "Phase-C A2: full-view isotonic (r2C iso_full_fits A2_SS) + shift to prevalence 1",
                  "DRreg_L5 / DRphys_L5 / DRphys1_L5": "net's own unperturbed a2_cal full-view isotonic (iso_fits_r2a) + shift",
                  "DRphys_4b / A2_4b": "shift-aware isotonic (a2_cal full view, identity + 8 Phi_theta draws) + shift",
                  "A2H3_L5": "A2 on the H3 input (site gamma from the P-pool, h3.json) with A2's L5",
                  "A2H3pi_L5": "A2 on the H3 input with per-image gamma (sensitivity only)", "blob": "Phase-0 non-learned floor"},
         "declared": {"f_pix": F_PIX, "h3": json.loads((EXP / "h3.json").read_text())["sites"]}}
    per, H, C, man, les = P0._run_tcbis("tcbis", ())
    S = P0.summarise_tcbis(per, H, C, man, les, maps=MAPS)
    # ---- reproduction
    p0r = json.loads((P0.EXP / "results.json").read_text())["tcbis"]["views"]["CC"]["maps"]["A1_L5"]
    pcr = json.loads((EXP_C / "results_real.json").read_text())["tcbis"]["views"]["CC"]["maps"]["A2_L5"]
    cc = S["CC"]["maps"]
    rep = {}
    for nm, ref in (("A1_L5", p0r), ("A2_L5", pcr)):
        for k, a_, b_ in (("pxap", cc[nm]["pxap"], ref["pxap"]), ("cpm", cc[nm]["froc"]["cpm"], ref["froc"]["cpm"]),
                          ("Bx_nll", cc[nm]["Bx"]["nll"], ref["Bx"]["nll"]), ("top1_hit", cc[nm]["top1_hit"], ref["top1_hit"])):
            rep[f"{nm}_{k}"] = {"r2a": a_, "reference": b_, "abs_diff": abs(a_ - b_)}
    R["reproduction_tcbis_cc"] = rep
    print("reproduction", rep, flush=True)
    # ---- pre-registered Holm family (CC)
    rp = S["CC"]["_reps"]
    fam = {"C1": P0.paired(rp, "DRphys_L5", "A2_L5", "pxap"), "C2": P0.paired(rp, "DRphys_L5", "DRreg_L5", "pxap"),
           "C3": P0.paired(rp, "A2H3_L5", "A2_L5", "pxap"), "C4": P0.paired(rp, "DRphys_4b", "DRphys_L5", "Bx_nll")}
    adj = P0.holm([fam[k]["p_boot"] for k in ("C1", "C2", "C3", "C4")])
    for k, a_ in zip(("C1", "C2", "C3", "C4"), adj):
        fam[k]["p_holm"] = a_
    px = {m: cc[m]["pxap"] for m in PROB + ["blob"]}
    seed_spread = abs(px["DRphys_L5"] - px["DRphys1_L5"])
    pred = {
        "P1": {"gain": px["DRphys_L5"] - px["A2_L5"], **fam["C1"],
               "holds": bool(fam["C1"]["p_holm"] < 0.05 and fam["C1"]["diff_ci95"][0] > 0),
               "in_expected_range_0.03_0.08": bool(0.03 <= px["DRphys_L5"] - px["A2_L5"] <= 0.08),
               "seed_spread_abs_s0_s1": seed_spread, "robust_vs_seed_spread": bool(px["DRphys_L5"] - px["A2_L5"] > seed_spread),
               "R1_refuted": bool(fam["C1"]["diff_ci95"][0] <= 0)},
        "P2": {"gain": px["DRphys_L5"] - px["DRreg_L5"], **fam["C2"],
               "holds": bool(fam["C2"]["p_holm"] < 0.05 and fam["C2"]["diff_ci95"][0] > 0),
               "DRreg_minus_A2": px["DRreg_L5"] - px["A2_L5"], "DRreg_within_0.02_of_A2": bool(abs(px["DRreg_L5"] - px["A2_L5"]) <= 0.02),
               "R2_refuted": bool(fam["C2"]["diff_ci95"][0] <= 0)},
        "P3": {"rel_gain": px["A2H3_L5"] / px["A2_L5"] - 1, **fam["C3"],
               "holds": bool(fam["C3"]["p_holm"] < 0.05 and px["A2H3_L5"] / px["A2_L5"] - 1 >= 0.15),
               "smaller_than_DRphys_gain": bool(px["A2H3_L5"] - px["A2_L5"] < px["DRphys_L5"] - px["A2_L5"]),
               "R3_refuted": bool(fam["C3"]["diff_ci95"][0] <= 0)},
        "P4": {"Bx_nll_L5": cc["DRphys_L5"]["Bx"]["nll"], "Bx_nll_4b": cc["DRphys_4b"]["Bx"]["nll"],
               "rel_change": cc["DRphys_4b"]["Bx"]["nll"] / cc["DRphys_L5"]["Bx"]["nll"] - 1, **fam["C4"],
               "area_ratio_L5": cc["DRphys_L5"]["W"]["area_ratio_median"], "area_ratio_4b": cc["DRphys_4b"]["W"]["area_ratio_median"],
               "mean_p_on_lesion_px_L5": cc["DRphys_L5"]["Bx"]["mean_p_on_lesion_px"], "mean_p_on_lesion_px_4b": cc["DRphys_4b"]["Bx"]["mean_p_on_lesion_px"],
               "observed_lesion_fraction_Bx": cc["DRphys_4b"]["Bx"]["observed_lesion_fraction"],
               "pxap_L5": px["DRphys_L5"], "pxap_4b": px["DRphys_4b"],
               "holds": bool(fam["C4"]["p_holm"] < 0.05 and fam["C4"]["diff_ci95"][1] < 0
                             and cc["DRphys_4b"]["Bx"]["nll"] <= 0.85 * cc["DRphys_L5"]["Bx"]["nll"]),
               "R4_refuted": bool(fam["C4"]["diff_ci95"][1] >= 0)},
        "C5": {"status": "not run: T-CDD images absent (manifests/cdd_cesm/t_cdd.csv image_present all False)"}}
    # ---- secondary (not in Holm)
    sec = {}
    for view in ("CC", "MLO", "all"):
        rpv = S[view]["_reps"]
        sec[view] = {}
        for a_, b_ in (("DRphys_L5", "A2_L5"), ("DRphys_L5", "DRreg_L5"), ("DRreg_L5", "A2_L5"), ("DRphys1_L5", "A2_L5"),
                       ("A2H3_L5", "A2_L5"), ("A2H3pi_L5", "A2_L5"), ("DRphys_4b", "DRphys_L5"), ("A2_4b", "A2_L5"),
                       ("DRphys_L5", "A1_L5"), ("DRreg_L5", "A1_L5"), ("A2H3_L5", "A1_L5"), ("A2_L5", "A1_L5"),
                       ("DRphys_L5", "blob"), ("DRphys_L5", "DRphys1_L5")):
            for m in ("pxap", "cpm") + (("Bx_nll", "W_nll") if b_ != "blob" else ()):
                sec[view][f"{a_}_vs_{b_}_{m}"] = P0.paired(rpv, a_, b_, m)
        for st in ("radius_gt10", "radius_7.5-10", "radius_le7.5", "margin_spiculated", "margin_other",
                   "density_1", "density_2", "density_3", "density_4"):
            for a_, b_ in (("DRphys_L5", "A2_L5"), ("DRreg_L5", "A2_L5"), ("A2H3_L5", "A2_L5"), ("DRphys_L5", "A1_L5")):
                ka, kb = (a_, f"pxap_{st}"), (b_, f"pxap_{st}")
                if ka in rpv and kb in rpv:
                    dd = rpv[ka] - rpv[kb]
                    sec[view][f"{a_}_vs_{b_}_pxap_{st}"] = {"diff_ci95": RB.ci(dd), "p_boot": CA.boot_p(dd)}
    # density interaction (design secondary): (DRphys - A2) gain in density 3-4 minus density 1-2, pooled strata
    rpc = S["CC"]["_reps"]
    have = all((m, f"pxap_density_{k}") in rpc for m in ("DRphys_L5", "A2_L5") for k in "1234")
    if have:
        g34 = (rpc[("DRphys_L5", "pxap_density_3")] + rpc[("DRphys_L5", "pxap_density_4")]
               - rpc[("A2_L5", "pxap_density_3")] - rpc[("A2_L5", "pxap_density_4")]) / 2
        g12 = (rpc[("DRphys_L5", "pxap_density_1")] + rpc[("DRphys_L5", "pxap_density_2")]
               - rpc[("A2_L5", "pxap_density_1")] - rpc[("A2_L5", "pxap_density_2")]) / 2
        dens = S["CC"]["strata"]["density"]
        pt34 = np.mean([dens[k]["maps"]["DRphys_L5"]["pxap"] - dens[k]["maps"]["A2_L5"]["pxap"] for k in ("3", "4")])
        pt12 = np.mean([dens[k]["maps"]["DRphys_L5"]["pxap"] - dens[k]["maps"]["A2_L5"]["pxap"] for k in ("1", "2")])
        sec["density_interaction_CC"] = {"definition": "mean over density 3,4 of (DRphys_L5 - A2_L5) PxAP minus the same over density 1,2",
                                         "gain_34": float(pt34), "gain_12": float(pt12), "diff": float(pt34 - pt12),
                                         "diff_ci95": RB.ci(g34 - g12), "p_boot": CA.boot_p(g34 - g12)}
    else:
        sec["density_interaction_CC"] = {"status": "density strata keys missing", "keys": sorted({k[1] for k in rpc if "density" in k[1]})}
    # monotone check of 4b (PxAP, CPM unchanged up to isotonic ties)
    sec["monotone_4b_check_CC"] = {"DRphys_pxap_L5": px["DRphys_L5"], "DRphys_pxap_4b": px["DRphys_4b"],
                                   "A2_pxap_L5": px["A2_L5"], "A2_pxap_4b": px["A2_4b"]}
    R["tcbis"] = {"views": S, "holm_family": fam, "predictions": pred, "secondary": sec}
    per.to_csv(EXP / "per_image_tcbis.csv", index=False, float_format="%.6g")
    sidecar(EXP / "per_image_tcbis.csv", "T-CBIS per image x map (Phase-0 columns) for the arm A maps",
            "scored only; missized images excluded from the primary pixel metrics in results_real.json")
    # ---- T-CMMD (mass vs calcification preference)
    dm, prev = P0.run_presence("tcmmd", PROJECT / "manifests" / "cmmd" / "t_cmmd.csv", "mass_present")
    cols = [f"{m}_{s}" for m in MAPS for s in ("topN", "max")]
    R["tcmmd"] = {"declared_prevalence": prev, "label": "mass breast (1) vs calcification-only breast (0): mass vs calcification "
                  "preference, not presence (Phase-0 post hoc)", "views": presence(dm, cols)}
    dm.to_csv(EXP / "per_image_tcmmd.csv", index=False, float_format="%.6g")
    sidecar(EXP / "per_image_tcmmd.csv", "T-CMMD per image: top-N mean and max of the arm A maps", "scored only")
    R["tcdd"] = {"status": "not run: CDD-CESM low-energy JPEGs still absent (manifests/cdd_cesm/t_cdd.csv image_present all False, "
                           "2026-10-04); C5 stays open"}
    (EXP / "results_real.json").write_text(json.dumps(P0.clean(R), indent=1))
    sidecar(EXP / "results_real.json", "arm A real-data results under the frozen Phase-0 protocol: Holm family C1-C4 on T-CBIS CC, "
            "secondary strata / views / T-CMMD, reproduction of Phase 0 (A1) and Phase C (A2)",
            "A1 and A2 reproduce exactly; nothing fitted on real data")
    if max(x["abs_diff"] for x in rep.values()) > 1e-6:
        raise SystemExit(f"reproduction failed: {rep}")
    print(json.dumps(P0.clean({"holm": fam, "pred": pred, "pxap_cc": px}), indent=1))


if __name__ == "__main__":
    main()
