# purpose:     round-2 extras real-data scoring with the FROZEN Phase-0 protocol (protocol.toml v1): the Phase-0 functions
#              (scripts/r2/p0_eval.py _run_tcbis / summarise_tcbis / paired / holm / run_presence; DeLong and patient bootstrap
#              from scripts/gmic_msynth/real_eval.py) are imported unchanged and only the map builder is swapped (as Phase C,
#              arm A and arm B did). Maps on identical frames, masks and patients: A1_L5 (Phase 0), A2_L5 (Phase C), F1_L5,
#              F2_L5, F3_L5, RM_L5 (each net's own a2_cal full-view isotonic + shift to prevalence 1), A2_4c, <F*>_4c, RM_4c
#              (per-site affine fit on the labeled P-CBIS cal4c slice, selection.json), arm A's DR-phys s0 L5 (read only,
#              cross-arm) and the blob floor. Pre-registered Holm family on T-CBIS CC (README): C1 F*_L5 vs A2_L5 PxAP,
#              C2 RM_L5 vs A2_L5 PxAP, C3 RM_4c vs RM_L5 Bx NLL (C4 T-CDD blocked); secondary: every F vs A2, strata, MLO /
#              all-view, T-CMMD (DeLong), and the arm A / arm B / r2X side-by-side table read from their results_real.json
# expectation: A1_L5 reproduces Phase 0 (T-CBIS CC PxAP 0.2652, CPM 0.4918, Bx NLL 1.0138) and A2_L5 reproduces Phase C
#              (0.270 / 0.480 / 0.891) to within 1e-6, and A2_4c reproduces arm B's B0_4c, else the script stops.
#              Predictions (README): P1 F* > A2 PxAP (Holm p < 0.05); P2 RM - A2 >= +0.05 PxAP (Holm p < 0.05);
#              P3 RM 4c Bx NLL >= 30% lower than RM L5 and median area ratio in [0.5, 2]. Nothing is fitted on real test data
# created:     2026-10-04
"""Reads Phase-0 preds, r2C preds/<set>_real.npz + iso_full_fits.json, r2A preds/<set>_real_r2a.npz + iso_fits_r2a.json (all read
only), r2X preds/<set>_real_<tag>.npz + iso_fits_r2x.json + selection.json. Writes results_real.json, per_image_tcbis.csv,
per_image_tcmmd.csv (+ sidecars).
Run:  uv run python scripts/r2x/x_real_eval.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "r2"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P0 = _load("p0_eval", PROJECT / "scripts" / "r2" / "p0_eval.py")
rc, acore, CA, RB = P0.rc, P0.acore, P0.CA, P0.RB
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2X"
EXP_C = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
EXP_A = PROJECT / "experiments" / "mammography-lesion-classification-r2A"
EXP_B = PROJECT / "experiments" / "mammography-lesion-classification-r2B"
DEV, EPS, lg = P0.DEV, P0.EPS, P0.lg
F_PIX = P0.F_PIX
FC = json.loads((EXP_C / "iso_full_fits.json").read_text())["fits"]
FA = json.loads((EXP_A / "iso_fits_r2a.json").read_text())["fits"]
FX = json.loads((EXP / "iso_fits_r2x.json").read_text())
assert abs(FX["f_pix"] - F_PIX) < 1e-12
FX = FX["fits"]
SEL = json.loads((EXP / "selection.json").read_text())
FSTAR = SEL.get("f_star") or __import__("os").environ["R2X_SMOKE_FSTAR"]   # env = smoke test only (before F* is declared)
NETS = [t for t in ("F1", "F2", "F3", "RM") if (EXP / "preds" / f"tcbis_real_{t.lower()}.npz").exists()]
C4 = ["A2_4c", f"{FSTAR}_4c"] + (["RM_4c"] if "RM" in NETS else [])
PROB_CBIS = ["A1_L5", "A2_L5"] + [f"{t}_L5" for t in NETS] + C4 + ["A_DRphys_L5"]
PROB_CMMD = ["A1_L5", "A2_L5"] + [f"{t}_L5" for t in NETS] + ["A_DRphys_L5"]
PB = "scripts/r2x/x_real_eval.py"
SET = {"name": "tcbis"}


def sidecar(path, purpose, expectation):
    Path(str(path) + ".meta.toml").write_text(
        f'purpose     = "{purpose}"\nexpectation = "{expectation}"\ncreated     = 2026-10-04\nproduced_by = "{PB}"\n')


P0_load_set = P0.load_set


def load_set(name):
    recs = P0_load_set(name)
    if recs is None:
        return None
    c = np.load(EXP_C / "preds" / f"{name}_real.npz", allow_pickle=True)
    a = np.load(EXP_A / "preds" / f"{name}_real_r2a.npz", allow_pickle=True)
    for d, keys in ((c, ("A2_s100", "frame_shape")), (a, ("drphys_s0",))):
        for j, i in enumerate(d["idx"]):
            r = recs[int(i)]
            assert r["image"] == str(d["image"][j])
            for k in keys:
                r[k] = d[k][j]
    for t in NETS:
        d = np.load(EXP / "preds" / f"{name}_real_{t.lower()}.npz", allow_pickle=True)
        for j, i in enumerate(d["idx"]):
            r = recs[int(i)]
            assert r["image"] == str(d["image"][j]) and list(d["frame_shape"][j]) == list(r["frame_shape"])
            r[t] = d["z"][j]
    return recs


def l5(fit, z, prev, shape):
    """full-view isotonic at p_full then analytic shift to the declared prevalence (Phase-C real L5 rule)."""
    pf = fit["p_full"]
    zt = torch.from_numpy(np.asarray(z, np.float32)).to(DEV).double()
    l4 = acore.upsample_cells(torch.sigmoid(zt + lg(F_PIX * pf) - lg(0.5)), shape).clamp(EPS, 1 - EPS)
    it = {"x": np.asarray(fit["x"]), "y": np.asarray(fit["y"])}
    return CA.shift_p(CA.iso_apply(it, l4), lg(F_PIX * prev) - lg(F_PIX * pf))


def m4c(net, p):
    f = SEL["fit4c"][net]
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
    for t in NETS:
        out[f"{t}_L5"] = l5(FX[f"{t}_L5full"], r[t], prev, shape)
    if SET["name"] == "tcbis":
        out["A2_4c"] = m4c("A2", out["A2_L5"])
        out[f"{FSTAR}_4c"] = m4c(FSTAR, out[f"{FSTAR}_L5"])
        if "RM" in NETS:
            out["RM_4c"] = m4c("RM", out["RM_L5"])
    out["A_DRphys_L5"] = l5(FA["DRphys_L5full"], r["drphys_s0"], prev, shape)
    out["blob"] = rc.blob_to_frame(r["blob"].astype(np.float32), shape).double()
    return out, g


def presence(df, cols, views=("CC", "MLO", "all")):
    from sklearn.metrics import roc_auc_score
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
        for m in PROB_CMMD:
            if m != "A2_L5":
                V["paired_delong"][f"{m}_topN_vs_A2_L5_topN"] = RB.delong_test(y, d[f"{m}_topN"].to_numpy(), d["A2_L5_topN"].to_numpy())
        out[view] = V
    return out


def side_by_side(S_cc, tcmmd_cc):
    """arm A / arm B / r2X CC rows from each arm's results_real.json (identical images, patients and bootstrap weights)."""
    rows = []

    def row(arm, name, m, tm, src):
        rows.append({"arm": arm, "map": name, "pxap": m["pxap"], "pxap_ci95": m["pxap_ci95"], "cpm": m["froc"]["cpm"],
                     "top1_hit": m["top1_hit"], "Bx_nll": m["Bx"]["nll"] if "Bx" in m else None,
                     "area_ratio_median": m["W"]["area_ratio_median"] if "W" in m else None,
                     "tcmmd_cc_auroc_topN": tm, "source": src})
    for arm, exp, names in (("A", EXP_A, ["A2_L5", "DRreg_L5", "DRphys_L5", "DRphys1_L5", "DRphys_4b", "A2_4b", "A2H3_L5"]),
                            ("B", EXP_B, ["B1cSite_L5", "B1cTent_L5", "B3a_L5", "Bstar_L5", "B0_4c", "Bstar_4c"])):
        R = json.loads((exp / "results_real.json").read_text())
        cc = R["tcbis"]["views"]["CC"]["maps"]
        tm = R["tcmmd"]["views"]["CC"]["scores"]
        for n in names:
            row(arm, n, cc[n], tm.get(f"{n}_topN", {}).get("auroc"), f"{exp.name}/results_real.json")
    for n in ["A1_L5", "A2_L5"] + [f"{t}_L5" for t in NETS] + C4:
        row("r2X", n, S_cc[n], tcmmd_cc.get(f"{n}_topN", {}).get("auroc"), "this run")
    return rows


def main():
    P0.build_maps = build_maps
    P0.PROB_MAPS = PROB_CBIS
    P0.load_set = load_set
    R = {"protocol": "experiments/mammography-lesion-classification-r2-phase0/protocol.toml (version 1), scored with "
                     "scripts/r2/p0_eval.py functions; only the map builder differs",
         "maps": {"A1_L5": "Phase-0 A1 L5, re-scored", "A2_L5": "Phase-C A2 (r2C A2_SS isotonic) + shift to prevalence 1",
                  "F1_L5 / F2_L5 / F3_L5 / RM_L5": "net's own a2_cal full-view isotonic (iso_fits_r2x) + shift to prevalence 1",
                  "<net>_4c": "per-site affine a logit(p_L5) + b, fit on the labeled P-CBIS cal4c slice (selection.json); T-CBIS only",
                  "A_DRphys_L5": "arm A DR-phys s0 L5 (read only, cross-arm reference)", "blob": "Phase-0 non-learned floor"},
         "declared": {"f_pix": F_PIX, "f_star": FSTAR, "rm_base": SEL.get("rm_base"), "fit4c": SEL["fit4c"], "hval": SEL["hval"]},
         "real_labels_touched": "CBIS Mass-Train masks (P-CBIS, patients disjoint from Mass-Test): hval for selection, cal4c for 4c, "
                                "bg as RM training targets; F1-F3 trained synthetic-only"}
    per, H, C, man, les = P0._run_tcbis("tcbis", ())
    S = P0.summarise_tcbis(per, H, C, man, les, maps=PROB_CBIS + ["blob"])
    p0r = json.loads((P0.EXP / "results.json").read_text())["tcbis"]["views"]["CC"]["maps"]["A1_L5"]
    pcr = json.loads((EXP_C / "results_real.json").read_text())["tcbis"]["views"]["CC"]["maps"]["A2_L5"]
    pbr = json.loads((EXP_B / "results_real.json").read_text())["tcbis"]["views"]["CC"]["maps"]["B0_4c"]
    cc = S["CC"]["maps"]
    rep = {}
    for nm, ref, ref_name in (("A1_L5", p0r, "A1_L5"), ("A2_L5", pcr, "A2_L5"), ("A2_4c", pbr, "B0_4c")):
        for k, a_, b_ in (("pxap", cc[nm]["pxap"], ref["pxap"]), ("cpm", cc[nm]["froc"]["cpm"], ref["froc"]["cpm"]),
                          ("Bx_nll", cc[nm]["Bx"]["nll"], ref["Bx"]["nll"]), ("top1_hit", cc[nm]["top1_hit"], ref["top1_hit"])):
            rep[f"{nm}_{k}"] = {"r2x": a_, "reference": b_, "reference_map": ref_name, "abs_diff": abs(a_ - b_)}
    R["reproduction_tcbis_cc"] = rep
    print("reproduction", rep, flush=True)
    # ---- pre-registered Holm family (CC)
    rp = S["CC"]["_reps"]
    fs = f"{FSTAR}_L5"
    fam = {"C1": P0.paired(rp, fs, "A2_L5", "pxap")}
    if "RM" in NETS:
        fam["C2"] = P0.paired(rp, "RM_L5", "A2_L5", "pxap")
        fam["C3"] = P0.paired(rp, "RM_4c", "RM_L5", "Bx_nll")
    keys = list(fam)
    for k, a_ in zip(keys, P0.holm([fam[k]["p_boot"] for k in keys])):
        fam[k]["p_holm"] = a_
    fam["C4"] = {"status": "not run: T-CDD images absent (manifests/cdd_cesm/t_cdd.csv image_present all False)"}
    px = {m: cc[m]["pxap"] for m in PROB_CBIS + ["blob"]}
    pred = {"P1": {"f_star": FSTAR, "gain": px[fs] - px["A2_L5"], **fam["C1"],
                   "holds": bool(fam["C1"]["p_holm"] < 0.05 and fam["C1"]["diff_ci95"][0] > 0),
                   "robust_vs_seed_bar_0.074": bool(px[fs] - px["A2_L5"] > 0.074),
                   "R1_backbone_not_bottleneck": bool(fam["C1"]["diff_ci95"][0] <= 0)}}
    if "RM" in NETS:
        g = px["RM_L5"] - px["A2_L5"]
        pred["P2"] = {"rm_base": SEL["rm_base"], "gain": g, **fam["C2"],
                      "holds": bool(fam["C2"]["p_holm"] < 0.05 and fam["C2"]["diff_ci95"][0] > 0 and g >= 0.05),
                      "robust_vs_seed_bar_0.074": bool(g > 0.074), "R2": bool(fam["C2"]["diff_ci95"][0] <= 0 or g < 0.05)}
        b5, b4 = cc["RM_L5"]["Bx"]["nll"], cc["RM_4c"]["Bx"]["nll"]
        ar = cc["RM_4c"]["W"]["area_ratio_median"]
        pred["P3"] = {"Bx_nll_L5": b5, "Bx_nll_4c": b4, "rel_change": b4 / b5 - 1, **fam["C3"],
                      "area_ratio_L5": cc["RM_L5"]["W"]["area_ratio_median"], "area_ratio_4c": ar,
                      "pxap_L5": px["RM_L5"], "pxap_4c": px["RM_4c"],
                      "holds": bool(fam["C3"]["p_holm"] < 0.05 and b4 <= 0.70 * b5 and 0.5 <= ar <= 2),
                      "R3": bool(b4 > 0.70 * b5 or not (0.5 <= ar <= 2))}
    # ---- secondary
    sec = {}
    pairs = [(f"{t}_L5", "A2_L5") for t in NETS] + [(f"{t}_L5", "A1_L5") for t in NETS] + \
            [(f"{t}_L5", "A_DRphys_L5") for t in NETS] + [("A_DRphys_L5", "A2_L5"), ("A2_L5", "A1_L5")]
    if "RM" in NETS and SEL["rm_base"] != "A2":
        pairs.append(("RM_L5", f"{SEL['rm_base']}_L5"))
    for view in ("CC", "MLO", "all"):
        rpv = S[view]["_reps"]
        sec[view] = {}
        for a_, b_ in pairs:
            for m in ("pxap", "cpm", "Bx_nll", "W_nll"):
                sec[view][f"{a_}_vs_{b_}_{m}"] = P0.paired(rpv, a_, b_, m)
        for a_, b_ in [(c, c.replace("_4c", "_L5")) for c in C4] + [("RM_4c", "A2_4c")] * ("RM" in NETS):
            for m in ("pxap", "cpm", "Bx_nll", "W_nll"):
                sec[view][f"{a_}_vs_{b_}_{m}"] = P0.paired(rpv, a_, b_, m)
        for st in ("radius_gt10", "radius_7.5-10", "radius_le7.5", "margin_spiculated", "margin_other",
                   "density_1", "density_2", "density_3", "density_4"):
            for t in NETS:
                ka, kb = (f"{t}_L5", f"pxap_{st}"), ("A2_L5", f"pxap_{st}")
                if ka in rpv and kb in rpv:
                    dd = rpv[ka] - rpv[kb]
                    sec[view][f"{t}_L5_vs_A2_L5_pxap_{st}"] = {"diff_ci95": RB.ci(dd), "p_boot": CA.boot_p(dd)}
    R["tcbis"] = {"views": S, "holm_family": fam, "predictions": pred, "secondary": sec}
    per.to_csv(EXP / "per_image_tcbis.csv", index=False, float_format="%.6g")
    sidecar(EXP / "per_image_tcbis.csv", "T-CBIS per image x map (Phase-0 columns) for the r2X maps",
            "scored only; missized images excluded from the primary pixel metrics in results_real.json")
    # ---- T-CMMD (mass vs calcification preference); 4c is a CBIS-site fit and is not applied here
    SET["name"] = "tcmmd"
    P0.PROB_MAPS = PROB_CMMD
    dm, prev = P0.run_presence("tcmmd", PROJECT / "manifests" / "cmmd" / "t_cmmd.csv", "mass_present")
    cols = [f"{m}_{s}" for m in PROB_CMMD + ["blob"] for s in ("topN", "max")]
    R["tcmmd"] = {"declared_prevalence": prev, "label": "mass breast (1) vs calcification-only breast (0): mass vs calcification "
                  "preference, not presence (Phase-0 post hoc)", "views": presence(dm, cols)}
    dm.to_csv(EXP / "per_image_tcmmd.csv", index=False, float_format="%.6g")
    sidecar(EXP / "per_image_tcmmd.csv", "T-CMMD per image: top-N mean and max of the r2X maps", "scored only")
    R["tcdd"] = {"status": "not run: CDD-CESM low-energy JPEGs still absent (TCIA Faspex server failing, 2026-10-04); C4 stays open"}
    R["side_by_side_tcbis_cc"] = side_by_side(cc, R["tcmmd"]["views"]["CC"]["scores"])
    (EXP / "results_real.json").write_text(json.dumps(P0.clean(R), indent=1))
    sidecar(EXP / "results_real.json", "r2X real-data results under the frozen Phase-0 protocol: Holm family C1-C3 on T-CBIS CC, "
            "secondary per-F / strata / views / T-CMMD, reproduction of Phase 0 (A1), Phase C (A2) and arm B (A2_4c), "
            "arm A / arm B / r2X side-by-side", "A1, A2 and A2_4c reproduce exactly; nothing fitted on real test data")
    if max(x["abs_diff"] for x in rep.values()) > 1e-6:
        raise SystemExit(f"reproduction failed: {rep}")
    print(json.dumps(P0.clean({"holm": fam, "pred": pred, "pxap_cc": px}), indent=1))


if __name__ == "__main__":
    main()
