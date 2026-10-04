# purpose:     round-2 Phase C real-data scoring of A2 with the FROZEN Phase-0 protocol (protocol.toml v1): the Phase-0
#              scoring functions (scripts/r2/p0_eval.py score_image / summarise_tcbis / FROC / patient bootstrap / DeLong)
#              are imported unchanged and only the map builder is swapped, so A1_L5 (re-scored from the Phase-0 cell
#              logits, reproduction check), A2_L5, A2_L4, A2MS_L5 and A1MS_L5 (C1a) and the blob floor are scored on
#              identical frames, masks and patients: T-CBIS (CC primary, MLO, all; strata), T-CMMD presence (labelled
#              mass vs calcification preference). T-CDD stays blocked (no images)
# expectation: A1_L5 reproduces the Phase-0 T-CBIS CC numbers (PxAP 0.265, CPM 0.492, Bx NLL 1.014) to within 1e-6
#              (same logits, same code), else the script stops. No pre-registered real-data win for A2: C1b/C2 are
#              in-silico carry-over fixes; the real numbers are reported as A2's Phase-0 baseline for Phases 1-4
#              (prediction recorded in README: A2 within the A1 CI on T-CBIS CC PxAP; the >10 mm stratum is where r9 /
#              multi-scale could move it). Nothing is fitted on real data: every calibrator is an M-SYNTH cal fit
# created:     2026-10-04
"""Reads Phase-0 preds (read only), r2C preds/<set>_real.npz (scripts/r2c/c_infer.py) and iso_full_fits.json
(scripts/r2c/c_msynth_eval.py). Writes results_real.json, per_image_tcbis.csv, per_image_tcmmd.csv (+ sidecars).
Run:  uv run python scripts/r2c/c_real_eval.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
DEV, EPS = P0.DEV, P0.EPS
FITS = json.loads((EXP / "iso_full_fits.json").read_text())
F_PIX = P0.F_PIX
assert abs(FITS["f_pix"] - F_PIX) < 1e-12
SCALES = {"s100": 1.0, "s075": 0.75, "s050": 0.5}
PROB = ["A1_L5", "A2_L5", "A2_L4", "A2MS_L5", "A1MS_L5"]
MAPS = PROB + ["blob"]
lg = P0.lg


def sidecar(path, purpose, expectation):
    Path(str(path) + ".meta.toml").write_text(
        f'purpose     = "{purpose}"\nexpectation = "{expectation}"\ncreated     = 2026-10-04\n'
        f'produced_by = "scripts/r2c/c_real_eval.py"\n')


def load_set(name):
    """Phase-0 parts (geometry, breast mask, lesions, A1 scale-1 logits, blob, ...) + Phase-C cell logits."""
    recs = P0_load_set(name)
    if recs is None:
        return None
    f = EXP / "preds" / f"{name}_real.npz"
    d = np.load(f, allow_pickle=True)
    for j, i in enumerate(d["idx"]):
        r = recs[int(i)]
        assert r["image"] == str(d["image"][j])
        for k in ("A1_s075", "A1_s050", "A2_s100", "A2_s075", "A2_s050", "frame_shape"):
            r[k] = d[k][j]
    return recs


P0_load_set = P0.load_set


def l4(r, net, prev, ms, shape):
    sh = lg(F_PIX * prev) - lg(0.5)
    z1 = r["A_centre"] if net == "A1" else r["A2_s100"]
    p = acore.upsample_cells(torch.sigmoid(torch.from_numpy(np.asarray(z1)).to(DEV).double() + sh), shape)
    if ms:
        for sk, s in SCALES.items():
            if s == 1.0:
                continue
            zs = torch.from_numpy(np.asarray(r[f"{net}_{sk}"])).to(DEV).double()
            shp = (max(1, int(round(shape[0] * s))), max(1, int(round(shape[1] * s))))
            q = acore.upsample_cells(torch.sigmoid(zs + sh), shp)
            q = F.interpolate(q[None, None], size=shape, mode="bilinear", align_corners=False)[0, 0]
            p = torch.maximum(p, q)
    return p.clamp(EPS, 1 - EPS)


def build_maps(r, prev, zs_variants):
    g = json.loads(r["geom"])
    shape = tuple(g["frame_shape"])
    assert list(shape) == list(r["frame_shape"])
    out = {}
    z = torch.from_numpy(r["A_centre"]).to(DEV).double()
    # A1_L5 exactly as Phase 0 (saved round-1 isotonic)
    l4_full = acore.upsample_cells(torch.sigmoid(z + lg(F_PIX * P0.P_FULL) - lg(0.5)), shape).clamp(EPS, 1 - EPS)
    out["A1_L5"] = CA.shift_p(CA.iso_apply(P0.ISO_L4, l4_full), lg(F_PIX * prev) - lg(F_PIX * P0.P_FULL))
    out["A2_L4"] = l4(r, "A2", prev, False, shape)
    for nm, net, ms, key in (("A2_L5", "A2", False, "A2_SS"), ("A2MS_L5", "A2", True, "A2_MS"), ("A1MS_L5", "A1", True, "A1_MS")):
        fit = FITS["fits"][key]
        pf = fit["p_full"]
        out[nm] = CA.shift_p(CA.iso_apply(fit, l4(r, net, pf, ms, shape)), lg(F_PIX * prev) - lg(F_PIX * pf))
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
        for a in ("A2_L5_topN", "A2MS_L5_topN", "A1MS_L5_topN"):
            V["paired_delong"][f"{a}_vs_A1_L5_topN"] = RB.delong_test(y, d[a].to_numpy(), d["A1_L5_topN"].to_numpy())
        out[view] = V
    return out


def main():
    P0.build_maps = build_maps
    P0.PROB_MAPS = PROB
    P0.load_set = load_set
    R = {"protocol": "experiments/mammography-lesion-classification-r2-phase0/protocol.toml (version 1), scored with "
                     "scripts/r2/p0_eval.py functions; only the map builder differs",
         "maps": {"A1_L5": "Phase-0 A1 L5 (saved round-1 isotonic), re-scored",
                  "A2_L5": "A2 centre FCN -> L4 at A2 p_full -> A2 full-view isotonic (cal + r9 cal) -> analytic shift to prevalence",
                  "A2_L4": "A2 zero-fit: sigmoid(z + logit(f_pix*prev) - logit 0.5), bilinear",
                  "A2MS_L5": "A2 at scales {1, 0.75, 0.5}, per-pixel max of shifted L4, A2 multi-scale full-view isotonic, analytic shift",
                  "A1MS_L5": "A1 at scales {1, 0.75, 0.5}, per-pixel max of shifted L4, isotonic refit on round-1 cal, analytic shift",
                  "blob": "Phase-0 non-learned floor"},
         "declared": {"f_pix": F_PIX, "p_full": {k: v["p_full"] for k, v in FITS["fits"].items()}}}
    # ---- T-CBIS (corrected spacing); _run_tcbis is called directly (no cache write into the Phase-0 dir)
    per, H, C, man, les = P0._run_tcbis("tcbis", ())
    S = P0.summarise_tcbis(per, H, C, man, les, maps=MAPS)
    con = {}
    for view in ("CC", "MLO", "all"):
        rp = S[view]["_reps"]
        con[view] = {}
        for a, b in (("A2_L5", "A1_L5"), ("A2MS_L5", "A1_L5"), ("A1MS_L5", "A1_L5"), ("A2MS_L5", "A2_L5"), ("A2_L5", "blob"),
                     ("A2MS_L5", "blob")):
            for m in ("pxap", "cpm") + (("Bx_nll", "W_nll") if b != "blob" else ()):
                con[view][f"{a}_vs_{b}_{m}"] = P0.paired(rp, a, b, m)
        for st in ("radius_gt10", "radius_7.5-10", "radius_le7.5", "margin_spiculated", "margin_other"):
            for a in ("A2_L5", "A2MS_L5", "A1MS_L5"):
                k = (a, f"pxap_{st}")
                if k in rp and ("A1_L5", f"pxap_{st}") in rp:
                    d = rp[k] - rp[("A1_L5", f"pxap_{st}")]
                    con[view][f"{a}_vs_A1_L5_pxap_{st}"] = {"diff_ci95": RB.ci(d), "p_boot": CA.boot_p(d)}
    p0r = json.loads((P0.EXP / "results.json").read_text())["tcbis"]["views"]["CC"]["maps"]["A1_L5"]
    mine = S["CC"]["maps"]["A1_L5"]
    rep = {"pxap": [mine["pxap"], p0r["pxap"]], "cpm": [mine["froc"]["cpm"], p0r["froc"]["cpm"]],
           "Bx_nll": [mine["Bx"]["nll"], p0r["Bx"]["nll"]], "top1_hit": [mine["top1_hit"], p0r["top1_hit"]]}
    rep = {k: {"phase_c": a, "phase0": b, "abs_diff": abs(a - b)} for k, (a, b) in rep.items()}
    R["reproduction_A1_L5_tcbis_cc"] = rep
    print("reproduction", rep, flush=True)
    R["tcbis"] = {"views": S, "paired": con}
    per.to_csv(EXP / "per_image_tcbis.csv", index=False, float_format="%.6g")
    sidecar(EXP / "per_image_tcbis.csv", "T-CBIS per image x map (Phase-0 columns) for the Phase C maps", "scored only; missized images "
            "excluded from the primary pixel metrics in results_real.json")
    # ---- T-CMMD presence (mass vs calcification-only; not presence, Phase-0 post hoc)
    dm, prev = P0.run_presence("tcmmd", PROJECT / "manifests" / "cmmd" / "t_cmmd.csv", "mass_present")
    cols = [f"{m}_{s}" for m in MAPS for s in ("topN", "max")]
    R["tcmmd"] = {"declared_prevalence": prev, "label": "mass breast (1) vs calcification-only breast (0): mass vs calcification "
                  "preference, not presence (Phase-0 post hoc)", "views": presence(dm, cols)}
    dm.to_csv(EXP / "per_image_tcmmd.csv", index=False, float_format="%.6g")
    sidecar(EXP / "per_image_tcmmd.csv", "T-CMMD per image: top-N mean and max of the Phase C maps", "scored only")
    R["tcdd"] = {"status": "not run: CDD-CESM low-energy JPEGs still absent (manifests/cdd_cesm/t_cdd.csv image_present all False, "
                           "2026-10-04); the co-primary presence AUROC stays open"}
    (EXP / "results_real.json").write_text(json.dumps(P0.clean(R), indent=1))
    sidecar(EXP / "results_real.json", "Phase C real-data results under the frozen Phase-0 protocol (A2 maps vs A1 L5 and blob)",
            "A1 L5 reproduces Phase 0 exactly; nothing fitted on real data")
    if max(x["abs_diff"] for x in rep.values()) > 1e-6:
        raise SystemExit(f"A1_L5 does not reproduce Phase 0: {rep}")
    cc = S["CC"]["maps"]
    print(json.dumps({m: {"pxap": cc[m]["pxap"], "ci": cc[m]["pxap_ci95"], "cpm": cc[m]["froc"]["cpm"]} for m in MAPS}, indent=1))


if __name__ == "__main__":
    main()
