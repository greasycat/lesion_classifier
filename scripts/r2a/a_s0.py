# purpose:     round-2 arm A stage S0 (mechanism exposure, inference only on A2): (1) physics stress test of M-SYNTH
#              test_p10 under the identity + K = 8 fixed seeded draws of Phi_theta (aphys.fixed_draws), scored as A2_L5
#              (r2C A2 net, isotonic refit on a2_cal_p10 from the saved r2C logits) with the round-1 metric code: PxAP,
#              W / Bx NLL, median area ratio, PxAP by M-SYNTH breast density, median lesion / background logit shift;
#              (2) per-component stress (each of the 7 components alone, forced on with each draw's parameters);
#              (3) calcification probe on 300 lesion-free test_p10 images: one synthetic speck cluster per image, max-p of
#              A2_L5 inside the cluster disc vs the same disc of the uninserted image, under identity, the unsharp-mask
#              component alone (8 draws' settings) and Phi_theta without its geometric step (8 draws)
# expectation: pre-registered in design A.toml (P0 / R0): the stress chain lowers A2_L5 test_p10 PxAP by >= 25% relative
#              (mean over the 8 draws); the drop is larger in hetero+dense than in fatty+scattered; lesion logits shrink
#              relative to background and the median area ratio falls; the probe's cluster/background max-p ratio rises
#              >= 2x under the unsharp mask. R0 (mechanism not the gap): relative PxAP drop < 10% or no density
#              dependence. The identity condition must reproduce Phase C's A2_L5 test_p10 (W NLL 0.003287, PxAP 0.645)
#              within 1% relative, else the script stops
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2A/s0_results.json, s0_per_image.csv, s0_probe.csv,
a2_iso_p10.json (+ .meta.toml each). Reads r2C (read only): checkpoints/a2/best.pt, preds/msynth.npz.
Run:  uv run python scripts/r2a/a_s0.py [--probe-images 300]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "r2a"))
import aeval as E  # noqa: E402
import aphys  # noqa: E402
from aeval import CA, acore  # noqa: E402

EXP = E.EXP
DENS = ["fatty", "scattered", "hetero", "dense"]
PB = "scripts/r2a/a_s0.py"


def conditions():
    draws = aphys.fixed_draws()
    C = [("id", aphys.identity_theta())]
    C += [(f"full_{k}", t) for k, t in enumerate(draws)]
    C += [(f"{comp}_{k}", aphys.only(t, comp)) for comp in aphys.COMPONENTS for k, t in enumerate(draws)]
    return C, draws


class StressSet(Dataset):
    def __init__(self, df, conds):
        self.df, self.conds = df.reset_index(drop=True), conds
        self.jobs = [(i, c) for c in range(len(conds)) for i in range(len(self.df))]

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, j):
        i, c = self.jobs[j]
        r = self.df.iloc[i]
        raw, bm, lm = acore.load_row(r)
        th = self.conds[c][1]
        x, bg, bm2, lm2 = aphys.apply_whole(raw, bm, lm, th, np.random.default_rng([th["seed"], i]))
        return i, c, x, bg, bm2, lm2


class ProbeSet(Dataset):
    def __init__(self, df, conds):
        self.df, self.conds = df.reset_index(drop=True), conds
        self.jobs = [(i, c) for c in range(len(conds)) for i in range(len(self.df))]

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, j):
        i, c = self.jobs[j]
        r = self.df.iloc[i]
        raw, bm, lm = acore.load_row(r)
        ins = aphys.insert_specks(raw, bm, np.random.default_rng([4242, i]))
        if ins is None:
            return i, c, None, bm, None
        th = self.conds[c][1]
        out = []
        for im in (raw, ins[0]):
            x, bg, _, _ = aphys.apply_whole(im, bm, lm, th, np.random.default_rng([th["seed"], i]))
            out.append((x, bg))
        return i, c, out, bm, (None if ins is None else ins[1])


def infer(net, x, bg):
    return acore.infer_image({"centre": net}, x, bg, None)["centre"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-images", type=int, default=300)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N test images, 2 draws (outputs overwritten by the full run)")
    a = ap.parse_args()
    t0 = time.time()
    torch.backends.cudnn.benchmark = False
    net, _ = acore.build("centre", ckpt=E.EXP_C / "checkpoints" / "a2" / "best.pt")
    net = net.cuda().eval()
    # ---- A2 p10 isotonic from the saved r2C logits (unperturbed a2_cal_p10)
    L = E.load_r2c_logits()
    pos = {im: k for k, im in enumerate(L["image"])}
    cal = pd.read_csv(E.MAN / "a2_cal_p10.csv")
    h = 0
    for i, bm, lm, *_ in CA.mask_loader(cal):
        b = torch.from_numpy(bm).to(E.DEV)
        p = E.l4_map(L["A2"][pos[cal.image[i]]], "p10", acore.SHAPE)
        h = h + CA.logit_hist(p[b], torch.from_numpy(lm).to(E.DEV)[b])
    iso = E.fit_iso(h)
    (EXP / "a2_iso_p10.json").write_text(json.dumps(E.iso_jsonable(iso)))
    E.sidecar(EXP / "a2_iso_p10.json", "A2 L4->L5 isotonic at p10, refit on a2_cal_p10 from the saved r2C A2 logits (unperturbed)",
              "identical rule to Phase C (c_msynth_eval cal_pass); reproduces A2_L5 test_p10", PB)
    print(f"iso p10 fit ({len(cal)} cal images) {time.time() - t0:.0f}s", flush=True)

    # ---- stress test
    test = pd.read_csv(E.MAN / "test_p10.csv")
    test = test.merge(pd.read_csv(E.MAN / "test.csv")[["image"]], on="image")
    conds, draws = conditions()
    if a.limit:
        test = test.groupby("lesion_present", group_keys=False).head(a.limit).reset_index(drop=True)
        conds = [c for c in conds if c[0] == "id" or c[0].endswith(("_0", "_1"))]
    main_c = ["id"] + [c for c, _ in conds if c.startswith("full_")]
    phs = {p: j for j, p in enumerate(sorted(test.phantom_id.unique()))}
    phist = {c: np.zeros((len(phs), 3, E.NB), np.float32) for c in main_c}
    dhist = {c: np.zeros((4, 3, E.NB), np.float64) for c, _ in conds}
    thist = {c: np.zeros((3, E.NB), np.float64) for c, _ in conds}
    rows = []
    cache = EXP / "preds" / "s0_hists.npz"
    if cache.exists() and (EXP / "s0_per_image.csv").exists() and not a.limit:
        hz = np.load(cache)
        for k in hz.files:
            kind, cname = k.split("__", 1)
            {"phist": phist, "dhist": dhist, "thist": thist}[kind][cname] = hz[k]
        rows = pd.read_csv(EXP / "s0_per_image.csv").to_dict("records")
        print("stress pass reused from preds/s0_hists.npz + s0_per_image.csv", flush=True)
    dl = [] if rows else DataLoader(StressSet(test, conds), batch_size=None, num_workers=a.workers, collate_fn=lambda x: x, prefetch_factor=2)
    for n, (i, c, x, bg, bm, lm) in enumerate(dl):
        r = test.iloc[i]
        cname = conds[c][0]
        z = infer(net, x, bg)
        p = E.l5_map(z, "p10", x.shape, iso)
        rec, hh = E.score(p, bm, lm)
        zl = E.logit_up(z, x.shape)
        b = torch.from_numpy(bm).to(E.DEV)
        y = torch.from_numpy(lm).to(E.DEV)
        rec.update(cond=cname, image=r.image, phantom_id=r.phantom_id, breast_density=r.breast_density,
                   lesion_present=int(r.lesion_present), lesion_radius_mm=r.lesion_radius_mm,
                   med_logit_bg=float(zl[b & ~y].median()), med_logit_les=float(zl[y].median()) if lm.any() else np.nan,
                   frame_rows=x.shape[0], frame_cols=x.shape[1])
        rows.append(rec)
        thist[cname] += hh
        dhist[cname][DENS.index(r.breast_density)] += hh
        if cname in phist:
            phist[cname][phs[r.phantom_id]] += hh.astype(np.float32)
        if (n + 1) % 2000 == 0:
            print(f"  stress {n + 1}/{len(conds) * len(test)} {time.time() - t0:.0f}s", flush=True)
    per = pd.DataFrame(rows)
    if not a.limit:
        np.savez_compressed(EXP / "preds" / "s0_hists.npz", **{f"phist__{k}": v for k, v in phist.items()},
                            **{f"dhist__{k}": v for k, v in dhist.items()}, **{f"thist__{k}": v for k, v in thist.items()})
    per.to_csv(EXP / "s0_per_image.csv", index=False, float_format="%.8g")
    E.sidecar(EXP / "s0_per_image.csv", "S0 per image x condition (identity, 8 full Phi draws, 7 components x 8 draws) on test_p10: "
              "W/Bx NLL sums, p sums, top-N, median lesion/background FCN logit", "A2_L5 maps; scored with the round-1 metric code", PB)

    # ---- summaries
    Wb = CA.phantom_weights(len(phs))
    R = {"draws": draws, "conditions": [c for c, _ in conds], "n_images": int(len(test)),
         "n_lesion_images": int(test.lesion_present.sum()), "n_phantoms": len(phs), "calibrator": "A2 p10 isotonic (a2_iso_p10.json)",
         "per_condition": {}}
    for cname, _ in conds:
        s = per[per.cond == cname]
        les = s[s.lesion_present == 1]
        R["per_condition"][cname] = {
            "pxap": CA.pxap(thist[cname]), "W_nll": float(s.W_nll.sum() / s.W_n.sum()), "Bx_nll": float(les.Bx_nll.sum() / les.Bx_n.sum()),
            "area_ratio_median": E.area_ratio_median(s),
            "pxap_by_density": {d: CA.pxap(dhist[cname][k]) for k, d in enumerate(DENS)},
            "med_logit_les": float(les.med_logit_les.median()), "med_logit_bg": float(s.med_logit_bg.median())}
    idc = R["per_condition"]["id"]
    sv = json.loads((E.EXP_C / "results_msynth.json").read_text())["results"]["test_p10"]["maps"]["A2_L5"]
    rep = {"W_nll": [idc["W_nll"], sv["W"]["nll"]], "pxap": [idc["pxap"], sv["pxap"]], "Bx_nll": [idc["Bx_nll"], sv["Bx"]["nll"]]}
    R["reproduction_A2_L5_test_p10"] = {k: {"s0_identity": x, "phase_c": y_, "rel_diff": abs(x - y_) / abs(y_)} for k, (x, y_) in rep.items()}
    # bootstrap of the mean relative PxAP drop over the 8 draws, overall and by density group
    pt_id, b_id = E.pxap_boot(phist["id"].astype(np.float64), Wb)
    b_full = np.stack([E.pxap_boot(phist[c].astype(np.float64), Wb)[1] for c in main_c[1:]])
    pt_full = np.array([R["per_condition"][c]["pxap"] for c in main_c[1:]])
    rel_pt = 1 - pt_full.mean() / pt_id
    rel_b = 1 - b_full.mean(0) / b_id
    # density groups: phantom bootstrap within each group
    dg = {"fatty+scattered": ["fatty", "scattered"], "hetero+dense": ["hetero", "dense"]}
    ph_dens = test.drop_duplicates("phantom_id").set_index("phantom_id").breast_density
    grp = {}
    for gname, members in dg.items():
        sel = np.array([ph_dens[p] in members for p in sorted(phs)])
        Wg = Wb[:, sel]
        pid, bid = E.pxap_boot(phist["id"][sel].astype(np.float64), Wg)
        bf = np.stack([E.pxap_boot(phist[c][sel].astype(np.float64), Wg)[1] for c in main_c[1:]])
        pf = np.array([E.pxap_boot(phist[c][sel].astype(np.float64), Wg)[0] for c in main_c[1:]])
        grp[gname] = {"pxap_id": pid, "pxap_full_mean": float(pf.mean()), "rel_drop": float(1 - pf.mean() / pid),
                      "rel_drop_reps": 1 - bf.mean(0) / bid, "n_lesion_images": int(test[test.breast_density.isin(members)].lesion_present.sum())}
    diff_b = grp["hetero+dense"]["rel_drop_reps"] - grp["fatty+scattered"]["rel_drop_reps"]
    # logit shift (paired per image): lesion - background contrast vs identity
    piv = per.pivot_table(index="image", columns="cond", values=["med_logit_les", "med_logit_bg"])
    contr = (piv["med_logit_les"] - piv["med_logit_bg"]).dropna()
    shrink = {c: float((contr[c] - contr["id"]).median()) for c in main_c[1:]}
    bg_shift = {c: float((piv["med_logit_bg"][c] - piv["med_logit_bg"]["id"]).median()) for c in main_c[1:]}
    les_shift = {c: float((piv["med_logit_les"][c] - piv["med_logit_les"]["id"]).dropna().median()) for c in main_c[1:]}
    ar = {c: R["per_condition"][c]["area_ratio_median"] for c in main_c}
    R["P0"] = {
        "a_rel_pxap_drop_mean8": float(rel_pt), "a_rel_pxap_drop_ci95": CA.ci_from(rel_b), "a_holds_ge_25pct": bool(rel_pt >= 0.25),
        "b_rel_drop_by_group": {g: {k: v for k, v in d.items() if k != "rel_drop_reps"} for g, d in grp.items()},
        "b_dense_minus_fatty_rel_drop_ci95": CA.ci_from(diff_b), "b_p_boot": CA.boot_p(diff_b),
        "b_holds": bool(grp["hetero+dense"]["rel_drop"] > grp["fatty+scattered"]["rel_drop"]),
        "c_median_lesion_minus_bg_logit_shift_by_draw": shrink, "c_median_bg_logit_shift_by_draw": bg_shift,
        "c_median_lesion_logit_shift_by_draw": les_shift,
        "c_mean_contrast_shift": float(np.mean(list(shrink.values()))),
        "c_area_ratio_median_id": ar["id"], "c_area_ratio_median_full_mean8": float(np.mean([ar[c] for c in main_c[1:]])),
        "c_holds": bool(np.mean(list(shrink.values())) < 0 and np.mean([ar[c] for c in main_c[1:]]) < ar["id"]),
        "R0_rel_drop_lt_10pct": bool(rel_pt < 0.10),
        "R0_no_density_dependence": bool(not (grp["hetero+dense"]["rel_drop"] > grp["fatty+scattered"]["rel_drop"]))}
    # per-component means over the 8 draws
    R["per_component"] = {}
    for comp in aphys.COMPONENTS:
        cs = [c for c, _ in conds if c.startswith(comp + "_")]
        pc = [R["per_condition"][c] for c in cs]
        R["per_component"][comp] = {
            "rel_pxap_drop_mean8": float(1 - np.mean([x["pxap"] for x in pc]) / idc["pxap"]),
            "W_nll_ratio_mean8": float(np.mean([x["W_nll"] for x in pc]) / idc["W_nll"]),
            "Bx_nll_ratio_mean8": float(np.mean([x["Bx_nll"] for x in pc]) / idc["Bx_nll"]),
            "area_ratio_median_mean8": float(np.mean([x["area_ratio_median"] for x in pc]))}
    print(json.dumps({"rep": R["reproduction_A2_L5_test_p10"], "P0": R["P0"], "comp": R["per_component"]}, indent=1, default=float), flush=True)
    bad = [k for k, v in R["reproduction_A2_L5_test_p10"].items() if v["rel_diff"] > 0.01]
    if bad and not a.limit:
        (EXP / "s0_results.json").write_text(json.dumps(R, indent=1, default=float))
        raise SystemExit(f"identity does not reproduce Phase C: {bad}")

    # ---- calcification probe
    neg = test[test.lesion_present == 0].sort_values("image").reset_index(drop=True)
    neg = neg.iloc[np.sort(np.random.default_rng(0).choice(len(neg), size=min(a.limit or a.probe_images, len(neg)), replace=False))]
    pconds = [("id", aphys.identity_theta())]
    kk = range(2) if a.limit else range(aphys.K_DRAWS)
    pconds += [(f"usm_{k}", aphys.only(draws[k], "usm")) for k in kk]
    pconds += [(f"phys_nogeom_{k}", aphys.no_geom(draws[k])) for k in kk]
    prow = []
    R_disc = int(round(6.0 / acore.PX_MM))
    dl = DataLoader(ProbeSet(neg, pconds), batch_size=None, num_workers=a.workers, collate_fn=lambda x: x, prefetch_factor=2)
    for n, (i, c, out, bm, centre) in enumerate(dl):
        if centre is None:
            continue
        H, W = bm.shape
        yy, xx = np.ogrid[:H, :W]
        disc = torch.from_numpy(((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2 <= R_disc ** 2) & bm).to(E.DEV)
        mp, m4 = [], []
        for x, bg in out:
            z = infer(net, x, bg)
            mp.append(float(E.l5_map(z, "p10", x.shape, iso)[disc].max()))
            m4.append(float(E.l4_map(z, "p10", x.shape)[disc].max()))
        prow.append({"cond": pconds[c][0], "image": neg.image.iloc[i], "maxp_clean": mp[0], "maxp_cluster": mp[1],
                     "maxp_L4_clean": m4[0], "maxp_L4_cluster": m4[1]})
        if (n + 1) % 1000 == 0:
            print(f"  probe {n + 1}/{len(dl.dataset)} {time.time() - t0:.0f}s", flush=True)
    pr = pd.DataFrame(prow)
    pr.to_csv(EXP / "s0_probe.csv", index=False, float_format="%.8g")
    E.sidecar(EXP / "s0_probe.csv", "S0 calcification probe per image x condition: A2_L5 max-p in the 6 mm disc around the synthetic "
              "speck cluster, with (cluster) and without (clean, same location) the specks", "synthetic labels only; no real data", PB)
    ratio = {}
    for cname, _ in pconds:
        s = pr[pr.cond == cname]
        ratio[cname] = {"median_maxp_cluster": float(s.maxp_cluster.median()), "median_maxp_clean": float(s.maxp_clean.median()),
                        "ratio": float(s.maxp_cluster.median() / s.maxp_clean.median()),
                        "frac_cluster_gt_clean": float((s.maxp_cluster > s.maxp_clean).mean()), "n": int(len(s)),
                        "L4_ratio": float(s.maxp_L4_cluster.median() / s.maxp_L4_clean.median()),
                        "L4_frac_cluster_gt_clean": float((s.maxp_L4_cluster > s.maxp_L4_clean).mean())}
    r_id = ratio["id"]["ratio"]
    usm = [ratio[f"usm_{k}"]["ratio"] for k in kk]
    full = [ratio[f"phys_nogeom_{k}"]["ratio"] for k in kk]
    R["probe"] = {"n_images": int(len(neg)), "disc_radius_mm": 6.0, "per_condition": ratio,
                  "ratio_id": r_id, "ratio_usm_mean8": float(np.mean(usm)), "ratio_phys_nogeom_mean8": float(np.mean(full)),
                  "usm_over_id": float(np.mean(usm) / r_id), "P0_d_holds_ge_2x": bool(np.mean(usm) / r_id >= 2.0),
                  "secondary_L4_usm_over_id": float(np.mean([ratio[f"usm_{k}"]["L4_ratio"] for k in kk]) / ratio["id"]["L4_ratio"]),
                  "note": "primary = A2_L5 (isotonic, step-shaped at low p, so max-p ties are common); L4 = same ranking before "
                          "the isotonic step, reported as a resolution aid only"}
    R["minutes"] = (time.time() - t0) / 60
    (EXP / "s0_results.json").write_text(json.dumps(R, indent=1, default=float))
    E.sidecar(EXP / "s0_results.json", "S0 mechanism exposure on A2: stress test (P0 a-c, R0), per-component deltas, calcification probe (P0 d)",
              "pre-registered in design A.toml; identity reproduces Phase C A2_L5 test_p10", PB)
    print(json.dumps(R["probe"], indent=1, default=float))


if __name__ == "__main__":
    main()
