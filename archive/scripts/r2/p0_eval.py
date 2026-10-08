# purpose:     round-2 Phase 0 scoring of the frozen round-1 baselines (A1 L5 / L4, B1, GMIC zero-shot) and the
#              non-learned blob floor on the real test sets, exactly as protocol.toml fixes it: T-CBIS localization
#              (PxAP + chance, per-image pixel AUROC, top-1 hit), FROC (7.5 mm NMS, 2 mm dilated hit, CPM), approximate
#              lesion-pixel calibration (Bx / W, declared prior), strata (radius, margin, density), sensitivities
#              (rescaled masks, legacy 0.05 mm spacing, zero-shot 'native'), and T-CMMD presence AUROC
# expectation: plan.md Phase 0 predictions (a)-(e); (a) A1 L5 PxAP lower CI above chance, (b) A1 L5 > blob (Holm),
#              (c) Bx NLL >= 0.512 and median area ratio outside [0.5, 2], (d) spiculated > other, (e) needs T-CDD
#              images (not available). Nothing is fitted on real data: every calibrator is a saved round-1 M-SYNTH fit
# created:     2026-10-04
"""Reads experiments/mammography-lesion-classification-r2-phase0/preds/<set>_part*.npz (scripts/r2/p0_infer.py),
lesions_tcbis.csv (scripts/r2/p0_lesions.py), r1A results/msynth_results.json (f_pix, isotonic_full_fit) and r1B
results/msynth_results_main.json (map_fits.full.B1).
Writes results.json, per_image_tcbis.csv, per_lesion_tcbis.csv, froc_candidates_tcbis.csv.gz, per_image_tcmmd.csv,
reliability_tcbis_cc.png (each with a .meta.toml sidecar).
Run:  uv run python scripts/r2/p0_eval.py
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2core as rc  # noqa: E402
from r2core import EXP, PROJECT, PX_MM, acore  # noqa: E402
import bcore  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CA = _load("calib_eval_A", PROJECT / "scripts" / "patch_msynth" / "calib_eval.py")   # round-1 metric code
RB = _load("real_eval_B", PROJECT / "scripts" / "gmic_msynth" / "real_eval.py")     # DeLong / patient bootstrap

DEV = "cuda"
EPS = 1e-7
NB = CA.NB
NBOOT, SEED = 2000, 0
DIL2 = int(round(2 / PX_MM))            # 24 px
BOX8 = CA.DIL                           # 94 px (8 mm), round-1 Bx dilation
NMS_MM, MAXC = 7.5, 50
TOPN = CA.TOPN                          # 10,871 px = 5 mm disc
FPS = (0.125, 0.25, 0.5, 1, 2, 4)
CPM_FPS = (0.25, 0.5, 1, 2, 4)
PROB_MAPS = ["A1_L5", "A1_L4", "B1"]
REF_BNLL_MSYNTH = 0.256                 # A1 L5 Bx NLL on M-SYNTH test_p10 (r1A README / msynth_results.json)

RA = json.loads((acore.EXP / "results" / "msynth_results.json").read_text())
RBj = json.loads((bcore.EXP / "results" / "msynth_results_main.json").read_text())
F_PIX = float(RA["f_pix"])
ISO_L4 = RA["isotonic_full_fit"]["L4"]
B1FIT = RBj["map_fits"]["full"]["B1"]
P_FULL = acore.view_prevalence("full")


def lg(p):
    return float(np.log(p) - np.log1p(-p))


# ----------------------------------------------------------------------------- loading
def load_set(name):
    parts = sorted((EXP / "preds").glob(f"{name}_part*.npz"))
    if not parts:
        return None
    recs = {}
    for p in parts:
        d = np.load(p, allow_pickle=True)
        keys = [k for k in d.files if k not in ("idx", "image")]
        for j, i in enumerate(d["idx"]):
            recs[int(i)] = {"image": str(d["image"][j]), **{k: d[k][j] for k in keys}}
    return recs


# ----------------------------------------------------------------------------- maps
def build_maps(r, prev, zs_variants):
    """All maps of one image on its frame (float64 torch on GPU). prev: declared image prevalence."""
    g = json.loads(r["geom"])
    shape = tuple(g["frame_shape"])
    out = {}
    z = torch.from_numpy(r["A_centre"]).to(DEV).double()
    d_prev = lg(F_PIX * prev) - lg(F_PIX * P_FULL)
    out["A1_L4"] = acore.upsample_cells(torch.sigmoid(z + lg(F_PIX * prev) - lg(0.5)), shape).clamp(EPS, 1 - EPS)
    l4_full = acore.upsample_cells(torch.sigmoid(z + lg(F_PIX * P_FULL) - lg(0.5)), shape).clamp(EPS, 1 - EPS)
    out["A1_L5"] = CA.shift_p(CA.iso_apply(ISO_L4, l4_full), d_prev)
    if r.get("B_sal") is not None:
        gb = json.loads(r["B_geom"])
        gb["rot_shape"] = tuple(gb["rot_shape"])
        L = bcore.map_to_native(torch.from_numpy(r["B_sal"]), gb, native_shape=shape).to(DEV).double()
        out["B1"] = torch.sigmoid(B1FIT["a"] * L + B1FIT["b"] * float(r["B_z"]) + B1FIT["c"] + d_prev).clamp(EPS, 1 - EPS)
    for v in zs_variants:
        if r.get(f"ZS_{v}_sal") is None:
            continue
        sal = r[f"ZS_{v}_sal"]                                    # (5, 2, 46, 30)
        zg = json.loads(r[f"ZS_{v}_geom"])
        for nm, s in ((f"ZS_{v}", sal.max(1).mean(0)), (f"ZS_{v}_mal", sal[:, 1].mean(0))):
            m = rc.zs_to_frame(s[None], g, zg)[0].double()
            cov = torch.isfinite(m)
            fill = m[cov].min() if cov.any() else torch.tensor(0.5, device=DEV, dtype=torch.float64)
            out[nm] = torch.where(cov, m, fill).clamp(EPS, 1 - EPS)
            out[nm + "__cov"] = cov
    out["blob"] = rc.blob_to_frame(r["blob"].astype(np.float32), shape).double()
    return out, g


def map_names(maps):
    return [k for k in maps if not k.endswith("__cov")]


# ----------------------------------------------------------------------------- per-image pieces
def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def bin_hist(v, y, edges_t):
    k = torch.bucketize(v.float().contiguous(), edges_t)
    return torch.stack([torch.bincount(k, minlength=NB).double(), torch.zeros(NB, device=DEV, dtype=torch.float64),
                        torch.bincount(k, weights=y.double(), minlength=NB)]).cpu().numpy()


def hist_auc(h):
    n, pos = h[0], h[2]
    neg = n - pos
    P, N = pos.sum(), neg.sum()
    if P <= 0 or N <= 0:
        return np.nan
    cneg = np.cumsum(neg) - neg
    return float((pos * (cneg + 0.5 * neg)).sum() / (P * N))


def candidates(p, bm_t):
    """Masked x4 average, local maxima, greedy 7.5 mm disc NMS, top MAXC. Returns [(score, row, col)] in frame px."""
    G = rc.GRID4
    H, W = p.shape
    Hp, Wp = -(-H // G) * G, -(-W // G) * G
    q = F.pad(torch.where(bm_t, p, torch.zeros_like(p)).float()[None, None], (0, Wp - W, 0, Hp - H))
    m = F.pad(bm_t.float()[None, None], (0, Wp - W, 0, Hp - H))
    qs = F.avg_pool2d(q, G)
    ms = F.avg_pool2d(m, G)
    qs = torch.where(ms >= 0.5, qs / ms.clamp_min(1e-6), torch.full_like(qs, -float("inf")))
    R = int(np.ceil(NMS_MM / (PX_MM * G)))
    mx = F.max_pool2d(qs, 2 * R + 1, 1, R)
    ok = (qs == mx) & torch.isfinite(qs)
    ii, jj = torch.nonzero(ok[0, 0], as_tuple=True)
    s = qs[0, 0, ii, jj]
    o = torch.argsort(s, descending=True)[:4 * MAXC]
    ii, jj, s = ii[o].cpu().numpy(), jj[o].cpu().numpy(), s[o].cpu().numpy()
    kept = []
    rmin = NMS_MM / (PX_MM * G)
    for a, b, sc in zip(ii, jj, s):
        if all((a - k[1]) ** 2 + (b - k[2]) ** 2 > rmin ** 2 for k in kept):
            kept.append((float(sc), int(a), int(b)))
            if len(kept) == MAXC:
                break
    return [(sc, int(min(a * G + G // 2, H - 1)), int(min(b * G + G // 2, W - 1))) for sc, a, b in kept]


def score_image(r, prev, zs_variants, with_lesions, blob_edges=None):
    maps, g = build_maps(r, prev, zs_variants)
    bm = rc.unpack(r["bm"])
    b = torch.from_numpy(bm).to(DEV)
    rec = {"frame_rows": bm.shape[0], "frame_cols": bm.shape[1], "n_breast": int(bm.sum()), "breast_frac": float(bm.mean())}
    out_maps = {}
    lesions = [rc.unpack(p) for p in r["les"]] if with_lesions else []
    if lesions:
        y_np = np.zeros_like(bm)
        dil = np.zeros_like(bm)
        bx = np.zeros_like(bm)
        les_dil = []
        for L in lesions:
            y_np |= L
            dd = cv2.dilate(L.astype(np.uint8), disk(DIL2)) > 0
            les_dil.append(dd)
            dil |= dd
            if L.any():
                r0, r1, c0, c1 = CA.lesion_box(L)
                bx[r0:r1, c0:c1] = True
        y = torch.from_numpy(y_np & bm).to(DEV)
        bx_t = torch.from_numpy(bx & bm).to(DEV)
        dil_t = torch.from_numpy(dil).to(DEV)
        rec["n_lesion_px"] = int((y_np & bm).sum())
        rec["n_lesion_px_outside_breast"] = int((y_np & ~bm).sum())
        rec["n_bx"] = int((bx & bm).sum())
        rec["lesion_area_frame_px"] = [int(L.sum()) for L in lesions]
    hists, cands = {}, {}
    for nm in map_names(maps):
        p = maps[nm]
        pw = p[b]
        top = torch.topk(pw, min(TOPN, len(pw))).values
        mrec = {"topN_mean": float(top.mean()), "max": float(top[0])}
        if nm + "__cov" in maps:
            mrec["window_cover_breast"] = float(maps[nm + "__cov"][b].double().mean())
        if lesions:
            yw = y[b]
            if nm == "blob":
                h = bin_hist(pw, yw, blob_edges)
            else:
                st, h = CA.pixel_stats(pw.clamp(EPS, 1 - EPS), yw)
                if nm in PROB_MAPS:
                    mrec.update({f"W_{k}": st[k] for k in ("n", "n_les", "nll", "brier", "psum", "psum_les")})
                    stb, hb = CA.pixel_stats(p[bx_t], y[bx_t])
                    mrec.update({f"Bx_{k}": stb[k] for k in ("n", "n_les", "nll", "brier", "psum", "psum_les")})
                    hists[(nm, "Bx")] = hb.astype(np.float32)
            hists[(nm, "W")] = h.astype(np.float32)
            mrec["px_auroc"] = hist_auc(h)
            am = int(torch.argmax(torch.where(b, p, torch.full_like(p, -float("inf")))))
            mrec["top1_hit"] = int(dil_t.reshape(-1)[am].item())
            cl = candidates(p, b)
            cands[nm] = [(sc, rr, cc, next((k for k, dd in enumerate(les_dil) if dd[rr, cc]), -1)) for sc, rr, cc in cl]
        elif nm != "blob" or blob_edges is None:
            pass
        out_maps[nm] = mrec
    return rec, out_maps, hists, cands


# ----------------------------------------------------------------------------- bootstrap helpers
def patient_weights(patients, n=NBOOT, seed=SEED):
    u, inv = np.unique(np.asarray(patients).astype(str), return_inverse=True)
    W = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=n).astype(np.float64)
    return W, inv, len(u)


def pxap_boot(H, Wimg):
    """H: (n_img, 3, NB) per-image hists; Wimg: (B, n_img) image weights -> point PxAP, replicate PxAPs."""
    point = CA.pxap(H.sum(0))
    n = Wimg @ H[:, 0, :]
    pos = Wimg @ H[:, 2, :]
    o = np.arange(NB)[::-1]
    tp, nn = np.cumsum(pos[:, o], 1), np.cumsum(n[:, o], 1)
    P = tp / np.maximum(nn, 1)
    R = tp / np.maximum(pos.sum(1, keepdims=True), 1)
    dR = np.diff(np.concatenate([np.zeros((len(R), 1)), R], 1), axis=1)
    return point, (dR * P).sum(1)


def chance_boot(H, Wimg):
    pt = H[:, 2, :].sum() / H[:, 0, :].sum()
    return float(pt), (Wimg @ H[:, 2, :].sum(1)) / (Wimg @ H[:, 0, :].sum(1))


def ratio_boot(num, den, Wimg):
    return float(num.sum() / den.sum()), (Wimg @ num) / (Wimg @ den)


def froc_curve(c_img, c_score, c_les_key, les_keys_img, n_img, Wimg=None):
    """Weighted FROC. c_*: candidate arrays (image index, score, hit lesion key or -1). les_keys_img: image index of each
    lesion (array position = lesion key). Returns sens at FPS and CPM for the point estimate and (optionally) replicates."""
    nl = len(les_keys_img)
    best = np.full(nl, -np.inf)
    hit = c_les_key >= 0
    np.maximum.at(best, c_les_key[hit], c_score[hit])
    fp_s, fp_i = c_score[~hit], c_img[~hit]
    ev_s = np.concatenate([best, fp_s])
    ev_l = np.concatenate([np.ones(nl, bool), np.zeros(len(fp_s), bool)])
    ev_i = np.concatenate([les_keys_img, fp_i])
    o = np.argsort(-ev_s, kind="stable")
    ev_s, ev_l, ev_i = ev_s[o], ev_l[o], ev_i[o]
    finite = np.isfinite(ev_s)
    # group ends of tied scores: evaluate the curve only at the last event of each tie group
    last = np.r_[ev_s[1:] != ev_s[:-1], True] & finite

    def curves(w_img):
        w = w_img[ev_i]
        sens = np.cumsum(w * ev_l) / max((w_img[les_keys_img]).sum(), 1e-12)
        fp = np.cumsum(w * ~ev_l) / max(w_img[:n_img].sum(), 1e-12)
        s, f = sens[last], fp[last]
        res = []
        for x in FPS:
            j = np.searchsorted(f, x, side="right") - 1
            res.append(s[j] if j >= 0 else 0.0)
        return np.array(res)
    pt = curves(np.ones(n_img))
    out = {"sens": dict(zip(map(str, FPS), pt.tolist())), "cpm": float(pt[[FPS.index(x) for x in CPM_FPS]].mean())}
    if Wimg is not None:
        reps = np.stack([curves(w) for w in Wimg])
        out["cpm_reps"] = reps[:, [FPS.index(x) for x in CPM_FPS]].mean(1)
        out["sens_ci95"] = {str(x): RB.ci(reps[:, k]) for k, x in enumerate(FPS)}
        out["cpm_ci95"] = RB.ci(out["cpm_reps"])
    # threshold reaching 1 FP / image (point estimate), for lesion-level strata
    s_all = ev_s[last]
    fp_pt = np.cumsum(~ev_l)[last] / n_img
    j = np.searchsorted(fp_pt, 1.0, side="right") - 1
    out["thr_1fp"] = float(s_all[j]) if j >= 0 else float("inf")
    out["best_per_lesion"] = best
    return out


# ----------------------------------------------------------------------------- T-CBIS
def blob_quantile_edges(recs, idxs, n_per=20000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for i in idxs:
        r = recs[i]
        g = json.loads(r["geom"])
        bm = rc.unpack(r["bm"])
        v = rc.blob_to_frame(r["blob"].astype(np.float32), tuple(g["frame_shape"])).cpu().numpy()[bm]
        vals.append(rng.choice(v, min(n_per, len(v)), replace=False))
    q = np.quantile(np.concatenate(vals), np.linspace(0, 1, NB + 1)[1:-1])
    return torch.tensor(np.maximum.accumulate(q), device=DEV, dtype=torch.float32)


def run_tcbis(name, zs_variants):
    cache = EXP / "preds" / f"_scored_{name}.pkl"
    if cache.exists():
        import pickle
        return pickle.loads(cache.read_bytes())
    out = _run_tcbis(name, zs_variants)
    if out is not None:
        import pickle
        cache.write_bytes(pickle.dumps(out))
    return out


def _run_tcbis(name, zs_variants):
    recs = load_set(name)
    if recs is None:
        return None
    man = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "mass_test.csv")
    les = pd.read_csv(EXP / "lesions_tcbis.csv")
    assert len(recs) == len(man) and all(recs[i]["image"] == man.image[i] for i in recs)
    edges = blob_quantile_edges(recs, sorted(recs))
    rows, H, C = [], {}, []
    t0 = time.time()
    for i in sorted(recs):
        r = recs[i]
        rec, mp, hists, cands = score_image(r, 1.0, zs_variants, True, edges)
        base = {"idx": i, "image": r["image"], "patient_id": man.patient_id[i], "view": man.view[i],
                "missized": int(les[les.image == r["image"]].image_has_missized_mask.max()), **{k: v for k, v in rec.items() if k != "lesion_area_frame_px"}}
        for nm, m in mp.items():
            rows.append({**base, "map": nm, **m})
        for k, h in hists.items():
            H[(k[0], k[1], i)] = h
        for nm, cl in cands.items():
            for rank, (sc, rr, cc, lk) in enumerate(cl):
                C.append({"idx": i, "map": nm, "rank": rank, "score": sc, "row": rr, "col": cc, "lesion_idx": lk})
        if (i + 1) % 50 == 0:
            print(f"  {name} {i + 1}/{len(recs)} {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), H, pd.DataFrame(C), man, les


def img_strata(les):
    g = les.groupby("image")
    return pd.DataFrame({
        "radius": g.radius_stratum.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "mixed"),
        "margin": g.margin_class.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "mixed"),
        "density": g.breast_density.first().astype(str)})


def summarise_tcbis(per, H, C, man, les, views=("CC", "MLO", "all"), include_missized=False, maps=None, strata=True,
                    contrasts=True):
    maps = maps or sorted(per["map"].unique())
    S = {}
    st_img = img_strata(les)
    for view in views:
        sel = man if view == "all" else man[man.view == view]
        bad = set(les.image[les.image_has_missized_mask == 1])
        keep = sel[~sel.image.isin(bad)] if not include_missized else sel
        idx = keep.index.to_numpy()
        Wp, inv, npat = patient_weights(keep.patient_id.to_numpy())
        Wimg = Wp[:, inv]
        V = {"n_images": int(len(idx)), "n_patients": int(npat),
             "n_images_excluded_missized": int(len(sel) - len(keep)) if not include_missized else 0, "maps": {}}
        les_v = les[les.image.isin(keep.image)].copy()
        pos_of = {im: k for k, im in enumerate(keep.image)}
        les_v["img_pos"] = les_v.image.map(pos_of)
        les_v = les_v.reset_index(drop=True)
        key_of = {(im, li): k for k, (im, li) in enumerate(zip(les_v.image, les_v.lesion_idx))}
        V["n_lesions"] = int(len(les_v))
        reps = {}
        for nm in maps:
            Hm = np.stack([H[(nm, "W", i)] for i in idx]).astype(np.float64)
            pt, bt = pxap_boot(Hm, Wimg)
            ch, chb = chance_boot(Hm, Wimg)
            pm = per[(per["map"] == nm) & per.idx.isin(idx)].set_index("idx").loc[idx]
            M = {"pxap": pt, "pxap_ci95": RB.ci(bt), "chance_lesion_px_fraction": ch, "chance_ci95": RB.ci(chb),
                 "pxap_over_chance": pt / ch,
                 "pxap_minus_chance_ci95": RB.ci(bt - chb),
                 "mean_px_auroc": float(pm.px_auroc.mean()),
                 "mean_px_auroc_ci95": RB.ci((Wimg @ pm.px_auroc.to_numpy()) / Wimg.sum(1)),
                 "top1_hit": float(pm.top1_hit.mean()),
                 "top1_hit_ci95": RB.ci((Wimg @ pm.top1_hit.to_numpy()) / Wimg.sum(1))}
            reps[(nm, "pxap")] = bt
            if "window_cover_breast" in pm:
                M["window_cover_breast_median"] = float(pm.window_cover_breast.median())
            # FROC
            cm = C[(C["map"] == nm) & C.idx.isin(idx)]
            ci_img = cm.idx.map(dict(zip(idx, range(len(idx))))).to_numpy()
            ck = np.array([key_of[(man.image[i], int(lk))] if lk >= 0 else -1 for i, lk in zip(cm.idx, cm.lesion_idx)], int)
            fr = froc_curve(ci_img, cm.score.to_numpy(), ck, les_v.img_pos.to_numpy(), len(idx), Wimg)
            reps[(nm, "cpm")] = fr.pop("cpm_reps")
            best = fr.pop("best_per_lesion")
            M["froc"] = {**fr, "fp_unit": "per lesion image (T-CBIS has no normals; upper bound)"}
            les_v[f"best_{nm}"] = best
            # calibration (probability maps)
            if nm in PROB_MAPS:
                for s in ("Bx", "W"):
                    nll_, nll_b = ratio_boot(pm[f"{s}_nll"].to_numpy(), pm[f"{s}_n"].to_numpy(), Wimg)
                    bri, bri_b = ratio_boot(pm[f"{s}_brier"].to_numpy(), pm[f"{s}_n"].to_numpy(), Wimg)
                    mp_, mp_b = ratio_boot(pm[f"{s}_psum"].to_numpy(), pm[f"{s}_n"].to_numpy(), Wimg)
                    ob, ob_b = ratio_boot(pm[f"{s}_n_les"].to_numpy(), pm[f"{s}_n"].to_numpy(), Wimg)
                    ml, ml_b = ratio_boot(pm[f"{s}_psum_les"].to_numpy(), pm[f"{s}_n_les"].to_numpy(), Wimg)
                    M[s] = {"nll": nll_, "nll_ci95": RB.ci(nll_b), "brier": bri, "brier_ci95": RB.ci(bri_b),
                            "mean_p": mp_, "mean_p_ci95": RB.ci(mp_b), "observed_lesion_fraction": ob,
                            "observed_ci95": RB.ci(ob_b), "mean_p_on_lesion_px": ml, "mean_p_on_lesion_px_ci95": RB.ci(ml_b)}
                    reps[(nm, f"{s}_nll")] = nll_b
                Hb = np.stack([H[(nm, "Bx", i)] for i in idx]).astype(np.float64)
                ace, aece, nbin = CA.ace_aece(Hb.sum(0))
                M["Bx"].update({"ace15": ace, "aece15": aece, "ace_bins": nbin})
                Hp = np.zeros((npat, 3, NB))
                np.add.at(Hp, inv, Hb)
                M["Bx"]["low_p_reliability"] = CA.low_p_reliability(Hp, Wp)
                ar = pm.W_psum / pm.W_n_les
                M["W"]["area_ratio_median"] = float(ar.median())
                M["W"]["area_ratio_iqr"] = [float(ar.quantile(.25)), float(ar.quantile(.75))]
            V["maps"][nm] = M
        # strata
        if strata:
            V["strata"] = {}
            for col in ("radius", "margin", "density"):
                V["strata"][col] = {}
                sv = st_img.loc[keep.image, col].to_numpy()
                V["strata"][col]["n_images_mixed_dropped"] = int((sv == "mixed").sum())
                for lev in sorted(set(sv) - {"mixed"}):
                    sub = np.flatnonzero(sv == lev)
                    Wsub = Wimg[:, sub]
                    D = {"n_images": int(len(sub)), "n_patients": int(keep.patient_id.iloc[sub].nunique()), "maps": {}}
                    for nm in maps:
                        Hm = np.stack([H[(nm, "W", idx[k])] for k in sub]).astype(np.float64)
                        pt, bt = pxap_boot(Hm, Wsub)
                        ch, _ = chance_boot(Hm, Wsub)
                        pm = per[(per["map"] == nm)].set_index("idx").loc[idx[sub]]
                        E = {"pxap": pt, "pxap_ci95": RB.ci(bt), "chance": ch, "top1_hit": float(pm.top1_hit.mean())}
                        reps[(nm, f"pxap_{col}_{lev}")] = bt
                        if nm in PROB_MAPS:
                            E["Bx_nll"] = float(pm.Bx_nll.sum() / pm.Bx_n.sum())
                        D["maps"][nm] = E
                    V["strata"][col][lev] = D
            # lesion-level FROC sensitivity at each map's overall 1-FP threshold
            V["strata"]["lesion_froc_sens_at_1fp"] = {}
            for col, lcol in (("radius", "radius_stratum"), ("margin", "margin_class"), ("density", "breast_density")):
                T = {}
                for lev, d in les_v.groupby(lcol):
                    T[str(lev)] = {"n_lesions": int(len(d)), **{nm: float((d[f"best_{nm}"] >= V["maps"][nm]["froc"]["thr_1fp"]).mean()) for nm in maps}}
                V["strata"]["lesion_froc_sens_at_1fp"][col] = T
        V["_reps"] = reps
        V["_les"] = les_v
        S[view] = V
    return S


def paired(reps, a, b, metric):
    d = reps[(a, metric)] - reps[(b, metric)]
    return {"a": a, "b": b, "metric": metric, "diff_ci95": RB.ci(d), "p_boot": CA.boot_p(d)}


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for k, j in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[j]))
        adj[j] = run
    return adj.tolist()


# ----------------------------------------------------------------------------- T-CMMD presence
def run_presence(name, man_path, label_col):
    recs = load_set(name)
    if recs is None:
        return None, None
    man = pd.read_csv(man_path)
    if name == "tcdd":
        man = man[man.tcdd_label.notna()].reset_index(drop=True)
    assert len(recs) == len(man)
    prev = float(man[label_col].mean())
    rows = []
    t0 = time.time()
    for i in sorted(recs):
        rec, mp, _, _ = score_image(recs[i], prev, ("fit",), False)
        r = recs[i]
        base = {"idx": i, "image": r["image"], "patient_id": man.patient_id[i], "view": man.view[i],
                "label": int(man[label_col][i]), "breast_frac": rec["breast_frac"]}
        for nm, m in mp.items():
            base[f"{nm}_topN"] = m["topN_mean"]
            base[f"{nm}_max"] = m["max"]
        base["ZS_fit_imageout"] = float(r["ZS_fit_y"].max(1).mean()) if r.get("ZS_fit_y") is not None else np.nan
        base["B_fusion_logit"] = float(r["B_z"]) if r.get("B_z") is not None else np.nan
        rows.append(base)
        if (i + 1) % 200 == 0:
            print(f"  {name} {i + 1}/{len(recs)} {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows), prev


def presence_stats(df, views=("CC", "MLO", "all")):
    cols = [c for c in df.columns if c.endswith(("_topN", "_max")) or c in ("ZS_fit_imageout", "B_fusion_logit")]
    out = {}
    for view in views:
        d = (df if view == "all" else df[df.view == view]).reset_index(drop=True).copy()
        d["malignant"] = d.label  # RB.patient_boot reads the label from this column
        y = d.label.to_numpy()
        boots, skipped = RB.patient_boot(d, cols)
        V = {"n_images": int(len(d)), "n_patients": int(d.patient_id.nunique()), "n_pos": int(y.sum()),
             "n_neg": int((1 - y).sum()), "n_boot_skipped": skipped, "scores": {}, "paired_delong": {}}
        for c in cols:
            V["scores"][c] = {"auroc": float(roc_auc_score(y, d[c])), "auroc_ci95": RB.ci(boots[c]["auroc"])}
        for a in ("A1_L5_topN", "A1_L4_topN", "B1_topN", "ZS_fit_topN"):
            for b in ("blob_topN", "ZS_fit_topN"):
                if a != b:
                    V["paired_delong"][f"{a}_vs_{b}"] = RB.delong_test(y, d[a].to_numpy(), d[b].to_numpy())
        out[view] = V
    return out


# ----------------------------------------------------------------------------- figure
def plot_reliability(S, path):
    fig, axs = plt.subplots(1, len(PROB_MAPS), figsize=(4.2 * len(PROB_MAPS), 3.8), constrained_layout=True)
    for ax, nm in zip(axs, PROB_MAPS):
        rel = S["CC"]["maps"][nm]["Bx"]["low_p_reliability"]
        if not rel.get("n_bins_effective"):
            ax.set_title(f"{nm}: no pixel with p<0.1")
            continue
        mp, ob = np.array(rel["mean_p"]), np.array(rel["obs"])
        lo, hi = np.array(rel["obs_ci95_lo"]), np.array(rel["obs_ci95_hi"])
        lgt = lambda v: np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7)))  # noqa: E731
        ax.plot(lgt(mp), lgt(ob), "o-", color="#3a6ea5", label="observed lesion fraction")
        ax.fill_between(lgt(mp), lgt(lo), lgt(hi), color="#3a6ea5", alpha=0.2, label="patient-bootstrap 95% band")
        a0, a1 = min(lgt(mp).min(), lgt(ob).min()), max(lgt(mp).max(), lgt(ob).max())
        ax.plot([a0, a1], [a0, a1], "k--", lw=0.8, label="ideal")
        ax.set_xlabel("logit(mean predicted p)")
        ax.set_ylabel("logit(observed)")
        ax.set_title(f"{nm}, T-CBIS CC Bx, p<0.1 (approximate labels)", fontsize=9)
        ax.legend(fontsize=7)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def meta(path, purpose, expectation, extra=()):
    lines = [f'purpose     = "{purpose}"', f'expectation = "{expectation}"', 'created     = 2026-10-04',
             'produced_by = "scripts/r2/p0_eval.py"', *extra]
    Path(str(path) + ".meta.toml").write_text("\n".join(lines) + "\n")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


# ----------------------------------------------------------------------------- main
def main():
    R = {"protocol": "experiments/mammography-lesion-classification-r2-phase0/protocol.toml (version 1)",
         "declared": {"f_pix": F_PIX, "prevalence_tcbis": 1.0, "p_full_msynth": P_FULL,
                      "shift_L5_prev1_vs_full": lg(F_PIX) - lg(F_PIX * P_FULL), "B1_full_fit": B1FIT,
                      "ref_msynth_test_p10_A1_L5_Bx_nll": REF_BNLL_MSYNTH},
         "bootstrap": {"n": NBOOT, "unit": "patient_id", "seed": SEED}}
    # ---- T-CBIS, corrected spacing
    per, H, C, man, les = run_tcbis("tcbis", ("fit", "native"))
    main_maps = ["A1_L5", "A1_L4", "B1", "ZS_fit", "ZS_fit_mal", "ZS_native", "blob"]
    S = summarise_tcbis(per, H, C, man, les, maps=main_maps)
    reps = S["CC"]["_reps"]
    con = {"b": paired(reps, "A1_L5", "blob", "pxap"),
           "d": {"a": "A1_L5 spiculated", "b": "A1_L5 other", "metric": "pxap",
                 **{k: v for k, v in zip(("diff_ci95", "p_boot"),
                                         (RB.ci(reps[("A1_L5", "pxap_margin_spiculated")] - reps[("A1_L5", "pxap_margin_other")]),
                                          CA.boot_p(reps[("A1_L5", "pxap_margin_spiculated")] - reps[("A1_L5", "pxap_margin_other")])))}}}
    adj = holm([con["b"]["p_boot"], con["d"]["p_boot"]])
    con["b"]["p_holm"], con["d"]["p_holm"] = adj
    con["e"] = {"status": "not tested: T-CDD images unavailable (TCIA Faspex failing)"}
    sec = {}
    for view in ("CC", "MLO", "all"):
        rp = S[view]["_reps"]
        sec[view] = {f"{a}_vs_{b}_{m}": paired(rp, a, b, m) for m in ("pxap", "cpm")
                     for a, b in (("A1_L5", "blob"), ("A1_L4", "blob"), ("B1", "blob"), ("ZS_fit", "blob"),
                                  ("A1_L5", "B1"), ("A1_L5", "ZS_fit"), ("A1_L5", "A1_L4"))}
        sec[view]["A1_L5_vs_B1_Bx_nll"] = paired(rp, "A1_L5", "B1", "Bx_nll")
    cc = S["CC"]["maps"]["A1_L5"]
    pred = {
        "a": {"pxap": cc["pxap"], "pxap_ci95": cc["pxap_ci95"], "chance": cc["chance_lesion_px_fraction"],
              "holds": bool(cc["pxap_ci95"][0] > cc["chance_lesion_px_fraction"])},
        "b": {**con["b"], "holds": bool(con["b"]["p_holm"] < 0.05 and con["b"]["diff_ci95"][0] > 0)},
        "c": {"Bx_nll": cc["Bx"]["nll"], "threshold": 2 * REF_BNLL_MSYNTH, "area_ratio_median": cc["W"]["area_ratio_median"],
              "holds": bool(cc["Bx"]["nll"] >= 2 * REF_BNLL_MSYNTH and not (0.5 <= cc["W"]["area_ratio_median"] <= 2))},
        "d": {"pxap_spiculated": S["CC"]["strata"]["margin"]["spiculated"]["maps"]["A1_L5"]["pxap"],
              "pxap_other": S["CC"]["strata"]["margin"]["other"]["maps"]["A1_L5"]["pxap"], **con["d"],
              "holds": bool(con["d"]["p_holm"] < 0.05 and con["d"]["diff_ci95"][0] > 0)},
        "e": con["e"]}
    R["tcbis"] = {"spacing": "corrected (DDSM .ics)", "views": S, "phase0_contrasts_holm": con,
                  "secondary_paired": sec, "predictions": pred}
    # sensitivity: rescaled masks included
    S_r = summarise_tcbis(per, H, C, man, les, include_missized=True, maps=main_maps, strata=False)
    R["tcbis_sensitivity_rescaled_masks"] = {v: {nm: {k: S_r[v]["maps"][nm][k] for k in ("pxap", "pxap_ci95", "chance_lesion_px_fraction", "top1_hit")}
                                                  | {"cpm": S_r[v]["maps"][nm]["froc"]["cpm"]} for nm in main_maps} | {"n_images": S_r[v]["n_images"]}
                                             for v in S_r}
    per.to_csv(EXP / "per_image_tcbis.csv", index=False, float_format="%.6g")
    meta(EXP / "per_image_tcbis.csv", "T-CBIS per image x map: breast/lesion pixel counts, top-N/max, per-image pixel AUROC, "
         "top-1 hit, W/Bx NLL/Brier sums (probability maps), zero-shot window coverage (corrected spacing)",
         "scored only; images flagged missized are excluded from primary pixel metrics")
    lv = S["all"]["_les"]
    lv.to_csv(EXP / "per_lesion_tcbis.csv", index=False, float_format="%.6g")
    meta(EXP / "per_lesion_tcbis.csv", "T-CBIS per lesion (missized images excluded): strata + best FROC candidate score per map "
         "(-inf = never hit)", "lesion counts once; hit = candidate inside the 2 mm dilated mask")
    C.assign(image=man.image[C.idx].to_numpy()).to_csv(EXP / "froc_candidates_tcbis.csv.gz", index=False, float_format="%.6g")
    meta(EXP / "froc_candidates_tcbis.csv.gz", "T-CBIS FROC candidates per image x map (7.5 mm NMS, top 50, frame pixel coords, "
         "lesion_idx = hit lesion or -1)", "frame = 0.085 mm common frame of r2core")
    plot_reliability(S, EXP / "reliability_tcbis_cc.png")
    meta(EXP / "reliability_tcbis_cc.png", "p<0.1 reliability on T-CBIS CC Bx pixels (logit axes, patient-bootstrap band) for "
         "A1 L5, A1 L4, B1", "approximate labels (coarse CBIS outlines)")
    # ---- legacy spacing sensitivity (A only)
    leg = run_tcbis("tcbis_legacy005", ())
    if leg is not None:
        per_l, H_l, C_l, _, _ = leg
        S_l = summarise_tcbis(per_l, H_l, C_l, man, les, maps=["A1_L5", "A1_L4", "blob"], strata=False)
        R["tcbis_sensitivity_legacy_spacing_005"] = {
            v: {nm: {"pxap": S_l[v]["maps"][nm]["pxap"], "pxap_ci95": S_l[v]["maps"][nm]["pxap_ci95"],
                     "chance": S_l[v]["maps"][nm]["chance_lesion_px_fraction"], "top1_hit": S_l[v]["maps"][nm]["top1_hit"],
                     "cpm": S_l[v]["maps"][nm]["froc"]["cpm"],
                     **({"Bx_nll": S_l[v]["maps"][nm]["Bx"]["nll"], "area_ratio_median": S_l[v]["maps"][nm]["W"]["area_ratio_median"]}
                        if nm in PROB_MAPS else {})} for nm in ("A1_L5", "A1_L4", "blob")} for v in S_l}
        per_l.to_csv(EXP / "per_image_tcbis_legacy005.csv", index=False, float_format="%.6g")
        meta(EXP / "per_image_tcbis_legacy005.csv", "T-CBIS per image x map with the round-1 0.05 mm spacing (A maps + blob)",
             "sensitivity only (Phase-1a H0 pipeline)")
    # ---- T-CMMD presence
    dm, prev = run_presence("tcmmd", PROJECT / "manifests" / "cmmd" / "t_cmmd.csv", "mass_present")
    if dm is not None:
        R["tcmmd"] = {"declared_prevalence": prev, "label": "mass breast (1) vs calcification-only breast (0)",
                      "views": presence_stats(dm)}
        dm.to_csv(EXP / "per_image_tcmmd.csv", index=False, float_format="%.6g")
        meta(EXP / "per_image_tcmmd.csv", "T-CMMD per image: top-N mean and max of every map, zero-shot image output, B fusion logit",
             "presence: mass vs calcification-only breasts (not normals)")
    R["tcdd"] = {"status": "not run: CDD-CESM low-energy JPEGs unavailable (TCIA Faspex failing 2026-10-04); protocol frozen"}
    (EXP / "results.json").write_text(json.dumps(clean(R), indent=1))
    meta(EXP / "results.json", "round-2 Phase 0 baseline numbers under the frozen protocol (protocol.toml v1)",
         "every number computed from preds/ by this script; nothing fitted on real data")
    print(json.dumps(clean(R["tcbis"]["predictions"]), indent=1))


if __name__ == "__main__":
    main()
