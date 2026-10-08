# purpose:     score the behaviour-study map (A1 L5) on real INbreast FFDM as-is (M-SYNTH calibration, one-curve and
#              per-density; nothing fitted on INbreast): image detection (mass vs normal), image-level P, top-k place
#              sensitivity, false places per image, pixel average precision and pixel O/E by ACR density
# expectation: worse than on M-SYNTH (sim-to-real gap; round 2: CBIS-DDSM PxAP 0.27 vs 0.68); real masses are larger
#              (median radius 8.2 mm vs 5-7 mm), so the map should under-cover them; calibration transfer is unknown
# created:     2026-10-08
"""Score A1 L5 on INbreast (manifests/inbreast/images.csv from scripts/prep/inbreast.py). No model is trained or fitted.

Frame: round-2 real-data frame (r2core: content flip, upstream crop, 0.07 -> 0.085 mm resample, chest wall on top);
masks go through the same transform. Calibration: the M-SYNTH 'full' fit (one curve = density-blind control 'all';
density = ACR 1-4 -> fatty / scattered / hetero / dense), moved by the post-fit prior shift to the declared prevalence,
which is the scored set's own mass rate (107 / 174 for mass vs normal). Image P: the M-SYNTH p50 image calibrator
(per mode) moved to that prevalence.
Primary set: mass images vs normal (BI-RADS 1, no finding). Secondary negatives: non-mass-finding images.
Hit: a place inside the mass mask dilated by 32 px (2.7 mm). CIs: 2,000 patient bootstrap replicates.

Run: uv run python scripts/behavior/score_inbreast.py [--reuse]
Out: experiments/inbreast_scoring/{results.json, README.md, *.png}; per-image table and frame cache on the data drive
     (<inbreast>/derived/a1_scoring/), as INbreast may not be redistributed.
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "r2"))
from msynth_heatmap import CALIB_DENSITY, ROOT, HeatmapModel, load_calibrators  # noqa: E402
import acore  # noqa: E402
import r2core as rc  # noqa: E402
TOPN = int(round(np.pi * (5.0 / 0.085) ** 2))   # 5 mm disc, as arm A calib_eval.TOPN
from common.config import dataset_dir  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

IB = dataset_dir("inbreast")
CACHE = IB / "derived" / "a1_scoring"
OUT = ROOT / "experiments" / "inbreast_scoring"
ACR2D = {1: "fatty", 2: "scattered", 3: "hetero", 4: "dense"}
PX_MM, HIT_PX, NBOOT = 0.085, 32, 2000
PX_EDGES = np.linspace(-17, 17, 4097)
sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
logit = lambda p: np.log(np.clip(p, 1e-12, 1)) - np.log1p(-np.clip(p, 0, 1 - 1e-12))  # noqa: E731


# ----------------------------------------------------------------------------- frames + logits (cached)
def frame(job):
    img = rc.read_image(job["path"])
    g, crop, _ = rc.frame_geom(img, job["spacing"])
    cr = cv2.resize(crop.astype(np.float32), (g["nw"], g["nh"]), interpolation=cv2.INTER_AREA if g["s"] < 1 else cv2.INTER_LINEAR)
    cr = np.ascontiguousarray(np.rot90(cr, -1))
    bm = rc.breast_mask(cr)
    les = None
    if job["mask"]:
        m = cv2.imread(job["mask"], cv2.IMREAD_GRAYSCALE) > 0
        assert m.shape == tuple(g["orig_shape"]), (m.shape, g["orig_shape"])
        les = rc.mask_to_frame(m, g)
    return job["i"], cr, bm, les


def build_cache(D):
    CACHE.mkdir(parents=True, exist_ok=True)
    hm = HeatmapModel()
    jobs = [{"i": i, "path": str(IB / r.image), "spacing": r.spacing_mm, "mask": str(IB / r.mask) if r.mask else ""}
            for i, r in enumerate(D.itertuples()) if not (CACHE / f"{r.file_id}.npz").exists()]
    with Pool(8) as pool:
        for k, (i, cr, bm, les) in enumerate(pool.imap_unordered(frame, jobs)):
            z = hm.logits(cr, bm)
            np.savez_compressed(CACHE / f"{D.file_id[i]}.npz", z=z.astype(np.float32), bm=bm,
                                les=les if les is not None else np.zeros_like(bm))
            if k % 50 == 0:
                print(f"frames {k}/{len(jobs)}", flush=True)


# ----------------------------------------------------------------------------- scoring
def places(hm, z, bm, prob, c, k=20, sep_mm=10.0):
    s = torch.sigmoid(torch.as_tensor(z).double() + c["shift"])
    s = acore.upsample_cells(s, bm.shape).float() * torch.from_numpy(bm)
    q = F.avg_pool2d(s[None, None], 8, ceil_mode=True)[0, 0]
    loc = (q == F.max_pool2d(q[None, None], 3, 1, 1)[0, 0]) & (q > 0)
    ii, jj = torch.nonzero(loc, as_tuple=True)
    out = []
    for t in torch.argsort(q[ii, jj], descending=True).tolist():
        r, cc = min(int(ii[t]) * 8 + 4, bm.shape[0] - 1), min(int(jj[t]) * 8 + 4, bm.shape[1] - 1)
        if all(np.hypot(r - a, cc - b) * PX_MM >= sep_mm for _, a, b in out):
            out.append((float(prob[r, cc]), r, cc))
            if len(out) == k:
                break
    return out


def entry(dcal, density, prev):
    """M-SYNTH 'full' fit (density or 'all') moved to the declared prevalence by the post-fit prior shift."""
    c = dict(dcal["densities"][density]["full"])
    c["post_shift"] = float(logit(prev * dcal["f_pix"]) - logit(c["pi_pix"]))
    return c


def score(D, mode, prev):
    hm, dcal = HeatmapModel(), load_calibrators(CALIB_DENSITY)
    imgcal = json.loads((ROOT / "experiments/behavior_image_detection" / ("density/" if mode == "density" else "")
                         / "results.json").read_text())["image_calibrators"]["p50"]
    rows, pxh, oe = [], {}, {}
    for r in D.itertuples():
        d = np.load(CACHE / f"{r.file_id}.npz")
        z, bm, les = d["z"], d["bm"], d["les"]
        dens = ACR2D.get(r.acr_density) if mode == "density" else None
        c = entry(dcal, dens or "all", prev)
        p = hm.calibrate_with(z, c, bm.shape)
        pw = p[bm]
        top = np.sort(pw)[::-1][:TOPN]
        hit_zone = cv2.dilate(les.astype(np.uint8), np.ones((2 * HIT_PX + 1, 2 * HIT_PX + 1), np.uint8)).astype(bool)
        pl = places(hm, z, bm, p, c)
        hits = [bool(hit_zone[a, b]) for _, a, b in pl]
        rank = next((n for n, h in enumerate(hits, 1) if h), 99)
        P = float(sig(imgcal["a"] * logit(top.mean()) + imgcal["b"] + logit(prev) - logit(0.5)))
        rows.append({"file_id": r.file_id, "patient_id": r.patient_id, "group": r.group, "view": r.view,
                     "acr_density": r.acr_density, "split": r.split, "mass": int(r.group == "mass"),
                     "top_mean": float(top.mean()), "max_p": float(top[0]), "psum": float(pw.sum()), "P": P,
                     "place_rank": rank, "place_p": json.dumps([round(q, 6) for q, _, _ in pl]), "place_hit": json.dumps(hits),
                     "lesion_px": int(les[bm].sum()), "lesion_max_p": float(p[les & bm].max()) if les.any() else np.nan})
        if r.group in ("mass", "normal"):
            y = les[bm]
            b = np.clip(np.digitize(logit(pw), PX_EDGES) - 1, 0, 4095)
            h = np.stack([np.bincount(b, minlength=4096), np.bincount(b, weights=y.astype(float), minlength=4096)])
            pxh[r.view] = pxh.get(r.view, 0) + h
            pxh["all"] = pxh.get("all", 0) + h
            key = f"acr{r.acr_density:.0f}" if r.acr_density == r.acr_density else "acr?"
            oe.setdefault(key, [0.0, 0.0])
            oe[key][0] += float(y.sum())
            oe[key][1] += float(pw.sum())
    return pd.DataFrame(rows), pxh, oe


def ap_from_hist(h):
    n, y = h[0][::-1], h[1][::-1]
    tp, fp = np.cumsum(y), np.cumsum(n - y)
    return float(np.sum(np.diff(np.r_[0, tp / max(y.sum(), 1)]) * tp / np.maximum(tp + fp, 1)))


def boot_auc(d, col):
    rng = np.random.default_rng(0)
    g = {k: v.index.to_numpy() for k, v in d.groupby("patient_id")}
    ph, vals = list(g), []
    for _ in range(NBOOT):
        b = d.loc[np.concatenate([g[q] for q in rng.choice(ph, len(ph))])]
        if b.mass.nunique() == 2:
            vals.append(roc_auc_score(b.mass, b[col]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarise(S, pxh, oe, prev):
    P = S[S.group.isin(["mass", "normal"])].reset_index(drop=True)
    M, N = P[P.mass == 1], P[P.mass == 0]
    out = {"n_mass": int(len(M)), "n_normal": int(len(N)), "declared_prevalence": prev,
           "auroc_mass_vs_normal": float(roc_auc_score(P.mass, P.P)), "auroc_ci95": boot_auc(P, "P"),
           "ap_mass_vs_normal": float(average_precision_score(P.mass, P.P)),
           "image_mean_P": float(P.P.mean()), "image_observed": float(P.mass.mean()),
           "image_mean_P_mass": float(M.P.mean()), "image_mean_P_normal": float(N.P.mean())}
    o = np.argsort(P.P.to_numpy())
    out["image_reliability_5bins"] = [[float(P.P.to_numpy()[i].mean()), float(P.mass.to_numpy()[i].mean())] for i in np.array_split(o, 5)]
    out["image_ece5"] = float(sum(abs(a - b) for a, b in out["image_reliability_5bins"]) / 5)
    out["cuts"] = []
    for t in (0.1, 0.3, 0.5, 0.7):
        f = P.P >= t
        out["cuts"].append({"cut": t, "sensitivity": float(f[P.mass == 1].mean()), "specificity": float((~f)[P.mass == 0].mean()),
                            "precision": float(P.mass[f].mean()) if f.any() else None})
    out["topk_sensitivity"] = {k: float((M.place_rank <= k).mean()) for k in (1, 3, 5)}
    hp = [json.loads(x) for x in P.place_p]
    hh = [json.loads(x) for x in P.place_hit]
    out["places_by_cut"] = []
    for t in (0.5, 0.3, 0.1, 0.05, 0.01):
        found = np.mean([any(h and q >= t for q, h in zip(a, b)) for a, b, m in zip(hp, hh, P.mass) if m])
        fp = np.sum([sum((not h) and q >= t for q, h in zip(a, b)) for a, b in zip(hp, hh)]) / len(P)
        out["places_by_cut"].append({"p_ge": t, "sensitivity": float(found), "false_places_per_image": float(fp)})
    out["top_place_p_normals"] = {"median": float(np.median([a[0] for a, m in zip(hp, P.mass) if not m])),
                                  "p90": float(np.percentile([a[0] for a, m in zip(hp, P.mass) if not m], 90))}
    out["pxap"] = {k: ap_from_hist(h) for k, h in pxh.items()}
    out["pixel_chance"] = float(pxh["all"][1].sum() / pxh["all"][0].sum())
    out["pixel_OE_by_acr"] = {k: (v[0] / v[1] if v[1] else None) for k, v in sorted(oe.items())}
    out["pixel_OE_all"] = float(sum(v[0] for v in oe.values()) / sum(v[1] for v in oe.values()))
    out["by_acr"] = {}
    for a, g in P.groupby("acr_density"):
        gm = g[g.mass == 1]
        out["by_acr"][f"acr{a:.0f}"] = {"n_mass": int(len(gm)), "n_normal": int((g.mass == 0).sum()),
                                        "auroc": float(roc_auc_score(g.mass, g.P)) if g.mass.nunique() == 2 else None,
                                        "top3": float((gm.place_rank <= 3).mean()) if len(gm) else None}
    out["by_view"] = {v: {"auroc": float(roc_auc_score(g.mass, g.P)), "top3": float((g[g.mass == 1].place_rank <= 3).mean()),
                          "n_mass": int(g.mass.sum())} for v, g in P.groupby("view")}
    X = S[S.group.isin(["mass", "nonmass_finding"])]
    out["auroc_mass_vs_nonmass_finding"] = float(roc_auc_score(X.mass, X.P))
    out["nonmass_top_place_p_median"] = float(np.median([json.loads(a)[0] for a in S[S.group == "nonmass_finding"].place_p]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    D = pd.read_csv(ROOT / "manifests/inbreast/images.csv")
    D["mask"] = D["mask"].fillna("")
    build_cache(D)
    prim = D[D.group.isin(["mass", "normal"])]
    prev = float((prim.group == "mass").mean())
    R = {"prevalence_rule": "declared = mass rate of mass + normal images", "modes": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    for mode in ("pooled", "density"):
        S, pxh, oe = score(D, mode, prev)
        S.to_csv(CACHE / f"per_image_{mode}.csv", index=False)
        R["modes"][mode] = summarise(S, pxh, oe, prev)
        s = R["modes"][mode]
        print(mode, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()
                     if k in ("auroc_mass_vs_normal", "ap_mass_vs_normal", "image_mean_P", "image_observed", "image_ece5",
                              "topk_sensitivity", "pxap", "pixel_OE_all", "pixel_OE_by_acr", "auroc_mass_vs_nonmass_finding")}, flush=True)
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    plots(R)


def plots(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for mode, col in (("pooled", "C0"), ("density", "C3")):
        s = R["modes"][mode]
        rb = np.array(s["image_reliability_5bins"])
        axs[0].plot(rb[:, 0], rb[:, 1], "o-", color=col, label=f"{mode} (ECE {s['image_ece5']:.2f})")
        pb = s["places_by_cut"]
        axs[1].plot([x["false_places_per_image"] for x in pb], [x["sensitivity"] for x in pb], "o-", color=col, label=mode)
    axs[0].plot([0, 1], [0, 1], "k:", lw=1)
    axs[0].set(title="INbreast: image P(mass) reliability", xlabel="predicted P", ylabel="observed mass fraction")
    axs[1].set(xscale="log", title="INbreast: places with p >= cut (0.5 ... 0.01)", xlabel="false places per image",
               ylabel="sensitivity (recall)")
    for ax in axs:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "inbreast_scores.png", dpi=110)


if __name__ == "__main__":
    main()
