# purpose:     per-image lesion detection of the behaviour-study map (A1 L5) on M-SYNTH: does the image contain a
#              lesion, with what probability, and does the map's top spot point at it; turns the calibrated pixel map
#              into an image-level probability fit on the cal split only, scored on test and the unseen sets
# expectation: image AUROC on test reproduces round 1 (topN score: p10 0.916, p50 0.912); cal-fitted image
#              probabilities are calibrated on test (ECE small, slope near 1); round-1 files are only read
# created:     2026-10-04
"""Per-image detection evaluation of the A1 L5 behaviour-study map on M-SYNTH.

Image scores (all from the view's calibrated map, breast pixels only)
    max_p      highest pixel probability
    top_mean   mean of the top-N pixels, N = a 5 mm disc (round-1 image score)
    psum       sum of p = expected number of lesion pixels
Image probabilities P(lesion in image)
    P_platt    logistic(a * logit(top_mean) + b), fit on the matching cal view (primary)
    P_shift    the cal_p50 Platt fit moved to the view's prevalence by the analytic log-prior shift
    P_count    1 - exp(-psum / mean lesion area on cal): no label fit beyond the mean area
Localization: NMS peaks (arm A's calib_eval.candidates); a peak hits if within lesion radius + 32 px of the centre.
    top1_hit   the highest peak is on the lesion;  top3_hit   one of the 3 highest is
    LROC AUC   P(lesion image scores higher than a lesion-free one AND its top peak is on the lesion)
CIs: 2,000 phantom-level bootstrap replicates.

Also: place_rank = rank of the first top-k place (notebook rule: peaks of the pre-isotonic map >= 10 mm apart) within
lesion radius + 32 px of the lesion centre (99 = not in the top 5); PxAP = pooled pixel average precision on test.

Run: uv run python scripts/behavior/image_detection_eval.py [--calib pooled|density] [--reuse]
Out: experiments/behavior_image_detection/{per_image.csv, results.json, reliability.png}  (density: .../density/)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from msynth_heatmap import ROOT, HeatmapModel  # noqa: E402
import acore  # noqa: E402
from calib_eval import PX_MM, TOPN, candidates  # noqa: E402

OUT = ROOT / "experiments" / "behavior_image_detection"
MAN = ROOT / "manifests" / "msynth"
VIEWS = ("p05", "p10", "p20", "p50")
SETS = {f"{s}_{v}": v for s in ("cal", "test") for v in VIEWS}
SETS.update({f"unseen_{u}_{v}": v for u in ("r9", "ld11_lowdose") for v in ("p10", "p50")})
NBOOT, SEED, EPS = 2000, 0, 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


# ----------------------------------------------------------------------------- per-image features
def top_places(hm, z, bm, prob, c, k=5, sep_mm=10.0):
    """Notebook top-k rule: peaks of the pre-isotonic map (no plateaus), greedy >= sep_mm apart -> [(p, row, col)]."""
    import torch.nn.functional as F
    s = torch.sigmoid(torch.as_tensor(z).double() + c["shift"])
    s = acore.upsample_cells(s, acore.SHAPE).float() * torch.from_numpy(bm)
    q = F.avg_pool2d(s[None, None], 8)[0, 0]
    loc = (q == F.max_pool2d(q[None, None], 3, 1, 1)[0, 0]) & (q > 0)
    ii, jj = torch.nonzero(loc, as_tuple=True)
    out = []
    for t in torch.argsort(q[ii, jj], descending=True).tolist():
        r, cc = int(ii[t]) * 8 + 4, int(jj[t]) * 8 + 4
        if all(np.hypot(r - a, cc - b) * PX_MM >= sep_mm for _, a, b in out):
            out.append((float(prob[r, cc]), r, cc))
            if len(out) == k:
                break
    return out


PX_EDGES = np.linspace(-17, 17, 4097)


def features(calib="pooled"):
    rows_by_img = {}
    for name, view in SETS.items():
        for r in pd.read_csv(MAN / f"{name}.csv").itertuples(index=False):
            rows_by_img.setdefault(r.image, (r, set()))[1].add(view)
    hm, out, t0 = HeatmapModel(calib_mode=calib), [], time.time()
    pxh = {}
    for k, (img, (r, views)) in enumerate(rows_by_img.items()):
        im = acore.load_msynth(img)
        bm = hm.breast(img, im)
        z = hm.logits(im, bm)
        bm_t = torch.from_numpy(bm).to(hm.device)
        cen = json.loads(r.lesion_rc) if r.lesion_present else None
        rad = r.lesion_radius_mm / PX_MM + 32
        lm = hm.lesion(img) if r.lesion_present else None
        for v in sorted(views):
            c = hm.params(v, r.breast_density)
            pn = hm.calibrate_with(z, c)
            p = torch.from_numpy(pn).to(hm.device)
            places = top_places(hm, z, bm, pn, c)
            rank = next((n for n, (_, rw, cl) in enumerate(places, 1)
                         if cen is not None and np.hypot(rw - cen[0], cl - cen[1]) <= rad), 99)
            if r.split == "test":
                lp = np.log(pn[bm]) - np.log1p(-pn[bm])
                y = lm[bm] if lm is not None else np.zeros(int(bm.sum()), bool)
                b = np.clip(np.digitize(lp, PX_EDGES) - 1, 0, 4095)
                h = np.stack([np.bincount(b, minlength=4096), np.bincount(b, weights=y.astype(float), minlength=4096)])
                pxh[v] = pxh.get(v, 0) + h
            pw = p[bm_t]
            top = torch.topk(pw, min(TOPN, pw.numel())).values
            peaks = candidates(p, bm_t, maxc=5)
            hits = [cen is not None and np.hypot(rw - cen[0], cl - cen[1]) <= rad for _, rw, cl in peaks]
            out.append({"image": img, "view": v, "phantom_id": r.phantom_id, "breast_density": r.breast_density,
                        "lesion_present": int(r.lesion_present), "lesion_density": r.lesion_density,
                        "lesion_radius_mm": r.lesion_radius_mm, "dose_pct": r.dose_pct,
                        "max_p": float(top[0]), "top_mean": float(top.mean()), "psum": float(pw.sum()),
                        "peak1_p": peaks[0][0] if peaks else 0.0,
                        "top1_hit": bool(hits[:1] and hits[0]), "top3_hit": any(hits[:3]), "split": r.split,
                        "place_rank": rank, "place1_p": places[0][0] if places else 0.0})
        if k % 250 == 0:
            print(f"{k}/{len(rows_by_img)} images, {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(out), pxh


def ap_from_hist(h):
    """Average precision from a (2, bins) histogram of (pixels, lesion pixels), bins scanned from high p down."""
    n, y = h[0][::-1], h[1][::-1]
    tp, fp = np.cumsum(y), np.cumsum(n - y)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(y.sum(), 1)
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


# ----------------------------------------------------------------------------- metrics
def ece(y, p, nb=10):
    o = np.argsort(p)
    return float(sum(abs(y[b].mean() - p[b].mean()) * len(b) for b in np.array_split(o, nb)) / len(y))


def cal_slope(y, p):
    m = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def lroc(y, s, loc):
    pos, neg = s[(y == 1)], np.sort(s[y == 0])
    return float((np.searchsorted(neg, pos, side="left") / len(neg) * loc[y == 1]).mean())


def at_cut(y, p, t):
    f = p >= t
    tp, fp = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
    return {"cut": t, "flagged": int(f.sum()), "precision": tp / max(f.sum(), 1), "recall": tp / max(y.sum(), 1),
            "specificity": float(((~f) & (y == 0)).sum() / max((y == 0).sum(), 1)),
            "npv": float(((~f) & (y == 0)).sum() / max((~f).sum(), 1))}


def point(d, col):
    y, p = d.lesion_present.to_numpy(), d[col].to_numpy()
    loc = d.top1_hit.to_numpy().astype(float)
    return {"auroc": roc_auc_score(y, p), "ap": average_precision_score(y, p), "lroc": lroc(y, d.max_p.to_numpy(), loc),
            "brier": float(np.mean((p - y) ** 2)), "nll": float(-np.mean(y * np.log(np.clip(p, EPS, 1)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1)))),
            "ece10": ece(y, p), "mean_P": float(p.mean()), "observed": float(y.mean())}


def boot(d, col, keys=("auroc", "ap", "lroc", "brier", "ece10")):
    rng = np.random.default_rng(SEED)
    ph = d.phantom_id.unique()
    g = {k: v.index.to_numpy() for k, v in d.groupby("phantom_id")}
    vals = {k: [] for k in keys}
    for _ in range(NBOOT):
        b = d.loc[np.concatenate([g[q] for q in rng.choice(ph, len(ph))])]
        if b.lesion_present.nunique() < 2:
            continue
        m = point(b, col)
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def summarise(d, col, ci=True):
    d = d.reset_index(drop=True)
    y, p = d.lesion_present.to_numpy(), d[col].to_numpy()
    s = point(d, col)
    s["slope"], s["intercept"] = cal_slope(y, p)
    s["n"], s["n_lesion"] = int(len(d)), int(y.sum())
    les = d[d.lesion_present == 1]
    s["top1_hit"], s["top3_hit"] = float(les.top1_hit.mean()), float(les.top3_hit.mean())
    s["lesion_P_below_0.1"] = float((les[col] < 0.1).mean())
    s["free_P_above_0.5"] = float((d[d.lesion_present == 0][col] >= 0.5).mean())
    s["cuts"] = [at_cut(y, p, t) for t in (0.1, 0.2, 0.3, 0.5, 0.7)]
    sens90 = np.quantile(les[col], 0.10)
    s["at_sens_0.9"] = at_cut(y, p, float(sens90))
    if ci:
        s["ci95"] = boot(d, col)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="reuse per_image features if present")
    ap.add_argument("--calib", default="pooled", choices=["pooled", "density"])
    a = ap.parse_args()
    global OUT
    if a.calib == "density":
        OUT = OUT / "density"
    OUT.mkdir(parents=True, exist_ok=True)
    f_csv = OUT / "per_image_features.csv"
    pxh = None
    if a.reuse and f_csv.exists():
        F = pd.read_csv(f_csv)
    else:
        F, pxh = features(a.calib)
    F.to_csv(f_csv, index=False, float_format="%.8g")

    sets = {n: set(pd.read_csv(MAN / f"{n}.csv").image) for n in SETS}
    pick = lambda n: F[(F.view == SETS[n]) & F.image.isin(sets[n])].copy()  # noqa: E731

    # image calibrators, cal only
    fits, prior = {}, {}
    for v in VIEWS:
        c = pick(f"cal_{v}")
        m = LogisticRegression(C=1e6).fit(logit(c.top_mean.to_numpy())[:, None], c.lesion_present)
        fits[v] = (float(m.coef_[0, 0]), float(m.intercept_[0]))
        prior[v] = float(c.lesion_present.mean())
    area = float(np.mean([float(np.pi * (r / PX_MM) ** 2) for r in pick("cal_p50").query("lesion_present == 1").lesion_radius_mm]))
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731

    def probs(d, v):
        a_, b_ = fits[v]
        d["P_platt"] = sig(a_ * logit(d.top_mean.to_numpy()) + b_)
        a5, b5 = fits["p50"]
        d["P_shift"] = sig(a5 * logit(d.top_mean.to_numpy()) + b5 + logit(prior[v]) - logit(prior["p50"]))
        d["P_count"] = 1 - np.exp(-d.psum.to_numpy() / area)
        return d

    R = {"image_calibrators": {v: {"a": fits[v][0], "b": fits[v][1], "cal_prevalence": prior[v]} for v in VIEWS},
         "mean_lesion_area_px": area, "topN": TOPN, "n_boot": NBOOT, "calib": a.calib, "sets": {},
         "pxap_test": {v: ap_from_hist(h) for v, h in (pxh or {}).items()}}
    per = []
    for n in SETS:
        if n.startswith("cal_"):
            continue
        d = probs(pick(n), SETS[n])
        d["set"] = n
        per.append(d)
        R["sets"][n] = {"view": SETS[n]}
        for col in ("P_platt", "P_shift", "P_count", "top_mean", "max_p"):
            R["sets"][n][col] = summarise(d, col, ci=col == "P_platt")
        print(n, {k: round(R["sets"][n]["P_platt"][k], 3) for k in ("auroc", "ap", "lroc", "ece10", "slope", "top1_hit")}, flush=True)
    P = pd.concat(per)
    P.to_csv(OUT / "per_image.csv", index=False, float_format="%.8g")

    # strata on test_p50 (positives in the stratum vs the lesion-free images they share)
    t = P[P.set == "test_p50"]
    R["strata_test_p50"] = {}
    for col in ("breast_density", "lesion_radius_mm", "lesion_density"):
        for val in sorted(t[col].dropna().unique()):
            pos = t[(t.lesion_present == 1) & (t[col] == val)]
            neg = t[(t.lesion_present == 0) & ((t.breast_density == val) if col == "breast_density" else True)]
            d = pd.concat([pos, neg])
            R["strata_test_p50"][f"{col}={val}"] = {k: summarise(d, "P_platt", ci=False)[k] for k in ("n_lesion", "auroc", "ap", "top1_hit", "lesion_P_below_0.1")}

    # top-k place sensitivity (recall), all distinct test lesion images
    L = F[(F.split == "test") & (F.lesion_present == 1)].sort_values("view").drop_duplicates("image")
    sens = lambda g: {k: float((g.place_rank <= k).mean()) for k in (1, 3, 5)}  # noqa: E731
    R["topk_test"] = {"n_lesion_images": int(len(L)), "all": sens(L),
                      **{f"breast_density={d}": sens(g) for d, g in L.groupby("breast_density")},
                      **{f"lesion_radius_mm={d}": sens(g) for d, g in L.groupby("lesion_radius_mm")}}
    print("top-k", R["topk_test"]["n_lesion_images"], R["topk_test"]["all"], "PxAP", R["pxap_test"], flush=True)

    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    plot(P)


def plot(P):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    for ax, v in zip(axs, VIEWS):
        d = P[P.set == f"test_{v}"]
        for col, c in (("P_platt", "C0"), ("P_count", "C1")):
            o = np.argsort(d[col].to_numpy())
            b = np.array_split(o, 10)
            ax.plot([d[col].to_numpy()[i].mean() for i in b], [d.lesion_present.to_numpy()[i].mean() for i in b], "o-", c=c, label=col)
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set(title=f"test_{v} (prevalence {d.lesion_present.mean():.2f})", xlabel="predicted P(lesion in image)", ylabel="observed fraction")
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "reliability.png", dpi=110)


if __name__ == "__main__":
    main()
