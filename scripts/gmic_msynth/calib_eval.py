# purpose:     arm B stages 2-3 and M-SYNTH metrics: image-level calibration of y_fusion (T, T+b, isotonic,
#              prior-shift check) and map calibration of GMIC's saliency (B-raw, B0-aff, B0-iso, B1), each
#              fit on cal_pXX and scored on test_pXX; pixel NLL/Brier/ACE/aECE, per-image area ratio,
#              lesion-free false area, p<0.1 reliability, PxAP, FROC, strata, ld1.0 hold-out; phantom bootstrap
# expectation: pre-registered in designs/B.toml (P1-P6). The hypothesis is refuted if on test_p10 B1 does
#              not lower W pixel NLL by >=10% vs the better of B0-aff/B0-iso with paired phantom bootstrap
#              p<0.01, or does not halve the median |log area ratio| (R2); or if B0 already has median area
#              ratio in [0.8,1.25] and lesion-free false area <10% of mean lesion area (R1); or if B0-iso is
#              not calibrated at dataset level (R3)
# created:     2026-10-03
"""Design B stages 2-3 + M-SYNTH evaluation.

Pixel conventions
- Saliency logit L: GMIC malignant-channel 46x30 logit, bilinearly upsampled to the 2944x1920 window and
  mapped back to the native 1500x3000 grid (bcore.map_to_native), clamped to |L| <= logit(1-1e-7)
  (equivalent to clamping s to [1e-7, 1-1e-7]).
- W = breast pixels (shared breast mask) of every image in the view, background included.
- Bx = lesion bounding box dilated by 8 mm (94 px), intersected with the breast; lesion-free images
  contribute no Bx pixels.
- Fit samples (cal images): every lesion pixel (weight 1) + breast background pixels sampled uniformly
  at rate 1/Q (weight Q), so the weighted lesion/background ratio equals the true one.
- Calibrators: B-raw sigmoid(L); B0-aff sigmoid(aL+c); B0-iso isotonic(L), outputs clipped to
  [1e-7, 1-1e-7]; B1 sigmoid(aL + b*z + c), z = the image's raw fusion logit.
- Per-image statistics are accumulated over all pixels; histograms on 1000 logit bins over
  [-17, 17] give the equal-mass bins (ACE, aECE, reliability), PxAP and the bootstrap.

Run:  uv run python scripts/gmic_msynth/calib_eval.py [--tag main] [--holdout-tag holdout_ld1]
"""

import argparse
import json
import time

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from bcore import CAM, EXP, LOGIT_CLAMP, PROJECT, PX_MM, WIN, breast_mask_path, load_mask, map_to_native

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MAN = PROJECT / "manifests" / "msynth"
VIEWS = {"p10": ("cal_p10", "test_p10"), "p05": ("cal_p05", "test_p05"), "p20": ("cal_p20", "test_p20"),
         "p50": ("cal_p50", "test_p50"), "full": ("cal", "test")}
NOMINAL = {"p05": 0.05, "p10": 0.10, "p20": 0.20, "p50": 0.50}
CALS = ["raw", "aff", "iso", "B1"]
SETS = ["W", "Bx"]
Q = 64                       # background subsampling rate for calibrator fitting
NB = 1000                    # fine logit bins
EDGES = np.linspace(-17, 17, NB + 1)
DIL = int(round(8 / PX_MM))  # 8 mm in px
NBOOT, SEED = 2000, 0
EPS = 1e-7
DEV = "cuda"


# ----------------------------------------------------------------------------- data
class Masks(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        bm = load_mask(breast_mask_path(r.image))
        lm = load_mask(r["mask"]) if isinstance(r["mask"], str) else None
        return i, bm, lm


def mask_loader(df, workers=12):
    return DataLoader(Masks(df), batch_size=None, num_workers=workers, collate_fn=lambda x: x)


def native_logit(sal, geom):
    return map_to_native(torch.from_numpy(sal).to(DEV), geom).clamp(-LOGIT_CLAMP, LOGIT_CLAMP)


def load_preds(tag):
    d = np.load(EXP / "preds" / tag / "msynth.npz", allow_pickle=True)
    meta = pd.read_csv(EXP / "preds" / tag / "msynth.csv")
    assert (meta.image.to_numpy() == d["image"]).all()
    meta["z"] = d["fusion_logit"][:, 1].astype(np.float64)
    geoms = [json.loads(g) for g in d["geom"]]
    for g in geoms:
        g["rot_shape"] = tuple(g["rot_shape"])
    return meta, d["sal_logit"][:, 1], geoms


def view_images(name):
    return set(pd.read_csv(MAN / f"{name}.csv").image)


# ----------------------------------------------------------------------------- stage 2: image level
def nll(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


def fit_logistic(X, y, w=None, x0=None):
    """Weighted logistic NLL fit of p = sigmoid(X @ theta), float64, L-BFGS."""
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    w = np.ones_like(y) if w is None else np.asarray(w, np.float64)
    W = w.sum()

    def f(t):
        s = X @ t
        loss = (w * (np.logaddexp(0, s) - y * s)).sum() / W
        g = X.T @ (w * (sig(s) - y)) / W
        return loss, g
    r = minimize(f, np.zeros(X.shape[1]) if x0 is None else x0, jac=True, method="L-BFGS-B")
    return r.x


def eq_mass_ece(p, y, nbins=15):
    o = np.argsort(p, kind="stable")
    bins = np.array_split(o, nbins)
    gaps = [abs(y[b].mean() - p[b].mean()) for b in bins if len(b)]
    return float(np.mean(gaps))


def image_level(meta, out):
    """Temperature, temperature+bias, isotonic on the fusion logit; prior-transfer check."""
    res, preds = {}, {}
    y_all = meta.lesion_present.to_numpy().astype(float)
    cal_full = meta.image.isin(view_images("cal")).to_numpy()
    pi_c = y_all[cal_full].mean()
    zc, yc = meta.z.to_numpy()[cal_full], y_all[cal_full]
    T_full = fit_logistic(zc[:, None], yc)              # p = sig(a z), a = 1/T
    A_full = fit_logistic(np.c_[zc, np.ones_like(zc)], yc)
    for v, (cv, tv) in VIEWS.items():
        ci = meta.image.isin(view_images(cv)).to_numpy()
        ti = meta.image.isin(view_images(tv)).to_numpy()
        z, y = meta.z.to_numpy(), y_all
        t = fit_logistic(z[ci][:, None], y[ci])
        ab = fit_logistic(np.c_[z[ci], np.ones(ci.sum())], y[ci])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(z[ci], y[ci])
        P = {"uncal": sig(z[ti]), "temp": sig(t[0] * z[ti]), "temp_bias": sig(ab[0] * z[ti] + ab[1]),
             "iso": np.clip(iso.predict(z[ti]), 1e-6, 1 - 1e-6)}
        if v in NOMINAL:
            shift = np.log(NOMINAL[v] / (1 - NOMINAL[v])) - np.log(pi_c / (1 - pi_c))
            P["prior_shift_temp"] = sig(T_full[0] * z[ti] + shift)
            P["prior_shift_temp_bias"] = sig(A_full[0] * z[ti] + A_full[1] + shift)
        yt = y[ti]
        ph = meta.phantom_id.to_numpy()[ti]
        r = {"n_cal": int(ci.sum()), "n_cal_pos": int(y[ci].sum()), "n_test": int(ti.sum()), "n_test_pos": int(yt.sum()),
             "params": {"T": float(1 / t[0]), "temp_bias_a": float(ab[0]), "temp_bias_b": float(ab[1]),
                        "iso_steps": int(len(np.unique(iso.y_thresholds_)))},
             "auroc": float(roc_auc_score(yt, z[ti])), "auprc": float(average_precision_score(yt, z[ti])),
             "flag_few_positives": bool(y[ci].sum() < 20)}
        boots = phantom_boot_index(ph)
        for k, p in P.items():
            e = nll(p, yt)
            b = (p - yt) ** 2
            r[k] = {"nll": float(e.mean()), "brier": float(b.mean()), "ece15": eq_mass_ece(p, yt),
                    "nll_ci95": ci_from(boot_mean(e, boots)), "brier_ci95": ci_from(boot_mean(b, boots))}
        r["auroc_ci95"] = ci_from(boot_auc(yt, z[ti], boots))
        # paired: temperature-only vs temperature+bias; prior shift vs fit-at-target
        pairs = [("temp", "temp_bias")] + ([("prior_shift_temp_bias", "temp_bias"), ("prior_shift_temp", "temp")]
                                            if v in NOMINAL else [])
        r["paired_nll"] = {}
        for a_, b_ in pairs:
            d = nll(P[a_], yt) - nll(P[b_], yt)
            r["paired_nll"][f"{a_}-minus-{b_}"] = paired(d, boots)
        res[v] = r
        preds[v] = pd.DataFrame({"image": meta.image[ti].to_numpy(), "phantom_id": ph, "lesion_present": yt,
                                 "z": z[ti], **{f"p_{k}": p for k, p in P.items()}})
    res["prior_transfer"] = {"cal_full_prevalence": float(pi_c), "T_full": float(1 / T_full[0]),
                             "temp_bias_full": [float(A_full[0]), float(A_full[1])]}
    pd.concat([d.assign(view=v) for v, d in preds.items()]).to_csv(out / "image_level_predictions.csv",
                                                                     index=False, float_format="%.6g")
    return res


# ----------------------------------------------------------------------------- bootstrap helpers
def phantom_boot_index(ph, n=NBOOT, seed=SEED):
    """Multinomial phantom counts -> per-row weights (n x rows)."""
    u, inv = np.unique(ph, return_inverse=True)
    rng = np.random.default_rng(seed)
    cnt = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=n)  # n x n_ph
    return cnt[:, inv].astype(np.float64)


def boot_mean(x, Wb):
    return (Wb @ x) / Wb.sum(1)


def boot_auc(y, s, Wb):
    out = []
    for w in Wb:
        idx = np.repeat(np.arange(len(y)), w.astype(int))
        if y[idx].min() == y[idx].max():
            continue
        out.append(roc_auc_score(y[idx], s[idx]))
    return np.array(out)


def ci_from(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]


def boot_p(b):
    """Two-sided bootstrap p for 'difference = 0', with the (k+1)/(n+1) correction (min 2/(n+1))."""
    b = np.asarray(b)
    b = b[np.isfinite(b)]
    n = len(b)
    return float(min(1.0, 2 * min(((b >= 0).sum() + 1) / (n + 1), ((b <= 0).sum() + 1) / (n + 1))))


def paired(d, Wb):
    bd = boot_mean(d, Wb)
    return {"mean_diff": float(d.mean()), "ci95": ci_from(bd),
            "p_two_sided": boot_p(bd)}


# ----------------------------------------------------------------------------- stage 3: map calibration
def collect_fit_samples(meta, sal, geoms, images, z):
    """Lesion pixels + 1/Q background sample of breast pixels for the given cal images."""
    df = meta[meta.image.isin(images)]
    L_, y_, w_, img_ = [], [], [], []
    for i, bm, lm in mask_loader(df):
        r = df.iloc[i]
        k = r.name
        L = native_logit(sal[k], geoms[k])
        b = torch.from_numpy(bm).to(DEV)
        y = torch.from_numpy(lm).to(DEV) & b if lm is not None else torch.zeros_like(b)
        g = torch.Generator(device=DEV).manual_seed(int(k))
        pick_bg = b & ~y & (torch.rand(b.shape, generator=g, device=DEV) < 1 / Q)
        Ll, Lb = L[y], L[pick_bg]
        L_ += [Ll.cpu().numpy(), Lb.cpu().numpy()]
        y_ += [np.ones(len(Ll), np.float32), np.zeros(len(Lb), np.float32)]
        w_ += [np.ones(len(Ll), np.float32), np.full(len(Lb), Q, np.float32)]
        img_ += [np.full(len(Ll) + len(Lb), k, np.int32)]
    return {"L": np.concatenate(L_), "y": np.concatenate(y_), "w": np.concatenate(w_), "img": np.concatenate(img_)}


def fit_map_calibrators(S, z, keep):
    m = np.isin(S["img"], keep)
    L, y, w, zz = S["L"][m].astype(np.float64), S["y"][m], S["w"][m], z[S["img"][m]]
    aff = fit_logistic(np.c_[L, np.ones_like(L)], y, w)
    b1 = fit_logistic(np.c_[L, zz, np.ones_like(L)], y, w, x0=np.r_[aff[0], 0.0, aff[1]])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(L, y, sample_weight=w)
    def wnll(p):
        p = np.clip(p, EPS, 1 - EPS)
        return float((w * nll(p, y)).sum() / w.sum())
    fit = {"aff": {"a": float(aff[0]), "c": float(aff[1])},
           "B1": {"a": float(b1[0]), "b": float(b1[1]), "c": float(b1[2])},
           "iso": {"n_thresholds": int(len(iso.X_thresholds_)), "n_steps": int(len(np.unique(iso.y_thresholds_)))},
           "n_samples": int(m.sum()), "n_lesion_px": int(y.sum()), "n_images": int(len(np.unique(S["img"][m]))),
           "fit_wnll": {"raw": wnll(sig(L)), "aff": wnll(sig(aff[0] * L + aff[1])),
                        "B1": wnll(sig(b1[0] * L + b1[1] * zz + b1[2])), "iso": wnll(iso.predict(L))}}
    return fit, iso


class Calib:
    """GPU evaluation of the four map calibrators for one view."""

    def __init__(self, fit, iso):
        self.fit = fit
        self.ix = torch.tensor(iso.X_thresholds_, device=DEV, dtype=torch.float32)
        self.iy = torch.tensor(iso.y_thresholds_, device=DEV, dtype=torch.float32)

    def iso(self, L):
        x, yv = self.ix, self.iy
        j = torch.searchsorted(x, L.contiguous()).clamp(1, len(x) - 1)
        x0, x1, y0, y1 = x[j - 1], x[j], yv[j - 1], yv[j]
        t = ((L - x0) / (x1 - x0).clamp_min(1e-12)).clamp(0, 1)
        return (y0 + t * (y1 - y0)).clamp(EPS, 1 - EPS)

    def logit(self, name, L, z):
        """returns the calibrated logit (iso via its probability)."""
        if name == "raw":
            return L
        if name == "aff":
            f = self.fit["aff"]
            return f["a"] * L + f["c"]
        if name == "B1":
            f = self.fit["B1"]
            return f["a"] * L + f["b"] * z + f["c"]
        p = self.iso(L)
        return torch.log(p) - torch.log1p(-p)


def pixel_stats(lg, y):
    """Sums for one pixel set: calibrated logit lg, labels y (bool). Returns dict + fine hist (3, NB)."""
    lg = lg.clamp(-LOGIT_CLAMP, LOGIT_CLAMP)
    p = torch.sigmoid(lg.double())
    yf = y.double()
    e = F.softplus(lg.double()) - yf * lg.double()          # -log p(y)
    br = (p - yf) ** 2
    k = torch.bucketize(lg.float(), torch.tensor(EDGES[1:-1], device=DEV, dtype=torch.float32))
    h = torch.stack([torch.bincount(k, minlength=NB).double(),
                     torch.bincount(k, weights=p, minlength=NB), torch.bincount(k, weights=yf, minlength=NB)])
    n_les = int(y.sum())
    st = {"n": int(len(p)), "n_les": n_les, "nll": float(e.sum()), "brier": float(br.sum()),
          "nll_les": float(e[y].sum()) if n_les else 0.0, "nll_bg": float(e[~y].sum()),
          "brier_les": float(br[y].sum()) if n_les else 0.0, "brier_bg": float(br[~y].sum()),
          "psum": float(p.sum()), "psum_les": float(p[y].sum()) if n_les else 0.0,
          "pmax": float(p.max()) if len(p) else 0.0, "pmean_les": float(p[y].mean()) if n_les else np.nan,
          "pmax_les": float(p[y].max()) if n_les else np.nan}
    return st, h.float().cpu().numpy()


def lesion_box(lm):
    ys, xs = np.nonzero(lm)
    return max(ys.min() - DIL, 0), ys.max() + 1 + DIL, max(xs.min() - DIL, 0), xs.max() + 1 + DIL


def candidates(sal_cell, geom, bm):
    """NMS (3x3) local maxima of the 46x30 saliency logit; native (row, col) of each cell centre."""
    t = torch.from_numpy(sal_cell).float()[None, None]
    mx = F.max_pool2d(t, 3, 1, 1)
    ii, jj = torch.nonzero((t == mx)[0, 0], as_tuple=True)
    out = []
    for i, j in zip(ii.tolist(), jj.tolist()):
        r, c = (i + 0.5) * WIN[0] / CAM[0], (j + 0.5) * WIN[1] / CAM[1]
        rr, cc = r - geom["pad_top"] + geom["r0"], c + geom["c0"]
        if not (geom["r0"] <= rr < geom["r1"] and geom["c0"] <= cc < geom["c1"]):
            continue
        if geom["vflip"]:
            rr = geom["rot_shape"][0] - 1 - rr
        row, col = int(cc), int(geom["rot_shape"][0] - 1 - rr)
        if bm[row, col]:
            out.append((float(sal_cell[i, j]), row, col))
    return out


def evaluate_maps(meta, sal, geoms, calibs, test_sets, extra_eval=None):
    """Per-image statistics for every (view, calibrator, pixel set) whose test view holds the image."""
    view_of = {v: test_sets[v] for v in calibs}
    all_test = set().union(*view_of.values())
    df = meta[meta.image.isin(all_test)]
    rows, hists, cands = [], {}, []
    t0 = time.time()
    for n_done, (i, bm, lm) in enumerate(mask_loader(df)):
        r = df.iloc[i]
        k = r.name
        L = native_logit(sal[k], geoms[k])
        b = torch.from_numpy(bm).to(DEV)
        y_full = torch.from_numpy(lm).to(DEV) & b if lm is not None else torch.zeros_like(b)
        Lw, yw = L[b], y_full[b]
        if lm is not None:
            r0, r1, c0, c1 = lesion_box(lm)
            bx = torch.zeros_like(b)
            bx[r0:r1, c0:c1] = True
            bx &= b
            Lb, yb = L[bx], y_full[bx]
        area = int(y_full.sum())
        cand = candidates(sal[k], geoms[k], bm)
        z = float(r.z)
        for v, cal in calibs.items():
            if r.image not in view_of[v]:
                continue
            for cn in CALS:
                for sname in SETS:
                    if sname == "Bx" and lm is None:
                        continue
                    LL, yy = (Lw, yw) if sname == "W" else (Lb, yb)
                    st, h = pixel_stats(cal.logit(cn, LL, z), yy)
                    st.update(view=v, cal=cn, set=sname, idx=int(k), image=r.image, phantom_id=r.phantom_id,
                              lesion_present=int(r.lesion_present), lesion_area_px=area)
                    rows.append(st)
                    hists[(v, cn, sname, int(k))] = h
                # FROC candidate scores under this calibrator
                cs = torch.tensor([c[0] for c in cand], device=DEV) if cand else torch.zeros(0, device=DEV)
                sc = torch.sigmoid(cal.logit(cn, cs, z)).cpu().numpy() if cand else []
                for (s0, row, col), s in zip(cand, sc):
                    cands.append((v, cn, int(k), float(s), row, col))
        if (n_done + 1) % 200 == 0:
            print(f"  maps {n_done + 1}/{len(df)} {time.time() - t0:.0f}s", flush=True)
    stats = pd.DataFrame(rows)
    cands = pd.DataFrame(cands, columns=["view", "cal", "idx", "score", "row", "col"])
    return stats, hists, cands


# ----------------------------------------------------------------------------- metric summaries
def eq_mass_from_hist(h, nbins):
    """Equal-mass bins from a fine histogram (3, NB): returns per adaptive bin (n, sum p, sum y).
    A fine bin is never split, so ties (e.g. a flat floor) merge adaptive bins."""
    n = h[0]
    cum = np.cumsum(n) - n / 2
    tot = n.sum()
    lab = np.minimum((cum / tot * nbins).astype(int), nbins - 1)
    out = np.zeros((3, nbins))
    for j in range(3):
        out[j] = np.bincount(lab, weights=h[j], minlength=nbins)
    return out[:, out[0] > 0]


def ace_aece(h, nbins=15):
    b = eq_mass_from_hist(h, nbins)
    gap = np.abs(b[2] / b[0] - b[1] / b[0])
    return float(gap.mean()), float((gap * b[0]).sum() / b[0].sum()), int(b.shape[1])


def pxap(h):
    o = np.arange(NB)[::-1]
    tp, n = np.cumsum(h[2][o]), np.cumsum(h[0][o])
    P = tp / np.maximum(n, 1)
    R = tp / max(h[2].sum(), 1)
    return float(np.sum(np.diff(np.r_[0, R]) * P))


def low_p_reliability(h_ph, nbins=20, pmax=0.1, Wb=None):
    """Reliability restricted to p<pmax (fine bins whose upper edge <= logit(pmax)), equal-mass bins,
    per-bin observed frequency with a phantom-bootstrap band."""
    lim = np.log(pmax / (1 - pmax))
    keep = EDGES[1:] <= lim + 1e-9
    H = h_ph.sum(0)
    n = np.where(keep, H[0], 0)
    cum = np.cumsum(n) - n / 2
    lab = np.minimum((cum / n.sum() * nbins).astype(int), nbins - 1)
    lab = np.where(keep, lab, -1)
    def agg(h):
        o = np.zeros((3, nbins))
        for j in range(3):
            o[j] = np.bincount(lab[keep], weights=h[j][keep], minlength=nbins)
        return o
    A = agg(H)
    ok = A[0] > 0
    res = {"mean_p": (A[1][ok] / A[0][ok]).tolist(), "obs": (A[2][ok] / A[0][ok]).tolist(),
           "n_px": A[0][ok].tolist(), "n_bins_effective": int(ok.sum())}
    if Wb is not None:
        # bootstrap: phantom-weighted sums of per-phantom bin aggregates
        per = np.stack([agg(h) for h in h_ph])        # n_ph x 3 x nbins
        bn = np.einsum("bp,pk->bk", Wb, per[:, 0, :])
        by = np.einsum("bp,pk->bk", Wb, per[:, 2, :])
        bp = np.einsum("bp,pk->bk", Wb, per[:, 1, :])
        obs = by / np.where(bn > 0, bn, np.nan)
        res["obs_ci95_lo"] = np.nanpercentile(obs, 2.5, axis=0)[ok].tolist()
        res["obs_ci95_hi"] = np.nanpercentile(obs, 97.5, axis=0)[ok].tolist()
        mp = bp / np.where(bn > 0, bn, np.nan)
        res["inside_band"] = [bool(lo <= m <= hi) for lo, m, hi in
                              zip(res["obs_ci95_lo"], np.nanmean(mp, 0)[ok], res["obs_ci95_hi"])]
    return res


def froc(c, stats_w, meta, fps=(0.25, 0.5, 1, 2, 4, 8)):
    """Lesion-level FROC: a candidate hits if within (radius + half a saliency cell) of the lesion centre."""
    imgs = stats_w[["idx", "lesion_present"]].drop_duplicates()
    n_img = len(imgs)
    les = meta.loc[imgs.idx[imgs.lesion_present == 1]]
    cen = {k: json.loads(v) for k, v in les.lesion_rc.items()}
    rad = (les.lesion_radius_mm / PX_MM + 32).to_dict()
    hit = np.zeros(len(c), bool)
    for j, (k, row, col) in enumerate(zip(c.idx, c.row, c.col)):
        if k in cen:
            hit[j] = np.hypot(row - cen[k][0], col - cen[k][1]) <= rad[k]
    c = c.assign(hit=hit)
    th = np.unique(c.score)[::-1]
    best_hit = c[c.hit].groupby("idx").score.max()            # lesion detected at threshold <= best hit score
    fp_scores = np.sort(c.score[~c.hit].to_numpy())[::-1]
    hs = np.sort(best_hit.to_numpy())[::-1]
    def at(t):
        fp = np.searchsorted(-fp_scores, -t, side="right") / n_img
        se = np.searchsorted(-hs, -t, side="right") / max(len(les), 1)
        return fp, se
    curve = np.array([at(t) for t in th]) if len(th) else np.zeros((0, 2))
    out = {}
    for f in fps:
        ok = curve[:, 0] <= f
        j = np.flatnonzero(ok)
        out[str(f)] = {"sens": float(curve[j[-1], 1]) if len(j) else 0.0,
                       "threshold": float(th[j[-1]]) if len(j) else None}
    return out, best_hit


def summarise_view(stats, hists, v, cn, meta, boot=True):
    s = stats[(stats.view == v) & (stats.cal == cn)]
    W, Bx = s[s.set == "W"].set_index("idx"), s[s.set == "Bx"].set_index("idx")
    ph = W.phantom_id.to_numpy()
    Wb = phantom_boot_index(ph) if boot else None
    out = {}
    for name, S in (("W", W), ("Bx", Bx)):
        if not len(S):
            continue
        tot = S[["n", "n_les", "nll", "brier", "nll_les", "nll_bg", "psum"]].sum()
        H = np.stack([hists[(v, cn, name, int(k))] for k in S.index])
        ace, aece, nbe = ace_aece(H.sum(0))
        o = {"n_px": int(tot.n), "n_lesion_px": int(tot.n_les), "nll": tot.nll / tot.n, "brier": tot.brier / tot.n,
             "nll_lesion_px": tot.nll_les / max(tot.n_les, 1), "nll_background_px": tot.nll_bg / (tot.n - tot.n_les),
             "ace15": ace, "aece15_classcond": aece, "ace_effective_bins": nbe, "pxap": pxap(H.sum(0))}
        if boot and name == "W":
            o["nll_ci95"] = ci_from((Wb @ S.nll.to_numpy()) / (Wb @ S.n.to_numpy()))
            o["brier_ci95"] = ci_from((Wb @ S.brier.to_numpy()) / (Wb @ S.n.to_numpy()))
            Hb = np.einsum("bi,ijk->bjk", Wb[:400], H)
            eb = np.array([ace_aece(h)[1] for h in Hb])
            o["aece15_boot_sd"] = float(eb.std())
            o["aece15_ci95"] = ci_from(eb)
        out[name] = o
    # per-image area ratio (lesion-bearing) and lesion-free false area
    les = W[W.lesion_present == 1]
    lr = np.log(les.psum / les.lesion_area_px)
    out["area_ratio"] = {"n_images": int(len(les)), "median_abs_log_ratio": float(np.median(np.abs(lr))),
                         "iqr_abs_log_ratio": [float(np.percentile(np.abs(lr), 25)), float(np.percentile(np.abs(lr), 75))],
                         "median_ratio": float(np.exp(np.median(lr))),
                         "frac_within_0.8_1.25": float(((lr > np.log(0.8)) & (lr < np.log(1.25))).mean())}
    if len(Bx):
        lb = Bx.loc[les.index]
        lrb = np.log(lb.psum / lb.lesion_area_px)
        out["area_ratio_Bx"] = {"median_abs_log_ratio": float(np.median(np.abs(lrb))),
                                "median_ratio": float(np.exp(np.median(lrb)))}
    free = W[W.lesion_present == 0]
    mean_lesion_area_mm2 = float(les.lesion_area_px.mean() * PX_MM ** 2) if len(les) else float(
        meta[meta.lesion_present == 1].lesion_radius_mm.pow(2).mul(np.pi).mean())
    if len(free):
        fa = free.psum * PX_MM ** 2
        out["lesion_free"] = {"n_images": int(len(free)), "false_area_mm2_mean": float(fa.mean()),
                              "false_area_mm2_median": float(fa.median()), "false_area_mm2_sd": float(fa.std()),
                              "mean_p": float(free.psum.sum() / free.n.sum()),
                              "frac_max_p_ge_0.5": float((free.pmax >= 0.5).mean()),
                              "mean_true_lesion_area_mm2": mean_lesion_area_mm2,
                              "false_over_lesion_area": float(fa.mean() / mean_lesion_area_mm2)}
    if boot:
        out["_boot"] = {"Wb": Wb, "W": W, "lr": lr}
    return out


def per_image_reliability(hists, stats, v, cn):
    """Barfoot-style: per image, observed vs mean p in coarse log bins; distribution over images."""
    edges = np.array([0, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0])
    pmid = 1 / (1 + np.exp(-(EDGES[:-1] + EDGES[1:]) / 2))
    lab = np.clip(np.searchsorted(edges, pmid, side="right") - 1, 0, len(edges) - 2)
    s = stats[(stats.view == v) & (stats.cal == cn) & (stats.set == "W")]
    gaps = {j: [] for j in range(len(edges) - 1)}
    for k, lp in zip(s.idx, s.lesion_present):
        h = hists[(v, cn, "W", int(k))]
        for j in range(len(edges) - 1):
            m = lab == j
            n = h[0][m].sum()
            if n > 0:
                gaps[j].append(h[2][m].sum() / n - h[1][m].sum() / n)
    return [{"p_bin": [float(edges[j]), float(edges[j + 1])], "n_images": len(g),
             "median_obs_minus_pred": float(np.median(g)) if g else None,
             "iqr": [float(np.percentile(g, 25)), float(np.percentile(g, 75))] if g else None,
             "frac_images_abs_gap_gt_0.05": float((np.abs(g) > 0.05).mean()) if g else None}
            for j, g in gaps.items()]


def plot_reliability(rel, path, title):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for (cn, r), col in zip(rel.items(), ["#888888", "#1f77b4", "#2ca02c", "#d62728"]):
        x, yv = np.array(r["mean_p"]), np.array(r["obs"])
        ax.plot(x, np.maximum(yv, 1e-8), "o-", ms=3, color=col, label=cn)
        if "obs_ci95_lo" in r:
            ax.fill_between(x, np.maximum(r["obs_ci95_lo"], 1e-8), np.maximum(r["obs_ci95_hi"], 1e-8), color=col, alpha=0.15)
    lim = [1e-7, 0.1]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(lim), ax.set_ylim(1e-8, 1)
    ax.set_xlabel("mean predicted p (bin)"), ax.set_ylabel("observed lesion-pixel frequency")
    ax.set_title(title, fontsize=9), ax.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(path, dpi=130), plt.close(fig)


def strata_table(stats, cands_full, best_thr, meta, v="full"):
    """Lesion-level FNR at the 1 FP/image threshold + lesion-pixel mean p and floor per stratum."""
    rows = []
    for cn in CALS:
        W = stats[(stats.view == v) & (stats.cal == cn) & (stats.set == "W")].set_index("idx")
        les = W[W.lesion_present == 1].join(meta[["lesion_radius_mm", "lesion_density", "breast_density", "dose_pct"]])
        floor = float(W[W.lesion_present == 0].psum.sum() / W[W.lesion_present == 0].n.sum())
        thr = best_thr[cn]["thr"]
        hit = best_thr[cn]["best_hit"]
        les["detected"] = [hit.get(k, -np.inf) >= thr if thr is not None else False for k in les.index]
        for keys, grp in les.groupby(["lesion_radius_mm", "lesion_density", "breast_density", "dose_pct"]):
            rows.append({"cal": cn, "radius_mm": keys[0], "lesion_density": keys[1], "breast_density": keys[2],
                         "dose_pct": keys[3], "n_lesions": len(grp), "fnr_at_1fp": float(1 - grp.detected.mean()),
                         "mean_lesion_px_p": float(grp.psum_les.sum() / grp.n_les.sum()),
                         "median_image_mean_lesion_p": float(grp.pmean_les.median()),
                         "background_floor_mean_p": floor,
                         "lesion_over_floor": float(grp.psum_les.sum() / grp.n_les.sum() / floor)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- driver
def run_maps(meta, sal, geoms, cal_views, test_sets, tag, fit_cache_name):
    z = meta.z.to_numpy()
    all_cal = set().union(*[view_images(cv) if isinstance(cv, str) else cv for cv in cal_views.values()])
    t0 = time.time()
    S = collect_fit_samples(meta, sal, geoms, all_cal, z)
    print(f"fit samples {len(S['L'])} ({S['y'].sum():.0f} lesion px) in {time.time() - t0:.0f}s", flush=True)
    fits, calibs = {}, {}
    for v, cv in cal_views.items():
        imgs = view_images(cv) if isinstance(cv, str) else cv
        keep = meta.index[meta.image.isin(imgs)].to_numpy()
        fit, iso = fit_map_calibrators(S, z, keep)
        fits[v] = fit
        calibs[v] = Calib(fit, iso)
        print(v, json.dumps(fit), flush=True)
    stats, hists, cands = evaluate_maps(meta, sal, geoms, calibs, test_sets)
    return fits, stats, hists, cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--holdout-tag", default="holdout_ld1")
    ap.add_argument("--skip-holdout", action="store_true")
    ap.add_argument("--holdout-only", action="store_true", help="add the hold-out block to an existing results JSON")
    a = ap.parse_args()
    out = EXP / "results"
    out.mkdir(parents=True, exist_ok=True)
    meta, sal, geoms = load_preds(a.tag)
    if a.holdout_only:
        f = out / f"msynth_results_{a.tag}.json"
        R = json.loads(f.read_text())
        R["holdout_ld1"] = holdout(meta, sal, geoms, a.holdout_tag)
        f.write_text(json.dumps(R, indent=1, default=float))
        print("added holdout_ld1 to", f, flush=True)
        return
    R = {"tag": a.tag, "Q_background_subsample": Q, "fine_bins": NB, "bx_dilation_px": DIL, "n_boot": NBOOT}

    # ---- stage 2
    R["image_level"] = image_level(meta, out)
    print(json.dumps(R["image_level"]["p10"], indent=1)[:2000], flush=True)

    # ---- stage 3
    test_sets = {v: view_images(tv) for v, (cv, tv) in VIEWS.items()}
    fits, stats, hists, cands = run_maps(meta, sal, geoms, {v: cv for v, (cv, tv) in VIEWS.items()}, test_sets, a.tag, "main")
    R["map_fits"] = fits
    stats.to_csv(out / "map_per_image_stats.csv", index=False, float_format="%.6g")
    cands.to_csv(out / "froc_candidates.csv", index=False, float_format="%.6g")
    R["maps"], rel_all = {}, {}
    for v in VIEWS:
        R["maps"][v], rel_all[v] = {}, {}
        for cn in CALS:
            sm = summarise_view(stats, hists, v, cn, meta, boot=True)
            bo = sm.pop("_boot")
            S_ = stats[(stats.view == v) & (stats.cal == cn) & (stats.set == "W")]
            H_ph = []
            ph_names = np.unique(S_.phantom_id)
            for p_ in ph_names:
                H_ph.append(sum(hists[(v, cn, "W", int(k))] for k in S_.idx[S_.phantom_id == p_]))
            H_ph = np.stack(H_ph)
            Wb_ph = np.random.default_rng(SEED).multinomial(len(ph_names), np.full(len(ph_names), 1 / len(ph_names)), size=NBOOT).astype(float)
            sm["reliability_p_lt_0.1"] = low_p_reliability(H_ph, Wb=Wb_ph)
            rel_all[v][cn] = sm["reliability_p_lt_0.1"]
            sm["per_image_reliability"] = per_image_reliability(hists, stats, v, cn)
            fr, best_hit = froc(cands[(cands.view == v) & (cands.cal == cn)], S_, meta)
            sm["froc"] = fr
            sm["_best_hit"] = best_hit
            sm["_bo"] = bo
            R["maps"][v][cn] = sm
        plot_reliability(rel_all[v], out / f"reliability_lowp_{v}.png", f"test_{v}: W pixels p<0.1, 20 equal-mass bins, phantom bootstrap 95%")

    # ---- paired comparisons (W NLL, Brier, area ratio) on every view; P3 uses p10
    R["paired"] = {}
    for v in VIEWS:
        M = R["maps"][v]
        Wd = {cn: M[cn]["_bo"]["W"] for cn in CALS}
        Wb = M["raw"]["_bo"]["Wb"]
        idx = Wd["raw"].index
        n = Wd["raw"].n.loc[idx].to_numpy()
        def boot_ratio(cn, col):
            return (Wb @ Wd[cn][col].loc[idx].to_numpy()) / (Wb @ n)
        comp = {}
        b0_best = min(("aff", "iso"), key=lambda c: M[c]["W"]["nll"])
        for a_, b_ in [("B1", "aff"), ("B1", "iso"), ("aff", "raw"), ("iso", "raw"), ("B1", "raw"), ("iso", "aff")]:
            r_ = {}
            for col in ("nll", "brier"):
                xa, xb = boot_ratio(a_, col), boot_ratio(b_, col)
                pa, pb = M[a_]["W"][col], M[b_]["W"][col]
                rel = 1 - xa / xb
                r_[col] = {"a": pa, "b": pb, "rel_reduction": 1 - pa / pb, "rel_reduction_ci95": ci_from(rel),
                           "p_two_sided": boot_p(rel)}
            # area ratio: median |log ratio|, bootstrap over phantoms
            la, lb = np.abs(M[a_]["_bo"]["lr"]), np.abs(M[b_]["_bo"]["lr"])
            les_ph = Wd[a_].loc[la.index].phantom_id.to_numpy()
            Wl = phantom_boot_index(les_ph, n=NBOOT)
            def wmed(x, w):
                o = np.argsort(x)
                cw = np.cumsum(w[o])
                return x[o][np.searchsorted(cw, cw[-1] / 2)]
            ra = np.array([wmed(la.to_numpy(), w) for w in Wl])
            rb = np.array([wmed(lb.to_numpy(), w) for w in Wl])
            cut = 1 - ra / rb
            r_["median_abs_log_area_ratio"] = {"a": float(np.median(la)), "b": float(np.median(lb)),
                                               "rel_cut": float(1 - np.median(la) / np.median(lb)),
                                               "rel_cut_ci95": ci_from(cut)}
            comp[f"{a_}_vs_{b_}"] = r_
        comp["b0_best_by_nll"] = b0_best
        R["paired"][v] = comp

    # ---- strata (full view, cal on full cal) + FROC thresholds at 1 FP/image
    thr = {cn: {"thr": R["maps"]["full"][cn]["froc"]["1"]["threshold"], "best_hit": R["maps"]["full"][cn]["_best_hit"].to_dict()}
           for cn in CALS}
    st = strata_table(stats, cands, thr, meta)
    st.to_csv(out / "strata_full_test.csv", index=False, float_format="%.6g")
    R["strata"] = {"file": "results/strata_full_test.csv", "view": "full (cal.csv -> test.csv)",
                   "fnr_by_cal": {cn: {"min": float(g.fnr_at_1fp.min()), "max": float(g.fnr_at_1fp.max())}
                                  for cn, g in st.groupby("cal")}}

    # ---- hold-out (ld1.0) variant
    if not a.skip_holdout and (EXP / "preds" / a.holdout_tag / "msynth.npz").exists():
        R["holdout_ld1"] = holdout(meta, sal, geoms, a.holdout_tag)

    for v in VIEWS:
        for cn in CALS:
            for k in ("_bo", "_best_hit"):
                R["maps"][v][cn].pop(k, None)
    (out / f"msynth_results_{a.tag}.json").write_text(json.dumps(R, indent=1, default=float))
    print("wrote", out / f"msynth_results_{a.tag}.json", flush=True)


def holdout(meta_main, sal_main, geoms_main, htag):
    """ld1.0 hold-out: calibrators fit on full cal without ld1.0 lesion images; scored on ld1.0 test lesions
    (plus all lesion-free test images for the floor/FROC), for the hold-out model and the main model."""
    out = {}
    cal_all = pd.read_csv(MAN / "cal.csv")
    cal_keep = set(cal_all[~((cal_all.lesion_present == 1) & (cal_all.lesion_density == 1.0))].image)
    test_all = pd.read_csv(MAN / "test.csv")
    test_keep = set(test_all[(test_all.lesion_present == 0) | (test_all.lesion_density == 1.0)].image)
    cal_df = cal_all[cal_all.image.isin(cal_keep)]
    out["cal_set"] = {"images": len(cal_df), "lesion_present": int(cal_df.lesion_present.sum()),
                      "lesion_density_left": sorted(cal_df[cal_df.lesion_present == 1].lesion_density.unique().tolist()),
                      "note": "full cal minus ld1.0 lesion-present images"}
    for name, (meta, sal, geoms) in {"holdout_model": load_preds(htag), "main_model": (meta_main, sal_main, geoms_main)}.items():
        fits, stats, hists, cands = run_maps(meta, sal, geoms, {"ho": cal_keep}, {"ho": test_keep}, htag, "ho")
        r = {"fits": fits["ho"]}
        ti = meta.image.isin(test_keep).to_numpy()
        y = meta.lesion_present.to_numpy()[ti]
        r["image_auroc_ld1_vs_free"] = float(roc_auc_score(y, meta.z.to_numpy()[ti]))
        for cn in CALS:
            sm = summarise_view(stats, hists, "ho", cn, meta, boot=False)
            S_ = stats[(stats.view == "ho") & (stats.cal == cn) & (stats.set == "W")]
            fr, best_hit = froc(cands[cands.cal == cn], S_, meta)
            les = S_[S_.lesion_present == 1]
            thr = fr["1"]["threshold"]
            det = [best_hit.get(k, -np.inf) >= thr if thr is not None else False for k in les.idx]
            sm["froc"] = fr
            sm["lesion_fnr_at_1fp"] = float(1 - np.mean(det))
            sm["mean_lesion_px_p"] = float(les.psum_les.sum() / les.n_les.sum())
            free = S_[S_.lesion_present == 0]
            sm["background_floor_mean_p"] = float(free.psum.sum() / free.n.sum())
            r[cn] = sm
        stats.to_csv(EXP / "results" / f"holdout_ld1_{name}_per_image_stats.csv", index=False, float_format="%.6g")
        out[name] = r
    return out


if __name__ == "__main__":
    main()
