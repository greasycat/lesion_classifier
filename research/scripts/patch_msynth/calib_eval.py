# purpose:     arm A map ladder and every M-SYNTH metric: builds L0-L5 (+L3b, L4em, p05 direct-fit
#              comparators) from the saved net outputs, fits isotonic/BCTS only on cal views, measures the
#              BCTS-bias vs analytic-prior mechanism, Saerens EM / BBSE prior recovery, then pixel NLL/Brier
#              (W, Bx, All, edge band), ACE/aECE, per-image area ratio and reliability, lesion-free stats,
#              p<0.1 reliability, PxAP, FROC, image AUROC, strata, paired phantom bootstrap + Holm, A vs B,
#              and the ld1.0 hold-out
# expectation: pre-registered in designs/A.toml (P1-P6). The mechanism is refuted (R1) if the BCTS bias
#              slope on logit(pi_t) is outside [0.8, 1.2] or T drifts >20%; (R2) if L4 W NLL is >15% worse
#              than L5 or its p<0.1 reliability misses the band in >3/10 bins; (R5) if calibrated GMIC (B)
#              matches or beats L5 on pixel NLL and Brier at p<=0.2
# created:     2026-10-03
"""Design A evaluation (designs/A.toml).

Ladder (view v with declared image prevalence p; pi_pix(p) = p*f_pix, pi_win(p) = p*f_win from cal masks):
  L0   Wu windows, uniform footprint averaging of sigmoid(z)
  L1   L0 with z + logit(pi_win) - logit(0.5) per window
  L2   L1 with Hann stitching
  L3   isotonic on the L2 map's breast pixels (fit on cal view)
  L3b  per-window BCTS sigmoid(a z + b) (fit on cal-view windows), Hann stitch, no refit
  L4   centre-pixel FCN, sigmoid(z + logit(pi_pix) - logit(0.5)) per cell, bilinear upsampling
  L5   isotonic on the L4 map (fit on cal view)
  L4em L4 with BCTS(cal_p50 cells) and pi estimated by Saerens EM on the unlabelled cal view cells
p05 rule: L3/L3b/L5 primary = cal_p20 fit moved to p05 by the analytic log-prior shift; *_d = direct cal_p05.
Pixel sets: W = breast pixels; Bx = lesion box dilated 8 mm (94 px) & breast (lesion images only);
All = every image pixel (L2, L3 with all lattice windows; L4, L5); Edge = 0-2 mm band outside the mask.
Probabilities are clamped to [1e-7, 1-1e-7] (as arm B). Fine histograms: 4,096 logit bins on [-17, 17].

Run:  uv run python scripts/patch_msynth/calib_eval.py [--tag main] [--skip-holdout] [--holdout-only]
"""

import argparse
import json
import time

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from acore import (EXP, EXP_B, MAN, OS, PX_MM, SHAPE, declared_priors, lattice, load_mask, breast_mask_path,
                   logit, stitch_windows, upsample_cells, view_prevalence, window_sets)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEV = "cuda"
VIEWS = {"p05": ("cal_p05", "test_p05"), "p10": ("cal_p10", "test_p10"), "p20": ("cal_p20", "test_p20"),
         "p50": ("cal_p50", "test_p50"), "full": ("cal", "test")}
EPS = 1e-7
NB = 4096
EDGES = np.linspace(-17, 17, NB + 1)
EDGES_T = torch.tensor(EDGES[1:-1], device=DEV, dtype=torch.float32)
DIL = int(round(8 / PX_MM))
EDGE_PX = int(round(2 / PX_MM))
NBOOT, SEED = 2000, 0
TOPN = int(round(np.pi * (5.0 / PX_MM) ** 2))
COARSE = np.array([0, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0])
COARSE_T = torch.tensor(COARSE[1:-1], device=DEV, dtype=torch.float64)
BASE_MAPS = ["L0", "L1", "L2", "L3", "L3b", "L4", "L5", "L4em"]
ALL_SET_MAPS = ["L2", "L3", "L4", "L5"]
RR, CC = lattice(SHAPE)
CELL_R, CELL_C = np.arange(47) * OS + 16, np.arange(94) * OS + 16


def maps_for(v):
    return BASE_MAPS + (["L3_d", "L3b_d", "L5_d"] if v == "p05" else [])


def sig(x):
    return 1 / (1 + np.exp(-x))


# ----------------------------------------------------------------------------- data
class Masks(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        bm = load_mask(breast_mask_path(r.image))
        lm = (load_mask(r["mask"]) & bm) if isinstance(r["mask"], str) else np.zeros_like(bm)
        pop, pos = window_sets(bm, lm)
        cr = np.clip(CELL_R, 0, SHAPE[0] - 1)
        ok_r = CELL_R < SHAPE[0]
        cell_in = bm[np.ix_(cr, CELL_C)] & ok_r[:, None]
        cell_y = lm[np.ix_(cr, CELL_C)] & ok_r[:, None]
        return i, bm, lm, pos[np.ix_(RR, CC)], cell_in, cell_y


def mask_loader(df, workers=12):
    return DataLoader(Masks(df), batch_size=None, num_workers=workers, collate_fn=lambda x: x, prefetch_factor=4)


def load_preds(tag):
    d = np.load(EXP / "preds" / f"{tag}.npz")
    meta = pd.concat([pd.read_csv(MAN / "cal.csv"), pd.read_csv(MAN / "test.csv")], ignore_index=True)
    assert (meta.image.to_numpy() == d["image"]).all()
    out = {"centre": d["centre"]}
    if "wu" in d and np.isfinite(d["wu"]).any():
        out["wu"], out["wu_pop"] = d["wu"], d["wu_pop"]
    return meta, out


def view_images(name):
    return set(pd.read_csv(MAN / f"{name}.csv").image)


# ----------------------------------------------------------------------------- fitting helpers
def fit_bcts_torch(z, y, w=None, iters=50):
    """Weighted logistic fit p = sigmoid(a z + b), Newton on GPU. z, y: (n,); w: (R, n) or None -> (R, 2)."""
    z, y = z.double(), y.double()
    if w is None:
        w = torch.ones(1, len(z), device=z.device, dtype=torch.float64)
    R = w.shape[0]
    th = torch.zeros(R, 2, device=z.device, dtype=torch.float64)
    th[:, 0] = 1.0
    X = torch.stack([z, torch.ones_like(z)], 1)  # n x 2
    W = w.sum(1, keepdim=True)
    for _ in range(iters):
        s = th[:, :1] * z[None] + th[:, 1:]
        p = torch.sigmoid(s)
        g = ((w * (p - y[None])) @ X) / W                    # R x 2
        h = w * p * (1 - p)                                 # R x n
        H = torch.einsum("rn,ni,nj->rij", h, X, X) / W[:, :, None] + 1e-9 * torch.eye(2, device=z.device, dtype=torch.float64)
        step = torch.linalg.solve(H, g)
        th = th - step
        if step.abs().max() < 1e-9:
            break
    return th


def iso_from_hist(h):
    """Isotonic regression on fine logit-bin centres (weights = counts) -> (x thresholds, y thresholds)."""
    n, sy = h
    ok = n > 0
    x = ((EDGES[:-1] + EDGES[1:]) / 2)[ok]
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x, sy[ok] / n[ok], sample_weight=n[ok])
    return {"x": ir.X_thresholds_.astype(np.float64), "y": ir.y_thresholds_.astype(np.float64),
            "n_steps": int(len(np.unique(ir.y_thresholds_)))}


def iso_apply(iso, p):
    x = torch.tensor(iso["x"], device=DEV)
    yv = torch.tensor(iso["y"], device=DEV)
    L = torch.log(p) - torch.log1p(-p)
    j = torch.searchsorted(x, L.contiguous()).clamp(1, len(x) - 1)
    x0, x1, y0, y1 = x[j - 1], x[j], yv[j - 1], yv[j]
    t = ((L - x0) / (x1 - x0).clamp_min(1e-12)).clamp(0, 1)
    return (y0 + t * (y1 - y0)).clamp(EPS, 1 - EPS)


def shift_p(p, d):
    return torch.sigmoid(torch.log(p) - torch.log1p(-p) + d).clamp(EPS, 1 - EPS)


def logit_hist(p, y):
    lg = (torch.log(p) - torch.log1p(-p)).float()
    k = torch.bucketize(lg, EDGES_T)
    return torch.stack([torch.bincount(k, minlength=NB).double(),
                        torch.bincount(k, weights=y.double(), minlength=NB)]).cpu().numpy()


# ----------------------------------------------------------------------------- map ladder
class Ladder:
    def __init__(self, f_pix, f_win, P):
        self.f_pix, self.f_win, self.P = f_pix, f_win, P
        self.iso, self.bcts_win, self.cell50, self.em = {}, {}, None, {}

    def pi_pix(self, v):
        return view_prevalence(v) * self.f_pix

    def pi_win(self, v):
        return view_prevalence(v) * self.f_win

    def sh_pix(self, v):
        return float(logit(self.pi_pix(v)) - logit(0.5))

    def sh_win(self, v):
        return float(logit(self.pi_win(v)) - logit(0.5))

    def wu_inputs(self, k, allwin=False):
        z = torch.from_numpy(self.P["wu"][k]).to(DEV).double()
        pop = torch.from_numpy(self.P["wu_pop"][k]).to(DEV)
        return z, (torch.ones_like(pop) if allwin else pop)

    def build(self, k, v, names, allwin=False):
        """dict name -> clamped float64 probability map (H, W) on GPU."""
        out = {}
        need_wu = any(n in names for n in ("L0", "L1", "L2", "L3", "L3b", "L3_d", "L3b_d"))
        if need_wu and "wu" in self.P:
            z, val = self.wu_inputs(k, allwin)
            z = torch.nan_to_num(z, nan=0.0)
            if "L0" in names:
                out["L0"] = stitch_windows(torch.sigmoid(z), val, SHAPE, "uniform")
            if "L1" in names:
                out["L1"] = stitch_windows(torch.sigmoid(z + self.sh_win(v)), val, SHAPE, "uniform")
            if any(n in names for n in ("L2", "L3", "L3_d")):
                out["L2"] = stitch_windows(torch.sigmoid(z + self.sh_win(v)), val, SHAPE, "hann")
            for n in ("L3b", "L3b_d"):
                if n in names:
                    src = "p20" if (v == "p05" and n == "L3b") else v
                    a, b = self.bcts_win[src]
                    d = self.sh_win(v) - self.sh_win(src)
                    out[n] = stitch_windows(torch.sigmoid(a * z + b + d), val, SHAPE, "hann")
            if "L3" in names or "L3_d" in names:
                if v == "p05":
                    l2_20 = stitch_windows(torch.sigmoid(z + self.sh_win("p20")), val, SHAPE, "hann").clamp(EPS, 1 - EPS)
                    if "L3" in names:
                        out["L3"] = shift_p(iso_apply(self.iso[("L2", "p20")], l2_20),
                                            float(logit(self.pi_pix("p05")) - logit(self.pi_pix("p20"))))
                    if "L3_d" in names:
                        out["L3_d"] = iso_apply(self.iso[("L2", "p05")], out["L2"].clamp(EPS, 1 - EPS))
                else:
                    out["L3"] = iso_apply(self.iso[("L2", v)], out["L2"].clamp(EPS, 1 - EPS))
        zc = torch.from_numpy(self.P["centre"][k]).to(DEV).double()
        if any(n in names for n in ("L4", "L5", "L5_d")):
            out["L4"] = upsample_cells(torch.sigmoid(zc + self.sh_pix(v)), SHAPE)
            if "L5" in names or "L5_d" in names:
                if v == "p05":
                    l4_20 = upsample_cells(torch.sigmoid(zc + self.sh_pix("p20")), SHAPE).clamp(EPS, 1 - EPS)
                    if "L5" in names:
                        out["L5"] = shift_p(iso_apply(self.iso[("L4", "p20")], l4_20),
                                            float(logit(self.pi_pix("p05")) - logit(self.pi_pix("p20"))))
                    if "L5_d" in names:
                        out["L5_d"] = iso_apply(self.iso[("L4", "p05")], out["L4"].clamp(EPS, 1 - EPS))
                else:
                    out["L5"] = iso_apply(self.iso[("L4", v)], out["L4"].clamp(EPS, 1 - EPS))
        if "L4em" in names and self.cell50 is not None:
            a, b = self.cell50
            d = float(logit(self.em[v]["pi_em"]) - logit(self.em["pi_src"]))
            out["L4em"] = upsample_cells(torch.sigmoid(a * zc + b + d), SHAPE)
        return {n: out[n].clamp(EPS, 1 - EPS) for n in names if n in out}


# ----------------------------------------------------------------------------- cal pass: fits + mechanism
def cal_pass(meta, P, lad, cal_sets):
    cal_all = set().union(*cal_sets.values())
    df = meta[meta.image.isin(cal_all)]
    hists = {}
    win_rows, cell_rows = [], []
    t0 = time.time()
    for n_done, (i, bm, lm, lat_pos, cell_in, cell_y) in enumerate(mask_loader(df)):
        r = df.iloc[i]
        k = r.name
        if "wu" in P:
            pop = P["wu_pop"][k]
            win_rows.append(pd.DataFrame({"k": k, "z": P["wu"][k][pop], "y": lat_pos[pop].astype(np.int8)}))
        cell_rows.append(pd.DataFrame({"k": k, "z": P["centre"][k][cell_in], "y": cell_y[cell_in].astype(np.int8)}))
        b = torch.from_numpy(bm).to(DEV)
        y = torch.from_numpy(lm).to(DEV)[b]
        for v, imgs in cal_sets.items():
            if r.image not in imgs:
                continue
            names = (["L2"] if "wu" in P else []) + ["L4"]
            M = lad.build(k, v, names)
            for n, p in M.items():
                h = logit_hist(p[b], y)
                hists[(n, v)] = hists.get((n, v), 0) + h
        if (n_done + 1) % 300 == 0:
            print(f"  cal {n_done + 1}/{len(df)} {time.time() - t0:.0f}s", flush=True)
    W = pd.concat(win_rows, ignore_index=True) if win_rows else None
    C = pd.concat(cell_rows, ignore_index=True)
    return hists, W, C


def mechanism(meta, lad, W, C, cal_sets):
    """BCTS (a = 1/T, b) per cal view for windows (Wu) and cells (centre), bias vs analytic prior, phantom
    bootstrap of the slope; Saerens EM and BBSE prior recovery on unlabelled cal-view cells."""
    res = {}
    ph_all = meta.phantom_id.to_numpy()
    for name, S, prior in (("wu_window", W, lad.pi_win), ("centre_cell", C, lad.pi_pix)):
        if S is None:
            continue
        uph, inv = np.unique(ph_all[S.k.to_numpy()], return_inverse=True)
        rng = np.random.default_rng(SEED)
        cnt = rng.multinomial(len(uph), np.full(len(uph), 1 / len(uph)), size=NBOOT)  # NBOOT x n_ph
        zt = torch.tensor(S.z.to_numpy(), device=DEV)
        yt = torch.tensor(S.y.to_numpy(), device=DEV)
        fits, boots = {}, {}
        for v in ("p50", "p20", "p10", "p05", "full"):
            m = np.isin(meta.image.to_numpy()[S.k.to_numpy()], list(cal_sets[v]))
            mt = torch.tensor(m, device=DEV)
            th = fit_bcts_torch(zt[mt], yt[mt])[0].cpu().numpy()
            pi_emp = float(S.y.to_numpy()[m].mean())
            fits[v] = {"a": float(th[0]), "T": float(1 / th[0]), "b": float(th[1]), "n": int(m.sum()),
                       "n_pos": int(S.y.to_numpy()[m].sum()), "empirical_prevalence": pi_emp,
                       "analytic_pi_t": float(prior(v)), "analytic_logit_pi_t": float(logit(prior(v))),
                       "analytic_shift": float(logit(prior(v)) - logit(0.5))}
            bb = []
            inv_m = inv[m]
            for c0 in range(0, NBOOT, 100):
                w = torch.tensor(cnt[c0:c0 + 100][:, inv_m], device=DEV, dtype=torch.float64)
                bb.append(fit_bcts_torch(zt[mt], yt[mt], w).cpu().numpy())
            boots[v] = np.concatenate(bb)
        xs = np.array([fits[v]["analytic_logit_pi_t"] for v in ("p50", "p20", "p10")])
        bs = np.array([fits[v]["b"] for v in ("p50", "p20", "p10")])
        slope, icpt = np.polyfit(xs, bs, 1)
        bsl = np.array([np.polyfit(xs, [boots[v][j, 1] for v in ("p50", "p20", "p10")], 1) for j in range(NBOOT)])
        Ts = np.array([fits[v]["T"] for v in ("p50", "p20", "p10")])
        res[name] = {"fits": fits, "regression_b_on_logit_pi_t": {
            "views": ["cal_p50", "cal_p20", "cal_p10"], "slope": float(slope), "intercept": float(icpt),
            "slope_ci95": [float(np.percentile(bsl[:, 0], 2.5)), float(np.percentile(bsl[:, 0], 97.5))],
            "intercept_ci95": [float(np.percentile(bsl[:, 1], 2.5)), float(np.percentile(bsl[:, 1], 97.5))]},
            "T_range": [float(Ts.min()), float(Ts.max())], "T_max_rel_drift": float(Ts.max() / Ts.min() - 1),
            "b_ci95": {v: [float(np.percentile(boots[v][:, 1], 2.5)), float(np.percentile(boots[v][:, 1], 97.5))] for v in boots},
            "T_ci95": {v: [float(np.percentile(1 / boots[v][:, 0], 2.5)), float(np.percentile(1 / boots[v][:, 0], 97.5))] for v in boots}}
        if name == "wu_window":
            for v in VIEWS:
                lad.bcts_win[v] = (fits[v]["a"], fits[v]["b"])
        else:
            lad.cell50 = (fits["p50"]["a"], fits["p50"]["b"])
    # EM / BBSE on cells after BCTS on cal_p50
    a, b = lad.cell50
    q_all = sig(a * C.z.to_numpy() + b)
    img = meta.image.to_numpy()[C.k.to_numpy()]
    m50 = np.isin(img, list(cal_sets["p50"]))
    pi_src = float(C.y.to_numpy()[m50].mean())
    yhat50 = q_all[m50] >= 0.5
    y50 = C.y.to_numpy()[m50] == 1
    tpr, fpr = float(yhat50[y50].mean()), float(yhat50[~y50].mean())
    em = {"pi_src": pi_src, "bbse_tpr": tpr, "bbse_fpr": fpr}
    for v in VIEWS:
        m = np.isin(img, list(cal_sets[v]))
        q = q_all[m]
        pi = pi_src
        for it in range(1000):
            num = pi / pi_src * q
            post = num / (num + (1 - pi) / (1 - pi_src) * (1 - q))
            new = float(post.mean())
            if abs(new - pi) < 1e-12:
                break
            pi = new
        bbse = (float((q >= 0.5).mean()) - fpr) / (tpr - fpr)
        true = float(C.y.to_numpy()[m].mean())
        em[v] = {"pi_em": pi, "em_iters": it + 1, "pi_bbse": bbse, "pi_true_cells": true, "pi_analytic": float(lad.pi_pix(v)),
                 "em_over_true": pi / true if true > 0 else None, "bbse_over_true": bbse / true if true > 0 else None,
                 "em_within_factor_1.5": bool(true > 0 and 1 / 1.5 <= pi / true <= 1.5)}
    lad.em = em
    res["prior_estimation"] = em
    return res


# ----------------------------------------------------------------------------- test pass
def lesion_box(lm):
    ys, xs = np.nonzero(lm)
    return max(ys.min() - DIL, 0), ys.max() + 1 + DIL, max(xs.min() - DIL, 0), xs.max() + 1 + DIL


def pixel_stats(p, y, hist=True):
    yf = y.double()
    lp, l1p = torch.log(p), torch.log1p(-p)
    e = -(yf * lp + (1 - yf) * l1p)
    br = (p - yf) ** 2
    n_les = int(y.sum())
    st = {"n": int(len(p)), "n_les": n_les, "nll": float(e.sum()), "brier": float(br.sum()),
          "nll_les": float(e[y].sum()) if n_les else 0.0, "nll_bg": float(e[~y].sum()),
          "brier_les": float(br[y].sum()) if n_les else 0.0, "brier_bg": float(br[~y].sum()),
          "psum": float(p.sum()), "psum_les": float(p[y].sum()) if n_les else 0.0,
          "pmax": float(p.max()) if len(p) else 0.0, "pmean_les": float(p[y].mean()) if n_les else np.nan,
          "pmax_les": float(p[y].max()) if n_les else np.nan}
    h = None
    if hist:
        lg = (lp - l1p).float()
        k = torch.bucketize(lg, EDGES_T)
        h = torch.stack([torch.bincount(k, minlength=NB).double(), torch.bincount(k, weights=p, minlength=NB),
                         torch.bincount(k, weights=yf, minlength=NB)]).cpu().numpy()
        kc = torch.bucketize(p, COARSE_T)
        cb = torch.stack([torch.bincount(kc, minlength=9).double(), torch.bincount(kc, weights=p, minlength=9),
                          torch.bincount(kc, weights=yf, minlength=9)]).cpu().numpy()
        for j in range(9):
            st[f"cb{j}_n"], st[f"cb{j}_p"], st[f"cb{j}_y"] = cb[0, j], cb[1, j], cb[2, j]
    return st, h


def candidates(p, bm_t, maxc=20):
    q = torch.where(bm_t, p, torch.zeros_like(p)).float()[None, None]
    q = F.avg_pool2d(F.pad(q, (0, 0, 0, 4)), 8)
    mx = F.max_pool2d(q, 15, 1, 7)
    ok = (q == mx) & (q > 0)
    ii, jj = torch.nonzero(ok[0, 0], as_tuple=True)
    s = q[0, 0, ii, jj]
    o = torch.argsort(s, descending=True)[:maxc]
    return [(float(s[t]), int(ii[t]) * 8 + 4, int(jj[t]) * 8 + 4) for t in o]


def test_pass(meta, lad, test_sets, has_wu):
    all_test = set().union(*test_sets.values())
    df = meta[meta.image.isin(all_test)]
    rows, phist, agg, cands, scores = [], {}, {}, [], []
    ph_index = {v: {p: j for j, p in enumerate(sorted(meta[meta.image.isin(s)].phantom_id.unique()))} for v, s in test_sets.items()}
    t0 = time.time()
    for n_done, (i, bm, lm, _, _, _) in enumerate(mask_loader(df)):
        r = df.iloc[i]
        k = r.name
        b = torch.from_numpy(bm).to(DEV)
        yfull = torch.from_numpy(lm).to(DEV)
        sets = {"W": b}
        if lm.any():
            r0, r1, c0, c1 = lesion_box(lm)
            bx = torch.zeros_like(b)
            bx[r0:r1, c0:c1] = True
            sets["Bx"] = bx & b
            ed = cv2.dilate(lm.astype(np.uint8), np.ones((2 * EDGE_PX + 1, 2 * EDGE_PX + 1), np.uint8)) > 0
            sets["Edge"] = torch.from_numpy(ed & ~lm & bm).to(DEV)
        area = int(lm.sum())
        for v, imgs in test_sets.items():
            if r.image not in imgs:
                continue
            names = [n for n in maps_for(v) if has_wu or not n.startswith(("L0", "L1", "L2", "L3"))]
            M = lad.build(k, v, names)
            Mall = lad.build(k, v, [n for n in ALL_SET_MAPS if n in names], allwin=True) if has_wu else \
                {n: M[n] for n in ALL_SET_MAPS if n in M}
            pj = ph_index[v][r.phantom_id]
            for n, p in M.items():
                for sname, msk in sets.items():
                    st, h = pixel_stats(p[msk], yfull[msk], hist=sname != "Edge")
                    st.update(view=v, map=n, set=sname, idx=int(k), image=r.image, phantom_id=r.phantom_id,
                              lesion_present=int(r.lesion_present), lesion_area_px=area)
                    rows.append(st)
                    if h is not None:
                        key = (v, n, sname)
                        if key not in phist:
                            phist[key] = np.zeros((len(ph_index[v]), 3, NB))
                        phist[key][pj] += h
                pw = p[b]
                top = torch.topk(pw, min(TOPN, len(pw))).values
                scores.append({"view": v, "map": n, "idx": int(k), "image": r.image, "phantom_id": r.phantom_id,
                               "lesion_present": int(r.lesion_present), "topN_mean": float(top.mean()), "max_p": float(top[0])})
                for s, row_, col_ in candidates(p, b):
                    cands.append((v, n, int(k), s, row_, col_))
            if v in ("p10", "full"):
                for n, p in Mall.items():
                    st, h = pixel_stats(p.reshape(-1), yfull.reshape(-1))
                    key = (v, n, "All")
                    agg[key] = agg.get(key, 0) + np.array([st["n"], st["nll"], st["brier"], st["n_les"], st["nll_les"]])
        if (n_done + 1) % 200 == 0:
            print(f"  test {n_done + 1}/{len(df)} {time.time() - t0:.0f}s", flush=True)
    stats = pd.DataFrame(rows)
    cands = pd.DataFrame(cands, columns=["view", "map", "idx", "score", "row", "col"])
    return stats, phist, agg, cands, pd.DataFrame(scores), ph_index


# ----------------------------------------------------------------------------- summaries
def eq_mass_from_hist(h, nbins):
    n = h[0]
    cum = np.cumsum(n) - n / 2
    lab = np.minimum((cum / n.sum() * nbins).astype(int), nbins - 1)
    out = np.zeros((3, nbins))
    for j in range(3):
        out[j] = np.bincount(lab, weights=h[j], minlength=nbins)
    return out[:, out[0] > 0]


def ace_aece(h, nbins=15):
    if h[0].sum() <= 0:
        return float("nan"), float("nan"), 0
    b = eq_mass_from_hist(h, nbins)
    gap = np.abs(b[2] / b[0] - b[1] / b[0])
    return float(gap.mean()), float((gap * b[0]).sum() / b[0].sum()), int(b.shape[1])


def pxap(h):
    o = np.arange(NB)[::-1]
    tp, n = np.cumsum(h[2][o]), np.cumsum(h[0][o])
    P = tp / np.maximum(n, 1)
    R = tp / max(h[2].sum(), 1)
    return float(np.sum(np.diff(np.r_[0, R]) * P))


def phantom_weights(nph, n=NBOOT, seed=SEED):
    return np.random.default_rng(seed).multinomial(nph, np.full(nph, 1 / nph), size=n).astype(np.float64)


def ci_from(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]


def boot_p(b):
    b = np.asarray(b)
    b = b[np.isfinite(b)]
    n = len(b)
    return float(min(1.0, 2 * min(((b >= 0).sum() + 1) / (n + 1), ((b <= 0).sum() + 1) / (n + 1))))


def low_p_reliability(h_ph, Wb, nbins=10, pmax=0.1):
    lim = np.log(pmax / (1 - pmax))
    keep = EDGES[1:] <= lim + 1e-9
    H = h_ph.sum(0)
    n = np.where(keep, H[0], 0)
    if n.sum() <= 0:
        return {"n_bins_effective": 0, "n_inside": 0, "note": "no pixel with p < 0.1"}
    cum = np.cumsum(n) - n / 2
    lab = np.minimum((cum / n.sum() * nbins).astype(int), nbins - 1)

    def agg(h):
        o = np.zeros((3, nbins))
        for j in range(3):
            o[j] = np.bincount(lab[keep], weights=h[j][keep], minlength=nbins)
        return o
    A = agg(H)
    ok = A[0] > 0
    per = np.stack([agg(h) for h in h_ph])
    bn = Wb @ per[:, 0, :]
    by = Wb @ per[:, 2, :]
    obs = by / np.where(bn > 0, bn, np.nan)
    lo, hi = np.nanpercentile(obs, 2.5, axis=0), np.nanpercentile(obs, 97.5, axis=0)
    mp = A[1] / np.where(A[0] > 0, A[0], np.nan)
    inside = [bool(l_ <= m_ <= h_) for l_, m_, h_ in zip(lo[ok], mp[ok], hi[ok])]
    return {"mean_p": mp[ok].tolist(), "obs": (A[2][ok] / A[0][ok]).tolist(), "n_px": A[0][ok].tolist(),
            "obs_ci95_lo": lo[ok].tolist(), "obs_ci95_hi": hi[ok].tolist(), "inside_band": inside,
            "n_inside": int(sum(inside)), "n_bins_effective": int(ok.sum()),
            "log_ratio_obs_over_pred": np.log(np.maximum(A[2][ok], 1e-12) / A[1][ok]).tolist()}


def froc(c, lesion_meta, n_img, fps=(0.25, 0.5, 1, 2, 4, 8)):
    cen = {k: json.loads(v) for k, v in lesion_meta.lesion_rc.items()}
    rad = (lesion_meta.lesion_radius_mm / PX_MM + 32).to_dict()
    hit = np.array([k in cen and np.hypot(rw - cen[k][0], cl - cen[k][1]) <= rad[k] for k, rw, cl in zip(c.idx, c.row, c.col)], bool)
    c = c.assign(hit=hit)
    best_hit = c[c.hit].groupby("idx").score.max()
    fp_scores = np.sort(c.score[~c.hit].to_numpy())[::-1]
    hs = np.sort(best_hit.to_numpy())[::-1]
    th = np.unique(c.score)[::-1]
    out = {}
    fp = np.searchsorted(-fp_scores, -th, side="right") / n_img
    se = np.searchsorted(-hs, -th, side="right") / max(len(lesion_meta), 1)
    for f in fps:
        j = np.flatnonzero(fp <= f)
        out[str(f)] = {"sens": float(se[j[-1]]) if len(j) else 0.0, "threshold": float(th[j[-1]]) if len(j) else None}
    return out, c


def summarise(stats, phist, scores, v, n, meta, Wb):
    s = stats[(stats.view == v) & (stats["map"] == n)]
    out = {}
    for sname in ("W", "Bx", "Edge"):
        S = s[s.set == sname]
        if not len(S):
            continue
        tot = S[["n", "n_les", "nll", "brier", "nll_les", "nll_bg", "brier_les", "brier_bg", "psum"]].sum()
        o = {"n_px": int(tot.n), "n_lesion_px": int(tot.n_les), "nll": tot.nll / tot.n, "brier": tot.brier / tot.n,
             "nll_lesion_px": tot.nll_les / max(tot.n_les, 1), "nll_background_px": tot.nll_bg / max(tot.n - tot.n_les, 1),
             "sum_p_over_sum_y": float(tot.psum / max(tot.n_les, 1)), "n_images": int(len(S))}
        if sname in ("W", "Bx"):
            H = phist[(v, n, sname)]
            Hs = H.sum(0)
            ace, aece, nbe = ace_aece(Hs)
            o.update(ace15=ace, aece15=aece, ace_effective_bins=nbe, pxap=pxap(Hs))
            # phantom bootstrap of pooled NLL/Brier
            phs = sorted(meta.phantom_id[meta.image.isin(set(stats[(stats.view == v)].image))].unique())
            pj = {p: j for j, p in enumerate(phs)}
            agg = np.zeros((len(phs), 3))
            for p_, g in S.groupby("phantom_id"):
                agg[pj[p_]] = [g.n.sum(), g.nll.sum(), g.brier.sum()]
            Wv = Wb[v]
            o["nll_ci95"] = ci_from((Wv @ agg[:, 1]) / (Wv @ agg[:, 0]))
            o["brier_ci95"] = ci_from((Wv @ agg[:, 2]) / (Wv @ agg[:, 0]))
            W100 = Wv[:100]
            o["nll_ci95_mehrtash_n100"] = ci_from((W100 @ agg[:, 1]) / (W100 @ agg[:, 0]))
            eb = np.array([ace_aece(np.einsum("p,pjk->jk", w, H))[0] for w in Wv[:400]])
            o["ace15_ci95_400boot"] = ci_from(eb)
        out[sname] = o
    W = s[s.set == "W"]
    les, free = W[W.lesion_present == 1], W[W.lesion_present == 0]
    if len(les):
        lr = np.log(les.psum / les.lesion_area_px)
        out["area_ratio"] = {"n_images": int(len(les)), "median_ratio": float(np.exp(np.median(lr))),
                             "iqr_ratio": [float(np.exp(np.percentile(lr, 25))), float(np.exp(np.percentile(lr, 75)))],
                             "median_abs_log_ratio": float(np.median(np.abs(lr))),
                             "frac_within_0.7_1.4": float(((lr >= np.log(0.7)) & (lr <= np.log(1.4))).mean()),
                             "frac_within_0.8_1.25": float(((lr >= np.log(0.8)) & (lr <= np.log(1.25))).mean())}
    if len(free):
        fa = free.psum * PX_MM ** 2
        out["lesion_free"] = {"n_images": int(len(free)), "note": "per-image ECE/ACE undefined (single class)",
                              "per_image_nll_mean": float((free.nll / free.n).mean()),
                              "per_image_brier_mean": float((free.brier / free.n).mean()),
                              "false_area_mm2_mean": float(fa.mean()), "false_area_mm2_median": float(fa.median()),
                              "max_p_median": float(free.pmax.median()), "max_p_p90": float(free.pmax.quantile(0.9)),
                              "frac_max_p_ge_0.5": float((free.pmax >= 0.5).mean()),
                              "mean_true_lesion_area_mm2": float(les.lesion_area_px.mean() * PX_MM ** 2) if len(les) else None}
    # Barfoot-style per-image reliability on coarse p bins
    pir = []
    for j in range(9):
        nn_, pp_, yy_ = W[f"cb{j}_n"].to_numpy(), W[f"cb{j}_p"].to_numpy(), W[f"cb{j}_y"].to_numpy()
        ok = nn_ > 0
        g = yy_[ok] / nn_[ok] - pp_[ok] / nn_[ok]
        pir.append({"p_bin": [float(COARSE[j]), float(COARSE[j + 1])], "n_images": int(ok.sum()),
                    "median_obs_minus_pred": float(np.median(g)) if len(g) else None,
                    "iqr": [float(np.percentile(g, 25)), float(np.percentile(g, 75))] if len(g) else None,
                    "frac_images_abs_gap_gt_0.05": float((np.abs(g) > 0.05).mean()) if len(g) else None})
    out["per_image_reliability"] = pir
    sc = scores[(scores.view == v) & (scores["map"] == n)]
    if sc.lesion_present.nunique() == 2:
        out["image_auroc_topN"] = float(roc_auc_score(sc.lesion_present, sc.topN_mean))
        out["image_auprc_topN"] = float(average_precision_score(sc.lesion_present, sc.topN_mean))
    out["reliability_p_lt_0.1"] = low_p_reliability(phist[(v, n, "W")], Wb[v])
    return out


def paired(stats, v, a, b, sname, Wv, phs, col):
    s = stats[(stats.view == v) & (stats.set == sname)]
    A = s[s["map"] == a].set_index("image")
    B = s[s["map"] == b].set_index("image").loc[A.index]
    pj = {p: j for j, p in enumerate(phs)}
    ag = np.zeros((len(phs), 3))
    for img, ra in A.iterrows():
        j = pj[ra.phantom_id]
        ag[j] += [ra.n, ra[col], B.loc[img, col]]
    xa, xb = (Wv @ ag[:, 1]) / (Wv @ ag[:, 0]), (Wv @ ag[:, 2]) / (Wv @ ag[:, 0])
    pa, pb = ag[:, 1].sum() / ag[:, 0].sum(), ag[:, 2].sum() / ag[:, 0].sum()
    d = xa - xb
    se = d.std()
    rel = 1 - xa / xb
    return {"a": a, "b": b, "set": sname, "metric": col, "value_a": pa, "value_b": pb, "rel_reduction_a_vs_b": 1 - pa / pb,
            "rel_reduction_ci95": ci_from(rel), "diff_ci95": ci_from(d), "p_boot": boot_p(d),
            "p_normal": float(2 * norm.sf(abs((pa - pb) / se))) if se > 0 else 0.0}


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, j in enumerate(o):
        run = max(run, (m - r) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def plot_reliability(rel, path, title):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    cols = {"L0": "#888888", "L2": "#9467bd", "L3": "#ff7f0e", "L3b": "#8c564b", "L4": "#1f77b4", "L5": "#2ca02c", "L4em": "#17becf"}
    for n, r in rel.items():
        if n not in cols or not r.get("n_bins_effective"):
            continue
        x, yv = np.array(r["mean_p"]), np.array(r["obs"])
        lx = np.log(x / (1 - x))
        ly = np.log(np.maximum(yv, 1e-9) / (1 - np.maximum(yv, 1e-9)))
        ax.plot(lx, ly, "o-", ms=3, color=cols[n], label=n)
        lo = np.log(np.maximum(r["obs_ci95_lo"], 1e-9) / (1 - np.maximum(r["obs_ci95_lo"], 1e-9)))
        hi = np.log(np.maximum(r["obs_ci95_hi"], 1e-9) / (1 - np.maximum(r["obs_ci95_hi"], 1e-9)))
        ax.fill_between(lx, lo, hi, color=cols[n], alpha=0.15)
    ax.plot([-16, -2.2], [-16, -2.2], "k--", lw=0.8)
    ax.set_xlabel("logit(mean predicted p) per bin"), ax.set_ylabel("logit(observed lesion-pixel frequency)")
    ax.set_title(title, fontsize=8), ax.legend(fontsize=7)
    fig.tight_layout(), fig.savefig(path, dpi=130), plt.close(fig)


def strata(stats, meta, thr, maps=("L2", "L4", "L5")):
    rows = []
    W = stats[(stats.view == "full") & (stats.set == "W")]
    Bx = stats[(stats.view == "full") & (stats.set == "Bx")]
    for n in maps:
        w = W[W["map"] == n].set_index("idx")
        bx = Bx[Bx["map"] == n].set_index("idx")
        les = w[w.lesion_present == 1].join(meta[["lesion_radius_mm", "lesion_density", "breast_density", "dose_pct"]])
        floor = float(w[w.lesion_present == 0].psum.sum() / w[w.lesion_present == 0].n.sum())
        for keys, g in les.groupby(["lesion_radius_mm", "lesion_density", "breast_density", "dose_pct"]):
            b = bx.loc[g.index]
            rows.append({"map": n, "radius_mm": keys[0], "lesion_density": keys[1], "breast_density": keys[2], "dose_pct": keys[3],
                         "n_lesions": len(g), "mean_lesion_px_p": float(g.psum_les.sum() / g.n_les.sum()),
                         "bx_mean_p": float(b.psum.sum() / b.n.sum()), "bx_observed_lesion_frac": float(b.n_les.sum() / b.n.sum()),
                         "bx_sum_p_over_sum_y": float(b.psum.sum() / b.n_les.sum()),
                         "background_floor_mean_p": floor, "lesion_over_floor": float(g.psum_les.sum() / g.n_les.sum() / floor),
                         "threshold_cal_lesion_free_q95_maxp": thr[n], "fnr": float((g.pmax_les < thr[n]).mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- A vs B
def a_vs_b(stats, R_B, Wb, ph_of_view):
    B = pd.read_csv(EXP_B / "results" / "map_per_image_stats.csv")
    out = {}
    for v in ("p05", "p10", "p20", "p50", "full"):
        best_b = min(("aff", "iso", "B1"), key=lambda c: R_B["maps"][v][c]["W"]["nll"])
        out[v] = {"b_best_by_W_nll": best_b}
        for sname in ("W", "Bx"):
            A = stats[(stats.view == v) & (stats.set == sname) & (stats["map"] == "L5")].set_index("image")
            for c in ("aff", "iso", "B1"):
                b = B[(B.view == v) & (B.set == sname) & (B.cal == c)].set_index("image").loc[A.index]
                n_mismatch = int((b.n.to_numpy() != A.n.to_numpy()).sum())
                phs = ph_of_view[v]
                pj = {p: j for j, p in enumerate(phs)}
                res = {"n_images": int(len(A)), "pixel_count_mismatch_images": n_mismatch}
                for col in ("nll", "brier"):
                    ag = np.zeros((len(phs), 3))
                    for img in A.index:
                        j = pj[A.loc[img, "phantom_id"]]
                        ag[j] += [A.loc[img, "n"], A.loc[img, col], b.loc[img, col]]
                    xa, xb = (Wb[v] @ ag[:, 1]) / (Wb[v] @ ag[:, 0]), (Wb[v] @ ag[:, 2]) / (Wb[v] @ ag[:, 0])
                    pa, pb = ag[:, 1].sum() / ag[:, 0].sum(), ag[:, 2].sum() / ag[:, 0].sum()
                    d = xa - xb
                    res[col] = {"A_L5": pa, "B": pb, "rel_reduction_A_vs_B": 1 - pa / pb, "rel_reduction_ci95": ci_from(1 - xa / xb),
                                "p_boot": boot_p(d), "p_normal": float(2 * norm.sf(abs((pa - pb) / d.std()))) if d.std() > 0 else 0.0}
                out[v][f"{sname}_vs_B_{c}"] = res
        out[v]["pxap_W"] = {"B_" + c: R_B["maps"][v][c]["W"]["pxap"] for c in ("aff", "iso", "B1")}
    return out


# ----------------------------------------------------------------------------- hold-out
def holdout(meta, lad_main, f_pix):
    """ld1.0 dose-100 test lesions vs dose-100 lesion-free test images; L4 (zero fit, 'full' prior) for the
    hold-out net and the main net."""
    out = {}
    test = pd.read_csv(MAN / "test.csv")
    keep = set(test[(test.dose_pct == 100) & ((test.lesion_present == 0) | (test.lesion_density == 1.0))].image)
    df = meta[meta.image.isin(keep)]
    for name, tag in (("holdout_model", "holdout_ld1"), ("main_model", "main")):
        _, P = load_preds(tag)
        lad = Ladder(f_pix, lad_main.f_win, P)
        rows = []
        for i, bm, lm, _, _, _ in mask_loader(df):
            r = df.iloc[i]
            k = r.name
            p = lad.build(k, "full", ["L4"])["L4"]
            b = torch.from_numpy(bm).to(DEV)
            y = torch.from_numpy(lm).to(DEV)
            st, _ = pixel_stats(p[b], y[b], hist=False)
            top = torch.topk(p[b], TOPN).values.mean()
            st.update(image=r.image, lesion_present=int(r.lesion_present), topN=float(top))
            rows.append(st)
        S = pd.DataFrame(rows)
        les, free = S[S.lesion_present == 1], S[S.lesion_present == 0]
        lp = float(les.psum_les.sum() / les.n_les.sum())
        bg = float(free.psum.sum() / free.n.sum())
        out[name] = {"n_ld1_dose100_lesions": int(len(les)), "n_lesion_free_dose100": int(len(free)),
                     "mean_lesion_px_p": lp, "background_mean_p": bg, "lesion_over_background": lp / bg,
                     "median_image_mean_lesion_p": float(les.pmean_les.median()),
                     "image_auroc_topN": float(roc_auc_score(S.lesion_present, S.topN))}
    return out


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--skip-holdout", action="store_true")
    ap.add_argument("--holdout-only", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="pipeline test: restrict views to the first N images (tag smoke)")
    a = ap.parse_args()
    out = EXP / ("results" if not a.smoke else "results_smoke")
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(EXP / "index_masks.csv")
    f_pix, f_win = declared_priors(idx)
    meta, P = load_preds(a.tag)
    lad = Ladder(f_pix, f_win, P)
    resf = out / "msynth_results.json"
    if a.holdout_only:
        R = json.loads(resf.read_text())
        R["holdout_ld1"] = holdout(meta, lad, f_pix)
        resf.write_text(json.dumps(R, indent=1, default=float))
        print(json.dumps(R["holdout_ld1"], indent=1))
        return
    has_wu = "wu" in P
    R = {"tag": a.tag, "f_pix": f_pix, "f_win": f_win, "fine_bins": NB, "bx_dilation_px": DIL, "edge_band_px": EDGE_PX,
         "topN": TOPN, "n_boot": NBOOT, "clamp": [EPS, 1 - EPS],
         "declared_priors": {v: {"p": view_prevalence(v), "pi_t_pix": lad.pi_pix(v), "pi_t_win": lad.pi_win(v),
                                 "shift_pix": lad.sh_pix(v), "shift_win": lad.sh_win(v)} for v in VIEWS}}
    cal_sets = {v: view_images(cv) for v, (cv, tv) in VIEWS.items()}
    test_sets = {v: view_images(tv) for v, (cv, tv) in VIEWS.items()}
    if a.smoke:
        done = set(pd.concat([pd.read_csv(MAN / f"{x}.csv").image[:a.smoke] for x in ("cal_p05", "cal_p10", "cal_p20", "cal_p50", "test_p05", "test_p10", "test_p20", "test_p50")]))
        cal_sets = {v: s_ & done for v, s_ in cal_sets.items()}
        test_sets = {v: s_ & done for v, s_ in test_sets.items()}

    # ---- cal pass: isotonic histograms (L2, L4 per view) + BCTS samples
    t0 = time.time()
    hists, Wsamp, Csamp = cal_pass(meta, P, lad, cal_sets)
    print(f"cal pass {time.time() - t0:.0f}s", flush=True)
    for (n, v), h in hists.items():
        lad.iso[(n, v)] = iso_from_hist(h)
    R["isotonic"] = {f"{n}_{v}": {"n_steps": lad.iso[(n, v)]["n_steps"], "n_px": float(h[0].sum()), "n_lesion_px": float(h[1].sum())}
                     for (n, v), h in hists.items()}
    R["isotonic_full_fit"] = {n: {"x": lad.iso[(n, "full")]["x"].tolist(), "y": lad.iso[(n, "full")]["y"].tolist()}
                              for n in ("L2", "L4") if (n, "full") in lad.iso}
    R["mechanism"] = mechanism(meta, lad, Wsamp, Csamp, cal_sets)
    print(json.dumps(R["mechanism"], indent=1, default=float)[:3000], flush=True)

    # cal-chosen thresholds for strata FNR: 95th percentile of max p over lesion-free cal images (full view)
    thr = {}
    free_cal = meta[meta.image.isin(cal_sets["full"]) & (meta.lesion_present == 0)]
    mx = {n: [] for n in ("L2", "L4", "L5")}
    for i, bm, lm, _, _, _ in mask_loader(free_cal):
        k = free_cal.iloc[i].name
        b = torch.from_numpy(bm).to(DEV)
        M = lad.build(k, "full", [n for n in mx if has_wu or n in ("L4", "L5")])
        for n, p in M.items():
            mx[n].append(float(p[b].max()))
    thr = {n: float(np.percentile(v, 95)) for n, v in mx.items() if v}

    # ---- test pass
    t0 = time.time()
    stats, phist, agg, cands, scores, ph_index = test_pass(meta, lad, test_sets, has_wu)
    print(f"test pass {time.time() - t0:.0f}s", flush=True)
    stats.to_csv(out / "map_per_image_stats.csv", index=False, float_format="%.8g")
    scores.to_csv(out / "image_scores_msynth.csv", index=False, float_format="%.8g")
    Wb = {v: phantom_weights(len(ph_index[v])) for v in VIEWS}
    phs = {v: sorted(ph_index[v], key=lambda p: ph_index[v][p]) for v in VIEWS}
    R["maps"] = {}
    for v in VIEWS:
        R["maps"][v] = {}
        rel = {}
        for n in sorted(stats[stats.view == v]["map"].unique()):
            sm = summarise(stats, phist, scores, v, n, meta, Wb)
            if (v, n, "All") in agg:
                g = agg[(v, n, "All")]
                sm["All"] = {"n_px": int(g[0]), "nll": g[1] / g[0], "brier": g[2] / g[0], "nll_lesion_px": g[4] / max(g[3], 1)}
            R["maps"][v][n] = sm
            rel[n] = sm["reliability_p_lt_0.1"]
        plot_reliability(rel, out / f"reliability_lowp_{v}.png", f"test_{v}: W pixels p<0.1, 10 equal-mass bins, phantom bootstrap 95%")
        print(v, {n: round(R["maps"][v][n]["W"]["nll"], 6) for n in R["maps"][v]}, flush=True)

    # ---- FROC
    for v in VIEWS:
        n_img = len(test_sets[v])
        tv = meta[meta.image.isin(test_sets[v]) & (meta.lesion_present == 1)]
        for n in R["maps"][v]:
            fr, c = froc(cands[(cands.view == v) & (cands["map"] == n)], tv, n_img)
            R["maps"][v][n]["froc"] = fr
            cands.loc[c.index, "hit"] = c.hit
    cands.to_csv(out / "froc_candidates.csv", index=False, float_format="%.6g")

    # ---- paired contrasts + Holm (pre-registered family)
    R_B = json.loads((EXP_B / "results" / "msynth_results_main.json").read_text())
    R["a_vs_b"] = a_vs_b(stats, R_B, Wb, phs)
    pre = []
    R["paired"] = {}
    for v in VIEWS:
        R["paired"][v] = {}
        pairs = [("L4", "L5"), ("L4em", "L5"), ("L4", "L2"), ("L2", "L0"), ("L5", "L3")]
        if has_wu:
            pairs += [("L3b", "L3"), ("L1", "L0")]
        if v == "p05":
            pairs += [("L5", "L5_d"), ("L3", "L3_d")]
        for x, y in pairs:
            for sname in ("W", "Bx"):
                for col in ("nll", "brier"):
                    key = f"{x}_vs_{y}_{sname}_{col}"
                    R["paired"][v][key] = paired(stats, v, x, y, sname, Wb[v], phs[v], col)
        # L3b vs L3 ACE on Bx (P3), phantom bootstrap on per-phantom Bx histograms
        if has_wu:
            Ha, Hb = phist[(v, "L3b", "Bx")], phist[(v, "L3", "Bx")]
            d = np.array([ace_aece(np.einsum("p,pjk->jk", w, Ha))[0] - ace_aece(np.einsum("p,pjk->jk", w, Hb))[0] for w in Wb[v]])
            va, vb = ace_aece(Ha.sum(0))[0], ace_aece(Hb.sum(0))[0]
            R["paired"][v]["L3b_vs_L3_Bx_ace15"] = {"value_a": va, "value_b": vb, "diff": va - vb, "diff_ci95": ci_from(d),
                                                    "p_boot": boot_p(d), "p_normal": float(2 * norm.sf(abs((va - vb) / d.std()))) if d.std() > 0 else 0.0}
    for v in ("p05", "p10", "p20"):
        for sname in ("W", "Bx"):
            for col in ("nll", "brier"):
                pre.append((f"{v}:L4_vs_L5_{sname}_{col}", R["paired"][v][f"L4_vs_L5_{sname}_{col}"]))
                if has_wu:
                    pre.append((f"{v}:L3_vs_L3b_{sname}_{col}", R["paired"][v][f"L3b_vs_L3_{sname}_{col}"]))
                bb = R["a_vs_b"][v]["b_best_by_W_nll"]
                pre.append((f"{v}:L5_vs_B_{bb}_{sname}_{col}", R["a_vs_b"][v][f"{sname}_vs_B_{bb}"][col]))
    adj_n = holm([d["p_normal"] for _, d in pre])
    adj_b = holm([d["p_boot"] for _, d in pre])
    R["holm_family"] = [{"contrast": k, "p_normal": d["p_normal"], "p_boot": d["p_boot"], "holm_p_normal": float(an), "holm_p_boot": float(ab)}
                        for (k, d), an, ab in zip(pre, adj_n, adj_b)]

    # ---- strata (full view)
    st = strata(stats, meta, thr, maps=[n for n in ("L2", "L4", "L5") if n in thr])
    st.to_csv(out / "strata_full_test.csv", index=False, float_format="%.6g")
    R["strata"] = {"file": "results/strata_full_test.csv", "thresholds": thr,
                   "threshold_rule": "95th percentile of max breast-pixel p over lesion-free cal images (full view); lesion missed if max lesion-pixel p < threshold"}
    hard = st[(st.radius_mm == 5) & (st.lesion_density == 1.0) & (st.breast_density == "dense") & (st.dose_pct == 20)]
    R["strata"]["hardest_cell"] = hard.to_dict("records")

    if not a.skip_holdout and (EXP / "preds" / "holdout_ld1.npz").exists():
        R["holdout_ld1"] = holdout(meta, lad, f_pix)
    resf.write_text(json.dumps(R, indent=1, default=float))
    print("wrote", resf, flush=True)


if __name__ == "__main__":
    main()
