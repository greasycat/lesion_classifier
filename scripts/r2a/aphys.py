# purpose:     round-2 arm A shared code: the forward image-formation chain Phi_theta of design A.toml (scale jitter +
#              pitch emulation -> detector MTF blur + quantum / electronic / structure noise -> monotone polarity-preserving
#              processing: log-gamma curve T, window/level tail clip, film sigmoid, unsharp mask, 8-bit quantisation ->
#              breast standardisation), the matched generic control DR-reg (SyntheX regular DR), the K = 8 fixed seeded
#              draws used by the S0 stress test and the 4b calibrator, per-component isolation, the calcification-probe
#              speck insertion, and the test-time harmonizer H3 (inverse of T, polarity preserving)
# expectation: selftest() passes: (1) the identity theta reproduces A2's crop exactly (same centre, same standardised
#              values) so DR-phys's identity branch is A2; (2) every geometric step keeps the target pixel at crop (240, 240)
#              of the 448 margin crop, i.e. (144, 144) of the 256 crop; (3) T and H3 are monotone increasing (polarity:
#              lesion stays brighter than surround) and H3 inverts T exactly when C = log(1 + vmax / s); (4) the noise
#              injection reproduces the measured variance law (noise_model.json) within 10% on a flat test field.
#              Any failure means DR-phys is not the declared chain and the arm stops
# created:     2026-10-04
"""Arm A physics chain (designs/A.toml Model / [training]).

Declared parameter ranges (never fitted on any real data; written before any arm-A training):
  geometry   z ~ U(0.85, 1.15) anatomy scale (zoom about the target pixel); pitch ~ U(0.05, 0.10) mm: resample the
             0.085 mm image to that pitch (INTER_AREA when shrinking) and back (INTER_LINEAR). Lesion mask warped with
             the image (linear, >= 0.5); the centre label is re-read after the warp.
  detector   MTF: Gaussian blur sigma ~ U(0, 2) px.
             quantum: relative dose d ~ U(0.2, 1.0); added variance c100 * v'^alpha * (1/d - 1) in units of the image's
               breast median (v' = v / median), alpha and c100 from noise_model.json (scripts/r2a/a_noise.py, M-SYNTH dose
               pairs only). Design risk 1: variance is NOT linear in v (alpha ~ 3), so the power law replaces k*v (logged).
             electronic: additive Gaussian, sd = e * median * sqrt(c100), e ~ U(0, 0.5).
             structure (p = 0.3): multiplicative gain field 1 + a * eta, eta = unit-sd Gaussian noise smoothed with sigma
               ~ U(1, 4) mm, a ~ U(0, 0.03).
  processing T(v) = [log(1 + v/s) / log(1 + vmax/s)]^gamma, vmax = 99.9th percentile of breast v, s / vmax log-uniform
             on [1e-3, 10] (4 decades), gamma ~ U(0.5, 2.0).
             W/L: clip the lower a ~ U(0, 0.02) and upper b ~ U(0, 0.02) breast-pixel tails, rescale to [0, 1].
             film sigmoid (p = 0.3): kappa ~ U(3, 10), mu ~ U(0.35, 0.65), normalised to [0, 1].
             unsharp mask (p = 0.5): y + amount * (y - G_sigma(y)), radius r ~ U(1, 8) mm with sigma = r / 2,
               amount ~ U(0, 1.5); then clip to [0, 1].
             8-bit quantisation (p = 0.5).
  standardise non-breast -> 0, then (y - mean) / std over breast pixels. For training crops the mean / std (and the
             vmax, median and W/L percentiles) come from an 8x-downsampled copy of the whole image under the same
             pointwise steps (T, W/L, sigmoid, quantisation); the crop is read with a 96 px margin.
  DR-phys    Phi_theta with probability 0.8 per crop, identity (= A2's crop) otherwise.
  DR-reg     (SyntheX regular DR, probability 0.8 per crop): zoom U(1.0, 1.11) about the target (the '90% crop rescaled',
             kept centred on the target so the centre label is defined), y = clip(v / vmax, 0, 1)^g with g ~ U(0.7, 1.3),
             Gaussian noise sd ~ U(0.005, 0.1) x range (range = 1), non-breast -> 0, standardise as above.
  H3         r = exp(C * x^(1/gamma)) - 1 on x = breast pixels rescaled to [0, 1] by their 0.5 / 99.5 percentiles. This is
             the inverse of T in M-SYNTH polarity (x^(1/gamma) * C = log(1 + v/s)). The design's literal formula
             exp(C - x^(1/gamma)) - 1 would invert the polarity (bright lesion -> dark), contradicting the design's own
             polarity fact, so the polarity-preserving inverse is used (deviation, logged). C = log(1 + R) with R the
             median over M-SYNTH train images of the breast-pixel 99.5 / 0.5 percentile ratio (set in a_h3.py).
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)   # data-loader workers run many processes; OpenCV's own thread pool would oversubscribe the CPU

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "patch_msynth"))
import acore  # noqa: E402

EXP = Path(os.environ.get("R2A_EXP", PROJECT / "experiments" / "mammography-lesion-classification-r2A"))  # env override = smoke tests only
PX = acore.PX_MM
MARGIN = 96
BIG = acore.CROP + 2 * MARGIN          # 448
CTR = acore.TGT + MARGIN               # 240: target position in the margin crop
DS = 8                                 # downsampling factor of the statistics copy
COMPONENTS = ("geom", "mtf", "noise", "curve", "sigmoid", "usm", "quant")
K_DRAWS, DRAW_SEED = 8, 20261004

_NM = None


def noise_model():
    global _NM
    if _NM is None:
        d = json.loads((EXP / "noise_model.json").read_text())
        _NM = {"alpha": float(d["alpha_median"]), "c100": float(d["c100_median"])}
    return _NM


# ----------------------------------------------------------------------------- theta
def sample_theta(rng):
    """One draw of every parameter (gated components carry their parameters even when switched off)."""
    return {
        "z": float(rng.uniform(0.85, 1.15)), "pitch": float(rng.uniform(0.05, 0.10)),
        "mtf": float(rng.uniform(0.0, 2.0)),
        "dose": float(rng.uniform(0.2, 1.0)), "elec": float(rng.uniform(0.0, 0.5)),
        "struct_on": bool(rng.random() < 0.3), "struct_amp": float(rng.uniform(0.0, 0.03)),
        "struct_sigma_mm": float(rng.uniform(1.0, 4.0)),
        "s_rel": float(10 ** rng.uniform(-3.0, 1.0)), "gamma": float(rng.uniform(0.5, 2.0)),
        "wl_lo": float(rng.uniform(0.0, 0.02)), "wl_hi": float(rng.uniform(0.0, 0.02)),
        "sig_on": bool(rng.random() < 0.3), "sig_kappa": float(rng.uniform(3.0, 10.0)), "sig_mu": float(rng.uniform(0.35, 0.65)),
        "usm_on": bool(rng.random() < 0.5), "usm_r_mm": float(rng.uniform(1.0, 8.0)), "usm_amount": float(rng.uniform(0.0, 1.5)),
        "quant_on": bool(rng.random() < 0.5),
        "seed": int(rng.integers(0, 2 ** 31)),
    }


def identity_theta():
    return {"z": 1.0, "pitch": PX, "mtf": 0.0, "dose": 1.0, "elec": 0.0, "struct_on": False, "struct_amp": 0.0,
            "struct_sigma_mm": 1.0, "s_rel": None, "gamma": 1.0, "wl_lo": 0.0, "wl_hi": 0.0, "sig_on": False,
            "sig_kappa": 5.0, "sig_mu": 0.5, "usm_on": False, "usm_r_mm": 1.0, "usm_amount": 0.0, "quant_on": False, "seed": 0}


def fixed_draws(k=K_DRAWS, seed=DRAW_SEED):
    rng = np.random.default_rng(seed)
    return [sample_theta(rng) for _ in range(k)]


def only(theta, comp):
    """theta with every component but `comp` at identity; `comp` is forced on with theta's parameters."""
    t = identity_theta()
    t["seed"] = theta["seed"]
    if comp == "geom":
        t.update(z=theta["z"], pitch=theta["pitch"])
    elif comp == "mtf":
        t["mtf"] = theta["mtf"]
    elif comp == "noise":
        t.update(dose=theta["dose"], elec=theta["elec"], struct_on=True, struct_amp=theta["struct_amp"],
                 struct_sigma_mm=theta["struct_sigma_mm"])
    elif comp == "curve":
        t.update(s_rel=theta["s_rel"], gamma=theta["gamma"], wl_lo=theta["wl_lo"], wl_hi=theta["wl_hi"])
    elif comp == "sigmoid":
        t.update(sig_on=True, sig_kappa=theta["sig_kappa"], sig_mu=theta["sig_mu"])
    elif comp == "usm":
        t.update(usm_on=True, usm_r_mm=theta["usm_r_mm"], usm_amount=theta["usm_amount"])
    elif comp == "quant":
        t["quant_on"] = True
    else:
        raise KeyError(comp)
    return t


def no_geom(theta):
    t = dict(theta)
    t.update(z=1.0, pitch=PX)
    return t


# ----------------------------------------------------------------------------- helpers
def gblur(x, sigma):
    """Gaussian blur; sigma > 8 px is done at 1/4 resolution (downsample, blur sigma/4, upsample)."""
    if sigma <= 0.05:
        return x
    if sigma <= 8:
        return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    h, w = x.shape
    sm = cv2.resize(x, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), sigma / 4, borderType=cv2.BORDER_REFLECT)
    return cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)


def image_stats(raw, bm):
    """Image-level statistics from the 8x-downsampled copy: masked raw copy, its breast mask, median, vmax."""
    v = np.where(bm, raw, 0).astype(np.float32)
    h, w = v.shape
    ds = cv2.resize(v, (max(1, w // DS), max(1, h // DS)), interpolation=cv2.INTER_AREA)
    dm = cv2.resize(bm.astype(np.float32), (max(1, w // DS), max(1, h // DS)), interpolation=cv2.INTER_AREA)
    bmd = dm >= 0.999                    # fully-breast cells only, so the copy's values are breast values
    if bmd.sum() < 50:
        bmd = dm >= 0.5
    vals = ds[bmd]
    med = float(max(np.median(vals), 1e-6))
    vmax = float(max(np.percentile(vals, 99.9), med * 1.01))
    return {"ds": ds, "bmd": bmd, "med": med, "vmax": vmax}


def curve(v, theta, vmax):
    """Pointwise processing curve before W/L. Identity: v / vmax (affine in v, so standardisation removes it)."""
    if theta["s_rel"] is None:
        return v / vmax
    s = float(theta["s_rel"] * vmax)
    y = np.log1p(np.maximum(v, 0) / s) / float(np.log1p(vmax / s))   # Python-float scalars keep float32 arrays float32
    return np.power(np.maximum(y, 0), float(theta["gamma"]))


def wl_levels(y_breast, theta):
    if theta["wl_lo"] <= 0 and theta["wl_hi"] <= 0 and theta["s_rel"] is None:
        return None
    lo, hi = np.percentile(y_breast, [100 * theta["wl_lo"], 100 * (1 - theta["wl_hi"])])
    return float(lo), float(max(hi, lo + 1e-6))


def sigmoid_curve(y, theta):
    k, mu = float(theta["sig_kappa"]), float(theta["sig_mu"])
    s = lambda t: 1 / (1 + np.exp(-t))  # noqa: E731
    a, b = float(s(-k * mu)), float(s(k * (1 - mu)))
    return (s(k * (y - mu)) - a) / (b - a)


def pointwise(v, theta, vmax, wl):
    y = curve(v, theta, vmax)
    if wl is not None:
        y = np.clip((y - wl[0]) / (wl[1] - wl[0]), 0, 1)
    if theta["sig_on"]:
        y = sigmoid_curve(y, theta)
    return y


def quantise(y):
    return np.round(np.clip(y, 0, 1) * 255) / 255


def proc_stats(st, theta):
    """W/L levels and breast mean / std of the processed statistics copy (pointwise steps only)."""
    vb = st["ds"][st["bmd"]].astype(np.float64)
    y0 = curve(vb, theta, st["vmax"])
    wl = wl_levels(y0, theta)
    y = pointwise(vb, theta, st["vmax"], wl)
    if theta["quant_on"]:
        y = quantise(y)
    return wl, float(y.mean()), float(max(y.std(), 1e-5))


# ----------------------------------------------------------------------------- detector + processing on an array
def detector(v, bm, theta, med, rng):
    """v: raw stored values (non-breast already 0). Returns raw with MTF blur and noise."""
    v = v.astype(np.float32)
    if theta["mtf"] > 0.05:
        v = gblur(v, theta["mtf"])
    nm = noise_model()
    if theta["dose"] < 1.0 or theta["elec"] > 0:
        vr = np.maximum(v / med, 0)
        var = nm["c100"] * np.power(vr, nm["alpha"]) * (1.0 / theta["dose"] - 1.0)
        var = var + (theta["elec"] ** 2) * nm["c100"]
        v = v + med * np.sqrt(var).astype(np.float32) * rng.standard_normal(v.shape, dtype=np.float32)
    if theta["struct_on"] and theta["struct_amp"] > 0:
        eta = gblur(rng.standard_normal(v.shape, dtype=np.float32), theta["struct_sigma_mm"] / PX)
        eta /= max(float(eta.std()), 1e-6)
        v = v * (1 + theta["struct_amp"] * eta)
    v = np.maximum(v, 0)
    return np.where(bm, v, 0).astype(np.float32)


def process(v, bm, theta, vmax, wl):
    y = pointwise(v, theta, vmax, wl)
    if theta["usm_on"] and theta["usm_amount"] > 0:
        yb = np.where(bm, y, 0).astype(np.float32)
        y = np.clip(yb + theta["usm_amount"] * (yb - gblur(yb, theta["usm_r_mm"] / 2 / PX)), 0, 1)
    elif wl is not None or theta["sig_on"] or theta["quant_on"]:
        y = np.clip(y, 0, 1)
    if theta["quant_on"]:
        y = quantise(y)
    return np.where(bm, y, 0).astype(np.float32)


# ----------------------------------------------------------------------------- geometry
def warp_crop(raw, bm, lm, r, c, z, vflip, hflip, pitch):
    """448 margin crop with the target pixel (r, c) at (CTR, CTR): zoom z about the target, flips, then pitch emulation.
    Returns raw crop, breast mask, lesion mask (float in [0, 1])."""
    sr, sc = (-1.0 if vflip else 1.0), (-1.0 if hflip else 1.0)
    M = np.array([[sc / z, 0, c - sc * CTR / z], [0, sr / z, r - sr * CTR / z]], np.float32)
    fl = cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
    # masks may come as uint8 {0, 1}: they are scaled to {0, 255} so linear interpolation keeps 8-bit precision
    out = [cv2.warpAffine(raw.astype(np.float32, copy=False), M, (BIG, BIG), flags=fl, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)]
    for m in (bm, lm):
        if m.dtype == np.float32:
            out.append(cv2.warpAffine(m, M, (BIG, BIG), flags=fl, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
        else:
            m8 = m.view(np.uint8) * np.uint8(255) if m.dtype == bool else m   # uint8 input is already {0, 255}
            w = cv2.warpAffine(m8, M, (BIG, BIG), flags=fl, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            out.append(w.astype(np.float32) / 255.0)
    if abs(pitch - PX) > 1e-6:
        f = PX / pitch
        n = max(8, int(round(BIG * f)))
        out = [cv2.resize(cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR),
                          (BIG, BIG), interpolation=cv2.INTER_LINEAR) for a in out]
    return out


def warp_whole(raw, bm, lm, z, pitch):
    """Whole-image scale jitter (resize by z) then pitch emulation; masks warped as uint8 {0, 255} and thresholded at
    0.5 (128)."""
    H, W = raw.shape
    m8 = [bm.view(np.uint8) * np.uint8(255), lm.view(np.uint8) * np.uint8(255)]
    raw = raw.astype(np.float32, copy=False)
    if abs(z - 1) > 1e-6:
        sz = (max(1, int(round(W * z))), max(1, int(round(H * z))))
        it = cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR
        raw = cv2.resize(raw, sz, interpolation=it)
        m8 = [cv2.resize(m, sz, interpolation=it) for m in m8]
    if abs(pitch - PX) > 1e-6:
        h, w = raw.shape
        f = PX / pitch
        sz = (max(1, int(round(w * f))), max(1, int(round(h * f))))
        it = cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR
        down = lambda a: cv2.resize(cv2.resize(a, sz, interpolation=it), (w, h), interpolation=cv2.INTER_LINEAR)  # noqa: E731
        raw, m8 = down(raw), [down(m) for m in m8]
    bm2, lm2 = m8[0] >= 128, m8[1] >= 128
    return raw, bm2, lm2 & bm2


# ----------------------------------------------------------------------------- whole image (S0, 4b, probe)
def apply_whole(raw, bm, lm, theta, rng=None):
    """Phi_theta on a whole M-SYNTH image. Returns (standardised x, bg, bm', lm'). Identity theta returns exactly
    acore.standardise(raw, bm)."""
    if theta["s_rel"] is None and not any(theta[k] for k in ("sig_on", "usm_on", "quant_on", "struct_on")) \
            and theta["mtf"] <= 0.05 and theta["dose"] >= 1.0 and theta["elec"] <= 0 and theta["z"] == 1.0 \
            and abs(theta["pitch"] - PX) < 1e-9:
        x, bg = acore.standardise(raw, bm)
        return x, bg, bm, lm
    rng = rng or np.random.default_rng(theta["seed"])
    raw, bm, lm = warp_whole(np.where(bm, raw, 0).astype(np.float32), bm, lm, theta["z"], theta["pitch"])
    st = image_stats(raw, bm)
    v = detector(np.where(bm, raw, 0), bm, theta, st["med"], rng)
    vb = v[bm][:: max(1, int(bm.sum()) // 400000)].astype(np.float64)
    wl = wl_levels(curve(vb, theta, st["vmax"]), theta)
    y = process(v, bm, theta, st["vmax"], wl)
    x, bg = acore.standardise(y, bm)
    return x, bg, bm, lm


# ----------------------------------------------------------------------------- training crops
def crop_inputs(raw, bm, lm):
    """Per-image float32 inputs for warp_crop (computed once per image, reused by its crops)."""
    return np.where(bm, raw, 0).astype(np.float32), bm.view(np.uint8) * np.uint8(255), lm.view(np.uint8) * np.uint8(255)


def phys_crop(ci, st, r, c, vflip, hflip, theta, rng):
    """One DR-phys 256 crop (target at (144, 144)) and its re-read centre label. ci = crop_inputs(raw, bm, lm)."""
    cr, cb, cl = warp_crop(*ci, r, c, theta["z"], vflip, hflip, theta["pitch"])
    b = cb >= 0.5
    label = float(cl[CTR, CTR] >= 0.5)
    v = detector(np.where(b, cr, 0), b, theta, st["med"], rng)
    wl, m, s = proc_stats(st, theta)
    y = process(v, b, theta, st["vmax"], wl)
    x = (y - m) / s
    return np.ascontiguousarray(x[MARGIN:MARGIN + acore.CROP, MARGIN:MARGIN + acore.CROP]), label


def reg_theta(rng):
    return {"z": float(rng.uniform(1.0, 1.11)), "g": float(rng.uniform(0.7, 1.3)), "sd": float(rng.uniform(0.005, 0.1))}


def reg_crop(ci, st, r, c, vflip, hflip, th, rng):
    """One DR-reg 256 crop (SyntheX regular DR) and its re-read centre label. ci = crop_inputs(raw, bm, lm)."""
    cr, cb, cl = warp_crop(*ci, r, c, th["z"], vflip, hflip, PX)
    b = cb >= 0.5
    label = float(cl[CTR, CTR] >= 0.5)
    y = np.power(np.clip(cr / st["vmax"], 0, 1), th["g"]) + th["sd"] * rng.standard_normal(cr.shape, dtype=np.float32)
    y = np.where(b, y, 0)
    yd = np.power(np.clip(st["ds"][st["bmd"]] / st["vmax"], 0, 1), th["g"])
    x = (y - yd.mean()) / max(float(yd.std()), 1e-5)
    return np.ascontiguousarray(x[MARGIN:MARGIN + acore.CROP, MARGIN:MARGIN + acore.CROP]).astype(np.float32), label


# ----------------------------------------------------------------------------- calcification probe
def insert_specks(raw, bm, rng, cluster_r_mm=5.0, edge_mm=12.0):
    """Insert one cluster of 5-15 bright Gaussian specks (FWHM 0.15-0.4 mm) within a 10 mm-diameter disc at a random
    breast location >= edge_mm from the breast edge. Peak contrast = U(1, 3) x the local dose-100 quantum-noise sd
    (noise_model). Returns new raw, cluster centre (r, c), or None when no location exists."""
    nm = noise_model()
    # image borders count as non-breast (cv2.erode's default border would leave the chest-wall edge un-eroded)
    er = cv2.erode(bm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(edge_mm / PX) + 1,) * 2),
                   borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    cand = np.flatnonzero(er)
    if not len(cand):
        return None
    r0, c0 = np.unravel_index(cand[rng.integers(len(cand))], bm.shape)
    st = image_stats(raw, bm)
    loc = cv2.GaussianBlur(np.where(bm, raw, 0).astype(np.float32), (0, 0), 3)
    out = raw.astype(np.float32).copy()
    n = int(rng.integers(5, 16))
    R = cluster_r_mm / PX
    for _ in range(n):
        rr = R * np.sqrt(rng.random())
        th = 2 * np.pi * rng.random()
        pr = float(np.clip(r0 + rr * np.sin(th), 0, raw.shape[0] - 1))
        pc = float(np.clip(c0 + rr * np.cos(th), 0, raw.shape[1] - 1))
        sig = rng.uniform(0.15, 0.4) / 2.355 / PX
        vloc = max(float(loc[int(round(pr)), int(round(pc))]), 1e-6)
        sd = st["med"] * np.sqrt(nm["c100"] * (vloc / st["med"]) ** nm["alpha"])
        amp = rng.uniform(1.0, 3.0) * sd
        h = int(np.ceil(4 * sig))
        y0, y1 = max(int(pr) - h, 0), min(int(pr) + h + 2, raw.shape[0])
        x0, x1 = max(int(pc) - h, 0), min(int(pc) + h + 2, raw.shape[1])
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out[y0:y1, x0:x1] += amp * np.exp(-((yy - pr) ** 2 + (xx - pc) ** 2) / (2 * sig ** 2))
    return np.where(bm, out, raw), (int(r0), int(c0))


# ----------------------------------------------------------------------------- H3
def h3(cr, bm, gamma, C):
    """Raw-equivalent of a real (for-presentation / film) image: r = exp(C x^(1/gamma)) - 1, x = breast pixels rescaled
    to [0, 1] by their 0.5 / 99.5 percentiles; non-breast -> 0 (acore.standardise then sets them to raw 0 anyway)."""
    v = cr[bm]
    lo, hi = np.percentile(v[:: max(1, len(v) // 400000)], [0.5, 99.5])
    x = np.clip((cr - lo) / max(hi - lo, 1e-6), 0, 1)
    r = np.expm1(C * np.power(x, 1.0 / gamma))
    return np.where(bm, r, 0).astype(np.float32)


def breast_moments(v):
    v = np.asarray(v, np.float64)
    m, s = v.mean(), max(v.std(), 1e-12)
    z = (v - m) / s
    return float((z ** 3).mean()), float(np.log((z ** 4).mean()))


# ----------------------------------------------------------------------------- self-test
def selftest():
    import pandas as pd
    res = {}
    df = pd.read_csv(PROJECT / "manifests" / "msynth" / "a2_train.csv")
    row = df[df.lesion_present == 1].iloc[0]
    raw, bm, lm = acore.load_row(row)
    x, bg = acore.standardise(raw, bm)
    rs, cs = np.nonzero(lm)
    r, c = int(rs[len(rs) // 2]), int(cs[len(cs) // 2])
    # (1)+(2) identity geometry + identity processing reproduces A2's crop (up to the statistics copy for mean/std)
    for vf in (False, True):
        for hf in (False, True):
            a = acore.centre_crop(x, bg, r, c, vf, hf)
            cr, cb, cl = warp_crop(np.where(bm, raw, 0), bm, lm, r, c, 1.0, vf, hf, PX)
            assert cl[CTR, CTR] == 1.0
            m, s = float(raw[bm].mean()), float(raw[bm].std())
            b = cb >= 0.5
            y = (np.where(b, cr, 0) - m) / s
            y = np.where(cb > 0, y, bg)
            d = np.abs(y[MARGIN:MARGIN + 256, MARGIN:MARGIN + 256] - a).max()
            assert d < 1e-3, (vf, hf, d)
    res["identity_crop_equals_A2"] = True
    # warped target stays at the centre under zoom + pitch
    probe = np.zeros_like(raw)
    probe[r, c] = 1.0
    for z in (0.85, 1.15):
        _, _, cl = warp_crop(probe, bm, probe > 0, r, c, z, True, False, PX)
        assert np.unravel_index(int(cl.argmax()), cl.shape) == (CTR, CTR), z
    res["target_fixed_under_zoom"] = True
    # (3) monotone T and exact inverse H3 at C = log(1 + vmax/s)
    v = np.linspace(0, 100, 1001)
    for s_rel, g in ((1e-3, 0.5), (1.0, 1.0), (10.0, 2.0)):
        t = {**identity_theta(), "s_rel": s_rel, "gamma": g}
        y = curve(v, t, 100.0)
        assert np.all(np.diff(y) >= -1e-12)
        C = np.log1p(100.0 / (s_rel * 100.0))
        back = np.expm1(C * np.power(y, 1 / g)) * s_rel * 100.0
        assert np.abs(back - v).max() < 1e-6 * 100, (s_rel, g)
    res["T_monotone_H3_inverse"] = True
    # (4) noise law on a flat field (no blur): measured added variance vs model
    nm = noise_model()
    flat = np.full((512, 512), 3.0, np.float32)
    bmf = np.ones_like(flat, bool)
    t = {**identity_theta(), "dose": 0.25}
    out = detector(flat, bmf, t, 1.0, np.random.default_rng(0))
    want = nm["c100"] * 3.0 ** nm["alpha"] * (1 / 0.25 - 1)
    got = float(out.var())
    assert abs(got / want - 1) < 0.1, (got, want)
    res["noise_law_flat_field"] = {"measured_var": got, "model_var": want}
    # whole-image identity
    xi, bgi, _, _ = apply_whole(raw, bm, lm, identity_theta())
    assert np.array_equal(xi, x)
    print("aphys selftest ok", res)
    return res


if __name__ == "__main__":
    selftest()
