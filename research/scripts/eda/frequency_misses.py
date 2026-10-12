# purpose:     exploratory look at the masses the frozen A1 map misses (INbreast, plus M-SYNTH test as the training-
#              distribution reference): do missed and found masses differ in the frequency domain (band-pass lesion
#              contrast per scale, lesion texture energy per scale, local power spectrum and its slope), once lesion
#              size, view and density are accounted for?
# expectation: unknown, exploratory. Candidate patterns: missed real masses carry their contrast at coarser scales than
#              M-SYNTH masses (bigger, smoother), sit in backgrounds with a different spectral slope, or differ in
#              high-frequency texture (Makino 2022: networks lean on high frequencies for masses). n is small (~107
#              INbreast masses, ~26 misses), so this ranks hypotheses; it does not test them
# created:     2026-10-11
"""Frequency-domain EDA of A1 misses. No model is trained, fitted or run: outcomes come from cached cell logits
(INbreast: <inbreast>/derived/a1_scoring/*.npz from score_inbreast.py; M-SYNTH: round-1 arm-A preds/main.npz).

Outcome per lesion (same rule on both datasets, cell grid, 1 cell = 32 px = 2.7 mm): breast cells ranked by logit,
greedy peaks >= 10 mm apart (as score_inbreast places); the lesion's rank = first peak whose cell touches the lesion
mask dilated by 2.7 mm. found3 = rank <= 3. Checked against score_inbreast's place_rank on INbreast.

Features, on the image the model sees (breast-standardised frame at 0.085 mm, chest wall on top):
- bands: difference-of-Gaussians, sigma 1..256 px (0.085..21.8 mm), normalised convolution inside the breast
  (no skin-edge ringing). Per band: snr = (mean lesion - mean ring) / sd ring (blob contrast at that scale);
  erat = log var(lesion + 1 mm margin) / var(ring) (texture energy at that scale). Ring = 1..6 mm outside the lesion.
- spectra: Hann-windowed 256 px (21.8 mm) patch PSDs, radially averaged; lesion patch centred on the lesion, background
  = mean over up to 8 breast patches clear of the lesion. beta = -slope of log PSD vs log f over 0.15-1.5 cyc/mm;
  hf = power fraction above 2 cyc/mm; excess(f) = log PSD lesion / PSD background.

Run:  cd research && PYTHONPATH=../third_party/GMIC uv run --project .. --with pydicom --with scikit-learn \\
        --with scipy --with pandas --with statsmodels python scripts/eda/frequency_misses.py [--reuse]
Out:  per-lesion tables on the data drive (<inbreast>/derived/frequency_eda/; INbreast may not be redistributed) and
      aggregates in experiments/frequency_eda/ (results.json, figures).
"""

import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)

RESEARCH = Path(__file__).resolve().parents[2]
PROD = RESEARCH.parent
sys.path.insert(0, str(PROD))
import msynth_heatmap.core as core  # noqa: E402  (production package: M-SYNTH IO, standardise)

sys.path.insert(1, str(RESEARCH / "scripts" / "r2"))
import r2core as rc  # noqa: E402  (round-2 real frame)
from common.config import dataset_dir  # noqa: E402

IB = dataset_dir("inbreast")
TAB = IB / "derived" / "frequency_eda"
OUT = RESEARCH / "experiments" / "frequency_eda"
A1_MAIN = RESEARCH / "experiments" / "mammography-lesion-classification-r1A" / "preds" / "main.npz"
A1_IB = IB / "derived" / "a1_scoring"

PX = 0.085
OS = 32
SIGMAS = [1, 2, 4, 8, 16, 32, 64, 128, 256]            # band k = G(s_k) - G(s_{k+1}); 8 bands
BAND_MM = [round(s * PX, 3) for s in SIGMAS[:-1]]      # label = inner sigma in mm
PATCH = 256
FREQ = np.fft.fftfreq(PATCH, d=PX)
FR = np.hypot(*np.meshgrid(FREQ, FREQ, indexing="ij"))
FBINS = np.geomspace(1 / (PATCH * PX), 0.5 / PX, 25)
FMID = np.sqrt(FBINS[:-1] * FBINS[1:])
HANN = np.outer(np.hanning(PATCH), np.hanning(PATCH))
MIN_LES_PX = 200


def disk(r_px):
    r = int(round(r_px))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def ncblur(x, bm, s):
    """Normalised Gaussian convolution inside the breast (downsampled for large sigma)."""
    f = 1
    while s / f > 16 and min(x.shape) / (2 * f) > 64:
        f *= 2
    xs, ws = x * bm, bm.astype(np.float32)
    if f > 1:
        sz = (x.shape[1] // f, x.shape[0] // f)
        xs, ws = cv2.resize(xs, sz, interpolation=cv2.INTER_AREA), cv2.resize(ws, sz, interpolation=cv2.INTER_AREA)
    k = int(4 * s / f) * 2 + 1
    num = cv2.GaussianBlur(xs, (k, k), s / f, borderType=cv2.BORDER_CONSTANT)
    den = cv2.GaussianBlur(ws, (k, k), s / f, borderType=cv2.BORDER_CONSTANT)
    g = num / np.maximum(den, 1e-6)
    if f > 1:
        g = cv2.resize(g, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)
    return g


def psd(x, bm, r0, c0):
    p = x[r0:r0 + PATCH, c0:c0 + PATCH].astype(np.float64)
    m = bm[r0:r0 + PATCH, c0:c0 + PATCH]
    p = np.where(m, p, p[m].mean()) - p[m].mean()
    P = np.abs(np.fft.fft2(p * HANN)) ** 2
    idx = np.digitize(FR.ravel(), FBINS) - 1
    ok = (idx >= 0) & (idx < len(FMID))
    return np.bincount(idx[ok], P.ravel()[ok], len(FMID)) / np.maximum(np.bincount(idx[ok], minlength=len(FMID)), 1)


def spec_stats(ps):
    sel = (FMID >= 0.15) & (FMID <= 1.5)
    beta = -np.polyfit(np.log(FMID[sel]), np.log(ps[sel] + 1e-30), 1)[0]
    w = np.diff(FBINS) * FMID        # ring area ~ f df
    hf = float((ps * w)[FMID > 2].sum() / (ps * w).sum())
    return float(beta), hf


def peaks_rank(z, bm, zone):
    """Greedy cell peaks >= 10 mm apart inside the breast; rank of the first peak touching zone (99 if none in 20)."""
    H, W = z.shape
    pad = lambda a: np.pad(a, ((0, H * OS - a.shape[0]), (0, W * OS - a.shape[1])))  # noqa: E731
    cov = pad(bm.astype(np.float32)).reshape(H, OS, W, OS).mean((1, 3))
    hit = pad(zone.astype(np.float32)).reshape(H, OS, W, OS).max((1, 3)) > 0
    zz = np.where(cov > 0.5, z, -np.inf)
    order = np.argsort(zz.ravel())[::-1]
    sep = 10.0 / (OS * PX)
    acc = []
    for o in order:
        if not np.isfinite(zz.flat[o]) or len(acc) >= 20:
            break
        r, c = divmod(int(o), W)
        if all((r - a) ** 2 + (c - b) ** 2 >= sep ** 2 for a, b in acc):
            acc.append((r, c))
            if hit[r, c]:
                return len(acc), float(z[r, c]), float(z[hit].max())
    return 99, float("nan"), float(z[hit & (cov > 0)].max()) if (hit & (cov > 0)).any() else float("nan")


def features(x, bm, les, z, rng):
    """Per connected lesion component: outcome + frequency features."""
    G = [ncblur(x, bm, s) for s in SIGMAS]
    bands = [G[k] - G[k + 1] for k in range(len(SIGMAS) - 1)]
    n, lab, st, cen = cv2.connectedComponentsWithStats(les.astype(np.uint8), connectivity=8)
    allzone = cv2.dilate(les.astype(np.uint8), disk(2.7 / PX)).astype(bool)
    rows = []
    for j in range(1, n):
        L = lab == j
        if L.sum() < MIN_LES_PX:
            continue
        r_eq = float(np.sqrt(L.sum() / np.pi) * PX)
        zone = cv2.dilate(L.astype(np.uint8), disk(2.7 / PX)).astype(bool)
        rank, zpk, zles = peaks_rank(z, bm, zone)
        M = cv2.dilate(L.astype(np.uint8), disk(1 / PX)).astype(bool) & bm
        R = cv2.dilate(L.astype(np.uint8), disk(6 / PX)).astype(bool) & ~M & bm & ~allzone
        d = {"r_eq_mm": r_eq, "rank": rank, "found3": int(rank <= 3), "z_les": zles, "ring_px": int(R.sum()),
             "edge_frac": float((cv2.dilate(L.astype(np.uint8), disk(3 / PX)).astype(bool) & ~bm).sum()
                                / max(L.sum(), 1))}
        for k, b in enumerate(bands):
            sd = float(b[R].std()) if R.sum() > 50 else np.nan
            d[f"snr_b{k}"] = float((b[L].mean() - b[R].mean()) / sd) if sd and sd > 0 else np.nan
            d[f"erat_b{k}"] = float(np.log(b[M].var() / b[R].var())) if R.sum() > 50 and b[R].var() > 0 else np.nan
        d["contrast_raw"] = float((x[L].mean() - x[R].mean()) / x[R].std()) if R.sum() > 50 else np.nan
        # spectra
        H, W = x.shape
        if H < PATCH or W < PATCH:
            rows.append(d)
            continue
        ccol, crow = cen[j]
        r0 = int(np.clip(round(crow) - PATCH // 2, 0, H - PATCH))
        c0 = int(np.clip(round(ccol) - PATCH // 2, 0, W - PATCH))
        pl = psd(x, bm, r0, c0)
        ok = bm & ~cv2.dilate(les.astype(np.uint8), disk(6 / PX)).astype(bool)
        bgs = []
        for _ in range(200):
            a, b_ = rng.integers(0, H - PATCH + 1), rng.integers(0, W - PATCH + 1)
            if ok[a:a + PATCH, b_:b_ + PATCH].mean() > 0.95:
                bgs.append(psd(x, bm, a, b_))
                if len(bgs) == 8:
                    break
        d["beta_les"], d["hf_les"] = spec_stats(pl)
        d["psd_les"] = pl.tolist()
        if bgs:
            pb = np.mean(bgs, 0)
            d["beta_bg"], d["hf_bg"] = spec_stats(pb)
            d["psd_bg"] = pb.tolist()
            d["n_bg"] = len(bgs)
        rows.append(d)
    return rows


# ----------------------------------------------------------------------------- per-dataset jobs
def job_inbreast(r):
    img = rc.read_image(IB / r["image"])
    g, crop, _ = rc.frame_geom(img, r["spacing_mm"])
    cr = cv2.resize(crop.astype(np.float32), (g["nw"], g["nh"]), interpolation=cv2.INTER_AREA if g["s"] < 1 else cv2.INTER_LINEAR)
    cr = np.ascontiguousarray(np.rot90(cr, -1))
    c = np.load(A1_IB / f"{r['file_id']}.npz")
    bm, les, z = c["bm"], c["les"], c["z"]
    assert bm.shape == cr.shape
    x, _ = core.standardise(cr, bm)
    rows = features(x, bm, les, z, np.random.default_rng(int(r["file_id"]) % 2**32))
    for k, d in enumerate(rows):
        d.update(dataset="inbreast", file_id=int(r["file_id"]), patient_id=r["patient_id"], view=r["view"],
                 acr_density=r["acr_density"], split=r["split"], comp=k, n_comp=len(rows))
    return rows


def job_msynth(a):
    r, z = a
    im = core.load_msynth(r["image"])
    bmp = core.MSYNTH / core.breast_mask_path(r["image"])
    bm = cv2.imread(str(bmp), cv2.IMREAD_UNCHANGED) > 0 if bmp.exists() else core.breast_mask(im)
    les = core.load_mask(r["mask"]) & bm
    x, _ = core.standardise(im, bm)
    rows = features(x, bm, les, z, np.random.default_rng(abs(hash(r["image"])) % 2**32))
    for k, d in enumerate(rows):
        d.update(dataset="msynth", image=r["image"], phantom_id=r["phantom_id"], breast_density=r["breast_density"],
                 lesion_radius_mm=r["lesion_radius_mm"], lesion_density=r["lesion_density"], dose_pct=r["dose_pct"],
                 comp=k, n_comp=len(rows))
    return rows


def extract(reuse):
    TAB.mkdir(parents=True, exist_ok=True)
    fi, fm = TAB / "inbreast_lesions.json", OUT / "msynth_lesions.json"
    if reuse and fi.exists() and fm.exists():
        return pd.read_json(fi), pd.read_json(fm)
    D = pd.read_csv(RESEARCH / "manifests" / "inbreast" / "images.csv")
    D = D[D.group == "mass"].to_dict("records")
    T = pd.read_csv(PROD / "manifests" / "msynth" / "test.csv")
    T = T[T.lesion_present == 1]
    A = np.load(A1_MAIN)
    C = A["centre"]
    zi = {p: i for i, p in enumerate(A["image"])}
    mj = [(r, C[zi[r["image"]]].copy()) for r in T.to_dict("records")]
    del C
    with get_context("spawn").Pool(12) as pool:
        ib = [d for rows in pool.imap_unordered(job_inbreast, D) for d in rows]
        print(f"inbreast lesions: {len(ib)}", flush=True)
        ms = [d for rows in pool.imap_unordered(job_msynth, mj, chunksize=4) for d in rows]
        print(f"msynth lesions: {len(ms)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ib, ms = pd.DataFrame(ib), pd.DataFrame(ms)
    ib.to_json(fi)
    ms.to_json(fm)
    return ib, ms


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    ib, ms = extract(ap.parse_args().reuse)
    print(ib.drop(columns=[c for c in ib if c.startswith("psd")]).describe().T.to_string())
