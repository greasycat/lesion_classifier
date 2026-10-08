# purpose:     round-2 arm A test-time harmonizer H3 (plan 1a, design A.toml [harmonizer]): (1) fix the constant C of the
#              polarity-preserving inverse r = exp(C x^(1/gamma)) - 1 from M-SYNTH train only (C = log(1 + R), R = median
#              over 200 train images of the breast-pixel 99.5 / 0.5 percentile ratio) and the M-SYNTH train reference
#              breast-pixel moments (skewness, log Pearson kurtosis; per image, then mean and sd over images); (2) choose
#              gamma per site from the grid {0.5, 0.75, 1, 1.5, 2, 3} on the UNLABELLED P-pools only (P-CBIS = CBIS
#              Mass-Train, P-CMMD = CMMD adapt half; 300 images each, seed 0, labels never read) by minimising
#              d(gamma) = ((skew_pool - skew_ref) / sd_skew_ref)^2 + ((logkurt_pool - logkurt_ref) / sd_logkurt_ref)^2 of the
#              pool-mean moments of H3(gamma) images; (3) sanity: push M-SYNTH test_p10 through the forward curve T at the
#              chosen gamma (s = vmax / (e^C - 1)), apply H3, score A2_L5
# expectation: design: the sanity PxAP returns to within 5% of the unperturbed A2_L5 test_p10 PxAP; if it does not, H3 is
#              not an inverse of the declared curve and C3 is reported with that caveat. No test image and no label of any
#              real image is read here
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2A/h3.json (+ .meta.toml).
Run:  uv run python scripts/r2a/a_h3.py
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[2]
for d in ("r2a", "r2"):
    sys.path.insert(0, str(PROJECT / "scripts" / d))
sys.path.insert(0, str(PROJECT / "scripts"))
import aeval as E  # noqa: E402
import aphys  # noqa: E402
import r2core as rc  # noqa: E402
from aeval import acore  # noqa: E402
from common.config import dataset_dir  # noqa: E402

EXP = E.EXP
GRID = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
N_POOL, N_REF = 300, 200
PB = "scripts/r2a/a_h3.py"


def sub(v, n=200000):
    return v[:: max(1, len(v) // n)]


def ref_one(rel):
    raw = acore.load_msynth(rel)
    bm = acore.load_mask(acore.breast_mask_path(rel))
    v = sub(raw[bm].astype(np.float64))
    lo, hi = np.percentile(v, [0.5, 99.5])
    sk, lk = aphys.breast_moments(v)
    return float(hi / max(lo, 1e-6)), sk, lk


def real_frame(job):
    """Phase-0 frame (r2core): flip, crop, resample to 0.085 mm, rotate, breast mask."""
    path, spacing = job
    img = rc.read_image(path)
    g, crop, _ = rc.frame_geom(img, spacing)
    cr = cv2.resize(crop.astype(np.float32), (g["nw"], g["nh"]), interpolation=cv2.INTER_AREA if g["s"] < 1 else cv2.INTER_LINEAR)
    cr = np.ascontiguousarray(np.rot90(cr, -1))
    return cr, rc.breast_mask(cr)


def pool_one(args):
    job, C = args
    cr, bm = real_frame(job)
    out = []
    for g in GRID:
        r = aphys.h3(cr, bm, g, C)
        out.append(aphys.breast_moments(sub(r[bm].astype(np.float64))))
    return out


def pool_jobs(site, n=N_POOL):
    if site == "cbis":
        man = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "mass_train.csv")[["image"]]
        sp = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "spacing.csv").set_index("image").spacing_mm
        man = man[man.image.map(sp).notna()].reset_index(drop=True)   # images without a recovered DDSM spacing cannot be framed
        root = dataset_dir("cbis_ddsm")
        man = man.iloc[np.sort(np.random.default_rng(0).choice(len(man), n, replace=False))]
        return [(str(root / im), float(sp[im])) for im in man.image]
    man = pd.read_csv(PROJECT / "manifests" / "cmmd" / "p_cmmd.csv")[["image", "pixel_spacing_mm"]]
    root = dataset_dir("cmmd")
    man = man.iloc[np.sort(np.random.default_rng(0).choice(len(man), n, replace=False))]
    return [(str(root / r.image), float(r.pixel_spacing_mm)) for r in man.itertuples()]


def choose(mom, ref):
    """mom: (n_img, n_grid, 2) -> gamma index minimising the moment distance of the pool means."""
    m = mom.mean(0)
    d = ((m[:, 0] - ref["skew_mean"]) / ref["skew_sd"]) ** 2 + ((m[:, 1] - ref["logkurt_mean"]) / ref["logkurt_sd"]) ** 2
    return int(np.argmin(d)), d


class Sanity(Dataset):
    def __init__(self, df, gamma, C):
        self.df, self.g, self.C = df.reset_index(drop=True), gamma, C

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        raw, bm, lm = acore.load_row(self.df.iloc[i])
        st = aphys.image_stats(raw, bm)
        s = st["vmax"] / np.expm1(self.C)
        t = {**aphys.identity_theta(), "s_rel": s / st["vmax"], "gamma": self.g}
        y = np.where(bm, aphys.curve(np.where(bm, raw, 0).astype(np.float64), t, st["vmax"]), 0).astype(np.float32)
        r = aphys.h3(y, bm, self.g, self.C)
        x, bg = acore.standardise(r, bm)
        return i, x, bg, bm, lm


def main():
    t0 = time.time()
    tr = pd.read_csv(E.MAN / "a2_train.csv")
    refimg = tr.image.iloc[np.sort(np.random.default_rng(0).choice(len(tr), N_REF, replace=False))].tolist()
    with Pool(16) as p:
        rr = p.map(ref_one, refimg)
    rr = np.array(rr)
    R = float(np.median(rr[:, 0]))
    C = float(np.log1p(R))
    ref = {"n_images": N_REF, "ratio_p995_p005_median": R, "C": C,
           "skew_mean": float(rr[:, 1].mean()), "skew_sd": float(rr[:, 1].std()),
           "logkurt_mean": float(rr[:, 2].mean()), "logkurt_sd": float(rr[:, 2].std())}
    print("reference", ref, f"{time.time() - t0:.0f}s", flush=True)
    out = {"grid": GRID, "reference_msynth_train": ref, "sites": {}}
    for site in ("cbis", "cmmd"):
        jobs = pool_jobs(site)
        with Pool(16) as p:
            mom = np.array(p.map(pool_one, [(j, C) for j in jobs]))
        k, d = choose(mom, ref)
        raw_m = mom.mean(0)
        out["sites"][site] = {"pool": "P-CBIS (CBIS Mass-Train images with a recovered DDSM spacing)" if site == "cbis" else "P-CMMD (adapt half)",
                              "n_images": len(jobs), "gamma": GRID[k], "distance_by_gamma": dict(zip(map(str, GRID), d.tolist())),
                              "pool_mean_skew_by_gamma": dict(zip(map(str, GRID), raw_m[:, 0].tolist())),
                              "pool_mean_logkurt_by_gamma": dict(zip(map(str, GRID), raw_m[:, 1].tolist()))}
        print(site, out["sites"][site]["gamma"], d.round(2), f"{time.time() - t0:.0f}s", flush=True)
    # ---- sanity on M-SYNTH test_p10 with A2_L5
    net, _ = acore.build("centre", ckpt=E.EXP_C / "checkpoints" / "a2" / "best.pt")
    net = net.cuda().eval()
    iso = E.iso_from_json(json.loads((EXP / "a2_iso_p10.json").read_text()))
    test = pd.read_csv(E.MAN / "test_p10.csv")
    ref_px = json.loads((E.EXP_C / "results_msynth.json").read_text())["results"]["test_p10"]["maps"]["A2_L5"]["pxap"]
    out["sanity"] = {"A2_L5_test_p10_pxap_unperturbed": ref_px}
    for g in sorted({out["sites"][s]["gamma"] for s in out["sites"]}):
        H = 0
        dl = DataLoader(Sanity(test, g, C), batch_size=None, num_workers=16, collate_fn=lambda x: x, prefetch_factor=2)
        for i, x, bg, bm, lm in dl:
            z = acore.infer_image({"centre": net}, x, bg, None)["centre"]
            _, h = E.score(E.l5_map(z, "p10", x.shape, iso), bm, lm)
            H = H + h
        px = E.CA.pxap(H)
        out["sanity"][f"gamma_{g}"] = {"pxap_forward_then_H3": px, "rel_diff": abs(px - ref_px) / ref_px,
                                       "within_5pct": bool(abs(px - ref_px) / ref_px <= 0.05)}
        print("sanity", g, out["sanity"][f"gamma_{g}"], flush=True)
    out["minutes"] = (time.time() - t0) / 60
    (EXP / "h3.json").write_text(json.dumps(out, indent=1))
    E.sidecar(EXP / "h3.json", "H3 harmonizer: constant C and reference moments from M-SYNTH train, gamma per site chosen on the "
              "unlabelled P-pools, forward-then-H3 sanity on M-SYNTH test_p10", "sanity PxAP within 5% of A2_L5 unperturbed", PB)


if __name__ == "__main__":
    main()
