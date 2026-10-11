# purpose:     round-2 arm A shared in-silico scoring: the round-1 M-SYNTH metric functions (scripts/patch_msynth/
#              calib_eval.py pixel_stats / lesion_box / pxap / phantom bootstrap) wrapped for maps computed on the fly,
#              the A2-family map builders (L4 = analytic shift + bilinear, L5 = isotonic on the L4 logit), isotonic fits
#              from cell-logit histograms, and loaders for the Phase-C (r2C, read only) A1/A2 cell logits
# expectation: with the r2C A2 logits and the A2 p10 isotonic refit here, A2_L5 on test_p10 reproduces the Phase-C numbers
#              (W NLL 0.003287, PxAP 0.645) to within 1% relative (checked by the callers); otherwise no arm-A number is
#              comparable with Phase C
# created:     2026-10-04
"""Helpers only; imported by a_s0.py, a_h3.py, a_infer.py, a_msynth_eval.py."""

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "patch_msynth"))
import acore  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CA = _load("calib_eval_A", PROJECT / "scripts" / "patch_msynth" / "calib_eval.py")
MAN = PROJECT / "manifests" / "msynth"
EXP = Path(os.environ.get("R2A_EXP", PROJECT / "experiments" / "mammography-lesion-classification-r2A"))  # env override = smoke tests only
EXP_C = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
DEV, EPS, NB = "cuda", CA.EPS, CA.NB
RA = json.loads((acore.EXP / "results" / "msynth_results.json").read_text())
F_PIX = float(RA["f_pix"])
P_FULL_A2 = float(pd.read_csv(MAN / "a2_cal.csv").lesion_present.mean())
PREV = {"p10": 0.10, "p50": 0.50, "full": P_FULL_A2}
CAL_VIEW = {"p10": "a2_cal_p10", "p50": "a2_cal_p50", "full": "a2_cal"}


def lg(p):
    return float(np.log(p) - np.log1p(-p))


def shift(level):
    return lg(F_PIX * PREV[level]) - lg(0.5)


def l4_map(z, level, shape):
    """Cell logits (h, w) -> L4 probability map on `shape` (analytic shift to the view's declared prevalence)."""
    zt = torch.as_tensor(np.asarray(z), device=DEV).double()
    return acore.upsample_cells(torch.sigmoid(zt + shift(level)), shape).clamp(EPS, 1 - EPS)


def logit_up(z, shape):
    zt = torch.as_tensor(np.asarray(z), device=DEV).float()
    up = torch.nn.functional.interpolate(zt[None, None], size=(zt.shape[0] * acore.OS, zt.shape[1] * acore.OS),
                                         mode="bilinear", align_corners=False)[0, 0]
    return up[:shape[0], :shape[1]]


def l5_map(z, level, shape, iso):
    return CA.iso_apply(iso, l4_map(z, level, shape))


def fit_iso(hist):
    it = CA.iso_from_hist(hist)
    it["n_px"], it["n_lesion_px"] = float(hist[0].sum()), float(hist[1].sum())
    return it


def iso_jsonable(it):
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in it.items()}


def iso_from_json(d):
    return {k: (np.asarray(v, np.float64) if k in ("x", "y") else v) for k, v in d.items()}


def load_r2c_logits():
    d = np.load(EXP_C / "preds" / "msynth.npz")
    return {"image": d["image"], "A1": d["A1_s100"], "A2": d["A2_s100"]}


def score(p, bm, lm, want_hist=True):
    """Round-1 per-image stats of map p (torch, image shape) over W = breast and Bx = lesion box dilated 8 mm & breast."""
    b = torch.as_tensor(bm, device=DEV)
    y = torch.as_tensor(lm, device=DEV)
    st, h = CA.pixel_stats(p[b], y[b], hist=want_hist)
    rec = {f"W_{k}": st[k] for k in ("n", "n_les", "nll", "brier", "psum", "psum_les")}
    pw = p[b]
    rec["topN_mean"] = float(torch.topk(pw, min(CA.TOPN, len(pw))).values.mean())
    if lm.any():
        r0, r1, c0, c1 = CA.lesion_box(lm)
        bx = torch.zeros_like(b)
        bx[r0:r1, c0:c1] = True
        bx &= b
        sb, _ = CA.pixel_stats(p[bx], y[bx], hist=False)
        rec.update({f"Bx_{k}": sb[k] for k in ("n", "n_les", "nll", "brier", "psum", "psum_les")})
    return rec, h


def pxap_boot(H, Wb):
    """H: (n_unit, 3, NB) hists, Wb: (B, n_unit) bootstrap weights -> point, replicates."""
    point = CA.pxap(H.sum(0))
    n = Wb @ H[:, 0, :]
    pos = Wb @ H[:, 2, :]
    o = np.arange(NB)[::-1]
    tp, nn = np.cumsum(pos[:, o], 1), np.cumsum(n[:, o], 1)
    P = tp / np.maximum(nn, 1)
    R = tp / np.maximum(pos.sum(1, keepdims=True), 1)
    dR = np.diff(np.concatenate([np.zeros((len(R), 1)), R], 1), axis=1)
    return point, (dR * P).sum(1)


def ratio_reps(per, phs, Wb, num, den):
    """per-image rows -> phantom sums -> bootstrap replicate ratios sum(num)/sum(den)."""
    ag = np.zeros((len(phs), 2))
    for p_, g in per.groupby("phantom_id"):
        ag[phs[p_]] = [g[num].sum(), g[den].sum()]
    return float(ag[:, 0].sum() / ag[:, 1].sum()), (Wb @ ag[:, 0]) / (Wb @ ag[:, 1])


def area_ratio_median(per):
    les = per[per.lesion_present == 1]
    if not len(les):
        return None
    return float(np.exp(np.median(np.log(les.W_psum / les.W_n_les))))


def sidecar(path, purpose, expectation, produced_by):
    Path(str(path) + ".meta.toml").write_text(
        f'purpose     = "{purpose}"\nexpectation = "{expectation}"\ncreated     = 2026-10-04\nproduced_by = "{produced_by}"\n')
