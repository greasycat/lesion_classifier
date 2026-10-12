# purpose:     test-time check of the frequency EDA hypothesis: real INbreast backgrounds have a shallower power spectrum
#              (beta ~2.7) than every M-SYNTH image (~3.6), and small real masses get no response from A1. Re-score
#              INbreast with the frozen A1 after reshaping each image's spectrum toward M-SYNTH's slope ("toward"), and
#              the opposite way as a control ("away"); identity reproduces the cached logits
# expectation: if the slope gap causes the small-mass misses, top-3 recall for masses <= 8 mm rises under "toward" and
#              falls under "away"; if recall does not move, the slope gap is not the cause (or not alone)
# created:     2026-10-11
"""No training or fitting; A1 (models/A1_centre.pt) is run as-is. INbreast per-image rows stay on the data drive.

Transform (on the breast-standardised frame, 0.085 mm): H(f) = (clip(f, 0.15, 1.5) / 0.5) ^ (-d/2) applied in the
Fourier domain (outside-breast pixels zeroed, 256 px zero pad), gain 1 at 0.5 cyc/mm, flat outside 0.15-1.5 cyc/mm.
d = 3.6 - beta_img ("toward"), -(3.6 - beta_img) ("away"), 0 ("identity"); beta_img from up to 16 breast patches.
The result is re-standardised over the breast (mean 0, SD 1) and outside-breast pixels keep A1's own background value.

Scored: per mass, rank of the first top-3 peak touching it (frequency_misses.peaks_rank), by size; image AUROC mass vs
normal with image score = max breast-cell logit
(INbreast only; T-CBIS has no normals). --dataset cbis: T-CBIS Mass-Test, phase-0 lesion table and frame. Paired differences vs identity: 2,000 patient bootstrap replicates.

Run:  cd research && PYTHONPATH=../third_party/GMIC uv run --project .. --with pydicom --with scikit-learn \\
        --with scipy --with pandas python scripts/eda/slope_whitening_test.py
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frequency_misses as fm  # noqa: E402  (frame, psd, spec_stats, peaks_rank; puts the production package on sys.path)
from frequency_misses import core, rc  # noqa: E402

OUT = fm.OUT
TAB = fm.TAB
BETA_T = 3.6
F_LO, F_HI, F_REF = 0.15, 1.5, 0.5
PAD = 256
NBOOT = 2000
CBIS = fm.dataset_dir("cbis_ddsm")
P0 = fm.RESEARCH / "experiments" / "mammography-lesion-classification-r2-phase0"


def to_frame(path, spacing):
    img = rc.read_image(path)
    g, crop, _ = rc.frame_geom(img, spacing)
    cr = cv2.resize(crop.astype(np.float32), (g["nw"], g["nh"]), interpolation=cv2.INTER_AREA if g["s"] < 1 else cv2.INTER_LINEAR)
    return np.ascontiguousarray(np.rot90(cr, -1)), g


def frame(r):
    """INbreast: frame + cached breast mask, lesion union, A1 logits. Lesions = connected components of the union."""
    cr, _ = to_frame(fm.IB / r["image"], r["spacing_mm"])
    c = np.load(fm.A1_IB / f"{r['file_id']}.npz")
    n, lab, _, _ = cv2.connectedComponentsWithStats(c["les"].astype(np.uint8), connectivity=8)
    les = [lab == j for j in range(1, n) if (lab == j).sum() >= fm.MIN_LES_PX] if r["group"] == "mass" else []
    return cr, c["bm"], les, c["z"]


def frame_cbis(r):
    """T-CBIS (round-2 phase-0 frame: DDSM .ics spacing, r2core breast mask); one mask per annotated mass."""
    cr, g = to_frame(CBIS / r["image"], r["spacing_mm"])
    bm = rc.breast_mask(cr)
    les = []
    for mp in r["masks"]:
        m = rc.read_image(CBIS / mp) > 0
        assert tuple(m.shape) == tuple(g["orig_shape"]), (m.shape, g["orig_shape"])
        les.append(rc.mask_to_frame(m, g))
    return cr, bm, les, None


def records(dataset):
    if dataset == "inbreast":
        D = pd.read_csv(fm.RESEARCH / "manifests" / "inbreast" / "images.csv")
        return D[D.group.isin(["mass", "normal"])].reset_index(drop=True).to_dict("records"), frame
    P = pd.read_csv(P0 / "per_lesion_tcbis.csv")          # mis-sized masks already excluded (phase-0 primary)
    recs = [{"file_id": img, "image": img, "patient_id": g.patient_id.iloc[0], "view": g.view.iloc[0], "group": "mass",
             "spacing_mm": float(g.spacing_mm.iloc[0]), "masks": g.mask_file.tolist()}
            for img, g in P.groupby("image", sort=True)]
    return recs, frame_cbis


def beta_img(x, bm, rng, n=16):
    H, W = x.shape
    ps = []
    for _ in range(400):
        a, b = rng.integers(0, H - fm.PATCH + 1), rng.integers(0, W - fm.PATCH + 1)
        if bm[a:a + fm.PATCH, b:b + fm.PATCH].mean() > 0.95:
            ps.append(fm.psd(x, bm, a, b))
            if len(ps) == n:
                break
    return fm.spec_stats(np.mean(ps, 0))[0] if ps else np.nan


def reshape(x, bm, d):
    if d == 0:
        return x
    H, W = x.shape
    a = np.zeros((H + 2 * PAD, W + 2 * PAD), np.float64)
    a[PAD:PAD + H, PAD:PAD + W] = np.where(bm, x, 0.0)
    fy, fx = np.fft.fftfreq(a.shape[0], d=fm.PX), np.fft.rfftfreq(a.shape[1], d=fm.PX)
    f = np.hypot(fy[:, None], fx[None, :])
    g = (np.clip(f, F_LO, F_HI) / F_REF) ** (-d / 2)
    y = np.fft.irfft2(np.fft.rfft2(a) * g, s=a.shape)[PAD:PAD + H, PAD:PAD + W]
    return np.where(bm, y, 0.0).astype(np.float32)


def main(dataset):
    D, load = records(dataset)
    net = core.load_model()
    rows, les_rows = [], []
    for i, r in enumerate(D):
        cr, bm, les, zc = load(r)
        if cr.shape[0] < fm.PATCH or cr.shape[1] < fm.PATCH:
            continue
        x, bg0 = core.standardise(cr, bm)
        seed = int(r["file_id"]) % 2**32 if dataset == "inbreast" else i
        rng = np.random.default_rng(seed)
        b0 = beta_img(x, bm, rng)
        for arm, d in (("identity", 0.0), ("toward", BETA_T - b0), ("away", -(BETA_T - b0))):
            y = reshape(x, bm, d)
            v = y[bm]
            xs = np.where(bm, (y - v.mean()) / max(v.std(), 1e-5), bg0).astype(np.float32)   # outside breast as A1 sees it
            z = core.cell_logits(net, xs, bg0)
            b1 = beta_img(xs, bm, np.random.default_rng(seed)) if arm != "identity" else b0
            cov = np.pad(bm.astype(np.float32), ((0, z.shape[0] * fm.OS - bm.shape[0]), (0, z.shape[1] * fm.OS - bm.shape[1])))
            cov = cov.reshape(z.shape[0], fm.OS, z.shape[1], fm.OS).mean((1, 3))
            rec = {"file_id": r["file_id"], "patient_id": r["patient_id"], "view": r["view"], "group": r["group"],
                   "arm": arm, "d": d, "beta_before": b0, "beta_after": b1, "score": float(z[cov > 0.5].max())}
            if arm == "identity" and zc is not None:
                rec["z_maxdiff_vs_cache"] = float(np.abs(z - zc).max())
            rows.append(rec)
            for j, L in enumerate(les):
                if L.sum():
                    zone = cv2.dilate(L.astype(np.uint8), fm.disk(2.7 / fm.PX)).astype(bool)
                    rank, _, zles = fm.peaks_rank(z, bm, zone)
                    les_rows.append({"file_id": r["file_id"], "patient_id": r["patient_id"], "view": r["view"], "comp": j,
                                     "arm": arm, "r_eq_mm": float(np.sqrt(L.sum() / np.pi) * fm.PX), "rank": rank,
                                     "found3": int(rank <= 3), "z_les": zles})
        if i % 25 == 0:
            print(f"{i}/{len(D)}", flush=True)
    I, L = pd.DataFrame(rows), pd.DataFrame(les_rows)
    tab = TAB if dataset == "inbreast" else OUT          # INbreast rows stay on the data drive; CBIS is public
    sfx = "" if dataset == "inbreast" else "_cbis"
    tab.mkdir(parents=True, exist_ok=True)
    I.to_csv(tab / f"slope_test_images{sfx}.csv", index=False)
    L.to_csv(tab / f"slope_test_lesions{sfx}.csv", index=False)
    summarise(I, L, sfx)


def summarise(I, L, sfx=""):
    L["size_bin"] = pd.cut(L.r_eq_mm, [0, 5, 8, 12, 100], labels=["<=5", "5-8", "8-12", ">12"]).astype(str)
    W = L.pivot_table(index=["file_id", "comp", "patient_id", "size_bin", "r_eq_mm"], columns="arm", values="found3").reset_index()
    S = I.pivot_table(index=["file_id", "patient_id", "group"], columns="arm", values="score").reset_index()
    S["y"] = (S.group == "mass").astype(int)
    rng = np.random.default_rng(0)
    pts = W.patient_id.unique()
    res = {"n_images": int(len(S)), "n_mass_images": int(S.y.sum()), "n_lesions": int(len(W)),
           "identity_z_maxdiff_vs_cache": float(I[I.arm == "identity"].z_maxdiff_vs_cache.max())
           if "z_maxdiff_vs_cache" in I else None,
           "beta": {a: {"before_median": float(g.beta_before.median()), "after_median": float(g.beta_after.median())}
                    for a, g in I.groupby("arm")}}

    def boot(fn):
        ps = S.patient_id.unique()
        out = []
        for _ in range(NBOOT):
            pick = rng.choice(ps, len(ps))
            out.append(fn(pick))
        return np.nanpercentile(out, [2.5, 97.5]).tolist()

    rec = {}
    W = W.merge(L[L.arm == "identity"][["file_id", "comp", "view"]], on=["file_id", "comp"])
    for name, sel in (("all", W), ("le8mm", W[W.r_eq_mm <= 8]), ("gt8mm", W[W.r_eq_mm > 8]),
                      ("cc", W[W.view == "CC"]), ("cc_le8mm", W[(W.view == "CC") & (W.r_eq_mm <= 8)])):
        rec[name] = {"n": int(len(sel))}
        for a in ("identity", "toward", "away"):
            rec[name][a] = float(sel[a].mean())
        for a in ("toward", "away"):
            def fn(pick, sel=sel, a=a):
                s = pd.concat([sel[sel.patient_id == p] for p in pick])
                return (s[a] - s.identity).mean() if len(s) else np.nan
            rec[name][f"{a}_minus_identity"] = float((sel[a] - sel.identity).mean())
            rec[name][f"{a}_minus_identity_ci"] = boot(fn)
    rec["by_size"] = {b: {a: float(g[a].mean()) for a in ("identity", "toward", "away")} | {"n": int(len(g))}
                      for b, g in W.groupby("size_bin")}
    res["top3_recall"] = rec

    if S.y.nunique() < 2:                                  # T-CBIS has no normals: no image AUROC
        json.dump(res, open(OUT / f"slope_test_results{sfx}.json", "w"), indent=1)
        print(json.dumps(res, indent=1))
        return
    auc = {a: float(roc_auc_score(S.y, S[a])) for a in ("identity", "toward", "away")}
    for a in ("toward", "away"):
        def fn(pick, a=a):
            s = pd.concat([S[S.patient_id == p] for p in pick])
            return roc_auc_score(s.y, s[a]) - roc_auc_score(s.y, s.identity) if s.y.nunique() == 2 else np.nan
        auc[f"{a}_minus_identity"] = auc[a] - auc["identity"]
        auc[f"{a}_minus_identity_ci"] = boot(fn)
    res["image_auroc_max_logit"] = auc
    json.dump(res, open(OUT / f"slope_test_results{sfx}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["inbreast", "cbis"], default="inbreast")
    main(ap.parse_args().dataset)
