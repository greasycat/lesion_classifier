# purpose:     render the round-1 calibrated lesion probability maps on M-SYNTH test images for visual
#              review: arm A L5 (centre-pixel net + analytic prior shift + isotonic, the arm's best map) and
#              arm B B1 (GMIC saliency + image logit, affine; arm B's best calibrator), side by side with the
#              image and the true lesion outline. Each map is shown on a linear scale (where the high
#              probabilities are) and a log10 scale (where the low tail is).
# expectation: maps are rebuilt exactly from each arm's saved outputs and saved calibrator (the "full"
#              view, declared image prevalence 2/3, the one view whose fits both arms saved); A is sharp and
#              centred on the lesion, B is coarse and offset ~7-8 mm along the GMIC window axis (arm B report).
# created:     2026-10-03
"""Render calibrated lesion probability heatmaps (arms A and B) on M-SYNTH test images.

Usage:
    uv run python scripts/viz/heatmaps.py                       # stratified sample, default 16 images
    uv run python scripts/viz/heatmaps.py --n 32 --seed 1
    uv run python scripts/viz/heatmaps.py --images images/ld1.0/dose20/r5mm/dense/001/image.png ...
    uv run python scripts/viz/heatmaps.py --manifest manifests/msynth/unseen_r9.csv --images ... \
        --out-dir experiments/round1_unseen_validation/heatmaps/unseen_r9
      (--manifest: read rows from this manifest instead of manifests/msynth/test.csv; images missing from the
       arms' 'main' predictions are taken from their 'unseen' predictions, A preds/unseen.npz and
       B preds/unseen/msynth.npz. Calibration is unchanged: the saved 'full'-view fits, from cal only.)

Writes experiments/round1_heatmaps/<view>/<stem>.png (one figure per image) and contact_sheet.png,
plus index.csv with each image's strata and per-map max/mean probabilities inside and outside the lesion.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "patch_msynth"))
sys.path.insert(0, str(ROOT / "scripts" / "gmic_msynth"))
import acore  # noqa: E402
import bcore  # noqa: E402

EXP_A = acore.EXP
EXP_B = acore.EXP_B
OUT = ROOT / "experiments" / "round1_heatmaps"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPS = 1e-7
VIEW = "full"


def iso_apply(iso, p):
    """Arm A's isotonic calibrator (logit-domain thresholds, linear interpolation), as calib_eval.iso_apply."""
    L = np.log(p) - np.log1p(-p)
    return np.clip(np.interp(L, iso["x"], iso["y"]), EPS, 1 - EPS)


def load_arm_a(tag="main"):
    d = np.load(EXP_A / "preds" / f"{tag}.npz")
    R = json.loads((EXP_A / "results" / "msynth_results.json").read_text())
    shift = R["declared_priors"][VIEW]["shift_pix"] if VIEW in R["declared_priors"] else None
    if shift is None:  # 'full' is not among the named views: recompute from f_pix and the 2/3 design prevalence
        pi = acore.view_prevalence(VIEW) * R["f_pix"]
        shift = float(np.log(pi) - np.log1p(-pi) - 0.0)
    iso = R["isotonic_full_fit"]["L4"]
    return {img: k for k, img in enumerate(d["image"])}, d["centre"], shift, iso


def map_a(idx, centre, shift, iso, image):
    z = torch.from_numpy(centre[idx[image]]).double()
    l4 = acore.upsample_cells(torch.sigmoid(z + shift), acore.SHAPE).double().clamp(EPS, 1 - EPS).numpy()
    return iso_apply(iso, l4)


def load_arm_b(tag="main"):
    d = np.load(EXP_B / "preds" / tag / "msynth.npz", allow_pickle=True)
    fit = json.loads((EXP_B / "results" / "msynth_results_main.json").read_text())["map_fits"][VIEW]["B1"]
    geoms = []
    for g in d["geom"]:
        g = json.loads(g)
        g["rot_shape"] = tuple(g["rot_shape"])
        geoms.append(g)
    return ({img: k for k, img in enumerate(d["image"])}, d["sal_logit"][:, 1], d["fusion_logit"][:, 1], geoms, fit)


def map_b(idx, sal, zf, geoms, fit, image):
    k = idx[image]
    L = bcore.map_to_native(torch.from_numpy(sal[k]), geoms[k]).double().numpy()
    lg = fit["a"] * L + fit["b"] * float(zf[k]) + fit["c"]
    return np.clip(1 / (1 + np.exp(-lg)), EPS, 1 - EPS)


def pick(test, n, seed):
    """Stratified: hardest/easiest lesion cells, every breast density, both radii, some lesion-free."""
    rng = np.random.default_rng(seed)
    pos, neg = test[test.lesion_present == 1], test[test.lesion_present == 0]
    picks = []
    hard = pos[(pos.lesion_radius_mm == 5) & (pos.lesion_density == 1.0) & (pos.dose_pct == 20)]
    for dens in ("dense", "hetero", "scattered", "fatty"):
        h = hard[hard.breast_density == dens]
        if len(h):
            picks.append(h.iloc[rng.integers(len(h))])
    n_pos = max(n - len(picks) - n // 4, 0)
    rest = pos.drop([p.name for p in picks])
    groups = rest.groupby(["breast_density", "lesion_radius_mm", "lesion_density"])
    keys = list(groups.groups)
    for i in range(n_pos):
        g = groups.get_group(keys[(i * 7 + seed) % len(keys)])
        picks.append(g.iloc[rng.integers(len(g))])
    for _ in range(n // 4):
        picks.append(neg.iloc[rng.integers(len(neg))])
    return pd.DataFrame(picks).drop_duplicates("image")


def bbox(bm, pad=40):
    ys, xs = np.nonzero(bm)
    return slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad)


def render(row, im, bm, lm, pa, pb, path):
    rs, cs = bbox(bm)
    v = im[bm]
    lo, hi = np.percentile(v, [1, 99.5])
    disp = np.clip((im - lo) / (hi - lo), 0, 1)
    crop = lambda a: a[rs, cs]  # noqa: E731
    title = (f"{row['phantom_id']}  lesion={'yes' if row['lesion_present'] else 'no'}"
             + (f"  r={row['lesion_radius_mm']:g}mm  ld={row['lesion_density']:g}" if row["lesion_present"] else "")
             + f"  dose={row['dose_pct']}%  ({row['breast_density']})")
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.9), constrained_layout=True)
    ax[0].imshow(crop(disp), cmap="gray")
    ax[0].set_title("image (lesion outlined)")
    panels = [(pa, "A  L5 calibrated patch map"), (pb, "B  B1 calibrated GMIC")]
    for j, (p, name) in enumerate(panels):
        pm = np.where(bm, p, np.nan)
        a1, a2 = ax[1 + 2 * j], ax[2 + 2 * j]
        a1.imshow(crop(disp), cmap="gray")
        h1 = a1.imshow(crop(pm), cmap="inferno", vmin=0, vmax=1, alpha=0.6)
        a1.set_title(f"{name}\nlinear p  (max {np.nanmax(pm):.3f})")
        h2 = a2.imshow(crop(pm), cmap="viridis", norm=LogNorm(vmin=1e-6, vmax=1))
        a2.set_title(f"{name}\nlog10 p (low tail)")
        fig.colorbar(h1, ax=a1, fraction=0.046)
        fig.colorbar(h2, ax=a2, fraction=0.046)
    if lm.any():
        for a in ax:
            a.contour(crop(lm), levels=[0.5], colors="cyan", linewidths=0.8)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(title + f"   [calibration: '{VIEW}' view, declared image prevalence 2/3]", fontsize=10)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def stats(p, bm, lm):
    out = {"max_breast": float(p[bm].max()), "mean_breast": float(p[bm].mean())}
    if lm.any():
        out |= {"max_lesion": float(p[lm].max()), "mean_lesion": float(p[lm].mean()),
                "mean_background": float(p[bm & ~lm].mean())}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--images", nargs="*", default=None, help="manifest image paths (test split) to render")
    ap.add_argument("--manifest", type=Path, default=None, help="manifest to read rows from (default: test.csv)")
    ap.add_argument("--out-dir", type=Path, default=None, help="output directory (default: round1_heatmaps/<view>)")
    a = ap.parse_args()
    test = pd.read_csv(a.manifest or acore.MAN / "test.csv")
    rows = test[test.image.isin(a.images)] if a.images else pick(test, a.n, a.seed)
    A = load_arm_a()
    B = load_arm_b()
    if a.manifest is not None and not set(rows.image) <= set(A[0]):
        A, B = load_arm_a("unseen"), load_arm_b("unseen")
        missing = set(rows.image) - set(A[0])
        assert not missing and set(rows.image) <= set(B[0]), f"no predictions for {sorted(missing)[:3]}"
    out = a.out_dir.resolve() if a.out_dir else OUT / VIEW
    out.mkdir(parents=True, exist_ok=True)
    index, thumbs = [], []
    for _, r in rows.iterrows():
        im, bm, lm = acore.load_row(r)
        pa, pb = map_a(*A, r["image"]), map_b(*B, r["image"])
        stem = r["image"].removeprefix("images/").removesuffix("/image.png").replace("/", "_")
        path = out / f"{stem}.png"
        render(r, im, bm, lm, pa, pb, path)
        thumbs.append(path)
        sa, sb = stats(pa, bm, lm), stats(pb, bm, lm)
        index.append({"figure": str(path.relative_to(ROOT)), "image": r["image"], "phantom_id": r["phantom_id"],
                      "lesion_present": r["lesion_present"], "lesion_radius_mm": r["lesion_radius_mm"],
                      "lesion_density": r["lesion_density"], "dose_pct": r["dose_pct"],
                      "breast_density": r["breast_density"],
                      **{f"A_{k}": v for k, v in sa.items()}, **{f"B_{k}": v for k, v in sb.items()}})
        print(f"{stem}: A max {sa['max_breast']:.3f}  B max {sb['max_breast']:.3f}", flush=True)
    pd.DataFrame(index).to_csv(out / "index.csv", index=False)
    # contact sheet: figures stacked 2 per row
    imgs = [plt.imread(p) for p in thumbs]
    cols = 2
    rows_n = int(np.ceil(len(imgs) / cols))
    fig, axs = plt.subplots(rows_n, cols, figsize=(cols * 12, rows_n * 4.4))
    for i, axx in enumerate(np.atleast_1d(axs).ravel()):
        axx.axis("off")
        if i < len(imgs):
            axx.imshow(imgs[i])
    fig.tight_layout()
    fig.savefig(out / "contact_sheet.png", dpi=90)
    plt.close(fig)
    print(f"{len(imgs)} figures -> {out}")


if __name__ == "__main__":
    main()
