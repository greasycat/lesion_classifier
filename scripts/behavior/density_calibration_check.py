# purpose:     is the behaviour-study map (A1 L5) calibrated within each breast density, not only pooled? pixel-level
#              (heatmap) and image-level (P_platt) reliability per density on M-SYNTH test, views p10 and p50
# expectation: the calibrators are density-blind, so pooled calibration need not hold per density; this measures the
#              gap (observed / expected with phantom-bootstrap CIs); round-1 files and calibrators are only read
# created:     2026-10-07
"""Per-breast-density calibration check of the A1 L5 map and the image-level P on M-SYNTH test.

Pixel level: breast pixels of each test image at the view's calibration, binned by p (log bins); per density:
    O/E = observed lesion pixels / sum of p   (1 = calibrated in the large; > 1 = under-confident)
    O/E restricted to the visible range p >= 0.01, and a reliability curve.
Image level: P_platt from image_detection_eval (per_image.csv): mean P vs observed lesion rate, ECE, slope.
CIs: 2,000 phantom-level bootstrap replicates within each density.

Run: uv run python scripts/behavior/density_calibration_check.py
Out: experiments/behavior_image_detection/density_calibration.{json,png}, density_calibration_per_image.csv
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from msynth_heatmap import ROOT, HeatmapModel  # noqa: E402
import acore  # noqa: E402
from image_detection_eval import cal_slope, ece  # noqa: E402

OUT = ROOT / "experiments" / "behavior_image_detection"
VIEWS = ("p10", "p50")
DENS = ("fatty", "scattered", "hetero", "dense")
EDGES = np.r_[0, np.logspace(-4, 0, 17)]
VIS = 0.01
NBOOT = 2000


def pixel_pass():
    hm, rows = HeatmapModel(calib_mode="pooled"), []
    imgs = {}
    for v in VIEWS:
        for r in pd.read_csv(ROOT / "manifests/msynth" / f"test_{v}.csv").itertuples(index=False):
            imgs.setdefault(r.image, (r, []))[1].append(v)
    for k, (img, (r, views)) in enumerate(imgs.items()):
        im = acore.load_msynth(img)
        bm = hm.breast(img, im)
        z = hm.logits(im, bm)
        lm = hm.lesion(img)
        y = lm[bm].astype(np.float64) if lm is not None else np.zeros(int(bm.sum()))
        for v in views:
            p = hm.calibrate(z, v)[bm].astype(np.float64)
            b = np.clip(np.digitize(p, EDGES) - 1, 0, len(EDGES) - 2)
            nb = len(EDGES) - 1
            rows.append({"image": img, "view": v, "phantom_id": r.phantom_id, "breast_density": r.breast_density,
                         "lesion_present": int(r.lesion_present),
                         "n": np.bincount(b, minlength=nb), "sp": np.bincount(b, weights=p, minlength=nb),
                         "sy": np.bincount(b, weights=y, minlength=nb)})
        if k % 300 == 0:
            print(f"{k}/{len(imgs)}", flush=True)
    return pd.DataFrame(rows)


def oe(d, vis_only=False):
    j = EDGES[:-1] >= VIS if vis_only else slice(None)
    sy = np.sum([a[j].sum() for a in d.sy])
    sp = np.sum([a[j].sum() for a in d.sp])
    return sy / sp if sp > 0 else np.nan


def boot(d, f):
    rng = np.random.default_rng(0)
    g = {k: v.index.to_numpy() for k, v in d.groupby("phantom_id")}
    ph = list(g)
    vals = [f(d.loc[np.concatenate([g[q] for q in rng.choice(ph, len(ph))])]) for _ in range(NBOOT)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = pixel_pass().reset_index(drop=True)
    img = pd.read_csv(OUT / "per_image.csv")
    R = {"edges": EDGES.tolist(), "visible_p": VIS, "n_boot": NBOOT, "views": {}}
    fig, axs = plt.subplots(2, len(VIEWS), figsize=(11, 9))
    for c, v in enumerate(VIEWS):
        R["views"][v] = {}
        for g in ("all", *DENS):
            d = D[D.view == v] if g == "all" else D[(D.view == v) & (D.breast_density == g)]
            d = d.reset_index(drop=True)
            q = img[img.set == f"test_{v}"]
            q = (q if g == "all" else q[q.breast_density == g]).reset_index(drop=True)
            y, P = q.lesion_present.to_numpy(), q.P_platt.to_numpy()
            n = np.sum(list(d.n), 0)
            R["views"][v][g] = {
                "n_images": int(len(d)), "n_lesion_images": int(d.lesion_present.sum()),
                "pixel_OE": float(oe(d)), "pixel_OE_ci95": boot(d, oe),
                "pixel_OE_visible": float(oe(d, True)), "pixel_OE_visible_ci95": boot(d, lambda x: oe(x, True)),
                "pixel_reliability": {"mean_p": (np.sum(list(d.sp), 0) / np.maximum(n, 1)).tolist(),
                                      "observed": (np.sum(list(d.sy), 0) / np.maximum(n, 1)).tolist(), "n_px": n.tolist()},
                "image_mean_P": float(P.mean()), "image_observed": float(y.mean()), "image_ece10": ece(y, P),
                "image_slope": cal_slope(y, P)[0] if 0 < y.sum() < len(y) else None}
            r = R["views"][v][g]
            ok = n > 1000
            if g != "all":
                axs[0, c].loglog(np.array(r["pixel_reliability"]["mean_p"])[ok], np.maximum(np.array(r["pixel_reliability"]["observed"])[ok], 1e-5),
                                 "o-", ms=4, label=f"{g} (O/E {r['pixel_OE']:.2f})")
                o = np.argsort(P)
                bb = np.array_split(o, 5)
                axs[1, c].plot([P[i].mean() for i in bb], [y[i].mean() for i in bb], "o-", label=f"{g} (ECE {r['image_ece10']:.3f})")
            print(v, g, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items() if k != "pixel_reliability"}, flush=True)
        axs[0, c].loglog([1e-5, 1], [1e-5, 1], "k:", lw=1)
        axs[0, c].set(title=f"pixels, test_{v}", xlabel="predicted p", ylabel="observed lesion fraction", xlim=(1e-5, 1), ylim=(1e-5, 1))
        axs[1, c].plot([0, 1], [0, 1], "k:", lw=1)
        axs[1, c].set(title=f"images, test_{v} (5 bins per density)", xlabel="predicted P(lesion in image)", ylabel="observed fraction")
        for a in axs[:, c]:
            a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "density_calibration.png", dpi=110)
    (OUT / "density_calibration.json").write_text(json.dumps(R, indent=1))
    D.drop(columns=["n", "sp", "sy"]).to_csv(OUT / "density_calibration_per_image.csv", index=False)


if __name__ == "__main__":
    main()
