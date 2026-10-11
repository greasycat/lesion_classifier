# purpose:     validate the per-breast-density calibrators against the pooled (round-1) ones on M-SYNTH test, views
#              p10 and p50: pixel O/E per density, pooled pixel NLL, reliability; plus the transfer control ('all' =
#              density-blind fit on the full cal split moved to each view by the post-fit prior shift)
# expectation: declared before running: (1) control within 5 % of pooled pixel NLL (the transfer rule works);
#              (2) density: per-density O/E closer to 1 for >= 3 of 4 densities at p50, pooled NLL no more than 2 %
#              worse than pooled at p10 and p50. Test images are never fitted on
# created:     2026-10-07
"""Run: uv run python scripts/behavior/density_calibrators_validate.py
Out: experiments/behavior_heatmaps/density_validation.{json,png}"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from msynth_heatmap import CALIB_DENSITY, DENSITIES, ROOT, HeatmapModel, load_calibrators  # noqa: E402
import acore  # noqa: E402
from density_calibration_check import EDGES, boot, oe  # noqa: E402

OUT = ROOT / "experiments" / "behavior_heatmaps"
VIEWS = ("p10", "p50")
MODES = ("pooled", "control", "density")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hm, dcal = HeatmapModel(), load_calibrators(CALIB_DENSITY)["densities"]
    par = {"pooled": lambda v, d: hm.cal["views"][v], "control": lambda v, d: dcal["all"][v], "density": lambda v, d: dcal[d][v]}
    imgs = {}
    for v in VIEWS:
        for r in pd.read_csv(ROOT / "manifests/msynth" / f"test_{v}.csv").itertuples(index=False):
            imgs.setdefault(r.image, (r, []))[1].append(v)
    rows, nb = [], len(EDGES) - 1
    for k, (img, (r, views)) in enumerate(imgs.items()):
        im = acore.load_msynth(img)
        bm = hm.breast(img, im)
        z = hm.logits(im, bm)
        lm = hm.lesion(img)
        y = lm[bm].astype(np.float64) if lm is not None else np.zeros(int(bm.sum()))
        for v in views:
            for mode in MODES:
                p = hm.calibrate_with(z, par[mode](v, r.breast_density))[bm].astype(np.float64)
                b = np.clip(np.digitize(p, EDGES) - 1, 0, nb - 1)
                rows.append({"image": img, "view": v, "mode": mode, "phantom_id": r.phantom_id, "breast_density": r.breast_density,
                             "lesion_present": int(r.lesion_present), "n_px": len(p),
                             "nll": float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).sum()),
                             "n": np.bincount(b, minlength=nb), "sp": np.bincount(b, weights=p, minlength=nb),
                             "sy": np.bincount(b, weights=y, minlength=nb)})
        if k % 300 == 0:
            print(f"{k}/{len(imgs)}", flush=True)
    D = pd.DataFrame(rows)
    nll = lambda d: d.nll.sum() / d.n_px.sum()  # noqa: E731
    R = {"declared": {"control_nll_ratio_max": 1.05, "density_nll_ratio_max": 1.02, "density_oe_closer_min": 3}, "views": {}}
    fig, axs = plt.subplots(len(VIEWS), len(MODES), figsize=(14, 8.5), sharex=True, sharey=True)
    for i, v in enumerate(VIEWS):
        R["views"][v] = {}
        for j, mode in enumerate(MODES):
            dm = D[(D.view == v) & (D["mode"] == mode)].reset_index(drop=True)
            res = {"pixel_nll": float(nll(dm)), "pixel_nll_ci95": boot(dm, nll), "pixel_OE": float(oe(dm)), "by_density": {}}
            for d in DENSITIES:
                dd = dm[dm.breast_density == d].reset_index(drop=True)
                n = np.sum(list(dd.n), 0)
                res["by_density"][d] = {"pixel_OE": float(oe(dd)), "pixel_OE_ci95": boot(dd, oe), "pixel_nll": float(nll(dd)),
                                        "pixel_OE_visible": float(oe(dd, True))}
                ok = n > 1000
                mp, ob = np.sum(list(dd.sp), 0)[ok] / n[ok], np.sum(list(dd.sy), 0)[ok] / n[ok]
                axs[i, j].loglog(mp, np.maximum(ob, 1e-5), "o-", ms=3, label=f"{d} (O/E {res['by_density'][d]['pixel_OE']:.2f})")
            axs[i, j].loglog([1e-5, 1], [1e-5, 1], "k:", lw=1)
            axs[i, j].set(title=f"test_{v}, {mode} (NLL {res['pixel_nll']:.5f})", xlim=(1e-5, 1), ylim=(1e-5, 1))
            axs[i, j].legend(fontsize=7, frameon=False)
            R["views"][v][mode] = res
            print(v, mode, round(res["pixel_nll"], 6), {d: round(x["pixel_OE"], 3) for d, x in res["by_density"].items()}, flush=True)
        P, C, Dn = (R["views"][v][m] for m in MODES)
        R["views"][v]["checks"] = {
            "control_nll_ratio": C["pixel_nll"] / P["pixel_nll"], "density_nll_ratio": Dn["pixel_nll"] / P["pixel_nll"],
            "density_oe_closer": int(sum(abs(np.log(Dn["by_density"][d]["pixel_OE"])) < abs(np.log(P["by_density"][d]["pixel_OE"]))
                                         for d in DENSITIES))}
        print(v, R["views"][v]["checks"], flush=True)
    for a in axs[-1]:
        a.set_xlabel("predicted p")
    for a in axs[:, 0]:
        a.set_ylabel("observed lesion fraction")
    fig.tight_layout()
    fig.savefig(OUT / "density_validation.png", dpi=110)
    (OUT / "density_validation.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
