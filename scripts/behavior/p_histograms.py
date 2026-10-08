# purpose:     distributions of the behaviour-study map's probabilities on M-SYNTH test: image P (lesion vs
#              lesion-free images) and patch P (lesion vs background patches), and flagged patches per image
# expectation: lesion patches/images sit at high P, background at low P with a thin tail; round-1 files only read
# created:     2026-10-05
"""Probability histograms for A1 L5 on M-SYNTH test (views p10, p50).

Patch = 32 x 32 px (2.7 mm, the model's output stride) block of the calibrated map, kept if >= 50 % breast;
patch P = mean map value; a lesion patch is >= 50 % lesion pixels. Image P = P_platt from image_detection_eval.
Run: uv run python scripts/behavior/p_histograms.py   Out: experiments/behavior_image_detection/p_hist*.{png,csv}
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from msynth_heatmap import ROOT, HeatmapModel  # noqa: E402
import acore  # noqa: E402

OUT = ROOT / "experiments" / "behavior_image_detection"
VIEWS = ("p10", "p50")
CUTS = (0.01, 0.05, 0.1, 0.3, 0.5)
BINS = np.logspace(-4, 0, 41)


def patches():
    hm, rows, per_img = HeatmapModel(calib_mode="pooled"), [], []
    for v in VIEWS:
        man = pd.read_csv(ROOT / "manifests" / "msynth" / f"test_{v}.csv")
        for r in man.itertuples(index=False):
            im = acore.load_msynth(r.image)
            bm = hm.breast(r.image, im)
            p = torch.from_numpy(hm.calibrate(hm.logits(im, bm), v))
            lm = hm.lesion(r.image)
            pool = lambda a: F.avg_pool2d(torch.as_tensor(a, dtype=torch.float32)[None, None], 32)[0, 0].numpy().ravel()  # noqa: E731
            bf, pp = pool(bm), pool(np.where(bm, p.numpy(), 0))
            lf = pool(lm) if lm is not None else np.zeros_like(bf)
            keep = bf >= 0.5
            pp, les = pp[keep] / bf[keep], lf[keep] >= 0.5
            rows.append(pd.DataFrame({"view": v, "lesion_patch": les, "p": pp.astype(np.float32)}))
            per_img.append({"view": v, "image": r.image, "lesion_present": int(r.lesion_present), "n_patches": int(keep.sum()),
                            **{f"flag_{c}": int((pp >= c).sum()) for c in CUTS},
                            **{f"flag_bg_{c}": int(((pp >= c) & ~les).sum()) for c in CUTS}})
        print(v, "done", flush=True)
    return pd.concat(rows), pd.DataFrame(per_img)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P, I = patches()
    I.to_csv(OUT / "p_hist_flags_per_image.csv", index=False)
    img = pd.read_csv(OUT / "per_image.csv")
    fig, axs = plt.subplots(len(VIEWS), 3, figsize=(17, 4.2 * len(VIEWS)))
    summ = []
    for ax, v in zip(axs, VIEWS):
        d = img[img.set == f"test_{v}"]
        for y, c, lab in ((0, "C0", "lesion-free images"), (1, "C3", "lesion images")):
            ax[0].hist(np.clip(d[d.lesion_present == y].P_platt, 1e-4, 1), BINS, color=c, alpha=0.6, label=f"{lab} ({(d.lesion_present == y).sum()})")
        ax[0].set(xscale="log", title=f"test_{v}: image P(lesion)", xlabel="P", ylabel="images")
        q = P[P.view == v]
        for y, c, lab in ((False, "C0", "background patches"), (True, "C3", "lesion patches")):
            ax[1].hist(np.clip(q[q.lesion_patch == y].p, 1e-4, 1), BINS, color=c, alpha=0.6, label=f"{lab} ({(q.lesion_patch == y).sum():,})")
        ax[1].set(xscale="log", yscale="log", title=f"test_{v}: patch P (2.7 mm patches)", xlabel="P", ylabel="patches")
        J = I[I.view == v]
        x = np.arange(len(CUTS))
        for k, (y, c, lab) in enumerate(((0, "C0", "lesion-free images"), (1, "C3", "lesion images: false flags"))):
            m = J[J.lesion_present == y][[f"flag_bg_{t}" for t in CUTS]].mean().to_numpy()
            ax[2].bar(x + (k - 0.5) * 0.4, m, 0.4, color=c, alpha=0.7, label=lab)
        ax[2].set(xticks=x, xticklabels=[f"P≥{t}" for t in CUTS], yscale="log", title=f"test_{v}: false-flag patches per image",
                  ylabel="mean patches (log)")
        for a in ax:
            a.legend(fontsize=8)
        for t in CUTS:
            bg, ls = q[~q.lesion_patch].p, q[q.lesion_patch].p
            summ.append({"view": v, "cut": t, "bg_patches_flagged_frac": float((bg >= t).mean()), "lesion_patches_flagged_frac": float((ls >= t).mean()),
                         "precision_patch": float((ls >= t).sum() / max((q.p >= t).sum(), 1)),
                         "free_img_mean_flags": float(J[J.lesion_present == 0][f"flag_{t}"].mean()),
                         "free_img_any_flag_frac": float((J[J.lesion_present == 0][f"flag_{t}"] > 0).mean()),
                         "lesion_img_mean_false_flags": float(J[J.lesion_present == 1][f"flag_bg_{t}"].mean()),
                         "images_P_ge_cut": int((d.P_platt >= t).sum()), "lesion_images_P_ge_cut": int(((d.P_platt >= t) & (d.lesion_present == 1)).sum())})
    fig.tight_layout()
    fig.savefig(OUT / "p_hist.png", dpi=110)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "p_hist_summary.csv", index=False, float_format="%.5g")
    print(S.to_string())


if __name__ == "__main__":
    main()
