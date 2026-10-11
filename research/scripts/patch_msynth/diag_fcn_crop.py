# purpose:     diagnostic for the centre-pixel net's train/deploy mismatch: it is trained on isolated 256 crops
#              (target at the centre of cell (4,4), zero-information padding beyond the crop) but deployed
#              fully convolutionally on the whole image; compare the FCN cell logit with the crop logit at the
#              same target pixel on cal images (never test)
# expectation: if the FCN logit tracks the crop logit (median |difference| < 1 logit, correlation > 0.9) the
#              analytic prior shift derived for crops transfers to the FCN map; a large systematic offset
#              would itself mis-calibrate L4 and has to be read before blaming the prior mechanism
# created:     2026-10-03
"""Run:  uv run python scripts/patch_msynth/diag_fcn_crop.py [--images 120 --per-image 24]
Writes experiments/mammography-lesion-classification-r1A/results/diag_fcn_vs_crop.csv (+ summary printed and
stored in diag_fcn_vs_crop.json)."""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from acore import EXP, MAN, OS, build, centre_crop, load_row, standardise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=120)
    ap.add_argument("--per-image", type=int, default=24)
    a = ap.parse_args()
    net, _ = build("centre", ckpt=EXP / "checkpoints" / "centre" / "best.pt")
    net = net.cuda().eval()
    d = np.load(EXP / "preds" / "main.npz")
    img_ix = {s: i for i, s in enumerate(d["image"])}
    cal = pd.read_csv(MAN / "cal.csv").sample(a.images, random_state=0)
    rng = np.random.default_rng(0)
    rows = []
    for r in cal.to_dict("records"):
        im, bm, lm = load_row(r)
        x, bg = standardise(im, bm)
        cells = []
        for cls, cand in ((1, lm), (0, bm & ~lm)):
            ii, jj = np.nonzero(cand[16::OS, 16::OS])
            if len(ii) == 0:
                continue
            pick = rng.choice(len(ii), size=min(a.per_image // 2, len(ii)), replace=False)
            cells += [(int(ii[p]), int(jj[p]), cls) for p in pick]
        crops = np.stack([centre_crop(x, bg, OS * i + 16, OS * j + 16, False, False) for i, j, _ in cells])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            zc = net(torch.from_numpy(crops)[:, None].cuda())[:, 4, 4].float().cpu().numpy()
        zf = d["centre"][img_ix[r["image"]]]
        for (i, j, cls), z in zip(cells, zc):
            rows.append({"image": r["image"], "cell_i": i, "cell_j": j, "label": cls, "z_crop": float(z), "z_fcn": float(zf[i, j])})
    df = pd.DataFrame(rows)
    df["diff"] = df.z_fcn - df.z_crop
    out = EXP / "results"
    df.to_csv(out / "diag_fcn_vs_crop.csv", index=False, float_format="%.5g")
    summ = {"n_cells": len(df), "n_images": int(df.image.nunique()),
            "pearson_r": float(np.corrcoef(df.z_fcn, df.z_crop)[0, 1]),
            "median_diff_fcn_minus_crop": float(df["diff"].median()), "median_abs_diff": float(df["diff"].abs().median()),
            "by_label": {int(k): {"n": int(len(g)), "median_diff": float(g["diff"].median()), "mean_z_crop": float(g.z_crop.mean()),
                                  "mean_z_fcn": float(g.z_fcn.mean())} for k, g in df.groupby("label")}}
    (out / "diag_fcn_vs_crop.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
