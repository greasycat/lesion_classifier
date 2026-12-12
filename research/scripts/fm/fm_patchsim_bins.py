# purpose:     per image, split the breast's Mammo-FM cells into 5 quantile bins of the calibrated heatmap p and plot,
#              per bin, the distribution of all within-bin pair cosines (n_bin choose 2), 5 curves per image; 10 images
#              each from CBIS Mass-Test and the M-SYNTH 100 subset of fm_patchsim.py
# expectation: the top-p bin is the most self-similar (its curve furthest right) on mass images where the lesion fills
#              much of it; lower bins broad and centred near the breast's background similarity; on normal images the
#              bins differ less; the top bin (~20 % of the breast) is mostly not lesion, which dilutes the effect
# created:     2026-10-20
"""User request 2026-10-20: "create a set of patches for one image, assign probability score from heatmap to each
patch, then create quantile of probability ... compute the similarity score of patches in that, bin_n choose 2
comparisons ... plot that bin pairwise similarity as a curve ... 5 bins of curves all on one plot ... 10 images in
CBIS and MSYNTH each". Inference only (Mammo-FM, the 5 + 10 mm probe and its INbreast calibrator as they are).

Patch = one final-map cell (fm_patchsim 'cell' mode: unit 512-d embedding, breast cells only). p = the calibrated
5 + 10 mm map at that cell (INbreast calibrator, set's own mass share as fm_patchsim). Bins = within-image quintiles of
p. Images: seeded draw (seed 1), CBIS Mass-Test 10 mass images; M-SYNTH 10 from fm_patchsim's 100 at 2:1 mass : normal.

Run:  cd research && /data/1TB/envs/fm/bin/python scripts/fm/fm_patchsim_bins.py --stage compute
      uv run --project .. --with matplotlib python scripts/fm/fm_patchsim_bins.py --stage plot
Out:  experiments/fm_patchsim/{bins_cbis.png, bins_msynth.png, bins.json}
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fm_patchsim as PS  # noqa: E402

NB, N_IMG = 5, 10
SETS = {"cbis": ("test", "CBIS Mass-Test"), "msynth": ("msynth", "M-SYNTH (100 subset)")}
COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]   # one-hue ramp, low p -> high p
BINS = np.linspace(-1, 1, 81)


def pick(R):
    rng = np.random.default_rng(1)
    mass, norm = [r for r in R if r["lesions"]], [r for r in R if not r["lesions"]]
    k = N_IMG if not norm else round(N_IMG * len(mass) / len(R))
    ids = list(rng.choice([r["idx"] for r in mass], k, replace=False))
    ids += list(rng.choice([r["idx"] for r in norm], N_IMG - k, replace=False)) if norm else []
    by = {r["idx"]: r for r in R}
    return [by[i] for i in ids]


def compute():
    import torch
    import fm_extract as X
    import fm_heatmap as H
    enc, proj, *_ = X.load_model("mammofm", "cuda")
    pr = np.load(H.probe_path("_b5_10"))
    w = torch.tensor(pr["coef"] / pr["scale"], dtype=torch.float32, device="cuda")
    b = float(pr["intercept"] - (pr["coef"] * pr["mean"] / pr["scale"]).sum())
    cal = json.load(open(H.OUT / "calibrators_mammofm_inbreast_b5_10.json"))
    H.X_BOXES = (5.0, 10.0)
    out = {}
    for key, (split, title) in SETS.items():
        R = PS.records(split)
        prev = float(np.mean([bool(r["lesions"]) for r in R]))
        res = []
        for r in pick(R):
            f = np.load(r["frame"])
            img = f["img"]
            x = torch.from_numpy(X.to_input(img))[None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                fmap = enc.extract_features(x)[0].float()
            E = PS.grid_embed(fmap, proj, img.shape, 0)
            z = np.rot90(H.cell_logits(fmap, img.shape, proj, w, b), -1)
            gh, gw = E.shape[:2]
            br, ly, _ = PS.grid_masks(f, r, gh, gw)
            ii, jj = np.nonzero(br)
            p = H.apply(cal, z[ii, jj].astype(np.float64), prev)
            les = ly[ii, jj]
            U = E[ii, jj]
            q = np.quantile(p, np.linspace(0, 1, NB + 1))
            bid = np.clip(np.searchsorted(q, p, "right") - 1, 0, NB - 1)
            row = {"idx": int(r["idx"]), "patient": r["patient_id"], "mass": bool(r["lesions"]),
                   "n_cells": int(len(p)), "n_lesion_cells": int(les.sum()), "bins": []}
            for k in range(NB):
                m = np.flatnonzero(bid == k)
                S = (U[m] @ U[m].T).cpu().numpy()[np.triu_indices(len(m), 1)]
                row["bins"].append({"p_range": [float(p[m].min()), float(p[m].max())], "n_cells": int(len(m)),
                                    "n_pairs": int(len(S)), "n_lesion_cells": int(les[m].sum()),
                                    "mean_cos": round(float(S.mean()), 4), "median_cos": round(float(np.median(S)), 4),
                                    "hist": np.histogram(S, BINS)[0].tolist()})
            row["r_eq_mm"] = r["lesions"][0]["r_eq_mm"] if r["lesions"] else None
            res.append(row)
        out[key] = res
        print(key, [[b_["mean_cos"] for b_ in r_["bins"]] for r_ in res], flush=True)
    json.dump({"n_bins": NB, "patch": "cell", "map": "5+10 mm probe, INbreast calibrator", "hist_edges": BINS.tolist(),
               "images": out}, open(PS.OUT / "bins.json", "w"), indent=1)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = json.load(open(PS.OUT / "bins.json"))
    mids = (BINS[1:] + BINS[:-1]) / 2
    for key, (split, title) in SETS.items():
        fig, axs = plt.subplots(2, 5, figsize=(17, 6.6), sharex=True)
        for ax, row in zip(axs.flat, D["images"][key]):
            for k, bn in enumerate(row["bins"]):
                h = np.array(bn["hist"], float)
                lab = f"Q{k + 1}: p {bn['p_range'][0]:.2g}-{bn['p_range'][1]:.2g}"
                if row["mass"]:
                    lab += f", {bn['n_lesion_cells']} lesion"
                ax.plot(mids, h / max(h.sum(), 1) / (mids[1] - mids[0]), color=COLORS[k], lw=2, label=lab)
            size = f", r {row['r_eq_mm']:.0f} mm" if row["mass"] else ""
            ax.set_title(f"{'mass' if row['mass'] else 'normal'} #{row['idx']} ({row['patient']}{size})", fontsize=8,
                         loc="left")
            ax.legend(fontsize=6, frameon=False, loc="upper left")
            ax.set_yticks([])
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
        for ax in axs[-1]:
            ax.set_xlabel("cosine between two cells of the same bin")
        fig.suptitle(f"{title}: within-bin pair similarity of Mammo-FM cells, bins = image quintiles of the calibrated "
                     f"heatmap p (5+10 mm map, INbreast calibrator)", fontsize=10, x=0.01, ha="left")
        fig.text(0.01, 0.005, "Each curve: density of all n_bin choose 2 cosines among the bin's cells. Light = low-p "
                 "quintile, dark = top quintile. 'lesion' = annotated lesion cells in the bin.", fontsize=7)
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
        fig.savefig(PS.OUT / f"bins_{key}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["compute", "plot"], required=True)
    {"compute": compute, "plot": plot}[ap.parse_args().stage]()
