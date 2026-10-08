# purpose:     baseline for score_inbreast.py: the released NYU GMIC (5-model ensemble, zero-shot, no fitting) on the same
#              INbreast images and metrics: image detection (mass vs normal), top-k place sensitivity, pixel average
#              precision; paired comparison with A1 L5 (patient bootstrap)
# expectation: GMIC was trained on real screening FFDM, so its image-level detection may beat A1 on real data; its
#              saliency is coarse (46 x 30 per window), so localization may be weaker. Round-2 conventions are reused:
#              image score = mean over models of max(benign, malignant); map = mean over models of max-class saliency
# created:     2026-10-08
"""Run: uv run python scripts/behavior/score_inbreast_gmic.py   (needs score_inbreast.py run first: frame cache)
Out: experiments/inbreast_scoring/gmic_baseline.json (+ README section); per-image table on the data drive."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "r2"))
import r2core as rc  # noqa: E402
from score_inbreast import CACHE, HIT_PX, IB, OUT, PX_EDGES, ROOT, ap_from_hist  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

VARIANTS = ("fit", "native")
NBOOT = 2000


def peaks(m, bm, k=20, sep_mm=10.0):
    import torch.nn.functional as F
    s = torch.from_numpy(np.where(bm, m, 0)).float()
    q = F.avg_pool2d(s[None, None], 8, ceil_mode=True)[0, 0]
    loc = (q == F.max_pool2d(q[None, None], 3, 1, 1)[0, 0]) & (q > 0)
    ii, jj = torch.nonzero(loc, as_tuple=True)
    out = []
    for t in torch.argsort(q[ii, jj], descending=True).tolist():
        r, c = min(int(ii[t]) * 8 + 4, bm.shape[0] - 1), min(int(jj[t]) * 8 + 4, bm.shape[1] - 1)
        if all(np.hypot(r - a, c - b) * 0.085 >= sep_mm for _, a, b in out):
            out.append((float(m[r, c]), r, c))
            if len(out) == k:
                break
    return out


@torch.no_grad()
def main():
    D = pd.read_csv(ROOT / "manifests/inbreast/images.csv")
    models = [m for m, _ in rc.ez.load_models("gpu")]
    rows, pxh = [], {v: {} for v in VARIANTS}
    for n, r in enumerate(D.itertuples()):
        c = np.load(CACHE / f"{r.file_id}.npz")
        bm, les = c["bm"], c["les"]
        img = rc.read_image(IB / r.image)
        g, crop, info = rc.frame_geom(img, r.spacing_mm)
        assert tuple(g["frame_shape"]) == bm.shape, (g["frame_shape"], bm.shape)
        hit_zone = cv2.dilate(les.astype(np.uint8), np.ones((2 * HIT_PX + 1, 2 * HIT_PX + 1), np.uint8)).astype(bool)
        row = {"file_id": r.file_id, "patient_id": r.patient_id, "group": r.group, "view": r.view,
               "acr_density": r.acr_density, "mass": int(r.group == "mass")}
        for v in VARIANTS:
            x, zg = rc.zs_window_geom(crop, info[1], v)
            t = torch.from_numpy(x)[None, None].cuda()
            ys, ss = [], []
            for m in models:
                ys.append(m(t).float().cpu().numpy()[0])
                ss.append(m.saliency_map.float().cpu().numpy()[0])
            ys, ss = np.stack(ys), np.stack(ss)                       # (5, 2), (5, 2, 46, 30)
            sal = rc.zs_to_frame(ss.max(1).mean(0)[None], g, zg)[0].cpu().numpy()
            sal = np.nan_to_num(sal, nan=0.0)                         # outside GMIC's window: no evidence
            pl = peaks(sal, bm)
            hits = [bool(hit_zone[a, b]) for _, a, b in pl]
            row |= {f"{v}_score": float(ys.max(1).mean()), f"{v}_score_mal": float(ys[:, 1].mean()),
                    f"{v}_rank": next((k for k, h in enumerate(hits, 1) if h), 99),
                    f"{v}_coverage": zg["coverage_of_crop"]}
            if r.group in ("mass", "normal"):
                sw = np.clip(sal[bm], 1e-7, 1 - 1e-7)
                b = np.clip(np.digitize(np.log(sw) - np.log1p(-sw), PX_EDGES) - 1, 0, 4095)
                y = les[bm].astype(float)
                h = np.stack([np.bincount(b, minlength=4096), np.bincount(b, weights=y, minlength=4096)])
                for key in ("all", r.view):
                    pxh[v][key] = pxh[v].get(key, 0) + h
        rows.append(row)
        if n % 50 == 0:
            print(f"{n}/{len(D)}", flush=True)
    G = pd.DataFrame(rows)
    G.to_csv(CACHE / "per_image_gmic.csv", index=False)

    A = pd.read_csv(CACHE / "per_image_pooled.csv")[["file_id", "P", "place_rank"]]
    G = G.merge(A, on="file_id")
    P = G[G.group.isin(["mass", "normal"])].reset_index(drop=True)
    X = G[G.group.isin(["mass", "nonmass_finding"])].reset_index(drop=True)
    gr = {k: v.index.to_numpy() for k, v in P.groupby("patient_id")}
    rng = np.random.default_rng(0)
    boots = [P.loc[np.concatenate([gr[q] for q in rng.choice(list(gr), len(gr))])] for _ in range(NBOOT)]
    boots = [b for b in boots if b.mass.nunique() == 2]
    ci = lambda f: [float(np.percentile([f(b) for b in boots], q)) for q in (2.5, 97.5)]  # noqa: E731
    R = {"n_mass": int(P.mass.sum()), "n_normal": int((P.mass == 0).sum()), "variants": {}}
    for v in VARIANTS:
        M = P[P.mass == 1]
        R["variants"][v] = {
            "auroc_mass_vs_normal": float(roc_auc_score(P.mass, P[f"{v}_score"])), "auroc_ci95": ci(lambda b: roc_auc_score(b.mass, b[f"{v}_score"])),
            "auroc_malignant_output": float(roc_auc_score(P.mass, P[f"{v}_score_mal"])),
            "auroc_mass_vs_nonmass_finding": float(roc_auc_score(X.mass, X[f"{v}_score"])),
            "topk_sensitivity": {k: float((M[f"{v}_rank"] <= k).mean()) for k in (1, 3, 5)},
            "top3_by_view": {w: float((g[f"{v}_rank"] <= 3).mean()) for w, g in M.groupby("view")},
            "pxap": {k: ap_from_hist(h) for k, h in pxh[v].items()},
            "window_coverage_median": float(G[f"{v}_coverage"].median()),
            "auroc_by_view": {w: float(roc_auc_score(g.mass, g[f"{v}_score"])) for w, g in P.groupby("view")},
            "paired_vs_A1": {
                "auroc_A1_minus_gmic": float(roc_auc_score(P.mass, P.P) - roc_auc_score(P.mass, P[f"{v}_score"])),
                "auroc_diff_ci95": ci(lambda b: roc_auc_score(b.mass, b.P) - roc_auc_score(b.mass, b[f"{v}_score"])),
                "top3_A1_minus_gmic": float((M.place_rank <= 3).mean() - (M[f"{v}_rank"] <= 3).mean()),
                "top3_diff_ci95": ci(lambda b: float((b[b.mass == 1].place_rank <= 3).mean() - (b[b.mass == 1][f"{v}_rank"] <= 3).mean()))}}
        print(v, json.dumps(R["variants"][v], default=float)[:900], flush=True)
    (OUT / "gmic_baseline.json").write_text(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
