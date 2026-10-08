# purpose:     round-2 Phase 0 POST-HOC diagnostics (not part of the frozen protocol, added after the Phase-0 numbers
#              were seen): (1) T-CMMD presence AUROC split by CMMD acquisition subset (D1/D2) and by pathology, to
#              test whether the below-0.5 presence AUROCs come from an acquisition confound or from calcification-only
#              breasts drawing map responses; (2) a visual QC sheet of T-CBIS CC maps with the lesion outline, to
#              confirm maps and masks share pixels
# expectation: if the inversion were an acquisition confound it would vanish within D1 and D2; if calcifications
#              drive it, it persists within subsets and is strongest for malignant cases. In the QC sheet the mask
#              outline must sit on the visible mass
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2-phase0/posthoc_tcmmd.json and qc_tcbis_cc.png (+ sidecars).
Run:  uv run python scripts/r2/p0_posthoc.py"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2core as rc  # noqa: E402
from r2core import EXP, PROJECT  # noqa: E402
import p0_eval as E  # noqa: E402
from common.config import dataset_dir  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLS = ["A1_L5_topN", "A1_L4_topN", "B1_topN", "ZS_fit_topN", "blob_topN", "ZS_fit_imageout", "B_fusion_logit"]


def cmmd():
    t = pd.read_csv(PROJECT / "manifests" / "cmmd" / "t_cmmd.csv")
    t["subset"] = t.patient_id.str[:2]
    d = pd.read_csv(EXP / "per_image_tcmmd.csv").merge(t[["image", "classification", "subset"]], on="image")
    out = {"note": "POST HOC (after Phase-0 numbers were seen); descriptive, no CI, not a protocol endpoint", "views": {}}
    for view in ("CC", "MLO"):
        dv = d[d.view == view]
        V = {"crosstab_subset": {k: {str(a): int(b) for a, b in g.label.value_counts().items()} for k, g in dv.groupby("subset")},
             "crosstab_pathology": {k: {str(a): int(b) for a, b in g.label.value_counts().items()} for k, g in dv.groupby("classification")},
             "median_by_label": {c: {str(k): float(v) for k, v in dv.groupby("label")[c].median().items()} for c in COLS},
             "auroc_by": {}}
        for key in ("subset", "classification"):
            for k, g in dv.groupby(key):
                if g.label.nunique() == 2:
                    V["auroc_by"][f"{key}={k}"] = {"n": int(len(g)), "n_pos": int(g.label.sum()),
                                                    **{c: float(roc_auc_score(g.label, g[c])) for c in COLS}}
        out["views"][view] = V
    (EXP / "posthoc_tcmmd.json").write_text(json.dumps(out, indent=1))
    E.meta(EXP / "posthoc_tcmmd.json", "POST HOC: T-CMMD presence AUROC by acquisition subset (D1/D2) and pathology",
           "added after the Phase-0 numbers were seen; descriptive only")
    Path(str(EXP / "posthoc_tcmmd.json") + ".meta.toml").write_text(
        Path(str(EXP / "posthoc_tcmmd.json") + ".meta.toml").read_text().replace("p0_eval.py", "p0_posthoc.py"))
    return out


def qc_sheet(n=8, seed=0):
    man = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "mass_test.csv")
    les = pd.read_csv(EXP / "lesions_tcbis.csv")
    sp = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "spacing.csv").set_index("image").spacing_mm
    recs = E.load_set("tcbis")
    cc = man[(man.view == "CC") & ~man.image.isin(les.image[les.image_has_missized_mask == 1])]
    pick = cc.sample(n, random_state=seed).index.tolist()
    root = dataset_dir("cbis_ddsm")
    names = ["A1_L5", "B1", "ZS_fit", "blob"]
    fig, axs = plt.subplots(n, 1 + len(names), figsize=(2.6 * (1 + len(names)), 3.0 * n), constrained_layout=True)
    for row, i in enumerate(pick):
        r = recs[i]
        L = les[les.image == r["image"]].sort_values("lesion_idx")
        o = rc.prepare({"idx": i, "path": str(root / r["image"]), "spacing": float(sp[r["image"]]), "zs_variants": (),
                        "lesions": [(str(root / f), s == "rescaled") for f, s in zip(L.mask_file, L.mask_status)]})
        y = np.zeros_like(o["bm"])
        for m in o["lesions"]:
            y |= m["mask"]
        assert np.array_equal(rc.unpack(r["bm"]), o["bm"])
        maps, _ = E.build_maps(r, 1.0, ("fit",))
        lo, hi = np.percentile(o["cr"][o["bm"]], [1, 99.5])
        disp = np.clip((o["cr"] - lo) / (hi - lo), 0, 1)
        axs[row, 0].imshow(disp, cmap="gray")
        axs[row, 0].set_title(f"{man.patient_id[i]} CC", fontsize=8)
        for k, nm in enumerate(names):
            p = maps[nm].cpu().numpy()
            pm = np.where(o["bm"], p, np.nan)
            a = axs[row, k + 1]
            a.imshow(disp, cmap="gray")
            a.imshow(pm, cmap="inferno", alpha=0.55)
            a.set_title(f"{nm} (max {np.nanmax(pm):.3g})", fontsize=8)
        for a in axs[row]:
            a.contour(y, levels=[0.5], colors="cyan", linewidths=0.7)
            a.set_xticks([])
            a.set_yticks([])
    fig.savefig(EXP / "qc_tcbis_cc.png", dpi=80)
    plt.close(fig)
    (EXP / "qc_tcbis_cc.png.meta.toml").write_text(
        'purpose     = "visual QC: 8 random T-CBIS CC images (seed 0) on the common frame, maps A1 L5 / B1 / GMIC zero-shot fit / '
        'blob with the lesion outline (cyan)"\nexpectation = "outline on the visible mass; maps on the same pixels"\n'
        'created     = 2026-10-04\nproduced_by = "scripts/r2/p0_posthoc.py"\n')


if __name__ == "__main__":
    print(json.dumps(cmmd()["views"]["CC"]["auroc_by"], indent=1))
    qc_sheet()
