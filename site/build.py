"""Build the static heatmap preview site (GitHub Pages): site/static/* + precomputed data -> site/_build/.

Per image (a stratified sample of M-SYNTH test images; M-SYNTH is CC0): a cropped, 4x-downsampled grayscale JPEG; per
prevalence view a log-coded calibrated map PNG (density calibration); the top 10 places with boxes; the lesion outline.
The browser does the rest (colormap, opacity, log floor, k, min p, heat mode, outline).

Map code: v = round((log10(p) + 4) / 4 * 255) for p >= 1e-4 inside the breast, else 0 (transparent).
Run: uv run python site/build.py [--per-cell 20]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import msynth_heatmap as mh  # noqa: E402
from msynth_heatmap import core  # noqa: E402

OUT = HERE / "_build"
VIEWS = ("p05", "p10", "p20", "p50")
DS = 2                     # display downsampling (0.17 mm per display pixel)
PAD = 40
CMAPS = ("inferno", "magma", "plasma", "viridis", "turbo", "hot", "jet", "Reds")


def encode(p, bm):
    v = np.where(bm & (p >= 1e-4), np.round((np.log10(np.clip(p, 1e-4, 1)) + 4) / 4 * 255), 0)
    return np.clip(v, 0, 255).astype(np.uint8)


def sample(per_cell):
    t = pd.read_csv(core.MANIFESTS / "test.csv")
    parts = []
    for (bd, les), g in t.groupby(["breast_density", "lesion_present"]):
        if les:   # spread over lesion density x radius
            g = pd.concat([x.sample(min(len(x), -(-per_cell // 6)), random_state=0)
                           for _, x in g.groupby(["lesion_density", "lesion_radius_mm"])])
        parts.append(g.sample(min(len(g), per_cell), random_state=0))
    return pd.concat(parts).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=20, help="images per (breast density x lesion present) cell")
    a = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(HERE / "static", OUT)
    (OUT / "data" / "img").mkdir(parents=True)
    (OUT / "data" / "map").mkdir(parents=True)
    import matplotlib
    luts = {c: (matplotlib.colormaps[c](np.linspace(0, 1, 256))[:, :3] * 255).round().astype(int).tolist() for c in CMAPS}

    S = sample(a.per_cell)
    model = mh.HeatmapModel()
    items = []
    for i, r in S.iterrows():
        m0 = model.map(r.image, VIEWS[0])
        bm = m0["breast"]
        rs, cs = mh.heatmap._bbox(bm, PAD)
        H, W = (rs.stop - rs.start) // DS * DS, (cs.stop - cs.start) // DS * DS
        rs, cs = slice(rs.start, rs.start + H), slice(cs.start, cs.start + W)
        size = (int(W // DS), int(H // DS))
        gray = mh.heatmap._gray(m0["image"], bm, (1.0, 99.5))[rs, cs]
        iid = f"{i:03d}"
        cv2.imwrite(str(OUT / "data" / "img" / f"{iid}.jpg"), cv2.resize((gray * 255).astype(np.uint8), size, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        bmd = cv2.resize(bm[rs, cs].astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 0.5
        to_d = lambda rr, cc: [round((rr - rs.start) / DS, 1), round((cc - cs.start) / DS, 1)]  # noqa: E731
        views = {}
        for v in VIEWS:
            m = m0 if v == VIEWS[0] else model.map(r.image, v)
            pd_ = cv2.resize(m["prob"][rs, cs], size, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT / "data" / "map" / f"{iid}_{v}.png"), encode(pd_, bmd))
            places = mh.top_places(m, k=10)
            views[v] = {"max_p": round(float(m["prob"][bm].max()), 5),
                        "places": [{"rank": o["rank"], "p": round(o["p"], 6), "peak": to_d(o["row"], o["col"]),
                                    "box": to_d(o["box"][0], o["box"][1]) + to_d(o["box"][2], o["box"][3]),
                                    "box_mm": list(o["box_mm"]), "on_lesion": o["on_lesion"]} for o in places]}
        outline = []
        if m0["lesion"] is not None and m0["lesion"].any():
            cnts, _ = cv2.findContours(m0["lesion"][rs, cs].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            outline = [[[round(float(y) / DS, 1), round(float(x) / DS, 1)] for x, y in c[:, 0, :][::2]] for c in cnts]
        items.append({"id": iid, "image": r.image, "w": size[0], "h": size[1], "breast_density": r.breast_density,
                      "lesion": int(r.lesion_present), "lesion_density": float(r.lesion_density) if r.lesion_present else None,
                      "radius_mm": float(r.lesion_radius_mm) if r.lesion_present else None, "dose": int(r.dose_pct),
                      "views": views, "outline": outline})
        print(f"[{len(items)}/{len(S)}] {r.image}", flush=True)
    meta = {"views": {v: model.cal["views"][v]["prevalence"] for v in VIEWS}, "calibration": "density",
            "px_mm": core.PX_MM * DS, "map_code": "v = round((log10(p) + 4) / 4 * 255), p >= 1e-4; 0 = none", "cmaps": luts}
    (OUT / "data" / "items.json").write_text(json.dumps({"meta": meta, "items": items}, separators=(",", ":"), allow_nan=False))
    print(f"{len(items)} images -> {OUT}")


if __name__ == "__main__":
    main()
