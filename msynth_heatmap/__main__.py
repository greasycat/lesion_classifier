"""CLI: python -m msynth_heatmap render | topk  (see --help)."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .core import MSYNTH
from .heatmap import VIEWS, VIZ_DEFAULT, HeatmapModel, VizConfig, parse_set, render_places, save, stem_of, top_places


def _add_source(r):
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", nargs="+", help="image paths (relative to the M-SYNTH root, or absolute)")
    src.add_argument("--manifest", type=Path, help="CSV with an 'image' column (e.g. manifests/msynth/test.csv)")
    r.add_argument("--where", nargs="*", default=[], help="manifest filters col=value, e.g. lesion_present=1 dose_pct=20")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--view", default="p10", choices=VIEWS, help="declared image prevalence of the stimulus set")
    r.add_argument("--calib", default="density", choices=["density", "pooled"],
                   help="density (default): one calibration curve per view and breast density; pooled: round-1 maps")
    r.add_argument("--out", type=Path, default=None)
    r.add_argument("--viz", type=Path, default=VIZ_DEFAULT, help="visual config YAML")
    r.add_argument("--set", nargs="*", default=[], help="viz overrides key=value, e.g. style=stimulus alpha=0.5")
    r.add_argument("--device", default=None)


def _images(a):
    if a.images:
        images = a.images
    else:
        import pandas as pd
        df = pd.read_csv(a.manifest)
        for w in a.where:
            k, v = w.split("=", 1)
            df = df[df[k].astype(str) == v]
        images = df.image.tolist()
    return images[:a.limit] if a.limit else images


def _write_csv(path, rows):
    keys = list(dict.fromkeys(k for r_ in rows for k in r_))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(prog="msynth_heatmap", description="Calibrated lesion heatmaps and top-k boxes on M-SYNTH")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="generate heatmaps")
    _add_source(r)
    t = sub.add_parser("topk", help="top-k places with bounding boxes")
    _add_source(t)
    t.add_argument("--k", type=int, default=3)
    t.add_argument("--min-p", type=float, default=0.0, help="drop places below this probability")
    t.add_argument("--sep-mm", type=float, default=10.0, help="minimum distance between places")
    t.add_argument("--box-frac", type=float, default=0.5, help="box = region around the peak with p >= frac * peak p")
    t.add_argument("--heat", default="full", choices=["full", "boxes", "none"], help="heatmap: whole map, inside boxes, none")
    t.add_argument("--no-ranks", action="store_true", help="do not draw rank numbers")
    t.add_argument("--save-maps", action="store_true", help="also write maps/<stem>.npz")
    a = ap.parse_args()

    cfg = VizConfig.load(a.viz, parse_set(a.set))
    images = _images(a)
    tag = f"{'A1d' if a.calib == 'density' else 'A1'}_{a.view}" + (f"_top{a.k}" if a.cmd == "topk" else "")
    out = a.out or (MSYNTH / "heatmaps" / tag)
    model = HeatmapModel(device=a.device, calib_mode=a.calib)
    rows = []
    for i, img in enumerate(images, 1):
        m = model.map(img, a.view)
        stem = stem_of(m["rel"])
        if a.cmd == "render":
            rows.append(save(m, cfg, out, stem))
            print(f"[{i}/{len(images)}] {stem}  max p {rows[-1]['max_p']:.3f}", flush=True)
            continue
        places = top_places(m, a.k, a.sep_mm, a.min_p, a.box_frac)
        (out / "png").mkdir(parents=True, exist_ok=True)
        fig = render_places(m, places, cfg, heat=a.heat, ranks=not a.no_ranks)
        if cfg.style == "stimulus":
            from PIL import Image
            Image.fromarray((fig * 255).round().astype(np.uint8)).save(out / "png" / f"{stem}.png")
        else:
            import matplotlib.pyplot as plt
            fig.savefig(out / "png" / f"{stem}.png", dpi=cfg.dpi)
            plt.close(fig)
        if a.save_maps:
            (out / "maps").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "maps" / f"{stem}.npz", prob=m["prob"], breast=m["breast"], view=m["view"],
                                prevalence=m["prevalence"], image=m["rel"])
        for o in places:
            r0, c0, r1, c1 = o["box"]
            rows.append({"image": m["rel"], "stem": stem, "view": m["view"], "calib_mode": m["calib_mode"],
                         "density": m["density"], "rank": o["rank"], "p": round(o["p"], 6), "row": o["row"], "col": o["col"],
                         "box_r0": r0, "box_c0": c0, "box_r1": r1, "box_c1": c1, "box_h_mm": o["box_mm"][0],
                         "box_w_mm": o["box_mm"][1], "on_lesion": o["on_lesion"]})
        print(f"[{i}/{len(images)}] {stem}  " + " ".join(f"#{o['rank']} p={o['p']:.3g}" for o in places), flush=True)
    if rows:
        _write_csv(out / ("index.csv" if a.cmd == "render" else "places.csv"), rows)
    (out / "viz_config.json").write_text(json.dumps(asdict(cfg) | ({"k": a.k, "min_p": a.min_p, "sep_mm": a.sep_mm,
                                                                      "box_frac": a.box_frac, "heat": a.heat} if a.cmd == "topk" else {}), indent=1))
    print(f"{len(images)} images -> {out}")



if __name__ == "__main__":
    main()
