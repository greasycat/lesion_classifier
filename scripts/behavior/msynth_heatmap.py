# purpose:     generate calibrated lesion probability heatmaps on M-SYNTH images for the behaviour study, using
#              the round-1 arm A map (A1 L5: centre-pixel FCN + analytic log-prior shift + bilinear upsampling +
#              isotonic calibrator fit on the M-SYNTH cal split at a declared image prevalence); library + CLI,
#              also imported by notebooks/preview_heatmaps.ipynb
# expectation: maps are identical to arm A's L5 (calibrators refit with arm A's own calib_eval code must equal
#              its saved 'full' fit, and a map recomputed from the checkpoint must match the one built from the
#              saved round-1 predictions to float precision); round-1 files are only read
# created:     2026-10-04
"""Calibrated lesion probability heatmaps for M-SYNTH (behaviour-study tool).

Model: experiments/mammography-lesion-classification-r1A/checkpoints/centre/best.pt (read-only), i.e. the map the
behaviour study uses. Calibrators: one per declared image prevalence view
    p05, p10, p20, p50   prevalence 5/10/20/50 % (p05 = the p20 fit moved by the analytic shift, as arm A did)
    full                 the cal/test design prevalence 2/3 (the view of the round-1 review heatmaps)
A map value p means: P(this pixel is lesion), for a stimulus set whose image prevalence is the view's.

Commands
    uv run python scripts/behavior/msynth_heatmap.py fit
        refit the calibrators from the saved round-1 cal predictions -> experiments/behavior_heatmaps/calibrators_A1.json
    uv run python scripts/behavior/msynth_heatmap.py render --manifest manifests/msynth/test.csv --view p10 --limit 20
    uv run python scripts/behavior/msynth_heatmap.py render --images images/ld1.0/dose100/r5mm/dense/001/image.png \
        --view p10 --style stimulus --set alpha=0.5 cmap=magma
Images are paths relative to the M-SYNTH root (config/datasets.yml) or absolute paths to an M-SYNTH image.png.

Outputs (default <msynth root>/heatmaps/A1_<view>/):
    maps/<stem>.npz   prob (float32, H x W, 0 outside the breast), breast (bool), view, prevalence
    png/<stem>.png    rendered figure, per the visual config (config/heatmap_viz.yml + --set overrides)
    index.csv         per image: max / mean p in the breast, and lesion / background means when a mask is known
"""

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "patch_msynth"))
sys.path.insert(0, str(ROOT / "scripts" / "prep"))
import acore  # noqa: E402
from common.config import dataset_dir  # noqa: E402

MSYNTH = dataset_dir("msynth")
CKPT = acore.EXP / "checkpoints" / "centre" / "best.pt"
CALIB = ROOT / "experiments" / "behavior_heatmaps" / "calibrators_A1.json"
CALIB_DENSITY = ROOT / "experiments" / "behavior_heatmaps" / "calibrators_A1_density.json"
DENSITIES = ("fatty", "scattered", "hetero", "dense")
VIZ_DEFAULT = ROOT / "config" / "heatmap_viz.yml"
VIEWS = ("p05", "p10", "p20", "p50", "full")
EPS = 1e-7


# ----------------------------------------------------------------------------- calibrators
def fit_calibrators(path=CALIB):
    """Refit arm A's L5 isotonic calibrators for every view with arm A's own code (calib_eval.cal_pass on the saved
    round-1 cal predictions) and save them with the analytic shifts. Needs a GPU (calib_eval runs on cuda)."""
    import pandas as pd
    import calib_eval as ce
    f_pix, f_win = acore.declared_priors(pd.read_csv(acore.EXP / "index_masks.csv"))
    meta, P = ce.load_preds("main")
    P = {"centre": P["centre"]}                       # L4/L5 only (skip the Wu-window ladder)
    lad = ce.Ladder(f_pix, f_win, P)
    cal_sets = {v: ce.view_images(cv) for v, (cv, _) in ce.VIEWS.items()}
    hists, _, _ = ce.cal_pass(meta, P, lad, cal_sets)
    iso = {v: ce.iso_from_hist(hists[("L4", v)]) for v in ce.VIEWS}
    out = {"model": str(CKPT.relative_to(ROOT)), "f_pix": f_pix, "eps": EPS, "views": {}}
    for v in VIEWS:
        src = "p20" if v == "p05" else v              # arm A's p05 rule: cal_p05 has too few positives
        out["views"][v] = {
            "prevalence": acore.view_prevalence(v), "pi_pix": lad.pi_pix(v),
            "shift": lad.sh_pix(src), "iso_source": src,
            "post_shift": float(acore.logit(lad.pi_pix(v)) - acore.logit(lad.pi_pix(src))) if v == "p05" else 0.0,
            "iso_x": iso[src]["x"].tolist(), "iso_y": iso[src]["y"].tolist(), "iso_steps": iso[src]["n_steps"],
            "n_cal_px": float(hists[("L4", src)][0].sum()), "n_cal_lesion_px": float(hists[("L4", src)][1].sum())}
    saved = json.loads((acore.EXP / "results" / "msynth_results.json").read_text())["isotonic_full_fit"]["L4"]
    same = (np.allclose(saved["x"], out["views"]["full"]["iso_x"]) and np.allclose(saved["y"], out["views"]["full"]["iso_y"]))
    out["check_full_matches_round1"] = bool(same)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def fit_density_calibrators(path=CALIB_DENSITY, source="full"):
    """Per-breast-density L5 calibrators: arm A's isotonic fit on the cal images of one density (cal split `source`,
    default the full cal split: ~150 lesion / 75 lesion-free images per density), moved to every view by the same
    post-fit log-prior shift arm A uses for p05. Density 'all' = the same recipe on all cal images (transfer control).
    Needs a GPU."""
    import pandas as pd
    import calib_eval as ce
    f_pix, f_win = acore.declared_priors(pd.read_csv(acore.EXP / "index_masks.csv"))
    meta, P = ce.load_preds("main")
    P = {"centre": P["centre"]}
    lad = ce.Ladder(f_pix, f_win, P)
    src_imgs = ce.view_images(ce.VIEWS[source][0])
    out = {"model": str(CKPT.relative_to(ROOT)), "f_pix": f_pix, "eps": EPS, "source": source, "densities": {}}
    for d in ("all", *DENSITIES):
        sel = meta[meta.image.isin(src_imgs) & ((meta.breast_density == d) if d != "all" else True)]
        hists, _, _ = ce.cal_pass(meta, P, lad, {source: set(sel.image)})
        iso = ce.iso_from_hist(hists[("L4", source)])
        out["densities"][d] = {v: {
            "prevalence": acore.view_prevalence(v), "pi_pix": lad.pi_pix(v), "shift": lad.sh_pix(source),
            "iso_source": f"{source}/{d}", "post_shift": float(acore.logit(lad.pi_pix(v)) - acore.logit(lad.pi_pix(source))),
            "iso_x": iso["x"].tolist(), "iso_y": iso["y"].tolist(), "iso_steps": iso["n_steps"],
            "n_images": int(len(sel)), "n_lesion_images": int(sel.lesion_present.sum()),
            "n_cal_px": float(hists[("L4", source)][0].sum()), "n_cal_lesion_px": float(hists[("L4", source)][1].sum())}
            for v in VIEWS}
        print(f"density {d}: {len(sel)} cal images ({int(sel.lesion_present.sum())} lesion), {iso['n_steps']} steps", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def load_calibrators(path=CALIB):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} missing: run `uv run python scripts/behavior/msynth_heatmap.py fit` once")
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------- model
class HeatmapModel:
    """A1 L5 heatmaps: model.map(image_rel or path, view) -> dict(prob, breast, image, lesion)."""

    def __init__(self, ckpt=CKPT, calib=CALIB, device=None, calib_mode="pooled", density_calib=CALIB_DENSITY):
        """calib_mode: 'pooled' (one curve per view, the round-1 maps) or 'density' (one curve per view and breast
        density; the density is read from the M-SYNTH manifests, or passed to map())."""
        if calib_mode not in ("pooled", "density"):
            raise ValueError("calib_mode must be 'pooled' or 'density'")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net, _ = acore.build("centre", ckpt)
        self.net.eval().to(self.device)
        self.cal = load_calibrators(calib)
        self.calib_mode = calib_mode
        self.dcal = load_calibrators(density_calib) if calib_mode == "density" else None
        self._lesion_masks = None
        self._densities = None

    # --- io
    @staticmethod
    def resolve(image):
        p = Path(image)
        if p.is_absolute():
            try:
                return str(p.relative_to(MSYNTH)), p
            except ValueError:
                return None, p
        return str(p), MSYNTH / p

    def breast(self, rel, im):
        """The phantom's shared breast mask when it exists (as training/evaluation used), else the same rule on
        this image alone (scripts/prep/msynth_breast_masks.py)."""
        if rel is not None and (MSYNTH / acore.breast_mask_path(rel)).exists():
            return acore.load_mask(acore.breast_mask_path(rel))
        from msynth_breast_masks import breast_mask
        return breast_mask(im)[0]

    def lesion(self, rel):
        """Lesion mask from the M-SYNTH manifests, or None (lesion-free or unknown image)."""
        if rel is None:
            return None
        if self._lesion_masks is None:
            import pandas as pd
            rows = pd.concat([pd.read_csv(f, usecols=["image", "mask"]) for f in (ROOT / "manifests" / "msynth").glob("*.csv")
                              if "image" in pd.read_csv(f, nrows=0).columns and "mask" in pd.read_csv(f, nrows=0).columns])
            self._lesion_masks = dict(rows.dropna().drop_duplicates("image").itertuples(index=False))
        m = self._lesion_masks.get(rel)
        return acore.load_mask(m) if isinstance(m, str) and m else None

    def density(self, rel):
        """Breast density of an M-SYNTH image from the manifests (else from its path), or None."""
        if rel is None:
            return None
        if self._densities is None:
            import pandas as pd
            rows = pd.concat([pd.read_csv(f, usecols=["image", "breast_density"]) for f in (ROOT / "manifests" / "msynth").glob("*.csv")
                              if {"image", "breast_density"} <= set(pd.read_csv(f, nrows=0).columns)])
            self._densities = dict(rows.drop_duplicates("image").itertuples(index=False))
        return self._densities.get(rel) or next((d for d in DENSITIES if f"/{d}/" in rel), None)

    def params(self, view, density=None, mode=None):
        """Calibration parameters for a view (and, in density mode, a breast density). mode overrides calib_mode
        for one call ('density' needs the model built with calib_mode='density')."""
        if (mode or self.calib_mode) == "pooled":
            return self.cal["views"][view]
        if self.dcal is None:
            raise ValueError("density calibration not loaded: build HeatmapModel(calib_mode='density')")
        if density not in DENSITIES:
            raise ValueError(f"density mode needs a breast density in {DENSITIES}, got {density!r}")
        return self.dcal["densities"][density][view]

    # --- maps
    @torch.no_grad()
    def logits(self, im, bm):
        x, bg = acore.standardise(im, bm)
        return acore.infer_image({"centre": self.net}, x, bg, None, dev=self.device)["centre"]

    def calibrate(self, z, view, density=None, mode=None):
        return self.calibrate_with(z, self.params(view, density, mode))

    def calibrate_with(self, z, c, shape=None):
        """Apply one calibrator entry (shift, isotonic curve, post-shift) to cell logits z -> pixel probabilities.
        shape: output (rows, cols); default the M-SYNTH frame (real images pass their own frame shape)."""
        zt = torch.from_numpy(np.asarray(z)).to(self.device).double()
        p = acore.upsample_cells(torch.sigmoid(zt + c["shift"]), shape or acore.SHAPE).clamp(EPS, 1 - EPS)
        L = torch.log(p) - torch.log1p(-p)
        xs = torch.tensor(c["iso_x"], device=self.device, dtype=torch.float64)
        ys = torch.tensor(c["iso_y"], device=self.device, dtype=torch.float64)
        j = torch.searchsorted(xs, L.double().contiguous()).clamp(1, len(xs) - 1)
        t = ((L - xs[j - 1]) / (xs[j] - xs[j - 1]).clamp_min(1e-12)).clamp(0, 1)
        q = (ys[j - 1] + t * (ys[j] - ys[j - 1])).clamp(EPS, 1 - EPS)
        if c["post_shift"]:
            q = torch.sigmoid(torch.log(q) - torch.log1p(-q) + c["post_shift"]).clamp(EPS, 1 - EPS)
        return q.float().cpu().numpy()

    def map(self, image, view="p10", density=None, mode=None):
        if view not in self.cal["views"]:
            raise ValueError(f"view must be one of {list(self.cal['views'])}")
        rel, path = self.resolve(image)
        im = acore.load_msynth(rel) if rel is not None else _load_any(path)
        bm = self.breast(rel, im)
        mode = mode or self.calib_mode
        if mode == "density":
            density = density or self.density(rel)
        prob = np.where(bm, self.calibrate(self.logits(im, bm), view, density, mode), 0).astype(np.float32)
        return {"image": im, "breast": bm, "prob": prob, "lesion": self.lesion(rel), "rel": rel or str(path),
                "view": view, "prevalence": self.cal["views"][view]["prevalence"], "calib_mode": mode,
                "density": density}


def _load_any(path):
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    hot = im == 65535
    if hot.any():
        im = im.copy()
        im[hot] = cv2.medianBlur(im, 3)[hot]
    return im.astype(np.float32)


# ----------------------------------------------------------------------------- visual config + rendering
@dataclass
class VizConfig:
    style: str = "figure"          # figure (axes, title, colorbar) | stimulus (native-resolution overlay, no axes)
    layout: str = "side_by_side"   # figure only: overlay | side_by_side (image | overlay) | map
    cmap: str = "inferno"
    scale: str = "log"             # log (shows every candidate region) | linear (only high p is visible)
    vmin: float = 0.0              # linear lower bound; log: lower bound used when vmin <= 0 -> log_floor
    vmax: float = 1.0
    log_floor: float = 1e-3
    alpha: float = 0.7             # overlay opacity at full colour
    alpha_by_p: bool = True        # scale opacity with normalised p, so low p fades out instead of darkening the image
    alpha_gamma: float = 0.5       # opacity = alpha * norm(p) ** alpha_gamma; < 1 keeps faint candidates visible
    threshold: float = 0.0         # pixels with p below this are not coloured
    window: tuple = (1.0, 99.5)    # display window of the mammogram, percentiles of breast pixels
    contour: bool = True           # outline the true lesion when its mask is known (figure style only)
    contour_color: str = "cyan"
    crop: bool = True              # crop to the breast bounding box
    pad: int = 40
    colorbar: bool = True
    title: bool = True
    dpi: int = 120

    @classmethod
    def load(cls, path=VIZ_DEFAULT, overrides=None):
        d = yaml.safe_load(Path(path).read_text()) if path and Path(path).exists() else {}
        d = {**(d or {}), **(overrides or {})}
        names = {f.name: f for f in fields(cls)}
        bad = set(d) - set(names)
        if bad:
            raise KeyError(f"unknown viz keys {sorted(bad)}; valid: {sorted(names)}")
        if "window" in d:
            d["window"] = tuple(d["window"])
        return cls(**d)


def parse_set(items):
    """['alpha=0.5', 'cmap=magma', 'crop=false'] -> typed dict."""
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def _norm(cfg):
    from matplotlib.colors import LogNorm, Normalize
    if cfg.scale == "log":
        return LogNorm(vmin=cfg.vmin if cfg.vmin > 0 else cfg.log_floor, vmax=cfg.vmax, clip=True)
    return Normalize(vmin=cfg.vmin, vmax=cfg.vmax, clip=True)


def _unit(cfg, p):
    """p -> colour position in [0, 1] under the configured norm (NaN and below-floor values -> 0)."""
    n = np.asarray(_norm(cfg)(np.nan_to_num(p, nan=0.0) + 1e-12), dtype=np.float64)
    return np.clip(np.nan_to_num(n, nan=0.0), 0.0, 1.0)


def _bbox(bm, pad):
    ys, xs = np.nonzero(bm)
    return slice(max(ys.min() - pad, 0), ys.max() + pad + 1), slice(max(xs.min() - pad, 0), xs.max() + pad + 1)


def _gray(im, bm, window):
    lo, hi = np.percentile(im[bm], window)
    return np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)


def overlay_rgb(m, cfg):
    """Native-resolution RGB overlay (float 0-1): mammogram in gray, p in colour where p >= threshold."""
    import matplotlib
    g = _gray(m["image"], m["breast"], cfg.window)
    p = m["prob"]
    n = _unit(cfg, p)
    col = matplotlib.colormaps[cfg.cmap](n)[..., :3]
    a = cfg.alpha * (n ** cfg.alpha_gamma if cfg.alpha_by_p else 1.0) * (m["breast"] & (p >= cfg.threshold))
    rgb = np.clip((1 - a[..., None]) * g[..., None] + a[..., None] * col, 0, 1)
    if cfg.crop:
        rs, cs = _bbox(m["breast"], cfg.pad)
        rgb = rgb[rs, cs]
    return rgb


def render(m, cfg=None):
    """Matplotlib figure for the 'figure' style (returned, not saved), or an RGB array for 'stimulus'."""
    cfg = cfg or VizConfig.load()
    if cfg.style == "stimulus":
        return overlay_rgb(m, cfg)
    import matplotlib.pyplot as plt
    g = _gray(m["image"], m["breast"], cfg.window)
    pm = np.where(m["breast"] & (m["prob"] >= cfg.threshold), m["prob"], np.nan)
    rs, cs = _bbox(m["breast"], cfg.pad) if cfg.crop else (slice(None), slice(None))
    panels = {"overlay": ["overlay"], "side_by_side": ["image", "overlay"], "map": ["map"]}[cfg.layout]
    fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), constrained_layout=True, squeeze=False)
    for ax, kind in zip(axs[0], panels):
        if kind in ("image", "overlay"):
            ax.imshow(g[rs, cs], cmap="gray", vmin=0, vmax=1)
        if kind in ("overlay", "map"):
            alpha = 1.0
            if kind == "overlay":
                alpha = cfg.alpha
                if cfg.alpha_by_p:  # fade low p to transparent instead of painting it dark
                    alpha = cfg.alpha * _unit(cfg, pm[rs, cs]) ** cfg.alpha_gamma
            h = ax.imshow(pm[rs, cs], cmap=cfg.cmap, norm=_norm(cfg), alpha=alpha)
            if cfg.colorbar:
                fig.colorbar(h, ax=ax, fraction=0.046, label="p(lesion)")
        if cfg.contour and m["lesion"] is not None and m["lesion"].any():
            ax.contour(m["lesion"][rs, cs], levels=[0.5], colors=cfg.contour_color, linewidths=0.8)
        ax.set_axis_off()
    if cfg.title:
        fig.suptitle(f"{m['rel']}\nview {m['view']} (image prevalence {m['prevalence']:.2g}), "
                     f"max p {np.nanmax(pm) if np.isfinite(pm).any() else 0:.3f}", fontsize=8)
    return fig


def save(m, cfg, out_dir, stem):
    """Write maps/<stem>.npz, png/<stem>.png and return the index row."""
    from PIL import Image
    (out_dir / "maps").mkdir(parents=True, exist_ok=True)
    (out_dir / "png").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "maps" / f"{stem}.npz", prob=m["prob"], breast=m["breast"],
                        view=m["view"], prevalence=m["prevalence"], image=m["rel"])
    r = render(m, cfg)
    if cfg.style == "stimulus":
        Image.fromarray((np.clip(r, 0, 1) * 255).round().astype(np.uint8)).save(out_dir / "png" / f"{stem}.png")
    else:
        import matplotlib.pyplot as plt
        r.savefig(out_dir / "png" / f"{stem}.png", dpi=cfg.dpi)
        plt.close(r)
    p, b, l = m["prob"], m["breast"], m["lesion"]
    row = {"image": m["rel"], "stem": stem, "view": m["view"], "prevalence": m["prevalence"],
           "calib_mode": m.get("calib_mode", "pooled"), "density": m.get("density"),
           "max_p": float(p[b].max()), "mean_p_breast": float(p[b].mean())}
    if l is not None and l.any():
        row |= {"mean_p_lesion": float(p[l & b].mean()), "max_p_lesion": float(p[l & b].max()),
                "mean_p_background": float(p[b & ~l].mean())}
    return row


def stem_of(rel):
    return rel.removeprefix("images/").removesuffix("/image.png").replace("/", "_") if rel.endswith("image.png") \
        else Path(rel).stem


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="refit the per-view calibrators (once; needs a GPU)")
    f.add_argument("--out", type=Path, default=None)
    f.add_argument("--density", action="store_true", help="fit the per-breast-density calibrators instead")
    r = sub.add_parser("render", help="generate heatmaps")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", nargs="+", help="image paths (relative to the M-SYNTH root, or absolute)")
    src.add_argument("--manifest", type=Path, help="CSV with an 'image' column (e.g. manifests/msynth/test.csv)")
    r.add_argument("--where", nargs="*", default=[], help="manifest filters col=value, e.g. lesion_present=1 dose_pct=20")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--view", default="p10", choices=VIEWS)
    r.add_argument("--out", type=Path, default=None, help="default <msynth>/heatmaps/A1_<view> (A1d_<view> for --calib density)")
    r.add_argument("--calib", default="pooled", choices=["pooled", "density"],
                   help="pooled: one calibration curve per view (round-1 maps); density: one per view and breast density")
    r.add_argument("--viz", type=Path, default=VIZ_DEFAULT, help="visual config YAML")
    r.add_argument("--set", nargs="*", default=[], help="viz overrides key=value, e.g. style=stimulus alpha=0.5")
    r.add_argument("--device", default=None)
    a = ap.parse_args()

    if a.cmd == "fit":
        if a.density:
            out = fit_density_calibrators(a.out or CALIB_DENSITY)
            print(f"density calibrators -> {a.out or CALIB_DENSITY}; densities {list(out['densities'])}")
            return
        out = fit_calibrators(a.out or CALIB)
        print(f"calibrators -> {a.out or CALIB}; views {list(out['views'])}; 'full' matches round 1: {out['check_full_matches_round1']}")
        return
    cfg = VizConfig.load(a.viz, parse_set(a.set))
    if a.images:
        images = a.images
    else:
        import pandas as pd
        df = pd.read_csv(a.manifest)
        for w in a.where:
            k, v = w.split("=", 1)
            df = df[df[k].astype(str) == v]
        images = df.image.tolist()
    if a.limit:
        images = images[:a.limit]
    out = a.out or (MSYNTH / "heatmaps" / f"{'A1d' if a.calib == 'density' else 'A1'}_{a.view}")
    model = HeatmapModel(device=a.device, calib_mode=a.calib)
    rows = []
    for i, img in enumerate(images, 1):
        m = model.map(img, a.view)
        rows.append(save(m, cfg, out, stem_of(m["rel"])))
        print(f"[{i}/{len(images)}] {rows[-1]['stem']}  max p {rows[-1]['max_p']:.3f}", flush=True)
    with open(out / "index.csv", "w", newline="") as fh:
        keys = sorted({k for r_ in rows for k in r_}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out / "viz_config.json").write_text(json.dumps(asdict(cfg), indent=1))
    print(f"{len(rows)} heatmaps -> {out}")


if __name__ == "__main__":
    main()
