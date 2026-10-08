"""Calibrated lesion probability heatmaps and top-k places on M-SYNTH (A1 L5 model).

A map value p = P(this pixel is lesion) for a stimulus set whose image prevalence is the view's
(p05, p10, p20, p50; full = 2/3). Calibration: 'density' (default) = one curve per view and breast density;
'pooled' = one curve per view.
"""

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import yaml

from . import core
from .core import CALIB, CALIB_DENSITY, MANIFESTS, MODEL, MSYNTH, VIZ_DEFAULT

VIEWS = ("p05", "p10", "p20", "p50", "full")
DENSITIES = ("fatty", "scattered", "hetero", "dense")
EPS = 1e-7


def load_calibrators(path=CALIB):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} missing")
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------- model
class HeatmapModel:
    """A1 L5 heatmaps: model.map(image_rel or path, view) -> dict(prob, breast, image, lesion)."""

    def __init__(self, ckpt=MODEL, calib=CALIB, device=None, calib_mode="density", density_calib=CALIB_DENSITY):
        """calib_mode: 'pooled' (one curve per view, the round-1 maps) or 'density' (one curve per view and breast
        density; the density is read from the M-SYNTH manifests, or passed to map())."""
        if calib_mode not in ("pooled", "density"):
            raise ValueError("calib_mode must be 'pooled' or 'density'")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = core.load_model(ckpt, self.device)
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
        this image alone (core.breast_mask)."""
        if rel is not None and (MSYNTH / core.breast_mask_path(rel)).exists():
            return core.load_mask(core.breast_mask_path(rel))
        return core.breast_mask(im)

    def lesion(self, rel):
        """Lesion mask from the M-SYNTH manifests, or None (lesion-free or unknown image)."""
        if rel is None:
            return None
        if self._lesion_masks is None:
            import pandas as pd
            rows = pd.concat([pd.read_csv(f, usecols=["image", "mask"]) for f in MANIFESTS.glob("*.csv")
                              if "image" in pd.read_csv(f, nrows=0).columns and "mask" in pd.read_csv(f, nrows=0).columns])
            self._lesion_masks = dict(rows.dropna().drop_duplicates("image").itertuples(index=False))
        m = self._lesion_masks.get(rel)
        return core.load_mask(m) if isinstance(m, str) and m else None

    def density(self, rel):
        """Breast density of an M-SYNTH image from the manifests (else from its path), or None."""
        if rel is None:
            return None
        if self._densities is None:
            import pandas as pd
            rows = pd.concat([pd.read_csv(f, usecols=["image", "breast_density"]) for f in MANIFESTS.glob("*.csv")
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
        x, bg = core.standardise(im, bm)
        return core.cell_logits(self.net, x, bg, self.device)

    def calibrate(self, z, view, density=None, mode=None):
        return self.calibrate_with(z, self.params(view, density, mode))

    def calibrate_with(self, z, c, shape=None):
        """Apply one calibrator entry (shift, isotonic curve, post-shift) to cell logits z -> pixel probabilities.
        shape: output (rows, cols); default the M-SYNTH frame (real images pass their own frame shape)."""
        zt = torch.from_numpy(np.asarray(z)).to(self.device).double()
        p = core.upsample_cells(torch.sigmoid(zt + c["shift"]), shape or core.SHAPE).clamp(EPS, 1 - EPS)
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
        im = core.load_msynth(rel) if rel is not None else _load_any(path)
        bm = self.breast(rel, im)
        mode = mode or self.calib_mode
        if mode == "density":
            density = density or self.density(rel)
        z = self.logits(im, bm)
        c = self.params(view, density, mode)
        prob = np.where(bm, self.calibrate_with(z, c), 0).astype(np.float32)
        return {"image": im, "breast": bm, "prob": prob, "lesion": self.lesion(rel), "rel": rel or str(path),
                "view": view, "prevalence": self.cal["views"][view]["prevalence"], "calib_mode": mode,
                "density": density, "z": z, "params": c}


# ----------------------------------------------------------------------------- top-k places + bounding boxes
def top_places(m, k=3, sep_mm=10.0, min_p=0.0, box_frac=0.5, box_max_mm=15.0):
    """The k highest peaks of a map at least sep_mm apart, with p >= min_p, each with a bounding box.

    Peaks are found on the smooth map before the isotonic step (same order, no flat plateaus); p is the calibrated
    value at the peak. Box = bounding box of the connected region around the peak where p >= box_frac * peak p and
    the pixel is nearer this peak than any other local peak (so a weak place does not spill into a stronger
    neighbour), searched within box_max_mm of the peak, at least one 2.7 mm cell wide. on_lesion (when the lesion mask is known):
    the peak lies within 2.7 mm of the lesion (the evaluation's hit rule).
    Returns [dict(rank, p, row, col, box=(r0, c0, r1, c1) end-exclusive, box_mm=(h, w), on_lesion)]."""
    import cv2
    import torch.nn.functional as F
    prob, bm = m["prob"], m["breast"]
    H, W = prob.shape
    s = torch.sigmoid(torch.as_tensor(np.asarray(m["z"])).double() + m["params"]["shift"])
    s = core.upsample_cells(s, (H, W)).float() * torch.from_numpy(bm)
    q = F.avg_pool2d(s[None, None], 8, ceil_mode=True)[0, 0]
    loc = (q == F.max_pool2d(q[None, None], 3, 1, 1)[0, 0]) & (q > 0)
    ii, jj = torch.nonzero(loc, as_tuple=True)
    allpk = np.stack([np.minimum(ii.numpy() * 8 + 4, H - 1), np.minimum(jj.numpy() * 8 + 4, W - 1)], 1)
    px_mm = core.PX_MM
    lesion_zone = None
    if m.get("lesion") is not None and m["lesion"].any():
        lesion_zone = cv2.dilate(m["lesion"].astype(np.uint8), np.ones((65, 65), np.uint8)).astype(bool)
    out, R = [], int(round(box_max_mm / px_mm))
    for t in torch.argsort(q[ii, jj], descending=True).tolist():
        r, c = min(int(ii[t]) * 8 + 4, H - 1), min(int(jj[t]) * 8 + 4, W - 1)
        if any(np.hypot(r - o["row"], c - o["col"]) * px_mm < sep_mm for o in out):
            continue
        p = float(prob[r, c])
        if p < min_p:
            break                                   # peaks come in decreasing order
        r0, r1, c0, c1 = max(r - R, 0), min(r + R + 1, H), max(c - R, 0), min(c + R + 1, W)
        near = allpk[(np.abs(allpk[:, 0] - r) <= 3 * R) & (np.abs(allpk[:, 1] - c) <= 3 * R)]
        yy, xx = np.mgrid[r0:r1, c0:c1]
        d_own = (yy - r) ** 2 + (xx - c) ** 2
        own = np.ones_like(d_own, bool)
        for pr, pc in near:
            if (pr, pc) != (r, c):
                own &= d_own <= (yy - pr) ** 2 + (xx - pc) ** 2
        win = ((prob[r0:r1, c0:c1] >= box_frac * p) & bm[r0:r1, c0:c1] & own).astype(np.uint8)
        _, lab = cv2.connectedComponents(win, connectivity=8)
        ys, xs = np.nonzero(lab == lab[r - r0, c - c0]) if lab[r - r0, c - c0] else ([r - r0], [c - c0])
        b = [int(np.min(ys)) + r0, int(np.min(xs)) + c0, int(np.max(ys)) + r0 + 1, int(np.max(xs)) + c0 + 1]
        for lo, hi, n in ((0, 2, H), (1, 3, W)):     # at least one cell (32 px) wide
            if b[hi] - b[lo] < 32:
                mid = (b[hi] + b[lo]) // 2
                b[lo], b[hi] = max(mid - 16, 0), min(mid + 16, n)
        out.append({"rank": len(out) + 1, "p": p, "row": r, "col": c, "box": tuple(b),
                    "box_mm": (round((b[2] - b[0]) * px_mm, 1), round((b[3] - b[1]) * px_mm, 1)),
                    "on_lesion": bool(lesion_zone[r, c]) if lesion_zone is not None else None})
        if len(out) == k:
            break
    return out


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


def render_places(m, places, cfg=None, heat="full", ranks=True, boxes=True, box_color=(1.0, 0.1, 0.1)):
    """Heatmap with top-k bounding boxes and rank labels. heat: 'full' (whole map), 'boxes' (map only inside the
    boxes), 'none' (boxes on the plain mammogram). Returns a figure ('figure' style) or an RGB array ('stimulus')."""
    import matplotlib.pyplot as plt
    cfg = cfg or VizConfig.load()
    mm = dict(m)
    if heat != "full":
        keep = np.zeros_like(m["breast"])
        if heat == "boxes":
            for o in places:
                r0, c0, r1, c1 = o["box"]
                keep[r0:r1, c0:c1] = True
        mm["prob"] = np.where(keep, m["prob"], 0)
    rgb = overlay_rgb(mm, cfg)
    off = _bbox(m["breast"], cfg.pad) if cfg.crop else (slice(0, None), slice(0, None))
    dr, dc = off[0].start, off[1].start
    if cfg.style == "stimulus":
        import cv2
        u8 = np.ascontiguousarray((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8))
        col = tuple(int(v * 255) for v in box_color)
        th = max(2, round(u8.shape[0] / 400))
        for o in places:
            r0, c0, r1, c1 = o["box"]
            if boxes:
                cv2.rectangle(u8, (c0 - dc, r0 - dr), (c1 - dc - 1, r1 - dr - 1), col, th)
            if ranks:
                cv2.putText(u8, str(o["rank"]), (c1 - dc + 4, max(r0 - dr + 20, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                            th * 0.45, col, th, cv2.LINE_AA)
        return u8.astype(np.float32) / 255
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    ax.imshow(rgb)
    for o in places:
        r0, c0, r1, c1 = o["box"]
        if boxes:
            ax.add_patch(Rectangle((c0 - dc - 0.5, r0 - dr - 0.5), c1 - c0, r1 - r0, fill=False, ec=box_color, lw=1.5))
        if ranks:
            ax.text(c1 - dc + 8, r0 - dr, str(o["rank"]), color=box_color, fontsize=9, fontweight="bold", va="top", clip_on=True)
    if cfg.contour and m.get("lesion") is not None and m["lesion"].any():
        ax.contour(m["lesion"][off], levels=[0.5], colors=cfg.contour_color, linewidths=0.8)
    if cfg.colorbar:
        fig.colorbar(ScalarMappable(norm=_norm(cfg), cmap=cfg.cmap), ax=ax, fraction=0.046, label="p(lesion)")
    if cfg.title:
        ax.set_title(f"{m['rel']}   view {m['view']}, {m.get('calib_mode', 'pooled')} calibration\n"
                     + ("   ".join(f"#{o['rank']} p={o['p']:.3g}" for o in places) or "no place above min p"), fontsize=8)
    ax.set_axis_off()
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
