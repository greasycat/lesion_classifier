# purpose:     shared pieces for round-2 Phase 0 (real-data protocol): one common evaluation frame per real image
#              (arm A's real preprocessing: flip, upstream crop, 0.085 mm resample, chest wall on top), the exact
#              geometry of that frame so lesion masks and every other model's map can be brought into it, the GMIC
#              zero-shot window geometry (eval_zeroshot 'native'/'fit') and the non-learned DoG blob map
# expectation: prepare() reproduces acore.real_preprocess and eval_zeroshot.preprocess bit for bit (checked by
#              selftest() on real images), and the zero-shot window is a pure translation of the (resized) crop;
#              if either check fails, the maps are not on the same pixels as the masks and every metric is void
# created:     2026-10-04
"""Round-2 Phase 0 core (experiments/mammography-lesion-classification-r2-phase0/protocol.toml).

Frame ("A frame"): crop = img[t:b, l:r] after the content flip; resized to (nh, nw) = round(crop * s), s = spacing/0.085;
A = rot90(resized, -1), so A has shape (nw, nh) and A[i, j] = resized[nh - 1 - j, i].
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]
for d in ("common", "patch_msynth", "gmic_msynth", "gmic"):
    sys.path.insert(0, str(PROJECT / "scripts" / d))
sys.path.insert(0, str(PROJECT / "scripts"))
import acore  # noqa: E402
import eval_zeroshot as ez  # noqa: E402
from src.data_loading import augmentations  # noqa: E402  (upstream GMIC, via eval_zeroshot's sys.path)

EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2-phase0"
PX_MM = acore.PX_MM
GRID4 = 4                                   # blob / FROC working grid: 4 x 0.085 = 0.34 mm
BLOB_R_MM = (5.0, 6.0, 7.0, 8.5, 10.0, 12.0)
BLOB_K = 1.6
WIN = ez.INPUT_SIZE


# ----------------------------------------------------------------------------- image IO
def read_image(path):
    if str(path).lower().endswith((".jpg", ".jpeg", ".png")):
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return im.astype(np.float32)
    return ez.read_dicom(path)[0]


def breast_mask(cr):
    """acore.real_preprocess breast mask, verbatim."""
    from scipy import ndimage
    lo, hi = np.percentile(cr, [0.5, 99.5])
    u8 = np.clip((cr - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    th = (cv2.GaussianBlur(u8, (15, 15), 0) > 10).astype(np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    bm = lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if n > 1 else np.ones_like(th, bool)
    return ndimage.binary_fill_holes(bm)


# ----------------------------------------------------------------------------- geometry
def frame_geom(img, spacing):
    """Content flip + upstream crop (as eval_zeroshot.preprocess / acore.real_preprocess) -> geometry dict, crop, info."""
    flip = bool(ez.chest_wall_on_right(img))
    if flip:
        img = np.ascontiguousarray(np.fliplr(img))
    err = None
    try:
        info = ez.crop_mammogram.crop_img_from_largest_connected(img, "right", True, 100, 50, 1 / 3)
    except Exception as e:  # noqa: BLE001  (same fallback window as both round-1 pipelines)
        err = repr(e)
        info = ((0, img.shape[0], 0, img.shape[1]), ((0, img.shape[0] - 1), img.shape[1]), None, 0)
    t, b, l, r = (int(v) for v in info[0])
    crop = img[t:b, l:r]
    s = spacing / PX_MM
    nh, nw = max(1, int(round(crop.shape[0] * s))), max(1, int(round(crop.shape[1] * s)))
    g = {"orig_shape": [int(img.shape[0]), int(img.shape[1])], "flip": flip, "crop": [t, b, l, r],
         "crop_shape": [int(crop.shape[0]), int(crop.shape[1])], "spacing_mm": float(spacing), "s": float(s),
         "nh": nh, "nw": nw, "frame_shape": [nw, nh], "crop_error": err}
    return g, crop, info


def to_frame(arr, g, interp):
    """Original-orientation image/mask (before the flip) -> A frame. interp: cv2 flag for the resize."""
    a = np.ascontiguousarray(np.fliplr(arr)) if g["flip"] else arr
    t, b, l, r = g["crop"]
    a = a[t:b, l:r].astype(np.float32)
    a = cv2.resize(a, (g["nw"], g["nh"]), interpolation=interp)
    return np.ascontiguousarray(np.rot90(a, -1))


def mask_to_frame(mask, g):
    """Binary lesion mask in the original image grid -> A frame (INTER_AREA on {0,1}, >= 0.5)."""
    return to_frame((mask > 0).astype(np.float32), g, cv2.INTER_AREA) >= 0.5


def frame_crop_coords(g, dev="cuda"):
    """For every A-frame pixel, its (row, col) in the crop grid (float, pixel-centre convention). Shape (2, nw, nh)."""
    nh, nw = g["nh"], g["nw"]
    H, W = g["crop_shape"]
    i = torch.arange(nw, device=dev, dtype=torch.float32)[:, None].expand(nw, nh)   # A row -> resized col
    j = torch.arange(nh, device=dev, dtype=torch.float32)[None, :].expand(nw, nh)   # A col -> resized row nh-1-j
    yr, xr = (nh - 1) - j, i
    yc = (yr + 0.5) * (H / nh) - 0.5
    xc = (xr + 0.5) * (W / nw) - 0.5
    return yc, xc


# ----------------------------------------------------------------------------- GMIC zero-shot window geometry
def zs_window_geom(cropped, rightmost, variant):
    """eval_zeroshot.gmic_input input + the pure-translation window geometry, found by pushing row/col index
    images through the same upstream window function (augmentations.random_augmentation_best_center)."""
    x, center = ez.gmic_input(cropped, rightmost, variant)
    h, w = cropped.shape
    if variant == "fit":
        sc = min(WIN[0] / h, WIN[1] / w)
        nh2, nw2 = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
    else:
        nh2, nw2 = h, w
    rows = np.broadcast_to(np.arange(1, nh2 + 1, dtype=np.float32)[:, None], (nh2, nw2)).copy()
    cols = np.broadcast_to(np.arange(1, nw2 + 1, dtype=np.float32)[None, :], (nh2, nw2)).copy()
    kw = dict(input_size=WIN, best_center=center, view="L-CC")
    R, _ = augmentations.random_augmentation_best_center(image=rows, random_number_generator=np.random.RandomState(0), **kw)
    C, _ = augmentations.random_augmentation_best_center(image=cols, random_number_generator=np.random.RandomState(0), **kw)
    ok = R > 0
    ii, jj = np.nonzero(ok)
    ro = np.unique(R[ok] - 1 - ii)
    co = np.unique(C[ok] - 1 - jj)
    assert len(ro) == 1 and len(co) == 1 and R.shape == WIN, (ro[:5], co[:5], R.shape)
    return x, {"variant": variant, "center": [int(center[0]), int(center[1])], "resized": [nh2, nw2],
               "row_off": int(ro[0]), "col_off": int(co[0]), "coverage_of_crop": float(ok.sum() / (nh2 * nw2))}


def zs_to_frame(sal, g, zg, dev="cuda"):
    """GMIC saliency (C, 46, 30) over the 2944x1920 window -> A frame (C, nw, nh) by bilinear sampling
    (identical to upstream-style bilinear upsampling to the window, align_corners=False). Pixels outside the window
    get NaN (caller fills)."""
    yc, xc = frame_crop_coords(g, dev)
    H, W = g["crop_shape"]
    nh2, nw2 = zg["resized"]
    yg = (yc + 0.5) * (nh2 / H) - 0.5 - zg["row_off"]
    xg = (xc + 0.5) * (nw2 / W) - 0.5 - zg["col_off"]
    inside = (yg >= -0.5) & (yg <= WIN[0] - 0.5) & (xg >= -0.5) & (xg <= WIN[1] - 0.5)
    grid = torch.stack([(xg + 0.5) / WIN[1] * 2 - 1, (yg + 0.5) / WIN[0] * 2 - 1], -1)[None]
    t = torch.as_tensor(sal, device=dev, dtype=torch.float32)[None]
    out = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
    return torch.where(inside[None], out, torch.full_like(out, float("nan")))


# ----------------------------------------------------------------------------- blob floor
def blob_map(x, bm):
    """Masked normalized-convolution DoG on the x4 grid (0.34 mm). x: breast-standardised A-frame image.
    Returns float32 (ceil(H/4), ceil(W/4)) response, max over radii of G_sigma - G_{k sigma}."""
    H, W = x.shape
    Hp, Wp = -(-H // GRID4) * GRID4, -(-W // GRID4) * GRID4
    xp = np.zeros((Hp, Wp), np.float32)
    mp = np.zeros((Hp, Wp), np.float32)
    xp[:H, :W] = np.where(bm, x, 0)
    mp[:H, :W] = bm
    xs = xp.reshape(Hp // GRID4, GRID4, Wp // GRID4, GRID4).sum((1, 3))
    ms = mp.reshape(Hp // GRID4, GRID4, Wp // GRID4, GRID4).sum((1, 3))
    xs = np.where(ms > 0, xs / np.maximum(ms, 1e-6), 0).astype(np.float32)
    ms = (ms / GRID4 ** 2).astype(np.float32)
    g_mm = PX_MM * GRID4
    best = np.full(xs.shape, -np.inf, np.float32)

    def smooth(sig):
        k = 2 * int(np.ceil(4 * sig)) + 1
        num = cv2.GaussianBlur(xs * ms, (k, k), sig, borderType=cv2.BORDER_CONSTANT)
        den = cv2.GaussianBlur(ms, (k, k), sig, borderType=cv2.BORDER_CONSTANT)
        return num / np.maximum(den, 1e-6)
    for r in BLOB_R_MM:
        sig = r / np.sqrt(2) / g_mm
        best = np.maximum(best, smooth(sig) - smooth(BLOB_K * sig))
    return best


def blob_to_frame(b4, shape, dev="cuda"):
    t = torch.as_tensor(b4, device=dev, dtype=torch.float32)[None, None]
    up = F.interpolate(t, size=(t.shape[2] * GRID4, t.shape[3] * GRID4), mode="bilinear", align_corners=False)[0, 0]
    return up[:shape[0], :shape[1]]


# ----------------------------------------------------------------------------- prepare (worker)
def prepare(job):
    """job: dict(idx, path, spacing, zs_variants, lesions=[(mask_path, rescale_to_full)]).
    Returns dict with A-frame image (cr), breast mask (bm), geometry, zero-shot inputs/geometry, blob map, lesion masks."""
    img = read_image(job["path"])
    g, crop, info = frame_geom(img, job["spacing"])
    cr = crop.astype(np.float32)
    cr = cv2.resize(cr, (g["nw"], g["nh"]), interpolation=cv2.INTER_AREA if g["s"] < 1 else cv2.INTER_LINEAR)
    cr = np.ascontiguousarray(np.rot90(cr, -1))
    bm = breast_mask(cr)
    out = {"idx": job["idx"], "cr": cr, "bm": bm, "geom": g}
    zs = {}
    for v in job.get("zs_variants", ()):
        zs[v] = zs_window_geom(crop, info[1], v)
    out["zs"] = zs
    x, _ = acore.standardise(cr, bm)
    out["blob"] = blob_map(x, bm)
    les = []
    for mpath, rescale in job.get("lesions", ()):
        m = read_image(mpath) if not str(mpath).endswith(".dcm") else ez.read_dicom(mpath)[0]
        m = m > 0
        if rescale:
            m = cv2.resize(m.astype(np.uint8), (g["orig_shape"][1], g["orig_shape"][0]), interpolation=cv2.INTER_NEAREST) > 0
        assert tuple(m.shape) == tuple(g["orig_shape"]), (m.shape, g["orig_shape"])
        les.append({"area_orig_px": int(m.sum()), "mask": mask_to_frame(m, g)})
    out["lesions"] = les
    return out


def pack(m):
    return {"bits": np.packbits(m.reshape(-1)), "shape": m.shape}


def unpack(p):
    return np.unpackbits(p["bits"], count=int(np.prod(p["shape"]))).reshape(p["shape"]).astype(bool)


# ----------------------------------------------------------------------------- self-test
def selftest(paths_spacings):
    """prepare() must equal acore.real_preprocess (cr, bm) and eval_zeroshot.preprocess (both variants) exactly."""
    res = []
    for k, (p, sp) in enumerate(paths_spacings):
        o = prepare({"idx": k, "path": p, "spacing": sp, "zs_variants": ("native", "fit")})
        _, cr_a, bm_a = acore.real_preprocess((k, p, sp))
        rec, inputs = ez.preprocess((k, p, "L"))
        img = read_image(p)
        g2, crop, info = frame_geom(img, sp)
        same = {"cr": bool(np.array_equal(cr_a, o["cr"])), "bm": bool(np.array_equal(bm_a, o["bm"]))}
        for v in ("native", "fit"):
            x, _ = zs_window_geom(crop, info[1], v)
            same[f"zs_{v}"] = bool(np.array_equal(x, inputs[v]))
        same["crop_window"] = list(rec["crop_window"]) == o["geom"]["crop"]
        res.append({"path": str(p), **same, "geom": o["geom"], "zs": {v: o["zs"][v][1] for v in o["zs"]}})
        assert all(v for kk, v in same.items()), same
    return res


def jdump(o):
    return json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
