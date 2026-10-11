# purpose:     shared pieces for round-1 arm A (prior-corrected patch lesion maps on M-SYNTH): image
#              standardisation, the two window/pixel populations and their class-conditionally uniform
#              samplers, the GMIC-local-network ResNet-18 patch net (Wu window head / centre-pixel FCN head),
#              lattice sliding windows, Hann/uniform/bilinear stitching, declared priors from cal masks,
#              real-image preprocessing (eval_zeroshot crop -> 0.085 mm grid -> M-SYNTH orientation)
# expectation: the stitching kernels must be convex (weights sum to 1 at every covered pixel) and the
#              centre-cell geometry must put FCN cell (i,j) on pixel (32i+16, 32j+16) (checked by
#              selftest()); if either fails, every map metric of arm A is void
# created:     2026-10-03
"""Arm A shared code (designs/A.toml). Upstream GMIC is imported unmodified as a library.

Conventions
- M-SYNTH native frame: 1500 x 3000 (rows x cols), chest wall on the top edge, 0.085 mm/px.
- Standardisation: non-breast pixels are set to raw 0 (GMIC rule), then the image is standardised by
  the mean/std of its BREAST pixels (not the whole canvas: real images have arbitrary canvas sizes).
  Padding outside the image uses the standardised value of raw 0.
- Wu window: 256x256 centred at c covers [c-128, c+128). Window population = windows that contain at
  least one breast pixel (centre in dilate(breast, 256 box, anchor 128)). Window label = any lesion
  pixel inside. Inference lattice: centres (128 i, 128 j) inside the image.
- Centre-pixel crop: 256x256 crop with the target pixel at (144, 144) so it sits in output cell (4, 4)
  of the stride-32 trunk (cell k covers crop pixels 32k..32k+31; target at offset 16). FCN inference:
  cell (i, j) <-> pixel (32 i + 16, 32 j + 16); bilinear upsampling (align_corners=False) puts cell
  centres at 32 i + 15.5.
"""

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402

GMIC_DIR = PROJECT / "third_party" / "GMIC"
for _m in ("imageio", "h5py"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.path.insert(0, str(GMIC_DIR))
from src.modeling.modules import BasicBlockV1, ResNetV1  # noqa: E402

MSYNTH = dataset_dir("msynth")
MAN = PROJECT / "manifests" / "msynth"
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r1A"
EXP_B = PROJECT / "experiments" / "mammography-lesion-classification-r1B"
PX_MM = 0.085
SHAPE = (1500, 3000)
CROP, HALF, STEP, OS, TGT = 256, 128, 128, 32, 144
GMIC_WEIGHTS = GMIC_DIR / "models" / "sample_model_1.p"
LOGIT_CLAMP = float(np.log(1 - 1e-7) - np.log(1e-7))
BOX = np.ones((CROP, CROP), np.uint8)
NOMINAL = {"p05": 0.05, "p10": 0.10, "p20": 0.20, "p50": 0.50}


# ----------------------------------------------------------------------------- M-SYNTH IO
def breast_mask_path(image_rel):
    p = Path(image_rel)
    return Path("breast_masks").joinpath(*p.parent.parts[1:]).with_suffix(".png")


def load_msynth(image_rel):
    """uint16 PNG -> float32; the single 65535 hot pixel is replaced by its 3x3 median (as arm B)."""
    im = cv2.imread(str(MSYNTH / image_rel), cv2.IMREAD_UNCHANGED)
    hot = im == 65535
    if hot.any():
        med = cv2.medianBlur(im, 3)
        im = im.copy()
        im[hot] = med[hot]
    return im.astype(np.float32)


def load_mask(rel):
    return cv2.imread(str(MSYNTH / rel), cv2.IMREAD_UNCHANGED) > 0


def load_row(r):
    """(image, breast mask, lesion mask (all False if lesion-free)) for a manifest row."""
    im = load_msynth(r["image"])
    bm = load_mask(breast_mask_path(r["image"]))
    lm = load_mask(r["mask"]) & bm if isinstance(r["mask"], str) else np.zeros_like(bm)
    return im, bm, lm


def standardise(im, bm):
    x = np.where(bm, im, 0).astype(np.float32)
    v = x[bm]
    m, s = float(v.mean()), float(max(v.std(), 1e-5))
    x = (x - m) / s
    return x.astype(np.float32), float(-m / s)


def window_sets(bm, lm):
    """Window-centre populations: pop = windows containing a breast pixel; pos = windows containing a
    lesion pixel (subset of pop since lesion is inside the breast)."""
    pop = cv2.dilate(bm.astype(np.uint8), BOX, anchor=(HALF, HALF)) > 0
    pos = cv2.dilate(lm.astype(np.uint8), BOX, anchor=(HALF, HALF)) > 0 if lm.any() else np.zeros_like(bm)
    return pop, pos


def lattice(shape):
    rr = np.arange(0, shape[0], STEP)
    cc = np.arange(0, shape[1], STEP)
    return rr, cc


# ----------------------------------------------------------------------------- crops
def crop_at(x, bg, r, c, r_off=HALF, c_off=HALF):
    """256x256 crop such that pixel (r, c) lands at (r_off, c_off); outside the image -> bg."""
    H, W = x.shape
    out = np.full((CROP, CROP), bg, np.float32)
    r0, c0 = r - r_off, c - c_off
    a0, a1 = max(r0, 0), min(r0 + CROP, H)
    b0, b1 = max(c0, 0), min(c0 + CROP, W)
    if a1 > a0 and b1 > b0:
        out[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = x[a0:a1, b0:b1]
    return out


def centre_crop(x, bg, r, c, vflip, hflip):
    """Centre-pixel crop with flips; the target ends at (TGT, TGT) after flipping."""
    ro = (CROP - 1 - TGT) if vflip else TGT
    co = (CROP - 1 - TGT) if hflip else TGT
    cr = crop_at(x, bg, r, c, ro, co)
    if vflip:
        cr = cr[::-1]
    if hflip:
        cr = cr[:, ::-1]
    return np.ascontiguousarray(cr)


def wu_crop(x, bg, r, c, vflip, hflip):
    cr = crop_at(x, bg, r, c)
    if vflip:
        cr = cr[::-1]
    if hflip:
        cr = cr[:, ::-1]
    return np.ascontiguousarray(cr)


# ----------------------------------------------------------------------------- model
class PatchNet(nn.Module):
    """GMIC local-network trunk (ResNet-18 V1, stride 32) + 1x1-conv binary head.
    mode 'wu': global average pool -> 1x1 conv -> one logit per window.
    mode 'centre': 1x1 conv on the feature map -> logit per stride-32 cell."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.trunk = ResNetV1(64, BasicBlockV1, [2, 2, 2, 2], input_channels=1)
        self.head = nn.Conv2d(512, 1, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def load_gmic(self, path=GMIC_WEIGHTS):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        tr = {k[len("dn_resnet."):]: v for k, v in sd.items() if k.startswith("dn_resnet.")}
        # GMIC expands the 1-channel crop to 3 identical channels: summing conv1 over input channels is exact
        tr["conv1.weight"] = tr["conv1.weight"].sum(1, keepdim=True)
        res = self.trunk.load_state_dict(tr, strict=True)
        return {"n_tensors": len(tr), "missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys)}

    def forward(self, x):
        f = self.trunk(x)
        if self.mode == "wu":
            return self.head(f.mean((2, 3), keepdim=True)).flatten()
        return self.head(f)[:, 0]


def build(mode, ckpt=None):
    m = PatchNet(mode)
    info = None
    if ckpt is None:
        info = m.load_gmic()
    else:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model"])
    return m, info


# ----------------------------------------------------------------------------- inference on one image
@torch.no_grad()
def infer_image(nets, x, bg, pop, dev="cuda", batch=128):
    """x: standardised image (H, W). Returns centre cell logits (ceil(H/32), ceil(W/32)) and Wu lattice
    window logits (len(rr), len(cc)) for all lattice windows, plus the population flag per window."""
    H, W = x.shape
    out = {}
    t = torch.from_numpy(x).to(dev)
    if "centre" in nets:
        Hp, Wp = -(-H // OS) * OS, -(-W // OS) * OS
        tp = F.pad(t[None, None], (0, Wp - W, 0, Hp - H), value=bg)
        with torch.autocast("cuda", dtype=torch.float16):
            out["centre"] = nets["centre"](tp)[0].float().cpu().numpy()
    if "wu" in nets:
        rr, cc = lattice((H, W))
        tp = F.pad(t[None, None], (HALF, HALF + CROP, HALF, HALF + CROP), value=bg)[0, 0]
        crops = tp.unfold(0, CROP, STEP).unfold(1, CROP, STEP)[:len(rr), :len(cc)]
        crops = crops.reshape(-1, 1, CROP, CROP)
        z = []
        for k in range(0, len(crops), batch):
            with torch.autocast("cuda", dtype=torch.float16):
                z.append(nets["wu"](crops[k:k + batch].contiguous()).float())
        out["wu"] = torch.cat(z).reshape(len(rr), len(cc)).cpu().numpy()
        out["wu_pop"] = pop[np.ix_(rr, cc)]
    return out


# ----------------------------------------------------------------------------- stitching (GPU)
def hann_kernel(dev="cuda"):
    t = (torch.arange(CROP, device=dev, dtype=torch.float64) + 0.5) / CROP
    w = torch.sin(np.pi * t) ** 2
    return (w[:, None] * w[None, :]).float()


_STITCH_CACHE = {}


def _footprint(n, size, kernel, dev):
    """(size, n) matrix: column i holds the 1-D window weight of lattice window i (centre 128 i) on image rows."""
    key = (n, size, kernel, str(dev))
    if key not in _STITCH_CACHE:
        t = (torch.arange(CROP, device=dev, dtype=torch.float64) + 0.5) / CROP
        w = torch.ones(CROP, device=dev, dtype=torch.float64) if kernel == "uniform" else torch.sin(np.pi * t) ** 2
        A = torch.zeros(size, n, device=dev, dtype=torch.float64)
        for i in range(n):
            a0 = i * STEP - HALF
            lo, hi = max(a0, 0), min(a0 + CROP, size)
            if hi > lo:
                A[lo:hi, i] = w[lo - a0:hi - a0]
        _STITCH_CACHE[key] = A
    return _STITCH_CACHE[key]


def stitch_windows(p_win, valid, shape, kernel):
    """Convex footprint stitching of window probabilities (n_r, n_c) on the 128 lattice.
    kernel: 'uniform' (Wu 2019 footprint averaging) or 'hann' (separable sin^2 window).
    Pixel value = sum_w K_w(x) p_w / sum_w K_w(x) over valid windows covering x; uncovered pixels -> nan."""
    dev = p_win.device
    Ar = _footprint(p_win.shape[0], shape[0], kernel, dev)
    Ac = _footprint(p_win.shape[1], shape[1], kernel, dev)
    v = valid.double()
    num = Ar @ (torch.nan_to_num(p_win.double()) * v) @ Ac.T
    den = Ar @ v @ Ac.T
    return torch.where(den > 1e-12, num / den.clamp_min(1e-12), torch.full_like(num, float("nan")))


def upsample_cells(p_cell, shape):
    """Bilinear (tent-kernel) upsampling of cell probabilities to pixels; convex weights."""
    h, w = p_cell.shape
    up = F.interpolate(p_cell.float()[None, None], size=(h * OS, w * OS), mode="bilinear", align_corners=False)[0, 0]
    return up[:shape[0], :shape[1]]


# ----------------------------------------------------------------------------- priors from cal masks
def logit(p):
    p = np.asarray(p, np.float64)
    return np.log(p) - np.log1p(-p)


def declared_priors(index):
    """pi_t_pix(p) = p * mean over cal lesion images of lesion/breast area;
    pi_t_win(p) = p * mean over cal lesion images of positive/population lattice-window fraction."""
    cal = index[(index.split == "cal") & (index.lesion_present == 1)]
    f_pix = float((cal.lesion_area / cal.breast_area).mean())
    f_win = float((cal.n_lat_pos / cal.n_lat_pop).mean())
    return f_pix, f_win


def view_prevalence(view):
    """Declared image prevalence of a view; 'full' uses the cal/test design prevalence (2/3)."""
    return NOMINAL.get(view, 600 / 900)


# ----------------------------------------------------------------------------- real images
def real_preprocess(job):
    """Real DICOM -> M-SYNTH-like frame at 0.085 mm. Steps: eval_zeroshot read + content-based flip
    (chest wall left) + upstream largest-connected-component crop; resample by spacing/0.085 (INTER_AREA
    when shrinking); rotate so the chest wall is on the top edge; breast mask = low threshold on the resampled
    crop above 4% of its intensity range, opened, largest component, holes filled."""
    from scipy import ndimage
    sys.path.insert(0, str(PROJECT / "scripts" / "gmic"))
    import eval_zeroshot as ez
    idx, path, spacing = job
    img, _ = ez.read_dicom(path)
    if ez.chest_wall_on_right(img):
        img = np.ascontiguousarray(np.fliplr(img))
    try:
        info = ez.crop_mammogram.crop_img_from_largest_connected(img, "right", True, 100, 50, 1 / 3)
        t, b, l, r = info[0]
    except Exception:  # noqa: BLE001
        t, b, l, r = 0, img.shape[0], 0, img.shape[1]
    cr = img[t:b, l:r].astype(np.float32)
    s = spacing / PX_MM
    nh, nw = max(1, int(round(cr.shape[0] * s))), max(1, int(round(cr.shape[1] * s)))
    cr = cv2.resize(cr, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    cr = np.ascontiguousarray(np.rot90(cr, -1))  # chest wall: left edge -> top edge
    lo, hi = np.percentile(cr, [0.5, 99.5])
    u8 = np.clip((cr - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    # Otsu splits fatty from dense tissue on for-presentation FFDM (CMMD); the background is near 0 on
    # both real sets, so a low fixed level (4% of the 0.5-99.5 percentile range) separates breast from air
    th = (cv2.GaussianBlur(u8, (15, 15), 0) > 10).astype(np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    bm = lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if n > 1 else np.ones_like(th, bool)
    bm = ndimage.binary_fill_holes(bm)
    return idx, cr, bm


# ----------------------------------------------------------------------------- self-test
def selftest():
    dev = "cuda"
    # 1. stitching convexity: a constant window probability must stitch to that constant everywhere covered
    rr, cc = lattice(SHAPE)
    pw = torch.full((len(rr), len(cc)), 0.3, device=dev)
    valid = torch.ones_like(pw, dtype=torch.bool)
    for k in ("uniform", "hann"):
        m = stitch_windows(pw, valid, SHAPE, k)
        assert torch.isfinite(m).all() and (m - 0.3).abs().max() < 1e-5, (k, float((m - 0.3).abs().max()))
    # interior Hann partition of unity
    K = hann_kernel(dev)
    s = K[:128, :128] + K[128:, :128] + K[:128, 128:] + K[128:, 128:]
    assert (s - 1).abs().max() < 1e-5
    up = upsample_cells(torch.full((47, 94), 0.2, device=dev), SHAPE)
    assert (up - 0.2).abs().max() < 1e-6
    # 2. centre geometry: an impulse at pixel (32i+16, 32j+16) must be read by cell (i, j) of a
    # stride-32 'probe' (avg-pool) and a crop centred there must put it at (TGT, TGT)
    x = np.zeros(SHAPE, np.float32)
    i, j = 20, 40
    x[32 * i + 16, 32 * j + 16] = 1
    pooled = F.avg_pool2d(torch.from_numpy(np.pad(x, ((0, 4), (0, 8))))[None, None], OS)[0, 0]
    assert tuple(np.unravel_index(int(pooled.argmax()), pooled.shape)) == (i, j)
    for vf in (False, True):
        for hf in (False, True):
            cr = centre_crop(x, 0.0, 32 * i + 16, 32 * j + 16, vf, hf)
            assert cr[TGT, TGT] == 1, (vf, hf)
    # 3. GMIC weights load into the trunk
    m, info = build("centre")
    print("selftest ok; GMIC trunk load:", info)
    return info


if __name__ == "__main__":
    selftest()
