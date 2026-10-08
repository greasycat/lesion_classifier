"""Model, M-SYNTH image IO and paths for the A1 L5 lesion heatmap (extracted verbatim from the round-1 arm A code)."""

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

PROJECT = Path(__file__).resolve().parents[1]
PKG = Path(__file__).resolve().parent
MODEL = PROJECT / "models" / "A1_centre.pt"
CALIB = PKG / "calibrators" / "calibrators_A1.json"
CALIB_DENSITY = PKG / "calibrators" / "calibrators_A1_density.json"
VIZ_DEFAULT = PROJECT / "config" / "heatmap_viz.yml"
MANIFESTS = PROJECT / "manifests" / "msynth"

PX_MM = 0.085                  # M-SYNTH pixel size
SHAPE = (1500, 3000)           # M-SYNTH frame (rows, cols), chest wall on the top edge
OS = 32                        # network output stride: one cell = 32 x 32 px = 2.7 mm


def _msynth_root():
    cfg = yaml.safe_load(open(PROJECT / "config" / "datasets.yml"))
    root = Path(cfg["datasets"]["msynth"]["root"])
    return root if root.is_absolute() else Path(cfg["data_root"]) / root


MSYNTH = _msynth_root()

# GMIC trunk (third_party/GMIC, pinned commit 594029e); imageio / h5py are imported there but unused
GMIC_DIR = PROJECT / "third_party" / "GMIC"
for _m in ("imageio", "h5py"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.path.insert(0, str(GMIC_DIR))
from src.modeling.modules import BasicBlockV1, ResNetV1  # noqa: E402


# ----------------------------------------------------------------------------- M-SYNTH IO
def breast_mask_path(image_rel):
    """'images/ld1.0/dose100/r5mm/dense/001/image.png' -> 'breast_masks/ld1.0/dose100/r5mm/dense/001.png'."""
    p = Path(image_rel)
    return Path("breast_masks").joinpath(*p.parent.parts[1:]).with_suffix(".png")


def load_msynth(image_rel):
    """uint16 PNG -> float32; the single 65535 hot pixel is replaced by its 3x3 median."""
    im = cv2.imread(str(MSYNTH / image_rel), cv2.IMREAD_UNCHANGED)
    hot = im == 65535
    if hot.any():
        med = cv2.medianBlur(im, 3)
        im = im.copy()
        im[hot] = med[hot]
    return im.astype(np.float32)


def load_mask(rel):
    return cv2.imread(str(MSYNTH / rel), cv2.IMREAD_UNCHANGED) > 0


def _mask_at(sm, floor):
    from scipy import ndimage
    v = np.rint(sm[sm >= floor]).astype(np.int64)
    P = float(np.bincount(v).argmax())
    T = P + max(0.5 * P, 6.0)
    b = cv2.morphologyEx((sm > T).astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return ndimage.binary_fill_holes(lab == k)


def breast_mask(im):
    """Breast mask of one M-SYNTH render (paddle-level threshold), for images without a shared phantom mask."""
    im = im.astype(np.float32)
    im[im >= 65535] = 0
    sm = cv2.blur(im, (15, 15))
    m = _mask_at(sm, 3)
    if m is None or m.mean() < 0.05:
        m = _mask_at(sm, 0.5)
    return m


def standardise(im, bm):
    x = np.where(bm, im, 0).astype(np.float32)
    v = x[bm]
    m, s = float(v.mean()), float(max(v.std(), 1e-5))
    return ((x - m) / s).astype(np.float32), float(-m / s)


# ----------------------------------------------------------------------------- model
class PatchNet(nn.Module):
    """GMIC local-network trunk (ResNet-18 V1, stride 32) + 1x1-conv head: one lesion logit per 2.7 mm cell."""

    def __init__(self):
        super().__init__()
        self.mode = "centre"
        self.trunk = ResNetV1(64, BasicBlockV1, [2, 2, 2, 2], input_channels=1)
        self.head = nn.Conv2d(512, 1, 1)

    def forward(self, x):
        return self.head(self.trunk(x))[:, 0]


def load_model(path=MODEL, device="cuda"):
    m = PatchNet()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    return m.eval().to(device)


@torch.no_grad()
def cell_logits(net, x, bg, device="cuda"):
    """Standardised image (H, W) -> cell logits (ceil(H/32), ceil(W/32)); padding with the background value."""
    H, W = x.shape
    t = torch.from_numpy(x).to(device)
    Hp, Wp = -(-H // OS) * OS, -(-W // OS) * OS
    tp = F.pad(t[None, None], (0, Wp - W, 0, Hp - H), value=bg)
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        return net(tp)[0].float().cpu().numpy()


def upsample_cells(p_cell, shape):
    """Bilinear (tent-kernel) upsampling of cell probabilities to pixels; convex weights."""
    h, w = p_cell.shape
    up = F.interpolate(p_cell.float()[None, None], size=(h * OS, w * OS), mode="bilinear", align_corners=False)[0, 0]
    return up[:shape[0], :shape[1]]
