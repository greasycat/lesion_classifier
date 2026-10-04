# purpose:     shared pieces for round-1 arm B (GMIC retrained on M-SYNTH): M-SYNTH loading and GMIC
#              input geometry (and its inverse, for mapping the saliency map back to native pixels),
#              the GMIC training forward that exposes logits, and GMIC's loss
# expectation: a round trip native -> GMIC window -> native must put a lesion-centred saliency cell back
#              on the lesion (checked by selftest_geometry); if it does not, every map metric is void
# created:     2026-10-03
"""Arm B shared code. Upstream GMIC (third_party/GMIC) is imported unmodified as a library.

M-SYNTH geometry. Raw images are 1500 x 3000 (rows x cols), chest wall on the top edge. GMIC wants
a portrait CC view facing right (chest wall on the left), so the image is rotated 90 degrees
counter-clockwise (np.rot90 k=1: top edge -> left edge), giving 3000 x 1500. Non-breast pixels are
set to 0 (air, as in the real FFDM inputs GMIC was trained on), the breast bounding box is cropped and
placed in the 2944 x 1920 GMIC window at native 0.085 mm (no resize): centred vertically with zero
padding top and bottom (upstream CC rule), chest wall at column 0, zero padding on the right. A crop
taller than 2944 rows is cut to a 2944-row window centred on the breast centroid. Then per-window
standardisation (upstream loading.standard_normalize_single_image).
"""

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402

GMIC_DIR = PROJECT / "third_party" / "GMIC"
for _m in ("imageio", "h5py"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.path.insert(0, str(GMIC_DIR))
from src.constants import PERCENT_T_DICT  # noqa: E402
from src.modeling import gmic  # noqa: E402

MSYNTH = dataset_dir("msynth")
WIN = (2944, 1920)
CAM = (46, 30)
PX_MM = 0.085
MODEL_ID = "1"                       # top-1 released instance (meta-repo default)
PERCENT_T = PERCENT_T_DICT[MODEL_ID]  # 0.02
BETA = 10 ** -4.5                     # geometric midpoint of the paper's search range 10^[-5.5,-3.5]
LOGIT_CLAMP = float(np.log(1 - 1e-7) - np.log(1e-7))  # logit(1-1e-7) = 16.118
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r1B"

PARAMS = {
    "device_type": "gpu", "gpu_number": 0,
    "max_crop_noise": (100, 100), "max_crop_size_noise": 100,
    "cam_size": CAM, "K": 6, "crop_shape": (256, 256),
    "post_processing_dim": 256, "num_classes": 2, "use_v1_global": False,
    "percent_t": PERCENT_T,
}


def breast_mask_path(image_rel):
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


def to_gmic(im, bm, shift=0, vflip=False):
    """Native image + breast mask -> (2944x1920 standardised input, geometry for the inverse map)."""
    x = np.where(bm, im, 0).astype(np.float32)
    x = np.rot90(x, 1)
    b = np.rot90(bm, 1)
    if vflip:
        x, b = x[::-1], b[::-1]
    ys, xs = np.nonzero(b)
    r0, r1, c0, c1 = ys.min(), ys.max() + 1, 0, xs.max() + 1  # chest wall kept at column 0
    if r1 - r0 > WIN[0]:
        rc = int(ys.mean())
        r0 = int(np.clip(rc - WIN[0] // 2, r0, r1 - WIN[0]))
        r1 = r0 + WIN[0]
    c1 = min(c1, WIN[1])
    h, w = r1 - r0, c1 - c0
    pad_top = (WIN[0] - h) // 2 + int(shift)
    pad_top = int(np.clip(pad_top, 0, WIN[0] - h))
    canvas = np.zeros(WIN, np.float32)
    canvas[pad_top:pad_top + h, :w] = x[r0:r1, c0:c1]
    canvas -= canvas.mean()
    canvas /= max(canvas.std(), 1e-5)
    geom = {"r0": int(r0), "r1": int(r1), "c0": int(c0), "c1": int(c1), "pad_top": pad_top,
            "rot_shape": tuple(int(s) for s in x.shape), "vflip": bool(vflip)}
    return canvas, geom


def map_to_native(cam_logit, geom, native_shape=(1500, 3000), fill=None):
    """(46,30) saliency logit -> native-grid logit map (bilinear upsampling to the 2944x1920 window,
    then the inverse of to_gmic). Pixels outside the placed crop get the edge value (replicate);
    they are outside the breast bounding box unless the crop was cut to 2944 rows.
    Works on torch tensors (GPU) and returns a torch tensor."""
    t = cam_logit if torch.is_tensor(cam_logit) else torch.from_numpy(np.asarray(cam_logit))
    t = t.float().reshape(1, 1, *CAM)
    up = F.interpolate(t, size=WIN, mode="bilinear", align_corners=False)[0, 0]
    g = geom
    h, w = g["r1"] - g["r0"], g["c1"] - g["c0"]
    win = up[g["pad_top"]:g["pad_top"] + h, :w]
    R, C = g["rot_shape"]
    # replicate-pad the placed window to the full rotated frame
    full = F.pad(win[None, None], (g["c0"], C - g["c1"], g["r0"], R - g["r1"]), mode="replicate")[0, 0]
    if g["vflip"]:
        full = torch.flip(full, [0])
    out = torch.rot90(full, -1, [0, 1])
    assert tuple(out.shape) == tuple(native_shape), (out.shape, native_shape)
    return out


def build_gmic(weights=GMIC_DIR / "models" / f"sample_model_{MODEL_ID}.p"):
    m = gmic.GMIC(dict(PARAMS))
    if weights is not None:
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        res = m.load_state_dict(sd, strict=False)
        print(f"loaded {weights}: missing {res.missing_keys} unexpected {res.unexpected_keys}")
    return m


def gmic_forward(g, x, train=False, amp=True):
    """GMIC forward (upstream modules, same wiring as GMIC.forward) that also returns logits.

    x: (N,1,2944,1920) float32 on GPU. Returns dict with saliency logits (N,2,46,30, fp32),
    y_global (N,2, prob), local and fusion logits (N,2)."""
    dt = torch.bfloat16
    with torch.autocast("cuda", dtype=dt, enabled=amp):
        h_g = g.ds_net(x)
    h_g = h_g.float()
    sal_logit = g.left_postprocess_net.gn_conv_last(h_g)
    s = torch.sigmoid(sal_logit)
    y_global = g.aggregation_function.forward(s)
    with torch.no_grad():
        small = g.retrieve_roi_crops.forward(x, g.cam_size, s.detach())
    locs = g._convert_crop_position(small, g.cam_size, x)
    crops = g._retrieve_crop(x, locs, g.retrieve_roi_crops.crop_method)
    N, K, I, J = crops.shape
    crops = crops.view(N * K, 1, I, J)
    if train:  # GMIC training: ROI patches rotated by {0,90,180,270} with equal probability
        ks = torch.randint(0, 4, (N * K,)).tolist()
        crops = torch.stack([torch.rot90(c, k, [1, 2]) for c, k in zip(crops, ks)])
    with torch.autocast("cuda", dtype=dt, enabled=amp):
        h_crops = g.local_network.forward(crops)
    h_crops = h_crops.float().view(N, K, -1)
    z, attn, _ = g.attention_module.forward(h_crops)
    local_logit = g.classifier_linear(z)
    g1, _ = torch.max(h_g, dim=2)
    gvec, _ = torch.max(g1, dim=2)
    fusion_logit = g.fusion_dnn(torch.cat([gvec, z], dim=1))
    return {"sal_logit": sal_logit, "s": s, "y_global": y_global, "local_logit": local_logit,
            "fusion_logit": fusion_logit, "patch_locations": locs, "attn": attn}


def gmic_loss(out, y, beta=BETA, ch=1):
    """GMIC loss (Shen 2021 eq. 13) on the malignant channel only (benign channel weight 0):
    BCE(y_global) + BCE(y_local) + BCE(y_fusion) + beta * sum |A_m|."""
    yg = out["y_global"][:, ch].clamp(1e-6, 1 - 1e-6)
    l_g = F.binary_cross_entropy(yg, y)
    l_l = F.binary_cross_entropy_with_logits(out["local_logit"][:, ch], y)
    l_f = F.binary_cross_entropy_with_logits(out["fusion_logit"][:, ch], y)
    l_r = out["s"][:, ch].sum(dim=(1, 2)).mean()
    total = l_g + l_l + l_f + beta * l_r
    return total, {"global": l_g.item(), "local": l_l.item(), "fusion": l_f.item(), "l1": l_r.item()}


def selftest_geometry():
    """A lesion-centred cell must map back onto the lesion."""
    import pandas as pd
    df = pd.read_csv(PROJECT / "manifests" / "msynth" / "train.csv")
    row = df[df.lesion_present == 1].iloc[0]
    im, bm = load_msynth(row.image), load_mask(breast_mask_path(row.image))
    lm = load_mask(row["mask"])
    x, geom = to_gmic(im, bm)
    # push the lesion mask through the same forward geometry
    lr = np.rot90(lm, 1)[geom["r0"]:geom["r1"], geom["c0"]:geom["c1"]]
    canvas = np.zeros(WIN, np.float32)
    canvas[geom["pad_top"]:geom["pad_top"] + lr.shape[0], :lr.shape[1]] = lr
    cam = cv2.resize(canvas, (CAM[1], CAM[0]), interpolation=cv2.INTER_AREA)
    back = map_to_native(torch.from_numpy(cam), geom).numpy()
    ys, xs = np.nonzero(lm)
    peak = np.unravel_index(np.argmax(back), back.shape)
    d_mm = np.hypot(peak[0] - ys.mean(), peak[1] - xs.mean()) * PX_MM
    print("geometry selftest:", geom, "peak", peak, "lesion centroid", (ys.mean(), xs.mean()), f"dist {d_mm:.2f} mm")
    assert d_mm < 64 * PX_MM * 1.5, d_mm
    return d_mm


if __name__ == "__main__":
    selftest_geometry()
