# purpose:     round-2 arm B shared code: paths, sidecars, the frozen Phase-0 real frame with its geometry (so CBIS
#              Mass-Train masks can be framed), the P-pool frame cache (uint16 + packed breast mask on /data/1TB), net
#              loading with swappable BN states (AdaBN / Tent), whole-image cell logits, the H3-type log-domain lesion
#              insertion and the 289 px stored-crop geometry used by the hybrid bank
# expectation: the framed image and breast mask equal r2c c_infer.prep_real (the Phase-0 frame) on every image (checked by
#              b_prep.py on a sample), and stored-crop extraction reproduces acore.centre_crop for all four flips
#              (selftest()); if either fails, hybrid crops are not on the test frame and arm B is void
# created:     2026-10-04
"""Helpers only; imported by the scripts/r2b/b_*.py stages."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]
for d in ("patch_msynth", "r2", "r2c"):
    sys.path.insert(0, str(PROJECT / "scripts" / d))
sys.path.insert(0, str(PROJECT / "scripts"))
import acore  # noqa: E402
import r2core as rc  # noqa: E402
from common.config import dataset_dir  # noqa: E402

EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2B"
EXP_C = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
EXP_A = PROJECT / "experiments" / "mammography-lesion-classification-r2A"
P0DIR = PROJECT / "experiments" / "mammography-lesion-classification-r2-phase0"
MAN = PROJECT / "manifests"
ART = Path("/data/1TB/breasts/artifacts/r2B")          # large regenerable binaries (frame cache, bank)
A2_CKPT = EXP_C / "checkpoints" / "a2" / "best.pt"
DEV = "cuda"
S = 289                                                # stored crop side: target at (144, 144), covers all 4 flips
TGT = acore.TGT
CREATED = "2026-10-04"


def sidecar(path, purpose, expectation, produced_by, extra=()):
    lines = [f'purpose     = "{purpose}"', f'expectation = "{expectation}"', f"created     = {CREATED}",
             f'produced_by = "{produced_by}"', *extra]
    Path(str(path) + ".meta.toml").write_text("\n".join(lines) + "\n")


def jdump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)))


# ----------------------------------------------------------------------------- frozen frame with geometry
def frame(path, spacing):
    """r2c c_infer.prep_real (= Phase-0 frame), also returning the geometry dict for framing masks."""
    img = rc.read_image(path)
    g, crop, _ = rc.frame_geom(img, spacing)
    cr = crop.astype(np.float32)
    cr = cv2.resize(cr, (g["nw"], g["nh"]), interpolation=cv2.INTER_AREA if g["s"] < 1 else cv2.INTER_LINEAR)
    cr = np.ascontiguousarray(np.rot90(cr, -1))
    return cr, rc.breast_mask(cr), g


# ----------------------------------------------------------------------------- pools
def pool_table():
    """P-CBIS (Mass-Train, spacing recovered) and P-CMMD rows with a global pool index."""
    root_c, root_m = dataset_dir("cbis_ddsm"), dataset_dir("cmmd")
    cb = pd.read_csv(MAN / "cbis_ddsm" / "mass_train.csv")
    sp = pd.read_csv(MAN / "cbis_ddsm" / "spacing.csv").set_index("image").spacing_mm
    cb["spacing_mm"] = sp.reindex(cb.image).to_numpy()
    cb["site"] = "cbis"
    cb["path"] = [str(root_c / p) for p in cb.image]
    cm = pd.read_csv(MAN / "cmmd" / "p_cmmd.csv").rename(columns={"pixel_spacing_mm": "spacing_mm"})
    cm["site"] = "cmmd"
    cm["path"] = [str(root_m / p) for p in cm.image]
    cols = ["site", "image", "path", "patient_id", "view", "spacing_mm"]
    t = pd.concat([cb[cols + ["masks", "n_masses", "breast_density"]], cm[cols]], ignore_index=True)
    t["has_spacing"] = t.spacing_mm.notna()
    t["pid"] = np.arange(len(t))
    return t


def cache_path(pid):
    return ART / "frames" / f"{pid:05d}.npz"


def load_frame(pid):
    """Cached pool frame -> (cr float32 up to a positive scale, breast mask, lesion union or None, meta dict)."""
    d = np.load(cache_path(pid), allow_pickle=True)
    cr = d["q"].astype(np.float32) / float(d["k"])
    bm = rc.unpack({"bits": d["bm_bits"], "shape": tuple(d["shape"])})
    les = rc.unpack({"bits": d["les_bits"], "shape": tuple(d["shape"])}) if d["les_bits"].size else None
    return cr, bm, les, json.loads(str(d["meta"]))


# ----------------------------------------------------------------------------- nets and BN states
def bn_layers(net):
    return [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]


def bn_state(net):
    return {k: v.detach().clone().cpu() for k, v in net.state_dict().items()
            if k.endswith(("running_mean", "running_var", "num_batches_tracked"))}


def affine_state(net):
    out = {}
    for n, m in net.named_modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            out[f"{n}.weight"] = m.weight.detach().clone().cpu()
            out[f"{n}.bias"] = m.bias.detach().clone().cpu()
    return out


def load_net(ckpt, states=()):
    """ckpt -> eval-mode net on GPU; `states` = dicts of tensors (BN running stats, BN affine) loaded on top."""
    m, _ = acore.build("centre", ckpt=ckpt)
    sd = m.state_dict()
    for st in states:
        for k, v in st.items():
            assert k in sd, k
            sd[k] = v.to(sd[k].dtype)
    m.load_state_dict(sd)
    return m.to(DEV).eval()


def b3a_ckpt(seed):
    return EXP / "checkpoints" / f"b3a_s{seed}" / "best.pt"


def infer(net, x, bg):
    return acore.infer_image({"centre": net}, x, bg, None)["centre"]


def padded_batch(items):
    """[(x, bg)] standardised frames -> (B,1,H,W) tensor padded (to a multiple of 32) with each image's own bg."""
    H = max(-(-x.shape[0] // acore.OS) * acore.OS for x, _ in items)
    W = max(-(-x.shape[1] // acore.OS) * acore.OS for x, _ in items)
    out = torch.empty(len(items), 1, H, W, device=DEV)
    for k, (x, bg) in enumerate(items):
        out[k, 0] = bg
        out[k, 0, :x.shape[0], :x.shape[1]] = torch.from_numpy(x).to(DEV)
    return out


def cell_mask(bm, shape_cells):
    """Breast cells: cell (i, j) whose centre pixel (32 i + 16, 32 j + 16) is a breast pixel."""
    h, w = shape_cells
    r = np.minimum(np.arange(h) * acore.OS + 16, bm.shape[0] - 1)
    c = np.minimum(np.arange(w) * acore.OS + 16, bm.shape[1] - 1)
    ok = bm[np.ix_(r, c)].copy()
    ok[(np.arange(h) * acore.OS + 16) >= bm.shape[0], :] = False
    ok[:, (np.arange(w) * acore.OS + 16) >= bm.shape[1]] = False
    return ok


# ----------------------------------------------------------------------------- stored crops
def store_crop(x, bg, r, c):
    """S x S crop with pixel (r, c) at (TGT, TGT); outside the image -> bg."""
    return acore.crop_at(x, bg, r, c, TGT, TGT) if S == acore.CROP else _crop_any(x, bg, r, c)


def _crop_any(x, bg, r, c):
    H, W = x.shape
    out = np.full((S, S), bg, np.float32)
    r0, c0 = r - TGT, c - TGT
    a0, a1 = max(r0, 0), min(r0 + S, H)
    b0, b1 = max(c0, 0), min(c0 + S, W)
    if a1 > a0 and b1 > b0:
        out[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = x[a0:a1, b0:b1]
    return out


def from_store(st, vflip, hflip):
    """Stored crop -> the 256 centre crop acore.centre_crop would give with these flips (target ends at (TGT, TGT))."""
    o = acore.CROP - 1 - TGT          # 111
    r0 = TGT - o if vflip else 0      # 33 or 0
    c0 = TGT - o if hflip else 0
    cr = st[r0:r0 + acore.CROP, c0:c0 + acore.CROP]
    if vflip:
        cr = cr[::-1]
    if hflip:
        cr = cr[:, ::-1]
    return np.ascontiguousarray(cr)


# ----------------------------------------------------------------------------- insertion (design [insertion])
def norm_params(cr, bm):
    lo, hi = np.percentile(cr[bm], [0.5, 99.5])
    return float(lo), float(max(hi - lo, 1e-6))


def to_u(cr, lo, sc, gamma):
    """Presentation value -> approximate log-attenuation domain u = x^(1/gamma), x = breast-percentile-rescaled value."""
    return np.maximum((cr - lo) / sc, 1e-4) ** (1.0 / gamma)


def from_u(u, lo, sc, gamma):
    return np.maximum(u, 0) ** gamma * sc + lo


def insert(cr, bm, lesions, gamma, sigma_ref):
    """Insert lesion signals into a framed real image (in place on a copy).
    lesions: [(r, c, s, m)]: centre (frame px), signal s (float32, nats, centred on its mask centroid), exact mask m.
    The log-attenuation domain is u = x^(1/gamma), affinely scaled per image so its breast-pixel sd equals the M-SYNTH
    log(v + 1) sd sigma_ref; s (positive on the lesion, brighter in M-SYNTH) is added in that domain, so the lesion is
    brighter in the forward image. Only breast pixels where the template signal is non-zero change. Returns (cr', lesion mask)."""
    out = cr.copy()
    lm = np.zeros_like(bm)
    lo, sc = norm_params(cr, bm)
    u_b = to_u(cr[bm], lo, sc, gamma)
    a = sigma_ref / max(float(u_b.std()), 1e-6)
    H, W = cr.shape
    for r, c, s, m in lesions:
        h, w = s.shape
        r0, c0 = r - h // 2, c - w // 2
        a0, a1, b0, b1 = max(r0, 0), min(r0 + h, H), max(c0, 0), min(c0 + w, W)
        if a1 <= a0 or b1 <= b0:
            continue
        ss = s[a0 - r0:a1 - r0, b0 - c0:b1 - c0]
        mm = m[a0 - r0:a1 - r0, b0 - c0:b1 - c0]
        win = out[a0:a1, b0:b1]
        bw = bm[a0:a1, b0:b1]
        ch = bw & (ss != 0)
        u = to_u(win[ch], lo, sc, gamma) + ss[ch] / a
        win[ch] = from_u(u, lo, sc, gamma)
        lm[a0:a1, b0:b1] |= mm & bw
    return out, lm


def selftest():
    x = np.random.default_rng(0).normal(size=(700, 600)).astype(np.float32)
    for vf in (False, True):
        for hf in (False, True):
            for r, c in ((5, 7), (350, 300), (690, 590)):
                a = acore.centre_crop(x, -3.0, r, c, vf, hf)
                b = from_store(_crop_any(x, -3.0, r, c), vf, hf)
                assert np.array_equal(a, b), (vf, hf, r, c)
    cr = np.random.default_rng(1).uniform(10, 200, size=(400, 400)).astype(np.float32)
    bm = np.ones_like(cr, bool)
    lo, sc = norm_params(cr, bm)
    assert np.allclose(from_u(to_u(cr, lo, sc, 2.0), lo, sc, 2.0)[cr > lo + 1e-3 * sc], cr[cr > lo + 1e-3 * sc], rtol=1e-4)
    s = np.zeros((51, 51), np.float32)
    s[20:31, 20:31] = 0.5
    out, lm = insert(cr, bm, [(200, 200, s, s > 0)], 2.0, 0.3)
    assert (out[lm] > cr[lm]).all() and np.array_equal(out[~lm], cr[~lm]) and lm.sum() == 121
    print("bshared selftest ok")


if __name__ == "__main__":
    selftest()
