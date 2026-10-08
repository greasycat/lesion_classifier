# purpose:     round-2 extras (r2X) shared code: paths and sidecars; the Phase-2 freeze ladder (F1 = conv1+layer1 frozen
#              with their BN statistics fixed at the NYU GMIC values, F2 = conv1..layer2 frozen likewise, F3 = layer-wise LR
#              decay 0.3 per stage, nothing frozen); the Phase-3b real-mask crop sampler on the arm-B P-CBIS frame cache
#              (Mass-Train masks framed on the frozen Phase-0 frame; bg patients = training, hval = selection, cal4c = 4c);
#              net loading for A2 / F1-F3 / RM
# expectation: a frozen stage keeps the NYU GMIC weights AND BN running statistics bit for bit after training (checked by
#              frozen_check()); the real crop sampler puts the target pixel at (144, 144) exactly as acore.centre_crop
#              does for M-SYNTH (it calls it). If either fails, F1/F2 are not the declared ladder or RM labels are shifted
# created:     2026-10-04
"""Helpers only; imported by scripts/r2x/x_*.py."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

PROJECT = Path(__file__).resolve().parents[2]
for d in ("patch_msynth", "r2", "r2c", "r2b"):
    sys.path.insert(0, str(PROJECT / "scripts" / d))
import acore  # noqa: E402
import bshared as B  # noqa: E402  (arm-B frame cache and pool table, read only)

EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2X"
EXP_C = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
EXP_A = PROJECT / "experiments" / "mammography-lesion-classification-r2A"
EXP_B = PROJECT / "experiments" / "mammography-lesion-classification-r2B"
MAN = PROJECT / "manifests"
A2_CKPT = EXP_C / "checkpoints" / "a2" / "best.pt"
DEV = "cuda"
CREATED = "2026-10-04"
PER = 8

# ----------------------------------------------------------------------------- freeze ladder (plan Phase 2)
FROZEN = {"F1": ["conv1", "bn1", "layer1"], "F2": ["conv1", "bn1", "layer1", "layer2"], "F3": []}
LLRD = 0.3
# F3 stage multipliers (top-down): head 1, layer4 0.3, layer3 0.09, layer2 0.027, layer1 0.0081, stem (conv1, bn1) 0.00243
STAGES = [("head", None), ("layer4", "trunk.layer4"), ("layer3", "trunk.layer3"), ("layer2", "trunk.layer2"),
          ("layer1", "trunk.layer1"), ("stem", ("trunk.conv1", "trunk.bn1"))]
RM_TRAINABLE = ["layer4"]          # 3b-2: head + last stage only (plan); conv1..layer3 frozen incl. BN statistics


def sidecar(path, purpose, expectation, produced_by, extra=()):
    lines = [f'purpose     = "{purpose}"', f'expectation = "{expectation}"', f"created     = {CREATED}",
             f'produced_by = "{produced_by}"', *extra]
    Path(str(path) + ".meta.toml").write_text("\n".join(lines) + "\n")


def jdump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)))


def freeze(net, names):
    """Freeze trunk sub-modules `names`: no gradients, and BN kept in eval mode whenever net.train() is called (so the
    running statistics stay at their loaded values)."""
    mods = [getattr(net.trunk, n) for n in names]
    for m in mods:
        for p in m.parameters():
            p.requires_grad_(False)

    def train(mode=True):
        torch.nn.Module.train(net, mode)
        for m in mods:
            m.eval()
        return net
    net.train = train
    net.train(net.training)
    return mods


def trainable_params(net, frozen):
    fz = {id(p) for n in frozen for p in getattr(net.trunk, n).parameters()}
    return [p for p in net.trunk.parameters() if id(p) not in fz]


def llrd_groups(net, base_lr_mult=1.0):
    """F3 parameter groups with their LR multipliers (0.3 per stage, top-down)."""
    groups, seen = [], set()
    for k, (name, prefix) in enumerate(STAGES):
        mult = base_lr_mult * LLRD ** k
        if prefix is None:
            ps = list(net.head.parameters())
        else:
            pre = prefix if isinstance(prefix, tuple) else (prefix,)
            ps = [p for n, p in net.named_parameters() if n.startswith(pre)]
        groups.append({"params": ps, "lr_mult": mult, "stage": name})
        seen |= {id(p) for p in ps}
    assert len(seen) == sum(1 for _ in net.parameters()), "every parameter in exactly one LLRD stage"
    return groups


def frozen_check(net, names, ref_state):
    """Max abs difference of the frozen modules' parameters and BN buffers vs a reference state dict (GMIC init or A2)."""
    sd = net.state_dict()
    d, n = 0.0, 0
    for k, v in sd.items():
        if any(k.startswith(f"trunk.{nm}.") for nm in names):
            d = max(d, float((v.float().cpu() - ref_state[k].float().cpu()).abs().max()) if v.numel() else 0.0)
            n += 1
    return {"modules": names, "n_tensors": n, "max_abs_diff": d}


def ckpt(tag):
    return A2_CKPT if tag == "A2" else EXP / "checkpoints" / tag.lower() / "best.pt"


def load_net(tag):
    m, _ = acore.build("centre", ckpt=ckpt(tag))
    return m.to(DEV).eval()


def infer(net, x, bg):
    return acore.infer_image({"centre": net}, x, bg, None)["centre"]


# ----------------------------------------------------------------------------- P-CBIS real-mask crops (plan Phase 3b-2)
def pool_cbis(role):
    """P-CBIS rows of one role (bg / hval / cal4c) with complete Mass-Train masks and a recovered spacing."""
    t = pd.read_csv(B.ART / "pool_table.csv")
    t = t[(t.site == "cbis") & (t.role == role) & t.complete.astype(bool) & t.has_spacing].reset_index(drop=True)
    mt = pd.read_csv(MAN / "cbis_ddsm" / "mass_test.csv")
    assert not set(t.patient_id) & set(mt.patient_id), "P-CBIS shares a patient with T-CBIS"
    return t


def real_frame(pid):
    """framed pool image -> standardised x, bg, breast mask, lesion mask (Mass-Train union & breast)."""
    cr, bm, les, _ = B.load_frame(int(pid))
    x, bg = acore.standardise(cr, bm)
    lm = (les & bm) if les is not None else np.zeros_like(bm)
    return x, bg, bm, lm


class RealItems(Dataset):
    """item k -> 8 positive crops (centre on a Mass-Train lesion pixel) of one image + 8 negative crops (breast, not lesion)
    of another; the plan draws images proportional to their positive / negative pixel counts, so centres are
    class-conditionally uniform (pi_s = 0.5), exactly as scripts/patch_msynth/train.py Items does for M-SYNTH."""

    def __init__(self, tab, plan, augment):
        self.tab, self.plan, self.augment = tab.reset_index(drop=True), plan, augment

    def __len__(self):
        return len(self.plan)

    def _crops(self, pid, cls, rng):
        x, bg, bm, lm = real_frame(pid)
        cand = lm if cls == 1 else (bm & ~lm)
        flat = np.flatnonzero(cand)
        pick = flat[rng.integers(0, len(flat), PER)]
        rs, cs = np.unravel_index(pick, cand.shape)
        out = []
        for r, c in zip(rs, cs):
            vf, hf = (bool(rng.integers(2)), bool(rng.integers(2))) if self.augment else (False, False)
            out.append(acore.centre_crop(x, bg, int(r), int(c), vf, hf))
        return np.stack(out)

    def __getitem__(self, k):
        ip, ineg, seed = self.plan[k]
        rng = np.random.default_rng(seed)
        a = self._crops(self.tab.pid[ip], 1, rng)
        b = self._crops(self.tab.pid[ineg], 0, rng)
        x = torch.from_numpy(np.concatenate([a, b]))[:, None].half()
        y = torch.cat([torch.ones(PER), torch.zeros(PER)])
        return x, y


def real_plan(tab, n_items, seed):
    wp = tab.lesion_area.to_numpy(np.float64)
    wn = tab.n_bg.to_numpy(np.float64)
    rng = np.random.default_rng(seed)
    ip = rng.choice(len(tab), size=n_items, p=wp / wp.sum())
    ineg = rng.choice(len(tab), size=n_items, p=wn / wn.sum())
    seeds = rng.integers(0, 2 ** 31, size=n_items)
    return list(zip(ip.tolist(), ineg.tolist(), seeds.tolist()))


def _count(pid):
    _, _, bm, lm = real_frame(pid)
    return int(pid), int(lm.sum()), int((bm & ~lm).sum())


def real_index(role):
    """pool_cbis(role) + lesion_area / n_bg pixel counts on the frame (cached in EXP/real_index_<role>.csv)."""
    f = EXP / f"real_index_{role}.csv"
    if f.exists():
        return pd.read_csv(f)
    from multiprocessing import Pool
    t = pool_cbis(role)
    with Pool(12) as p:
        cnt = {pid: (a, b) for pid, a, b in p.map(_count, t.pid.tolist())}
    t["lesion_area"] = [cnt[p][0] for p in t.pid]
    t["n_bg"] = [cnt[p][1] for p in t.pid]
    t = t[t.lesion_area > 0].reset_index(drop=True)
    t.to_csv(f, index=False)
    sidecar(f, f"P-CBIS {role} images with complete Mass-Train masks: framed lesion / background pixel counts (sampler weights)",
            "every P-CBIS Mass-Train image carries >= 1 mass, so lesion_area > 0; patients disjoint from T-CBIS (asserted)",
            "scripts/r2x/xshared.py")
    return t
