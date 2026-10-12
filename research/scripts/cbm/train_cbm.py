# purpose:     concept-bottleneck experiment, training: a region model on 40 mm crops that predicts the concepts
#              mass-present, BI-RADS shape (7, multi-label), margin (5, multi-label) and log size ("cbm"), and a black-box
#              twin with the same backbone that predicts mass-present and malignancy directly ("bb")
# expectation: concept heads well above the majority / VLM baselines on Mass-Test (VLM shape 0.26, margin 0.27);
#              black-box malignancy AUROC at or slightly above the bottleneck's (the usual CBM cost)
# created:     2026-10-11
"""Training data: CBIS Mass-Training (prep_cbm.py), 15 % of patients held out for model selection (seed 0). A1 is not
touched; its candidates are only used as hard negatives. Backbone: torchvision ResNet-50, ImageNet weights, grey -> 3
channels. Crop: 320 px at 0.125 mm (40 mm); positives centred on the lesion centroid with +-4 mm jitter (A1 peaks land
within 4 mm), random rotation, scale 0.9-1.1, flips, gamma 0.8-1.25; negatives = A1 candidates that hit nothing +
random breast points (1:1 with positives per epoch). Shape/margin losses only on positives with a label (N/A masked).

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/cbm/train_cbm.py --mode cbm|bb
Out:  /data/1TB/breasts/artifacts/classifiers/cbm_r1/<mode>.pt (+ <mode>_log.json); not in git
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score

cv2.setNumThreads(1)
ROOT = Path("/data/1TB/breasts/cbis-ddsm/derived/cbm_r1")
ART = Path("/data/1TB/breasts/artifacts/classifiers/cbm_r1")
PX2, CROP, JIT_MM = 0.125, 320, 4.0
SHAPES = ["ROUND", "OVAL", "LOBULATED", "IRREGULAR", "ARCHITECTURAL_DISTORTION", "LYMPH_NODE", "ASYMMETRY"]
MARGINS = ["CIRCUMSCRIBED", "MICROLOBULATED", "OBSCURED", "ILL_DEFINED", "SPICULATED"]
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def multihot(s, vocab):
    toks = set(str(s).upper().replace("ASYMMETRIC_BREAST_TISSUE", "ASYMMETRY")
               .replace("FOCAL_ASYMMETRIC_DENSITY", "ASYMMETRY").split("-"))
    v = np.array([t in toks for t in vocab], np.float32)
    return v, float(v.any())                              # mask 0 for N/A / nan / unknown


def load_split(split):
    R = [json.loads(l) for l in open(ROOT / split / "index.jsonl")]
    frames = {}
    for r in R:
        z = np.load(r["frame"])
        frames[r["idx"]] = z["img"]
    return R, frames


def samples(R):
    pos, neg = [], []
    for r in R:
        for j, L in enumerate(r["lesions"]):
            if L["cy"] is None:
                continue
            sh, msh = multihot(L["shape"], SHAPES)
            mg, mmg = multihot(L["margins"], MARGINS)
            pos.append({"idx": r["idx"], "pid": r["patient_id"], "y": L["cy"], "x": L["cx"], "present": 1.0,
                        "shape": sh, "m_shape": msh, "margin": mg, "m_margin": mmg,
                        "size": math.log(max(L["r_eq_mm"], 1.0)), "malig": float(L["pathology"] == "MALIGNANT"),
                        "r_eq_mm": L["r_eq_mm"], "j": j})
        for c in [c for c in r["cands"] if not any(c["hits"])] + r["rand"]:
            neg.append({"idx": r["idx"], "pid": r["patient_id"], "y": c["y"], "x": c["x"], "present": 0.0,
                        "shape": np.zeros(len(SHAPES), np.float32), "m_shape": 0.0,
                        "margin": np.zeros(len(MARGINS), np.float32), "m_margin": 0.0, "size": 0.0, "malig": 0.0,
                        "r_eq_mm": 0.0, "j": -1})
    return pos, neg


def crop(img, y, x, rng=None):
    ang, sc, fl = 0.0, 1.0, (False, False)
    if rng is not None:
        j = JIT_MM / PX2
        y, x = y + rng.uniform(-j, j), x + rng.uniform(-j, j)
        ang, sc, fl = rng.uniform(0, 360), rng.uniform(0.9, 1.1), (rng.random() < 0.5, rng.random() < 0.5)
    M = cv2.getRotationMatrix2D((float(x), float(y)), ang, sc)
    M[:, 2] += [CROP / 2 - x, CROP / 2 - y]
    p = cv2.warpAffine(img, M, (CROP, CROP), flags=cv2.INTER_LINEAR, borderValue=0)
    if fl[0]:
        p = p[:, ::-1]
    if fl[1]:
        p = p[::-1]
    p = p.astype(np.float32) / 255
    if rng is not None:
        p = p ** rng.uniform(0.8, 1.25)
    return np.ascontiguousarray(p)


class Crops(torch.utils.data.Dataset):
    def __init__(self, items, frames, train, seed=0):
        self.items, self.frames, self.train, self.seed = items, frames, train, seed
        self.epoch = 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        s = self.items[k]
        rng = np.random.default_rng((self.seed, self.epoch, k)) if self.train else None
        p = crop(self.frames[s["idx"]], s["y"], s["x"], rng)
        p = (np.repeat(p[None], 3, 0) - MEAN[:, None, None]) / STD[:, None, None]
        t = {key: torch.as_tensor(np.asarray(s[key], np.float32)) for key in
             ("present", "shape", "m_shape", "margin", "m_margin", "size", "malig")}
        return torch.from_numpy(p.astype(np.float32)), t


class Net(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        b = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        b.fc = nn.Identity()
        self.backbone = b
        self.present = nn.Linear(2048, 1)
        if mode == "cbm":
            self.shape, self.margin, self.size = nn.Linear(2048, len(SHAPES)), nn.Linear(2048, len(MARGINS)), nn.Linear(2048, 1)
        else:
            self.malig = nn.Linear(2048, 1)

    def forward(self, x):
        f = self.backbone(x)
        o = {"present": self.present(f)[:, 0]}
        if self.mode == "cbm":
            o |= {"shape": self.shape(f), "margin": self.margin(f), "size": self.size(f)[:, 0]}
        else:
            o["malig"] = self.malig(f)[:, 0]
        return o


def loss_fn(o, t, mode):
    L = F.binary_cross_entropy_with_logits(o["present"], t["present"])
    pos = t["present"]
    if mode == "cbm":
        ls = F.binary_cross_entropy_with_logits(o["shape"], t["shape"], reduction="none").mean(1)
        lm = F.binary_cross_entropy_with_logits(o["margin"], t["margin"], reduction="none").mean(1)
        lz = F.smooth_l1_loss(o["size"], t["size"], reduction="none")
        L = L + (ls * t["m_shape"]).sum() / t["m_shape"].sum().clamp(min=1) \
              + (lm * t["m_margin"]).sum() / t["m_margin"].sum().clamp(min=1) \
              + (lz * pos).sum() / pos.sum().clamp(min=1)
    else:
        lb = F.binary_cross_entropy_with_logits(o["malig"], t["malig"], reduction="none")
        L = L + (lb * pos).sum() / pos.sum().clamp(min=1)
    return L


@torch.no_grad()
def predict(net, items, frames, bs=64):
    dl = torch.utils.data.DataLoader(Crops(items, frames, False), batch_size=bs, num_workers=6)
    out = {}
    net.eval()
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(x.cuda(non_blocking=True))
        for k, v in o.items():
            out.setdefault(k, []).append(v.float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def val_metrics(net, pos, neg, frames, mode):
    o = predict(net, pos + neg, frames)
    n = len(pos)
    y = np.r_[np.ones(n), np.zeros(len(neg))]
    m = {"present_auc": roc_auc_score(y, o["present"])}
    if mode == "cbm":
        aucs = []
        for key, vocab in (("shape", SHAPES), ("margin", MARGINS)):
            T = np.stack([p[key] for p in pos])
            msk = np.array([p["m_" + key] for p in pos]) > 0
            for c in range(len(vocab)):
                yy = T[msk, c]
                if 5 <= yy.sum() <= len(yy) - 5:
                    a = roc_auc_score(yy, o[key][:n][msk, c])
                    m[f"{key}_{vocab[c]}"] = a
                    aucs.append(a)
        m["concept_auc_mean"] = float(np.mean(aucs))
        m["size_r"] = float(np.corrcoef(o["size"][:n], [p["size"] for p in pos])[0, 1])
        m["select"] = m["present_auc"] + m["concept_auc_mean"]
    else:
        m["malig_auc"] = roc_auc_score([p["malig"] for p in pos], o["malig"][:n])
        m["select"] = m["present_auc"] + m["malig_auc"]
    return m


def main(mode, epochs, seed):
    torch.manual_seed(seed)
    R, frames = load_split("train")
    pids = sorted({r["patient_id"] for r in R})
    rng = np.random.default_rng(0)
    val_p = set(rng.choice(pids, int(round(0.15 * len(pids))), replace=False))
    pos, neg = samples(R)
    tr_pos = [p for p in pos if p["pid"] not in val_p]
    tr_neg = [p for p in neg if p["pid"] not in val_p]
    va_pos = [p for p in pos if p["pid"] in val_p]
    va_neg = [p for p in neg if p["pid"] in val_p]
    print(f"train pos {len(tr_pos)} neg {len(tr_neg)}; val pos {len(va_pos)} neg {len(va_neg)}", flush=True)

    net = Net(mode).cuda()
    heads = [p for n, p in net.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.AdamW([{"params": net.backbone.parameters(), "lr": 1e-4}, {"params": heads, "lr": 1e-3}],
                            weight_decay=1e-4)
    reps = 3
    steps_per_epoch = (2 * reps * len(tr_pos)) // 48
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 1e-3], total_steps=epochs * steps_per_epoch,
                                                pct_start=0.1)
    ART.mkdir(parents=True, exist_ok=True)
    log, best = [], -1
    for ep in range(epochs):
        er = np.random.default_rng((seed, ep))
        items = tr_pos * reps + [tr_neg[k] for k in er.choice(len(tr_neg), reps * len(tr_pos), replace=True)]
        ds = Crops(items, frames, True, seed)
        ds.epoch = ep
        dl = torch.utils.data.DataLoader(ds, batch_size=48, shuffle=True, num_workers=8, drop_last=True,
                                         persistent_workers=False, generator=torch.Generator().manual_seed(seed + ep))
        net.train()
        t0, tot = time.time(), 0.0
        for k, (x, t) in enumerate(dl):
            if k >= steps_per_epoch:
                break
            x = x.cuda(non_blocking=True)
            t = {a: b.cuda(non_blocking=True) for a, b in t.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(x)
            loss = loss_fn({a: b.float() for a, b in o.items()}, t, mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        m = val_metrics(net, va_pos, va_neg, frames, mode)
        m |= {"epoch": ep, "train_loss": tot / max(k, 1), "sec": round(time.time() - t0)}
        log.append(m)
        print(json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in m.items()
                          if not a.startswith(("shape_", "margin_"))}), flush=True)
        if m["select"] > best:
            best = m["select"]
            torch.save({"model": net.state_dict(), "mode": mode, "epoch": ep, "val": m, "val_patients": sorted(val_p),
                        "shapes": SHAPES, "margins": MARGINS}, ART / f"{mode}.pt")
    json.dump(log, open(ART / f"{mode}_log.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cbm", "bb"], default="cbm")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.mode, a.epochs, a.seed)
