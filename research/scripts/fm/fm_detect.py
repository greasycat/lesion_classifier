# purpose:     Mammo-FM's own localiser: the authors' RetinaNet head (Mammo-FM repo, src/codebase/Detectors/retinanet:
#              FPN on EfficientNet-B5 blocks 26 / 37 + head, 9 anchors per place, focal loss) on the FROZEN Mammo-FM
#              image encoder, trained on CBIS Mass-Training boxes; scored with the same 4 mm centre-hit rule as A1's
#              candidates and the Mammo-FM map peaks.
"""Training go: user, 2026-10-16 ("do 1" = train the RetinaNet head on CBIS with the backbone frozen; VinDr stays a test
set). Only the FPN + box / class heads are trained; the encoder's weights and BatchNorm statistics stay fixed (the
authors' loop calls .train() every epoch, which would update BN statistics; here the encoder is kept in eval mode).

Deviations from the authors' VinDr recipe (train_detector.py, vindr_detection_run.sh): CBIS instead of VinDr; backbone
frozen; input = the 1520 x 912 frame of fm_extract.py (the probes' input; the encoder's pre-training size), padded to
1536 x 928 for the FPN, not a 512 x 512 resize; augmentation = horizontal / vertical flips only; 30 epochs, Adam 1e-4 cosine, batch 4 (theirs 120
epochs, 5e-5, batch 7); epoch chosen on the CBM validation patients (lesion sensitivity at 1 false positive / image).
Focal alpha 0.25, gamma 2, grad-clip 0.1, NMS 0.5 as theirs.

Sets: train = CBIS Mass-Training minus the CBM validation patients; val = those patients; tests = CBIS Mass-Test
(masses only), TOMPEI and DMID clean + normals, VinDr official test split (as fm_heatmap.py). INbreast not used.
Hit = box centre within 4 mm of a lesion mask (prep_cbm.HIT_MM); IoU with the lesion box also kept.
Comparison on the same images: A1's candidates (index cands, A1 z) and Mammo-FM 5 + 10 mm map peaks (local maxima,
>= 10 mm apart, probe logit), as in the second-opinions viewer.

Run (fm env):  /data/1TB/envs/fm/bin/python research/scripts/fm/fm_detect.py [--epochs 30] [--eval-only]
Out:  /data/1TB/breasts/artifacts/classifiers/fm_det_r1/retinanet.pt (+ log),
      /data/1TB/breasts/cbis-ddsm/derived/fm_r1/mammofm/detector/<set>.json (top-20 boxes per image, frame px),
      research/experiments/fm_detect/results.json
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fm_extract as X  # noqa: E402

sys.path.insert(0, str(X.FM / "code/Mammo-FM/src/codebase"))
from Detectors.retinanet.detector_model import RetinaNet  # noqa: E402
from Detectors.retinanet.efficient_net import EfficientNet  # noqa: E402

ROOT = X.ROOT
ART = Path("/data/1TB/breasts/artifacts/classifiers/fm_det_r1")
DET = X.OUT / "mammofm" / "detector"
RES = HERE.parents[1] / "experiments" / "fm_detect"
CBM_CK = Path("/data/1TB/breasts/artifacts/classifiers/cbm_r1/cbm.pt")
VREC = Path("/data/1TB/breasts/vindr-mammo/derived/records.json")
PX2, HIT_MM, K, SEP_MM = 0.125, 4.0, 20, 10.0
PH, PW = 1536, 928
FPS = (0.25, 0.5, 1.0, 2.0)


class Det(RetinaNet):
    """RetinaNet whose encoder stays in eval mode (frozen weights and BN statistics)."""

    def train(self, mode=True):
        super().train(mode)
        self.efficientnet.eval()
        return self

    def heads(self, x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            _, C3, C4, C5 = self.efficientnet(x)
        feats = self.fpn([C3.float(), C4.float(), C5.float()])
        reg = torch.cat([self.regressionModel(f) for f in feats], 1)
        cls = torch.cat([self.classificationModel(f) for f in feats], 1)
        return cls, reg

    def loss(self, x, ann):
        cls, reg = self.heads(x)
        c, r = self.focalLoss(cls, reg, self.anchors(x), ann)
        return c.mean(), r.mean()

    @torch.no_grad()
    def detect(self, x, k=K):
        cls, reg = self.heads(x)
        boxes = self.clipBoxes(self.regressBoxes(self.anchors(x), reg), x)
        out = []
        for b, s in zip(boxes, cls[..., 0]):
            top = s.topk(min(2000, len(s))).indices
            keep = top[nms(b[top], s[top], 0.5)][:k]
            out.append((b[keep].cpu().numpy(), s[keep].cpu().numpy()))
        return out


def build(dev):
    eff = EfficientNet.from_name("efficientnet-b5", override_params={"num_classes": 1})
    sd = torch.load(X.FM / X.MODELS["mammofm"]["ckpt"], map_location="cpu", weights_only=False)["model"]
    res = eff.load_state_dict({k[14:]: v for k, v in sd.items() if k.startswith("image_encoder.")}, strict=False)
    assert sorted(res.missing_keys) == ["_fc.bias", "_fc.weight"] and not res.unexpected_keys, res
    eff.source_layer_indexes = [26, 37]
    for p in eff.parameters():
        p.requires_grad = False
    return Det(1, eff, [176, 512, 2048], focal_alpha=0.25, focal_gamma=2.0).to(dev)


def to_box_in(b, hw):
    """frame bbox [y0, x0, y1, x1] -> input [x1, y1, x2, y2] (frame turned: chest wall left; then resized to H x W)"""
    h0, w0 = hw
    y0, x0, y1, x1 = b
    return [y0 * X.W / h0, (w0 - 1 - x1) * X.H / w0, y1 * X.W / h0, (w0 - 1 - x0) * X.H / w0]


def to_box_frame(b, hw):
    """input [x1, y1, x2, y2] -> frame [y0, x0, y1, x1]"""
    h0, w0 = hw
    a, c, e, g = b
    return [a * h0 / X.W, w0 - 1 - g * w0 / X.H, e * h0 / X.W, w0 - 1 - c * w0 / X.H]


def to_input(img):
    """fm_extract.to_input, padded bottom / right with the background value to 1536 x 928 (FPN needs multiples of 32)"""
    x = X.to_input(img)
    out = np.full((3, PH, PW), -X.MEAN / X.STD, np.float32)
    out[:, : X.H, : X.W] = x
    return out


def load_frame(r):
    z = np.load(r["frame"])
    return z["img"], z["breast"], z["lesions"]


def batch(recs, frames, flip, dev):
    xs, anns = [], []
    for r in recs:
        img = frames[r["idx"]]
        x = to_input(img)
        bx = [to_box_in(L["bbox"], img.shape) for L in r["lesions"]]
        if flip:
            if np.random.rand() < 0.5:
                x = np.concatenate([x[:, :, : X.W][:, :, ::-1], x[:, :, X.W:]], 2)
                bx = [[X.W - b[2], b[1], X.W - b[0], b[3]] for b in bx]
            if np.random.rand() < 0.5:
                x = np.concatenate([x[:, : X.H][:, ::-1], x[:, X.H:]], 1)
                bx = [[b[0], X.H - b[3], b[2], X.H - b[1]] for b in bx]
        xs.append(torch.from_numpy(np.ascontiguousarray(x)))
        anns.append(bx)
    n = max(1, max(len(a) for a in anns))
    A = -torch.ones(len(recs), n, 5)
    for i, a in enumerate(anns):
        for j, b in enumerate(a):
            A[i, j] = torch.tensor(b + [0.0])
    return torch.stack(xs).to(dev), A.to(dev)


# ---------- scoring: every source as per-image lists of (score, set of lesions hit)

def hit_masks(les):
    return [cv2.dilate(m.astype(np.uint8), X_disk()).astype(bool) for m in les]


_DISK = {}


def X_disk():
    if "d" not in _DISK:
        r = int(round(HIT_MM / PX2))
        _DISK["d"] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return _DISK["d"]


def hits_at(hz, y, x):
    h, w = hz[0].shape if hz else (1, 1)
    yi, xi = min(max(int(round(y)), 0), h - 1), min(max(int(round(x)), 0), w - 1)
    return {j for j, m in enumerate(hz) if m[yi, xi]}


def iou(a, b):
    iy = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ix = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iy * ix
    return iy * ix / u if u > 0 else 0.0


def metrics(imgs):
    """imgs: [{"n_les": int, "dets": [(score, set_hit)] strongest first}]"""
    from sklearn.metrics import roc_auc_score
    n_img, n_les = len(imgs), sum(i["n_les"] for i in imgs)
    mass = [i for i in imgs if i["n_les"]]
    out = {"n_images": n_img, "n_mass_images": len(mass), "n_lesions": n_les,
           "top1_hit": float(np.mean([bool(i["dets"] and i["dets"][0][1]) for i in mass])),
           "top3_hit": float(np.mean([any(d[1] for d in i["dets"][:3]) for i in mass]))}
    allp = sorted(((s, n, frozenset(h)) for n, i in enumerate(imgs) for s, h in i["dets"]), key=lambda t: -t[0])
    found, fp, curve = set(), 0, [(0.0, 0.0)]
    for s, n, h in allp:
        if h:
            found |= {(n, j) for j in h}
        else:
            fp += 1
        curve.append((fp / n_img, len(found) / max(n_les, 1)))
    for f in FPS:
        out[f"sens_at_{f:g}fp"] = max(se for fpi, se in curve if fpi <= f)
    norm = [i for i in imgs if not i["n_les"]]
    if norm:
        y = [1] * len(mass) + [0] * len(norm)
        s = [i["dets"][0][0] if i["dets"] else -1e9 for i in mass + norm]
        out["image_auroc_max"] = float(roc_auc_score(y, s))
    return out


def fm_peaks(zf, bm, hz):
    from scipy.ndimage import maximum_filter
    h, w = bm.shape
    gh, gw = zf.shape
    inb = cv2.resize(bm.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.5
    zz = np.where(inb, zf, -np.inf)
    loc = inb & (zz >= maximum_filter(zz, size=3, mode="constant", cval=-np.inf))
    pts = []
    for o in np.argsort(np.where(loc, zz, -np.inf).ravel())[::-1]:
        rr, cc = divmod(int(o), gw)
        if not loc[rr, cc] or len(pts) >= K:
            break
        y, x = (rr + 0.5) * h / gh - 0.5, (cc + 0.5) * w / gw - 0.5
        if any(math.hypot(y - p[0], x - p[1]) * PX2 < SEP_MM for p in pts):
            continue
        pts.append((y, x, float(zf[rr, cc])))
    return [(s, hits_at(hz, y, x)) for y, x, s in pts]


def test_sets():
    R = {s: [json.loads(l) for l in open(ROOT / s / "index.jsonl")] for s in ("test", "tompei", "dmid", "vindr")}
    vs = {r["image"]: r["vindr_split"] for r in json.load(open(VREC))}
    clean = lambda rs: [r for r in rs if (not r["lesions"] and r.get("multiplicity", "Normal") == "Normal") or  # noqa: E731
                        (r.get("multiplicity") == "Single" and len(r["lesions"]) == 1)]
    return {"cbis_test": ("test", R["test"]), "tompei_clean": ("tompei", clean(R["tompei"])),
            "dmid_clean": ("dmid", clean(R["dmid"])),
            "vindr_test": ("vindr", [r for r in R["vindr"] if (r.get("vindr_split") or vs.get(r["image"])) == "test"])}


def run_set(net, ds, recs, dev, keep_dets=True):
    maps = np.load(X.OUT / "mammofm" / "heatmap" / f"{ds}_b5_10.npz") if ds != "train" else None
    src = {"retinanet": [], "a1": [], "fm_peaks": []}
    dets, ious = {}, []
    for i in range(0, len(recs), 4):
        rs = recs[i:i + 4]
        fr = [load_frame(r) for r in rs]
        x = torch.stack([torch.from_numpy(to_input(f[0])) for f in fr]).to(dev)
        for r, (img, bm, les), (b, s) in zip(rs, fr, net.detect(x)):
            les = les[: len(r["lesions"])] if len(r["lesions"]) else les[:0]
            hz = hit_masks(les)
            fb = [[float(v) for v in to_box_frame(bb, img.shape)] for bb in b]
            dl = []
            for bb, sc in zip(fb, s):
                hs = hits_at(hz, (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
                dl.append((float(sc), hs))
            nl = len(r["lesions"])
            src["retinanet"].append({"n_les": nl, "dets": dl})
            src["a1"].append({"n_les": nl, "dets": [(c["z"], {j for j, v in enumerate(c.get("hits", [])) if v})
                                                    for c in r["cands"]]})
            if maps is not None:
                src["fm_peaks"].append({"n_les": nl, "dets": fm_peaks(maps[str(r["idx"])], bm, hz)})
            if nl and dl:
                ious.append(max(iou(fb[0], L["bbox"]) for L in r["lesions"]))
            if keep_dets:
                dets[r["idx"]] = [{"y0": round(bb[0], 1), "x0": round(bb[1], 1), "y1": round(bb[2], 1),
                                   "x1": round(bb[3], 1), "score": round(float(sc), 4), "hit": int(bool(h[1]))}
                                  for bb, sc, h in zip(fb, s, dl)]
    out = {k: metrics(v) for k, v in src.items() if v}
    out["retinanet"]["top1_iou_median"] = float(np.median(ious)) if ious else None
    return out, dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(0)
    np.random.seed(0)
    ART.mkdir(parents=True, exist_ok=True)
    DET.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    val_p = set(torch.load(CBM_CK, map_location="cpu", weights_only=False)["val_patients"])
    Rtr = [json.loads(l) for l in open(ROOT / "train" / "index.jsonl")]
    tr = [r for r in Rtr if r["patient_id"] not in val_p]
    va = [r for r in Rtr if r["patient_id"] in val_p]
    print(f"train {len(tr)} images, val {len(va)}", flush=True)
    net = build(dev)
    log = []
    if not a.eval_only:
        frames = {r["idx"]: load_frame(r)[0] for r in tr}
        params = [p for p in net.parameters() if p.requires_grad]
        print("trainable", sum(p.numel() for p in params), flush=True)
        opt = torch.optim.Adam(params, lr=a.lr)
        steps = a.epochs * math.ceil(len(tr) / a.bs)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / steps, 1))))
        best = -1.0
        for ep in range(a.epochs):
            net.train()
            t0, L = time.time(), []
            order = np.random.permutation(len(tr))
            for i in range(0, len(order), a.bs):
                x, A = batch([tr[j] for j in order[i:i + a.bs]], frames, True, dev)
                c, r = net.loss(x, A)
                loss = c + r
                if not torch.isfinite(loss) or loss.item() == 0:
                    continue
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 0.1)
                opt.step()
                sch.step()
                L.append((c.item(), r.item()))
            net.eval()
            m, _ = run_set(net, "train", va, dev, keep_dets=False)
            v = m["retinanet"]
            rec = {"epoch": ep + 1, "cls": float(np.mean([l[0] for l in L])), "reg": float(np.mean([l[1] for l in L])),
                   "val": v, "s": round(time.time() - t0)}
            log.append(rec)
            print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in rec.items() if k != "val"}),
                  {k: round(x, 3) for k, x in v.items() if isinstance(x, float)}, flush=True)
            if v["sens_at_1fp"] > best:
                best = v["sens_at_1fp"]
                torch.save({"model": {k: t for k, t in net.state_dict().items() if not k.startswith("efficientnet.")},
                            "epoch": ep + 1, "val": v, "args": vars(a)}, ART / "retinanet.pt")
        json.dump(log, open(ART / "train_log.json", "w"), indent=1)
    ck = torch.load(ART / "retinanet.pt", map_location="cpu", weights_only=False)
    res = net.load_state_dict(ck["model"], strict=False)
    assert all(k.startswith("efficientnet.") for k in res.missing_keys) and not res.unexpected_keys
    net.eval()
    print("chosen epoch", ck["epoch"], flush=True)
    out = {"chosen_epoch": ck["epoch"], "val": ck["val"], "sets": {}}
    for name, (ds, recs) in test_sets().items():
        m, dets = run_set(net, ds, recs, dev)
        out["sets"][name] = m
        json.dump(dets, open(DET / f"{name}.json", "w"), separators=(",", ":"))
        print(name, json.dumps({s: {k: round(x, 3) for k, x in v.items() if isinstance(x, float)} for s, v in m.items()}),
              flush=True)
    json.dump(out, open(RES / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
