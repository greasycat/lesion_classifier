# purpose:     frozen mammography CLIP models (Mammo-CLIP B5, Mammo-FM) as a second opinion on A1's candidates: one
#              whole-image pass per breast frame, region embeddings pooled from the final feature map at every A1
#              candidate, lesion centre and random breast point, plus the image embedding and fixed text prompts
# expectation: extraction only; scores and comparisons are in fm_eval.py
# created:     2026-10-12
"""Input = the cbm_r1 breast frames (0.125 mm, chest wall on top, windowed uint8, outside breast 0), turned so the
chest wall is on the left, resized to 1520 x 912 (h x w) as both models' own pipeline does (breast crop resized
without keeping the aspect), 3 channels, per-image min-max, then (x - 0.3089) / 0.2505 (checkpoint config).
Image encoder = the checkpoints' EfficientNet-B5 (lukemelas variant, avg pool, 2048-d) + linear projection to 512.
Average pooling and the projection commute, so a region embedding = projection(mean of the final-map cells whose
centres fall in a square box around the point); boxes 20 and 40 mm (40 mm = the concept model's crop), nearest cell
when the box holds none (added 2026-10-14: --boxes 5,10 --tag _b5_10 for the small-box probe, user go "pool over small
boxes"; a 5 mm box is usually the nearest cell alone). The whole-map mean is the models' own image embedding. Text: the models' own encoders and
'eos' pooling; prompts fixed below before any scoring.

Points: train (CBIS Mass-Training, index top-5 + lesion centres + random points), test (CBIS Mass-Test, top-20 from
cands_k20.jsonl + lesion centres + random), tompei (TOMPEI-CMMD, all images incl. normals, top-20 + lesion centres),
dmid (DMID, as tompei; added 2026-10-13, --splits dmid), vindr (VinDr-Mammo, as tompei; added 2026-10-13), msynth (M-SYNTH test phantoms, as tompei; added 2026-10-14).

Run:  cd research && /data/1TB/envs/fm/bin/python scripts/fm/fm_extract.py --model mammoclip|mammofm
Out:  /data/1TB/breasts/cbis-ddsm/derived/fm_r1/<model>/<split>.npz, text.npz (not in git)
"""

import argparse
import importlib
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

FM = Path("/data/1TB/breasts/foundation")
ROOT = Path("/data/1TB/breasts/cbis-ddsm/derived/cbm_r1")
OUT = Path("/data/1TB/breasts/cbis-ddsm/derived/fm_r1")
H, W, MEAN, STD = 1520, 912, 0.3089279, 0.25053555408335154
PX2, BOXES, TAG = 0.125, (20.0, 40.0), ""
MODELS = {
    "mammoclip": {"ckpt": "weights/mammoclip_b5.tar", "code": "code/Mammo-CLIP", "text": "emilyalsentzer/Bio_ClinicalBERT",
                  "prefix": "text_encoder.text_encoder."},
    "mammofm": {"ckpt": "weights/mammofm_batman.tar", "code": "code/Mammo-FM", "text": "answerdotai/ModernBERT-base",
                "prefix": "text_encoder."},
}
PROMPTS = {   # first pair per task = the authors' zero-shot prompts (configs/zs_clip.yaml); the rest fixed alternates
    "mass": ["no mass", "mass"],
    "mass_alt": ["normal breast tissue", "breast mass"],
    "malignancy": ["no malignancy", "malignancy"],
    "malignancy_alt": ["benign", "malignant"],
    "shape": ["round mass", "oval mass", "lobulated mass", "irregular mass"],
    "margin": ["mass with circumscribed margins", "mass with microlobulated margins", "mass with obscured margins",
               "mass with ill-defined margins", "mass with spiculated margins"],
}


def load_model(name, dev):
    m = MODELS[name]
    moddir = FM / m["code"] / "src/codebase/breastclip/model/modules"
    pkg = types.ModuleType("fmmods")          # import the EfficientNet files alone (the package __init__ pulls torchvision)
    pkg.__path__ = [str(moddir)]
    sys.modules["fmmods"] = pkg
    effnet = importlib.import_module("fmmods.efficientnet_custom").EfficientNet
    sd = torch.load(FM / m["ckpt"], map_location="cpu", weights_only=False)["model"]
    enc = effnet.from_name("efficientnet-b5", num_classes=1)
    miss = enc.load_state_dict({k[14:]: v for k, v in sd.items() if k.startswith("image_encoder.")}, strict=False)
    assert not miss.missing_keys, miss.missing_keys
    proj = torch.nn.Linear(2048, 512)
    proj.load_state_dict({k.split(".")[-1]: v for k, v in sd.items() if k.startswith("image_projection.")})
    txt = AutoModel.from_config(AutoConfig.from_pretrained(m["text"]))
    tsd = {k[len(m["prefix"]):]: v for k, v in sd.items() if k.startswith(m["prefix"])}
    miss = txt.load_state_dict(tsd, strict=False)
    assert not [k for k in miss.missing_keys if "position_ids" not in k], miss.missing_keys
    tproj = torch.nn.Linear(txt.config.hidden_size, 512)
    tproj.load_state_dict({k.split(".")[-1]: v for k, v in sd.items() if k.startswith("text_projection.")})
    tok = AutoTokenizer.from_pretrained(m["text"])
    return [x.to(dev).eval() for x in (enc, proj, txt, tproj)] + [tok, float(sd["logit_scale"].exp())]


@torch.no_grad()
def encode_text(txt, tproj, tok, dev):
    out = {}
    for task, ps in PROMPTS.items():
        t = tok(ps, padding="longest", truncation=True, max_length=256, return_tensors="pt").to(dev)
        h = txt(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).last_hidden_state
        e = h[torch.arange(len(ps)), t["attention_mask"].sum(-1) - 1]          # 'eos' pooling as the authors
        e = tproj(e)
        out[task] = (e / e.norm(dim=1, keepdim=True)).cpu().numpy()
    return out


def points(r, k20):
    pts = [("cand", k, c["y"], c["x"]) for k, c in enumerate(k20.get(r["idx"], r["cands"]))]
    pts += [("lesion", j, L["cy"], L["cx"]) for j, L in enumerate(r["lesions"]) if L["cy"] is not None]
    pts += [("rand", k, c["y"], c["x"]) for k, c in enumerate(r.get("rand", []))]
    return pts


def to_input(img):
    a = np.rot90(img, 1)                                         # chest wall (top) -> left
    a = cv2.resize(np.ascontiguousarray(a), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    a -= a.min()
    a /= max(a.max(), 1e-6)
    return np.repeat(((a - MEAN) / STD)[None], 3, 0)


def pool(fmap, hw, pts):
    """fmap (2048, h, w) on the turned frame; frame point (y, x) -> turned (W0 - 1 - x, y)"""
    fh, fw = fmap.shape[1:]
    h0, w0 = hw
    cy = (np.arange(fh) + 0.5) / fh * w0                          # cell centres in turned-frame px (height = frame width)
    cx = (np.arange(fw) + 0.5) / fw * h0
    out = {b: [] for b in BOXES}
    for _, _, y, x in pts:
        ty, tx = w0 - 1 - x, y
        for b in BOXES:
            hb = b / 2 / PX2
            iy, ix = np.where(np.abs(cy - ty) <= hb)[0], np.where(np.abs(cx - tx) <= hb)[0]
            if not len(iy):
                iy = [int(np.argmin(np.abs(cy - ty)))]
            if not len(ix):
                ix = [int(np.argmin(np.abs(cx - tx)))]
            out[b].append(fmap[:, iy][:, :, ix].mean((1, 2)))
    return out


def main(name):
    dev = "cuda"
    enc, proj, txt, tproj, tok, scale = load_model(name, dev)
    od = OUT / name
    od.mkdir(parents=True, exist_ok=True)
    if not TAG:
        np.savez(od / "text.npz", logit_scale=scale, **{f"{k}": v for k, v in encode_text(txt, tproj, tok, dev).items()},
                 **{f"prompts_{k}": np.array(v) for k, v in PROMPTS.items()})
    for split in SPLITS:
        R = [json.loads(l) for l in open(ROOT / split / "index.jsonl")]
        f20 = ROOT / split / "cands_k20.jsonl"
        k20 = {json.loads(l)["idx"]: json.loads(l)["cands"] for l in open(f20)} if f20.exists() else {}
        rows, E, img_e, img_idx = [], {b: [] for b in BOXES}, [], []
        for n, r in enumerate(R):
            img = np.load(r["frame"])["img"]
            x = torch.from_numpy(to_input(img))[None].to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                fmap = enc.extract_features(x)[0].float()
            pts = points(r, k20)
            pooled = pool(fmap, img.shape, pts)
            with torch.no_grad():
                img_e.append(proj(fmap.mean((1, 2))).cpu().numpy())
                if pts:
                    for b in BOXES:
                        E[b].append(proj(torch.stack(pooled[b])).cpu().numpy())
            img_idx.append(r["idx"])
            rows += [(r["idx"], kind, k, y, x_) for kind, k, y, x_ in pts]
            if n % 200 == 0:
                print(name, split, n, len(R), flush=True)
        np.savez(od / f"{split}{TAG}.npz", idx=np.array([t[0] for t in rows]), kind=np.array([t[1] for t in rows]),
                 k=np.array([t[2] for t in rows]), y=np.array([t[3] for t in rows], np.float32),
                 x=np.array([t[4] for t in rows], np.float32),
                 **{f"emb{b:g}": np.concatenate(E[b]).astype(np.float32) for b in BOXES}, img_idx=np.array(img_idx),
                 img_emb=np.stack(img_e).astype(np.float32))
        print(name, split, "done", len(rows), "points", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--splits", default="train,test,tompei")
    ap.add_argument("--boxes", default="20,40", help="box sides in mm (added 2026-10-14: 5,10 for the small-box probe)")
    ap.add_argument("--tag", default="", help="output suffix, <split><tag>.npz (e.g. _b5_10); text.npz only without a tag")
    a = ap.parse_args()
    SPLITS = a.splits.split(",")
    BOXES = tuple(float(b) for b in a.boxes.split(","))
    TAG = a.tag
    main(a.model)
