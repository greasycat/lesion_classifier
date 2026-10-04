# purpose:     arm B inference: run a retrained GMIC checkpoint on M-SYNTH cal+test (image logits plus the
#              46x30 saliency logit map and the geometry to put it back on the native grid) and on the
#              real CC test sets (CBIS-DDSM Mass-Test, CMMD mass) with the zero-shot preprocessing
# expectation: M-SYNTH predictions must be deterministic (two runs identical) and the real-set
#              preprocessing identical to scripts/gmic/eval_zeroshot.py; real data is scored, never fitted
# created:     2026-10-03
"""Writes experiments/mammography-lesion-classification-r1B/preds/<tag>/
  msynth.npz          keys: image (str), fusion_logit (N,2), local_logit (N,2), y_global (N,2),
                      sal_logit (N,2,46,30) float32, geom (json strings)
  msynth.csv          per image: manifest columns + fusion/local logits + y_global (malignant channel)
  real_<set>.csv      per image: manifest keys + label + malignant fusion prob/logit (native and fit)
  --manifest A.csv [B.csv ...]  (M-SYNTH only) run on the union of these manifests (deduplicated by image, in
                      the given order) instead of cal+test; --pred-tag names the output directory (default: --tag),
                      e.g. preds/unseen/ with checkpoint 'main'. Default behaviour is unchanged.
Run:  uv run python scripts/gmic_msynth/infer.py --tag main [--sets msynth cbis_ddsm cmmd]
      uv run python scripts/gmic_msynth/infer.py --tag main --sets msynth --pred-tag unseen \
          --manifest manifests/msynth/unseen_r9.csv manifests/msynth/unseen_ld11_lowdose.csv
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from bcore import EXP, PROJECT, breast_mask_path, build_gmic, gmic_forward, load_mask, load_msynth, to_gmic

sys.path.insert(0, str(PROJECT / "scripts" / "gmic"))
import eval_zeroshot as ez  # noqa: E402  (real-set preprocessing, reused unchanged)

MAN = PROJECT / "manifests" / "msynth"


class MS(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x, geom = to_gmic(load_msynth(r.image), load_mask(breast_mask_path(r.image)))
        return torch.from_numpy(x)[None], json.dumps(geom), i


def load_ckpt(tag):
    g = build_gmic(weights=None)
    ck = torch.load(EXP / "checkpoints" / tag / "best.pt", map_location="cpu", weights_only=False)
    g.load_state_dict(ck["model"])
    print(f"{tag}: best.pt from step {ck['state']['best']}", flush=True)
    return g.cuda().eval(), ck["state"]["best"]


@torch.no_grad()
def run_msynth(g, out, workers, manifest=None):
    if manifest:
        df = pd.concat([pd.read_csv(m) for m in manifest], ignore_index=True).drop_duplicates("image").reset_index(drop=True)
    else:
        df = pd.concat([pd.read_csv(MAN / "cal.csv"), pd.read_csv(MAN / "test.csv")], ignore_index=True)
    dl = DataLoader(MS(df), batch_size=1, num_workers=workers)
    N = len(df)
    fl, ll, yg = np.zeros((N, 2), np.float32), np.zeros((N, 2), np.float32), np.zeros((N, 2), np.float32)
    sal = np.zeros((N, 2, 46, 30), np.float32)
    geoms = [None] * N
    t0 = time.time()
    for k, (x, geom, i) in enumerate(dl):
        o = gmic_forward(g, x.cuda(), train=False, amp=False)
        i = int(i)
        fl[i], ll[i], yg[i] = (o[n][0].cpu().numpy() for n in ("fusion_logit", "local_logit", "y_global"))
        sal[i] = o["sal_logit"][0].cpu().numpy()
        geoms[i] = geom[0]
        if (k + 1) % 500 == 0:
            print(f"  msynth {k + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out / "msynth.npz", image=df.image.to_numpy().astype(str), fusion_logit=fl, local_logit=ll,
                        y_global=yg, sal_logit=sal, geom=np.array(geoms, dtype=str))
    res = df.copy()
    res["fusion_logit"], res["local_logit"], res["y_global"] = fl[:, 1], ll[:, 1], yg[:, 1]
    res["fusion_prob"] = 1 / (1 + np.exp(-fl[:, 1]))
    res.to_csv(out / "msynth.csv", index=False, float_format="%.6g")


@torch.no_grad()
def run_real(g, name, out, workers):
    df = pd.read_csv(ez.SETS[name])
    root = ez.dataset_dir(name)
    jobs = [(i, str(root / p), lat) for i, (p, lat) in enumerate(zip(df.image, df.laterality))]
    pred = {}
    t0 = time.time()
    with Pool(workers) as pool:
        for c in range(0, len(jobs), 2 * workers):
            for rec, inputs in pool.imap_unordered(ez.preprocess, jobs[c:c + 2 * workers]):
                for v, x in inputs.items():
                    o = gmic_forward(g, torch.from_numpy(x)[None, None].cuda(), train=False, amp=False)
                    pred[(rec["idx"], v)] = o["fusion_logit"][0, 1].item()
            print(f"  {name} {min(c + 2 * workers, len(jobs))}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    res = df[["image", "patient_id", "laterality", "malignant"]].copy()
    for v, pre in (("native", ""), ("fit", "fit_")):
        z = np.array([pred[(i, v)] for i in range(len(df))])
        res[f"{pre}logit"] = z
        res[f"{pre}prob"] = 1 / (1 + np.exp(-z))
    res.to_csv(out / f"real_{name}.csv", index=False, float_format="%.6g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--sets", nargs="+", default=["msynth", "cbis_ddsm", "cmmd"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--manifest", nargs="+", default=None, help="M-SYNTH manifests to run instead of cal+test")
    ap.add_argument("--pred-tag", default=None, help="output directory under preds/ (default: --tag)")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out = EXP / "preds" / (a.pred_tag or a.tag)
    out.mkdir(parents=True, exist_ok=True)
    g, best = load_ckpt(a.tag)
    (out / "checkpoint.json").write_text(json.dumps({"tag": a.tag, "best": best}, indent=1))
    for s in a.sets:
        if s == "msynth":
            run_msynth(g, out, a.workers, a.manifest)
        else:
            run_real(g, s, out, a.workers)


if __name__ == "__main__":
    main()
