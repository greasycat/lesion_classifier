# purpose:     round-2 Phase C inference: centre-FCN cell logits of A1 (round-1 r1A checkpoints/centre/best.pt, read only)
#              and A2 (r2C checkpoints/a2/best.pt) at input scales {1, 0.75, 0.5} (C1a multi-scale inference: the image
#              and its breast mask are resized by s before breast standardisation, so a 9 mm mass looks like a 6.75 /
#              4.5 mm one), on (i) M-SYNTH cal + r9 cal + test + unseen U1 (r9) + U2 (ld1.1 low dose) + A2 train_val and
#              (ii) the real test sets T-CBIS (corrected spacing) and T-CMMD on the frozen Phase-0 frame
# expectation: A1 at scale 1 reproduces the saved round-1 / Phase-0 cell logits (r1A preds/main.npz, unseen.npz;
#              phase0 preds A_centre) up to fp16 autocast nondeterminism (max abs difference < 1e-2 logits), and the
#              real breast masks equal the Phase-0 masks; a failure means the new maps are not comparable and the
#              script stops. Nothing is fitted here
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2C/preds/
  msynth.npz         image (str), A1_s100/A1_s075/A1_s050, A2_s100/A2_s075/A2_s050 cell logits (N, h_s, w_s)
  <set>_real.npz     (tcbis, tcmmd) image, idx, object arrays A1_s075, A1_s050, A2_s100, A2_s075, A2_s050, frame_shape;
                     A1 at scale 1 is read from the Phase-0 parts at scoring time (checked equal here on every image)
  infer_checks.json  reproduction checks
Run:  uv run python scripts/r2c/c_infer.py [--sets msynth tcbis tcmmd]
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[2]
for d in ("patch_msynth", "r2"):
    sys.path.insert(0, str(PROJECT / "scripts" / d))
sys.path.insert(0, str(PROJECT / "scripts"))
import acore  # noqa: E402
import r2core as rc  # noqa: E402
from common.config import dataset_dir  # noqa: E402

MAN = PROJECT / "manifests" / "msynth"
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
P0 = PROJECT / "experiments" / "mammography-lesion-classification-r2-phase0"
SCALES = {"s100": 1.0, "s075": 0.75, "s050": 0.5}
MS_MANIFESTS = ["cal.csv", "r9_cal.csv", "test.csv", "unseen_r9.csv", "unseen_ld11_lowdose.csv", "a2_train_val.csv"]


def sidecar(path, purpose, expectation):
    Path(str(path) + ".meta.toml").write_text(
        f'purpose     = "{purpose}"\nexpectation = "{expectation}"\ncreated     = 2026-10-04\n'
        f'produced_by = "scripts/r2c/c_infer.py"\n')


def scaled(im, bm, s):
    if s == 1.0:
        return im, bm
    H, W = im.shape
    sz = (max(1, int(round(W * s))), max(1, int(round(H * s))))
    im2 = cv2.resize(im, sz, interpolation=cv2.INTER_AREA)
    bm2 = cv2.resize(bm.astype(np.float32), sz, interpolation=cv2.INTER_AREA) >= 0.5
    return im2, bm2


def load_nets():
    nets = {}
    for name, ck in (("A1", acore.EXP / "checkpoints" / "centre" / "best.pt"), ("A2", EXP / "checkpoints" / "a2" / "best.pt")):
        m, _ = acore.build("centre", ckpt=ck)
        nets[name] = m.cuda().eval()
    return nets


def run_all(nets, im, bm, skip=()):
    out = {}
    for sk, s in SCALES.items():
        im_s, bm_s = scaled(im, bm, s)
        x, bg = acore.standardise(im_s, bm_s)
        for nn_, net in nets.items():
            if (nn_, sk) in skip:
                continue
            out[f"{nn_}_{sk}"] = acore.infer_image({"centre": net}, x, bg, None)["centre"]
    return out


class MS(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        im = acore.load_msynth(r.image)
        bm = acore.load_mask(acore.breast_mask_path(r.image))
        return i, im, bm


def run_msynth(nets, workers):
    df = pd.concat([pd.read_csv(MAN / m) for m in MS_MANIFESTS], ignore_index=True).drop_duplicates("image").reset_index(drop=True)
    N = len(df)
    arr = {}
    t0 = time.time()
    dl = DataLoader(MS(df), batch_size=None, num_workers=workers, collate_fn=lambda x: x, prefetch_factor=4)
    for k, (i, im, bm) in enumerate(dl):
        o = run_all(nets, im, bm)
        for key, v in o.items():
            if key not in arr:
                arr[key] = np.zeros((N,) + v.shape, np.float32)
            arr[key][i] = v
        if (k + 1) % 300 == 0:
            print(f"  msynth {k + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(EXP / "preds" / "msynth.npz", image=df.image.to_numpy().astype(str), **arr)
    # reproduction check against the round-1 saved A1 cell logits
    chk = {}
    for tag in ("main", "unseen"):
        d = np.load(acore.EXP / "preds" / f"{tag}.npz")
        pos = {im: j for j, im in enumerate(df.image)}
        sel = [(j, pos[im]) for j, im in enumerate(d["image"]) if im in pos]
        a = d["centre"][[s for s, _ in sel]]
        b = arr["A1_s100"][[t for _, t in sel]]
        chk[f"r1A_{tag}"] = {"n": len(sel), "max_abs_diff": float(np.abs(a - b).max()), "mean_abs_diff": float(np.abs(a - b).mean())}
    print("msynth check", chk, flush=True)
    assert all(c["max_abs_diff"] < 1e-2 for c in chk.values()), chk
    return {"n_images": N, "manifests": MS_MANIFESTS, "a1_scale1_vs_round1": chk}


# ----------------------------------------------------------------------------- real
def real_jobs(name):
    if name == "tcbis":
        root = dataset_dir("cbis_ddsm")
        man = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "mass_test.csv")
        sp = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "spacing.csv").set_index("image").spacing_mm
        return man, [(i, str(root / r.image), float(sp[r.image])) for i, r in man.iterrows()]
    if name == "tcmmd":
        root = dataset_dir("cmmd")
        man = pd.read_csv(PROJECT / "manifests" / "cmmd" / "t_cmmd.csv")
        return man, [(i, str(root / r.image), float(r.pixel_spacing_mm)) for i, r in man.iterrows()]
    raise KeyError(name)


def prep_real(job):
    """Phase-0 frame (r2core.prepare without zero-shot / blob / lesions): flip, crop, resample to 0.085 mm, rotate, mask."""
    i, path, spacing = job
    img = rc.read_image(path)
    g, crop, _ = rc.frame_geom(img, spacing)
    cr = crop.astype(np.float32)
    cr = cv2.resize(cr, (g["nw"], g["nh"]), interpolation=cv2.INTER_AREA if g["s"] < 1 else cv2.INTER_LINEAR)
    cr = np.ascontiguousarray(np.rot90(cr, -1))
    return i, cr, rc.breast_mask(cr)


def load_p0(name):
    recs = {}
    for p in sorted((P0 / "preds").glob(f"{name}_part*.npz")):
        d = np.load(p, allow_pickle=True)
        for j, i in enumerate(d["idx"]):
            recs[int(i)] = {"image": str(d["image"][j]), "bm": d["bm"][j], "A_centre": d["A_centre"][j]}
    return recs


def run_real(nets, name, workers):
    man, jobs = real_jobs(name)
    p0 = load_p0(name)
    assert len(p0) == len(man), (len(p0), len(man))
    rec = {k: [None] * len(man) for k in ("A1_s075", "A1_s050", "A2_s100", "A2_s075", "A2_s050", "frame_shape")}
    bm_mismatch, dmax = [], 0.0
    t0 = time.time()
    with Pool(workers) as pool:
        for c in range(0, len(jobs), 2 * workers):
            for i, cr, bm in pool.imap_unordered(prep_real, jobs[c:c + 2 * workers]):
                assert p0[i]["image"] == man.image[i]
                if not np.array_equal(rc.unpack(p0[i]["bm"]), bm):
                    bm_mismatch.append(man.image[i])
                o = run_all(nets, cr, bm)
                dmax = max(dmax, float(np.abs(o["A1_s100"] - p0[i]["A_centre"]).max()))
                for k in rec:
                    rec[k][i] = list(bm.shape) if k == "frame_shape" else o[k]
            print(f"  {name} {min(c + 2 * workers, len(jobs))}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    obj = {}
    for k, v in rec.items():
        a = np.empty(len(v), dtype=object)
        for j, x in enumerate(v):
            a[j] = x
        obj[k] = a
    np.savez_compressed(EXP / "preds" / f"{name}_real.npz", image=man.image.to_numpy().astype(str), idx=np.arange(len(man)), **obj)
    chk = {"n": len(man), "breast_mask_mismatch_vs_phase0": len(bm_mismatch), "A1_s100_max_abs_diff_vs_phase0": dmax}
    print(name, chk, flush=True)
    assert not bm_mismatch and dmax < 1e-2, chk
    return chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["msynth", "tcbis", "tcmmd"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    (EXP / "preds").mkdir(parents=True, exist_ok=True)
    nets = load_nets()
    best = torch.load(EXP / "checkpoints" / "a2" / "best.pt", map_location="cpu", weights_only=False)["state"]["best"]
    chkf = EXP / "infer_checks.json"
    checks = json.loads(chkf.read_text()) if chkf.exists() else {}
    checks["a2_checkpoint_best"] = best
    checks["scales"] = SCALES
    for s in a.sets:
        checks[s] = run_msynth(nets, a.workers) if s == "msynth" else run_real(nets, s, a.workers)
        chkf.write_text(json.dumps(checks, indent=1))
    sidecar(chkf, "Phase C inference reproduction checks: A1 at scale 1 vs saved round-1 / Phase-0 logits, real breast masks vs "
            "Phase-0 masks, chosen A2 checkpoint", "max abs logit difference < 1e-2 and 0 mask mismatches, else the script stopped")


if __name__ == "__main__":
    main()
