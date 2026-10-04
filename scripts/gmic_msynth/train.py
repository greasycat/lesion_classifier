# purpose:     arm B stage 1: fine-tune all GMIC modules (NYU top-1 instance) on M-SYNTH train for mass
#              presence with GMIC's own loss; checkpoint chosen on a 5% train_val phantom hold-out
# expectation: M-SYNTH masses are conspicuous enough that train_val fusion AUROC should exceed 0.9 within
#              ~3 epochs; a train_val loss that does not fall below the prevalence-only BCE (0.637 at
#              prevalence 0.667) means the retrain failed and stages 2-3 have nothing to calibrate
# created:     2026-10-03
"""Stage 1 of design B (designs/B.toml): retrain GMIC on M-SYNTH.

- Model: third_party/GMIC sample_model_1.p (top-1), architecture unchanged, all modules trained.
- Loss: GMIC eq. 13 on the malignant channel (label = mass presence); benign channel weight 0;
  beta = 10^-4.5 (model 1's beta is not published; midpoint of the paper's search range); t = 0.02.
- Data: manifests/msynth/train.csv minus a 5% phantom hold-out (train_val, stratified by breast
  density x presence, seed 0). Natural prevalence, no re-weighting. --holdout-ld1 removes
  lesion-present images with lesion_density 1.0 from train and train_val (hold-out variant).
- Optimiser: Adam lr 1e-5, batch 1, grad accumulation 8, bf16 autocast for the conv trunks.
- Augmentation: random vertical flip of the GMIC-oriented image, vertical window shift +-100 px,
  ROI patch rotation (GMIC).
- Checkpoints every --ckpt-every optimiser steps (resume with the same command) and at each epoch
  end; best.pt = lowest train_val fusion BCE.

Run:  uv run python scripts/gmic_msynth/train.py --tag main [--epochs 3] [--probe 50] [--holdout-ld1]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from bcore import EXP, PROJECT, breast_mask_path, build_gmic, gmic_forward, gmic_loss, load_mask, load_msynth, to_gmic

MAN = PROJECT / "manifests" / "msynth"


def split_train_val(df, frac=0.05, seed=0):
    ph = df.groupby("phantom_id").agg(breast_density=("breast_density", "first"),
                                      present=("lesion_present", "max")).reset_index()
    rng = np.random.default_rng(seed)
    val = []
    for _, g in ph.groupby(["breast_density", "present"]):
        k = max(1, int(round(frac * len(g))))
        val += list(rng.choice(g.phantom_id.to_numpy(), size=k, replace=False))
    return set(val)


class MSynth(Dataset):
    def __init__(self, df, train):
        self.df, self.train = df.reset_index(drop=True), train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        im, bm = load_msynth(r.image), load_mask(breast_mask_path(r.image))
        if self.train:
            rng = np.random.default_rng()
            x, _ = to_gmic(im, bm, shift=rng.integers(-100, 101), vflip=bool(rng.integers(2)))
        else:
            x, _ = to_gmic(im, bm)
        return torch.from_numpy(x)[None], torch.tensor(float(r.lesion_present)), i


@torch.no_grad()
def evaluate(g, loader):
    g.eval()
    ys, ps, losses = [], [], []
    for x, y, _ in loader:
        out = gmic_forward(g, x.cuda(non_blocking=True))
        f = out["fusion_logit"][:, 1].float().cpu()
        ys.append(y), ps.append(f)
    y, f = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    bce = float(torch.nn.functional.binary_cross_entropy_with_logits(torch.from_numpy(f), torch.from_numpy(y)))
    g.train()
    return {"fusion_bce": bce, "auroc": float(roc_auc_score(y, f)) if 0 < y.mean() < 1 else None, "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--probe", type=int, default=0, help="time this many iterations and exit")
    ap.add_argument("--holdout-ld1", action="store_true")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=100, help="optimiser steps")
    ap.add_argument("--val-every", type=int, default=0, help="optimiser steps; 0 = once per epoch")
    a = ap.parse_args()

    out_dir = EXP / "checkpoints" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    df = pd.read_csv(MAN / "train.csv")
    val_ph = split_train_val(df)
    if a.holdout_ld1:
        df = df[~((df.lesion_present == 1) & (df.lesion_density == 1.0))]
    tr, va = df[~df.phantom_id.isin(val_ph)], df[df.phantom_id.isin(val_ph)]
    split_file = EXP / f"train_val_split_{a.tag}.csv"
    df.assign(subset=np.where(df.phantom_id.isin(val_ph), "train_val", "train"))[
        ["image", "phantom_id", "lesion_present", "lesion_density", "subset"]].to_csv(split_file, index=False)
    print(f"train {len(tr)} imgs ({tr.lesion_present.mean():.3f} pos), train_val {len(va)} "
          f"({va.lesion_present.mean():.3f} pos), {len(val_ph)} val phantoms", flush=True)

    g = build_gmic().cuda().train()
    opt = torch.optim.Adam(g.parameters(), lr=a.lr)
    steps_per_epoch = len(tr) // a.accum
    total_steps = int(round(a.epochs * steps_per_epoch)) if not a.probe else 10 ** 9
    state = {"step": 0, "epoch": 0, "history": [], "best": None}
    last = out_dir / "last.pt"
    if last.exists() and not a.probe:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        g.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"resumed at step {state['step']}", flush=True)

    def save(path):
        torch.save({"model": g.state_dict(), "opt": opt.state_dict(), "state": state, "args": vars(a)}, str(path) + ".tmp")
        (path.parent / (path.name + ".tmp")).replace(path)

    vl = DataLoader(MSynth(va, False), batch_size=1, num_workers=a.workers, pin_memory=True)
    t0, n_it, run = time.time(), 0, {}
    while state["step"] < total_steps:
        # one pass over a reshuffled train set per epoch; resume skips the steps already taken
        rng = np.random.default_rng(1000 + state["epoch"])
        order = rng.permutation(len(tr))
        done_in_epoch = state["step"] - state["epoch"] * steps_per_epoch
        order = order[done_in_epoch * a.accum: steps_per_epoch * a.accum]
        tl = DataLoader(MSynth(tr.iloc[order], True), batch_size=1, shuffle=False, num_workers=a.workers,
                        pin_memory=True, persistent_workers=False, prefetch_factor=4)
        opt.zero_grad(set_to_none=True)
        for k, (x, y, _) in enumerate(tl):
            out = gmic_forward(g, x.cuda(non_blocking=True), train=True)
            loss, parts = gmic_loss(out, y.cuda())
            (loss / a.accum).backward()
            for kk, v in parts.items():
                run[kk] = run.get(kk, 0) + v
            n_it += 1
            if a.probe and n_it == 5:
                torch.cuda.synchronize(); tp = time.time()
            if a.probe and n_it == a.probe + 5:
                torch.cuda.synchronize()
                dt = (time.time() - tp) / a.probe
                res = {"sec_per_image": dt, "train_images": len(tr), "epoch_hours": dt * len(tr) / 3600,
                       "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
                print(json.dumps(res), flush=True)
                (EXP / f"timing_probe_{a.tag}.json").write_text(json.dumps(res, indent=1))
                return
            if (k + 1) % a.accum == 0:
                opt.step(), opt.zero_grad(set_to_none=True)
                state["step"] += 1
                if state["step"] % 25 == 0:
                    msg = {kk: round(v / (25 * a.accum), 4) for kk, v in run.items()}
                    print(f"step {state['step']}/{total_steps} ep {state['epoch']} {msg} "
                          f"{(time.time() - t0) / 60:.1f} min mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                    run = {}
                if state["step"] % a.ckpt_every == 0:
                    save(last)
                if a.val_every and state["step"] % a.val_every == 0:
                    ev = evaluate(g, vl)
                    ev.update(step=state["step"])
                    state["history"].append(ev)
                    print("train_val", ev, flush=True)
                    if state["best"] is None or ev["fusion_bce"] < state["best"]["fusion_bce"]:
                        state["best"] = ev
                        torch.save({"model": g.state_dict(), "state": state}, out_dir / "best.pt")
                if state["step"] >= total_steps:
                    break
        else:
            pass
        if state["step"] >= (state["epoch"] + 1) * steps_per_epoch or state["step"] >= total_steps:
            ev = evaluate(g, vl)
            ev.update(step=state["step"], epoch_end=state["epoch"])
            state["history"].append(ev)
            print("train_val (epoch end)", ev, flush=True)
            if state["best"] is None or ev["fusion_bce"] < state["best"]["fusion_bce"]:
                state["best"] = ev
                torch.save({"model": g.state_dict(), "state": state}, out_dir / "best.pt")
            state["epoch"] += 1
            save(last)
    (EXP / f"train_history_{a.tag}.json").write_text(json.dumps(state["history"] + [{"best": state["best"]}], indent=1))
    print("done; best", state["best"], flush=True)


if __name__ == "__main__":
    main()
