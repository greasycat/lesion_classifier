# purpose:     arm A training: GMIC-local-network ResNet-18 patch nets on M-SYNTH train, 1:1 class-conditionally
#              uniform sampling (pi_s = 0.5): 'wu' = 256 window labelled by any lesion pixel (Wu 2019 rule),
#              'centre' = label of the crop's target pixel read at its stride-32 output cell; checkpoint
#              chosen by NLL on a fixed balanced crop sample from cal_p50 (never test)
# expectation: both nets must beat the balanced-prior NLL log 2 = 0.693 on the cal_p50 crops by a wide
#              margin (M-SYNTH masses are conspicuous); a selection NLL near 0.69 means training failed and
#              the map ladder has nothing to calibrate
# created:     2026-10-03
"""Design A [training] (designs/A.toml).

Sampler. One dataset item = 8 positive crops from one image + 8 negative crops from another image.
Images are drawn with probability proportional to their count of positive (resp. negative) centres
and the centres are then drawn uniformly inside the image, so the marginal centre distribution is
exactly uniform over all positive (negative) centres of all train images.
  centre: positive centres = lesion pixels; negative = breast pixels that are not lesion (lesion-free
          and lesion-bearing images alike).
  wu:     positive centres = window centres whose 256 window contains a lesion pixel; negative =
          window centres whose window contains breast but no lesion.
Batch 64 = 4 items. crops_per_epoch 67,200 -> 1,050 steps.
Optimiser: AdamW (weight decay 0.01). Epoch 0: head only, lr 1e-4 (trunk frozen, BN statistics
adapting). Epochs 1..E-1: all layers, lr 3e-5 cosine to 0. AMP (fp16 + GradScaler).
Augmentation (GPU): h/v flip (done at crop time so the centre target stays at (144,144)), contrast
scale U(0.9, 1.1) on the standardised crop, Gaussian noise sd U(0, 0.1) (dose-noise jitter).
--holdout-ld1 drops every lesion_density 1.0 lesion-present image from train (and from the cal_p50
selection crops).
Run:  uv run python scripts/patch_msynth/train.py --model centre|wu [--tag X] [--epochs 15] [--holdout-ld1]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from acore import EXP, MAN, build, centre_crop, load_row, standardise, window_sets, wu_crop

PER = 8  # crops per class per item


class Items(Dataset):
    """item k -> (16 crops, 16 labels). plan[k] = (pos image row, neg image row, seed)."""

    def __init__(self, df, mode, plan, augment):
        self.df, self.mode, self.plan, self.augment = df.reset_index(drop=True), mode, plan, augment

    def __len__(self):
        return len(self.plan)

    def _crops(self, row, cls, rng):
        im, bm, lm = load_row(row)
        x, bg = standardise(im, bm)
        if self.mode == "centre":
            cand = lm if cls == 1 else (bm & ~lm)
            crop = centre_crop
        else:
            pop, pos = window_sets(bm, lm)
            cand = pos if cls == 1 else (pop & ~pos)
            crop = wu_crop
        flat = np.flatnonzero(cand)
        pick = flat[rng.integers(0, len(flat), PER)]
        rs, cs = np.unravel_index(pick, cand.shape)
        out = []
        for r, c in zip(rs, cs):
            vf, hf = (bool(rng.integers(2)), bool(rng.integers(2))) if self.augment else (False, False)
            out.append(crop(x, bg, int(r), int(c), vf, hf))
        return np.stack(out)

    def __getitem__(self, k):
        ip, ineg, seed = self.plan[k]
        rng = np.random.default_rng(seed)
        a = self._crops(self.df.iloc[ip], 1, rng)
        b = self._crops(self.df.iloc[ineg], 0, rng)
        x = torch.from_numpy(np.concatenate([a, b]))[:, None].half()
        y = torch.cat([torch.ones(PER), torch.zeros(PER)])
        return x, y


def make_plan(df, mode, n_items, seed):
    wp = (df.lesion_area if mode == "centre" else df.n_win_pos).to_numpy(np.float64)
    wn = (df.n_bg if mode == "centre" else df.n_win_neg).to_numpy(np.float64)
    rng = np.random.default_rng(seed)
    ip = rng.choice(len(df), size=n_items, p=wp / wp.sum())
    ineg = rng.choice(len(df), size=n_items, p=wn / wn.sum())
    seeds = rng.integers(0, 2 ** 31, size=n_items)
    return list(zip(ip.tolist(), ineg.tolist(), seeds.tolist()))


def collate(b):
    x = torch.cat([t[0] for t in b])
    y = torch.cat([t[1] for t in b])
    return x, y


def logits_of(net, x, mode):
    z = net(x)
    if mode == "centre":
        return z[:, 4, 4]
    return z


@torch.no_grad()
def evaluate(net, sel, mode):
    net.eval()
    zs = []
    for k in range(0, len(sel[0]), 256):
        with torch.autocast("cuda", dtype=torch.float16):
            zs.append(logits_of(net, sel[0][k:k + 256].cuda().float(), mode).float())
    z = torch.cat(zs).cpu()
    y = sel[1]
    nll = float(F.binary_cross_entropy_with_logits(z, y))
    acc = float(((z > 0).float() == y).float().mean())
    net.train()
    return {"nll": nll, "acc": acc, "mean_logit_pos": float(z[y == 1].mean()), "mean_logit_neg": float(z[y == 0].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["centre", "wu"], required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--crops-per-epoch", type=int, default=67200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--holdout-ld1", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe", type=int, default=0, help="time this many steps and exit")
    a = ap.parse_args()
    tag = a.tag or a.model
    out = EXP / "checkpoints" / tag
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    idx = pd.read_csv(EXP / "index_masks.csv")
    tr = pd.read_csv(MAN / "train.csv").merge(idx.drop(columns=["phantom_id", "lesion_present"]), on="image")
    sel_df = pd.read_csv(MAN / "cal_p50.csv").merge(idx.drop(columns=["phantom_id", "lesion_present"]), on="image")
    if a.holdout_ld1:
        tr = tr[~((tr.lesion_present == 1) & (tr.lesion_density == 1.0))].reset_index(drop=True)
        sel_df = sel_df[~((sel_df.lesion_present == 1) & (sel_df.lesion_density == 1.0))].reset_index(drop=True)
    print(f"{tag}: train {len(tr)} images ({int(tr.lesion_present.sum())} lesion), selection set cal_p50 {len(sel_df)}", flush=True)

    per_item = 2 * PER
    n_items = a.crops_per_epoch // per_item
    steps_per_epoch = n_items * per_item // a.batch
    ipb = a.batch // per_item

    # fixed balanced selection crops from cal_p50 (4,096 crops, seed 0, no augmentation)
    sel_ds = Items(sel_df, a.model, make_plan(sel_df, a.model, 256, seed=12345), augment=False)
    xs, ys = zip(*[sel_ds[k] for k in range(len(sel_ds))]) if not a.probe else ([torch.zeros(1, 1, 256, 256).half()], [torch.zeros(1)])
    sel = (torch.cat(xs), torch.cat(ys))

    net, info = build(a.model)
    net = net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler()
    state = {"epoch": 0, "history": [], "best": None, "gmic_load": info, "args": vars(a)}
    last = out / "last.pt"
    if last.exists() and not a.probe:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        print(f"resumed after epoch {state['epoch']}", flush=True)

    def save(path, extra=None):
        d = {"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "state": state}
        torch.save(d, str(path) + ".tmp")
        (path.parent / (path.name + ".tmp")).replace(path)

    t0 = time.time()
    while state["epoch"] < a.epochs:
        ep = state["epoch"]
        head_only = ep == 0 and not a.probe
        for p in net.trunk.parameters():
            p.requires_grad_(not head_only)
        plan = make_plan(tr, a.model, n_items, seed=1000 + ep)
        dl = DataLoader(Items(tr, a.model, plan, augment=True), batch_size=ipb, shuffle=True, num_workers=a.workers,
                        collate_fn=collate, pin_memory=True, drop_last=True, prefetch_factor=4, persistent_workers=False)
        run, nrun = 0.0, 0
        for k, (x, y) in enumerate(dl):
            step_global = k
            if head_only:
                lr = 1e-4
            else:
                tot = (a.epochs - 1) * steps_per_epoch
                s = (ep - 1) * steps_per_epoch + k
                lr = 3e-5 * 0.5 * (1 + np.cos(np.pi * s / tot))
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = x.cuda(non_blocking=True).float(), y.cuda(non_blocking=True)
            B = x.shape[0]
            x = x * torch.empty(B, 1, 1, 1, device="cuda").uniform_(0.9, 1.1)
            x = x + torch.randn_like(x) * torch.empty(B, 1, 1, 1, device="cuda").uniform_(0, 0.1)
            with torch.autocast("cuda", dtype=torch.float16):
                z = logits_of(net, x, a.model)
            loss = F.binary_cross_entropy_with_logits(z.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item()
            nrun += 1
            if a.probe and k == 4:
                torch.cuda.synchronize()
                tp = time.time()
            if a.probe and k == a.probe + 4:
                torch.cuda.synchronize()
                dt = (time.time() - tp) / a.probe
                res = {"sec_per_step": dt, "epoch_min": dt * steps_per_epoch / 60, "steps_per_epoch": steps_per_epoch,
                       "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
                print(json.dumps(res), flush=True)
                (EXP / f"timing_probe_{tag}.json").write_text(json.dumps(res, indent=1))
                return
            if (k + 1) % 150 == 0:
                print(f"ep {ep} step {k + 1}/{steps_per_epoch} loss {run / nrun:.4f} lr {lr:.2e} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
                run, nrun = 0.0, 0
        ev = evaluate(net, sel, a.model)
        ev.update(epoch=ep, minutes=(time.time() - t0) / 60)
        state["history"].append(ev)
        print("selection (cal_p50 crops)", ev, flush=True)
        if state["best"] is None or ev["nll"] < state["best"]["nll"]:
            state["best"] = ev
            torch.save({"model": net.state_dict(), "state": state}, out / "best.pt")
        state["epoch"] += 1
        save(last)
    (EXP / f"train_history_{tag}.json").write_text(json.dumps({"history": state["history"], "best": state["best"],
                                                               "gmic_load": state["gmic_load"]}, indent=1))
    print("done; best", state["best"], flush=True)


if __name__ == "__main__":
    main()
