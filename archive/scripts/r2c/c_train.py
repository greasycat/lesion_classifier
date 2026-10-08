# purpose:     round-2 Phase C: train A2 = the round-1 arm-A centre-pixel FCN recipe (GMIC local-net ResNet-18 init,
#              1:1 class-conditionally uniform centre sampling, head-only epoch 0 then all layers at 3e-5 cosine,
#              AdamW, batch 64, 67,200 crops/epoch, 15 epochs, fp16 AMP, same augmentation) with two carry-over
#              fixes: C1b = r9 train-phantom images added to training (manifests/msynth/a2_train.csv), and C2 =
#              checkpoint chosen by NLL on 4,096 fixed balanced crops from the 40-phantom train_val slice
#              (manifests/msynth/a2_train_val.csv), never on M-SYNTH cal (cal is used only to fit calibrators)
# expectation: the train_val selection NLL falls far below log 2 = 0.693 (A1's cal_p50 crops reached 0.121 at epoch 2);
#              a selection NLL near 0.69 means training failed. If the best epoch is again 1-3 with a rising curve
#              afterwards, the round-1 early-best pattern was not an artefact of selecting on cal
# created:     2026-10-04
"""Imports the round-1 sampler, crop and model code unchanged (scripts/patch_msynth/train.py, acore.py); only the
training rows, the selection rows and the output directory differ. Resumes from checkpoints/a2/last.pt.
Writes experiments/mammography-lesion-classification-r2C/checkpoints/a2/{best,last}.pt and train_history_a2.json.
Run:  uv run python scripts/r2c/c_train.py [--epochs 15] [--probe 30]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "patch_msynth"))
from acore import build  # noqa: E402
from train import PER, Items, collate, evaluate, logits_of, make_plan  # noqa: E402

MAN = PROJECT / "manifests" / "msynth"
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2C"
MODE = "centre"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="a2")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--crops-per-epoch", type=int, default=67200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe", type=int, default=0, help="time this many steps and exit")
    a = ap.parse_args()
    out = EXP / "checkpoints" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    idx = pd.read_csv(EXP / "index_masks_a2.csv")
    tr = pd.read_csv(MAN / "a2_train.csv").merge(idx.drop(columns=["phantom_id", "lesion_present"]), on="image")
    sel_df = pd.read_csv(MAN / "a2_train_val.csv").merge(idx.drop(columns=["phantom_id", "lesion_present"]), on="image")
    assert len(tr) == len(pd.read_csv(MAN / "a2_train.csv")) and len(sel_df) == len(pd.read_csv(MAN / "a2_train_val.csv"))
    assert not set(tr.phantom_id) & set(sel_df.phantom_id)
    print(f"{a.tag}: train {len(tr)} images ({int(tr.lesion_present.sum())} lesion; r9 {int((tr.lesion_radius_mm == 9).sum())}), "
          f"selection train_val {len(sel_df)} images / {sel_df.phantom_id.nunique()} phantoms", flush=True)

    per_item = 2 * PER
    n_items = a.crops_per_epoch // per_item
    steps_per_epoch = n_items * per_item // a.batch
    ipb = a.batch // per_item

    # fixed balanced selection crops from train_val (256 items x 16 = 4,096 crops, seed 12345 as round 1, no augmentation)
    if a.probe:
        sel = (torch.zeros(1, 1, 256, 256).half(), torch.zeros(1))
    else:
        sel_ds = Items(sel_df, MODE, make_plan(sel_df, MODE, 256, seed=12345), augment=False)
        xs, ys = zip(*[sel_ds[k] for k in range(len(sel_ds))])
        sel = (torch.cat(xs), torch.cat(ys))

    net, info = build(MODE)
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

    def save(path):
        d = {"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "state": state}
        tmp = path.parent / (path.name + ".tmp")
        torch.save(d, tmp)
        tmp.replace(path)

    t0 = time.time()
    while state["epoch"] < a.epochs:
        ep = state["epoch"]
        head_only = ep == 0 and not a.probe
        for p in net.trunk.parameters():
            p.requires_grad_(not head_only)
        plan = make_plan(tr, MODE, n_items, seed=1000 + ep)
        dl = DataLoader(Items(tr, MODE, plan, augment=True), batch_size=ipb, shuffle=True, num_workers=a.workers,
                        collate_fn=collate, pin_memory=True, drop_last=True, prefetch_factor=4, persistent_workers=False)
        run, nrun = 0.0, 0
        for k, (x, y) in enumerate(dl):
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
                z = logits_of(net, x, MODE)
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
                print(json.dumps({"sec_per_step": dt, "epoch_min": dt * steps_per_epoch / 60,
                                  "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9}), flush=True)
                return
            if (k + 1) % 150 == 0:
                print(f"ep {ep} step {k + 1}/{steps_per_epoch} loss {run / nrun:.4f} lr {lr:.2e} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
                run, nrun = 0.0, 0
        ev = evaluate(net, sel, MODE)
        ev.update(epoch=ep, minutes=(time.time() - t0) / 60)
        state["history"].append(ev)
        print("selection (train_val crops)", ev, flush=True)
        if state["best"] is None or ev["nll"] < state["best"]["nll"]:
            state["best"] = ev
            torch.save({"model": net.state_dict(), "state": state}, out / "best.pt")
        state["epoch"] += 1
        save(last)
    (EXP / f"train_history_{a.tag}.json").write_text(json.dumps(
        {"selection_set": "4,096 fixed balanced crops (seed 12345) from manifests/msynth/a2_train_val.csv",
         "history": state["history"], "best": state["best"], "gmic_load": state["gmic_load"]}, indent=1))
    Path(str(EXP / f"train_history_{a.tag}.json") + ".meta.toml").write_text(
        'purpose     = "A2 per-epoch selection NLL/accuracy on the train_val crops (C2 epoch curve) and the chosen epoch"\n'
        'expectation = "selection NLL far below 0.693; best epoch reported (round 1: epoch 2 on cal_p50 crops)"\n'
        'created     = 2026-10-04\nproduced_by = "scripts/r2c/c_train.py"\n')
    print("done; best", state["best"], flush=True)


if __name__ == "__main__":
    main()
