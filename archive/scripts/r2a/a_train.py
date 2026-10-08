# purpose:     round-2 arm A training: the A2 recipe (scripts/r2c/c_train.py: GMIC local-net init, centre-pixel target,
#              1:1 class-conditionally uniform sampler with the same per-epoch plans, head-only epoch 0 then 3e-5 cosine,
#              AdamW, batch 64, 67,200 crops/epoch, 15 epochs, fp16 AMP, the same GPU contrast/noise jitter, train_val
#              selection on the same 4,096 unperturbed crops) where ONLY the crop augmentation differs:
#              --aug reg  = DR-reg (SyntheX regular DR, p 0.8), --aug phys = DR-phys (Phi_theta, p 0.8), identity branch =
#              A2's crop. --seed 0 uses A2's sampler plans (seed 1000 + epoch); --seed 1 changes plans, torch and theta
#              streams (variance only). A perturbed train_val curve (DR-phys always on, fixed draws) is logged as a
#              diagnostic, never used for selection
# expectation: the unperturbed train_val selection NLL falls far below log 2 = 0.693 (A2 reached 0.088); a DR net whose
#              best selection NLL stays above about 0.2 has lost the in-silico task and will fail the guard. Pre-registered
#              (design A.toml): DR-phys loses at most 10% M-SYNTH W NLL vs A2 (guard), and its perturbed train_val NLL is
#              lower than A2-type training would give (diagnostic only)
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2A/checkpoints/<tag>/{best,last}.pt and train_history_<tag>.json.
Resumes from last.pt. Run:
  uv run python scripts/r2a/a_train.py --aug phys --seed 0 --tag drphys_s0 [--probe 30]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts" / "patch_msynth"))
sys.path.insert(0, str(PROJECT / "scripts" / "r2a"))
import acore  # noqa: E402
import aphys  # noqa: E402
from train import PER, Items, collate, evaluate, logits_of, make_plan  # noqa: E402

MAN = PROJECT / "manifests" / "msynth"
EXP = PROJECT / "experiments" / "mammography-lesion-classification-r2A"
IDX = PROJECT / "experiments" / "mammography-lesion-classification-r2C" / "index_masks_a2.csv"
MODE = "centre"


class DRItems(Items):
    """Items with DR crops. The crop centres and flips consume the item rng exactly as Items does, so seed-0 nets see
    A2's centres; theta and noise come from a separate stream."""

    def __init__(self, df, plan, aug, p, seed_off=0):
        super().__init__(df, MODE, plan, augment=True)
        self.aug, self.p, self.seed_off = aug, p, seed_off

    def _crops(self, row, cls, rng, rng2):
        raw, bm, lm = acore.load_row(row)
        st = aphys.image_stats(raw, bm)
        ci = aphys.crop_inputs(raw, bm, lm)
        std = None   # A2's standardised image, computed only if the identity branch is drawn
        cand = lm if cls == 1 else (bm & ~lm)
        flat = np.flatnonzero(cand)
        pick = flat[rng.integers(0, len(flat), PER)]
        rs, cs = np.unravel_index(pick, cand.shape)
        out, lab = [], []
        for r, c in zip(rs, cs):
            vf, hf = bool(rng.integers(2)), bool(rng.integers(2))
            if rng2.random() >= self.p:
                if std is None:
                    std = acore.standardise(raw, bm)
                out.append(acore.centre_crop(*std, int(r), int(c), vf, hf))
                lab.append(float(cls))
                continue
            if self.aug == "phys":
                th = aphys.sample_theta(rng2)
                cr, y = aphys.phys_crop(ci, st, int(r), int(c), vf, hf, th, rng2)
            else:
                cr, y = aphys.reg_crop(ci, st, int(r), int(c), vf, hf, aphys.reg_theta(rng2), rng2)
            out.append(cr)
            lab.append(y)
        return np.stack(out).astype(np.float32), np.array(lab, np.float32)

    def __getitem__(self, k):
        ip, ineg, seed = self.plan[k]
        rng = np.random.default_rng(seed)
        rng2 = np.random.default_rng([seed, 7 + self.seed_off])
        a, ya = self._crops(self.df.iloc[ip], 1, rng, rng2)
        b, yb = self._crops(self.df.iloc[ineg], 0, rng, rng2)
        x = torch.from_numpy(np.concatenate([a, b]))[:, None].half()
        return x, torch.from_numpy(np.concatenate([ya, yb]))


def worker_init(_):
    """One thread per data-loader worker (torch intra-op and OpenCV pools would otherwise oversubscribe the CPU)."""
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", choices=["reg", "phys"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--p", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--crops-per-epoch", type=int, default=67200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--probe", type=int, default=0, help="time this many steps and exit")
    a = ap.parse_args()
    out = EXP / "checkpoints" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    plan_base = 1000 if a.seed == 0 else 1000 + 1000 * a.seed

    idx = pd.read_csv(IDX)
    tr = pd.read_csv(MAN / "a2_train.csv").merge(idx.drop(columns=["phantom_id", "lesion_present"]), on="image")
    sel_df = pd.read_csv(MAN / "a2_train_val.csv").merge(idx.drop(columns=["phantom_id", "lesion_present"]), on="image")
    assert not set(tr.phantom_id) & set(sel_df.phantom_id)
    print(f"{a.tag}: aug {a.aug} p {a.p} seed {a.seed}; train {len(tr)} images, train_val {len(sel_df)}", flush=True)

    per_item = 2 * PER
    n_items = a.crops_per_epoch // per_item
    steps_per_epoch = n_items * per_item // a.batch
    ipb = a.batch // per_item

    if a.probe:
        sel = (torch.zeros(1, 1, 256, 256).half(), torch.zeros(1))
        selp = sel
    else:
        # identical to A2's selection crops (c_train.py): seed 12345, no augmentation
        sel_ds = Items(sel_df, MODE, make_plan(sel_df, MODE, 256, seed=12345), augment=False)
        xs, ys = zip(*[sel_ds[k] for k in range(len(sel_ds))])
        sel = (torch.cat(xs), torch.cat(ys))
        # diagnostic: the same centres under DR-phys always on (fixed theta stream)
        pds = DRItems(sel_df, make_plan(sel_df, MODE, 256, seed=12345), "phys", 1.0, seed_off=99)
        xs, ys = zip(*[pds[k] for k in range(len(pds))])
        selp = (torch.cat(xs), torch.cat(ys))

    net, info = acore.build(MODE)
    net = net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler()
    state = {"epoch": 0, "history": [], "best": None, "gmic_load": info, "args": vars(a)}
    last = out / "last.pt"
    if last.exists() and not a.probe:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"resumed after epoch {state['epoch']}", flush=True)

    def save(path):
        d = {"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "state": state,
             "torch_rng": torch.get_rng_state()}
        tmp = path.parent / (path.name + ".tmp")
        torch.save(d, tmp)
        tmp.replace(path)

    t0 = time.time()
    while state["epoch"] < a.epochs:
        ep = state["epoch"]
        head_only = ep == 0 and not a.probe
        for p in net.trunk.parameters():
            p.requires_grad_(not head_only)
        plan = make_plan(tr, MODE, n_items, seed=plan_base + ep)
        dl = DataLoader(DRItems(tr, plan, a.aug, a.p, seed_off=a.seed), batch_size=ipb, shuffle=True,
                        num_workers=a.workers, collate_fn=collate, pin_memory=True, drop_last=True, prefetch_factor=4,
                        persistent_workers=False, worker_init_fn=worker_init)
        run, nrun, tw = 0.0, 0, time.time()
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
                res = {"tag": a.tag, "sec_per_step": dt, "epoch_min": dt * steps_per_epoch / 60,
                       "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "label_pos_frac_last_batch": float(y.mean())}
                print(json.dumps(res), flush=True)
                (EXP / f"timing_probe_{a.tag}.json").write_text(json.dumps(res, indent=1))
                return
            if (k + 1) % 150 == 0:
                print(f"ep {ep} step {k + 1}/{steps_per_epoch} loss {run / nrun:.4f} lr {lr:.2e} "
                      f"{(time.time() - t0) / 60:.1f} min ({(time.time() - tw) / (k + 1):.3f} s/step)", flush=True)
                run, nrun = 0.0, 0
        ev = evaluate(net, sel, MODE)
        evp = evaluate(net, selp, MODE)
        ev.update(epoch=ep, minutes=(time.time() - t0) / 60, perturbed_nll=evp["nll"], perturbed_acc=evp["acc"])
        state["history"].append(ev)
        print("selection (train_val crops)", ev, flush=True)
        if state["best"] is None or ev["nll"] < state["best"]["nll"]:
            state["best"] = ev
            torch.save({"model": net.state_dict(), "state": state}, out / "best.pt")
        state["epoch"] += 1
        save(last)
    hist = EXP / f"train_history_{a.tag}.json"
    hist.write_text(json.dumps(
        {"selection_set": "4,096 fixed balanced crops (seed 12345) from manifests/msynth/a2_train_val.csv (= A2's)",
         "diagnostic_set": "the same centres under DR-phys always on (theta stream seed_off 99); diagnostic only",
         "aug": a.aug, "p": a.p, "seed": a.seed, "history": state["history"], "best": state["best"],
         "gmic_load": state["gmic_load"]}, indent=1))
    Path(str(hist) + ".meta.toml").write_text(
        f'purpose     = "{a.tag}: per-epoch train_val selection NLL/accuracy (unperturbed, chooses the checkpoint) and the '
        f'perturbed diagnostic NLL"\n'
        'expectation = "selection NLL far below 0.693 (A2 best 0.088 at epoch 4); perturbed curve is a diagnostic only"\n'
        'created     = 2026-10-04\nproduced_by = "scripts/r2a/a_train.py"\n')
    print("done; best", state["best"], flush=True)


if __name__ == "__main__":
    main()
