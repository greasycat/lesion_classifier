# purpose:     round-2 arm B training of B3a (design [training]): A2 (r2C best.pt) fine-tuned on a 50:50 mix of M-SYNTH
#              crops (A1/A2 centre-pixel sampler, scripts/patch_msynth/train.py Items unchanged, a2_train) and hybrid crops
#              from the pre-rendered bank (half P-CBIS, half P-CMMD backgrounds), 1:1 class-conditionally uniform in both
#              halves (pi_s = 0.5, so the analytic prior shift stays valid); AdamW, all layers, lr 1e-5 cosine, AMP fp16,
#              batch 64, 67,200 crops/epoch, 8 epochs, A1 augmentation (flips, +/-10% contrast, noise sd U(0, 0.1));
#              checkpoint = lowest mean of the NLL on A2's 4,096 train_val crops and on the 2,000 hybrid-val crops
# expectation: both selection NLLs fall well below log 2 = 0.693 (A2 starts at 0.0877 on train_val); a hybrid-val NLL that
#              stays near A2's starting value means the hybrid task was not learned. Pre-registered (design B): B3a passes
#              the in-silico guard vs A2 (W NLL <= 1.10x, PxAP >= A2 - 0.02 on test_p10); seeds 1-2 measure variance only
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2B/checkpoints/b3a_s<seed>/{best,last}.pt and
train_history_b3a_s<seed>.json. Resumes from last.pt.
Run:  uv run python scripts/r2b/b_train.py --seed 0 [--probe 30]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bshared as B  # noqa: E402
from bshared import acore  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("train_patch", B.PROJECT / "scripts" / "patch_msynth" / "train.py")
_T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_T)                               # scripts/patch_msynth/train.py, unchanged
PER, Items, collate, logits_of, make_plan = _T.PER, _T.Items, _T.collate, _T.logits_of, _T.make_plan

MODE = "centre"
IDX = B.EXP_C / "index_masks_a2.csv"
HALF = 32                       # hybrid crops per step: 8 pos + 8 neg per site
LR = 1e-5


class Hybrid(Dataset):
    """step k -> 32 bank crops (8 pos CBIS, 8 neg CBIS, 8 pos CMMD, 8 neg CMMD), uniform with replacement, random flips."""

    def __init__(self, index, n_steps, seed):
        self.groups = [index.row[(index.site == s) & (index.label == l)].to_numpy() for s in ("cbis", "cmmd") for l in (1, 0)]
        self.labels = [1, 0, 1, 0]
        self.n, self.seed, self.mm = n_steps, seed, None

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        if self.mm is None:
            self.mm = np.load(B.ART / "train.f16.npy", mmap_mode="r")
        rng = np.random.default_rng([*self.seed, k])
        xs, ys = [], []
        for g, lab in zip(self.groups, self.labels):
            for r in g[rng.integers(0, len(g), HALF // 4)]:
                xs.append(B.from_store(np.asarray(self.mm[r], np.float32), bool(rng.integers(2)), bool(rng.integers(2))))
                ys.append(lab)
        return torch.from_numpy(np.stack(xs))[:, None].half(), torch.tensor(ys, dtype=torch.float32)


def hval_set():
    idx = pd.read_csv(B.ART / "val_index.csv")
    mm = np.load(B.ART / "val.f16.npy", mmap_mode="r")
    x = np.stack([B.from_store(np.asarray(mm[r], np.float32), False, False) for r in idx.row])
    return torch.from_numpy(x)[:, None].half(), torch.tensor(idx.label.to_numpy(), dtype=torch.float32)


@torch.no_grad()
def nll(net, sel):
    net.eval()
    zs = []
    for k in range(0, len(sel[0]), 256):
        with torch.autocast("cuda", dtype=torch.float16):
            zs.append(logits_of(net, sel[0][k:k + 256].cuda().float(), MODE).float())
    z = torch.cat(zs).cpu()
    y = sel[1]
    net.train()
    return {"nll": float(F.binary_cross_entropy_with_logits(z, y)), "acc": float(((z > 0).float() == y).float().mean()),
            "mean_logit_pos": float(z[y == 1].mean()), "mean_logit_neg": float(z[y == 0].mean())}


def worker_init(_):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--crops-per-epoch", type=int, default=67200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe", type=int, default=0)
    a = ap.parse_args()
    tag = f"b3a_s{a.seed}"
    out = B.EXP / "checkpoints" / tag
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(a.seed)
    plan_base = 5000 + 1000 * a.seed

    idx = pd.read_csv(IDX)
    tr = pd.read_csv(B.MAN / "msynth" / "a2_train.csv").merge(idx.drop(columns=["phantom_id", "lesion_present"]), on="image")
    sel_df = pd.read_csv(B.MAN / "msynth" / "a2_train_val.csv").merge(idx.drop(columns=["phantom_id", "lesion_present"]), on="image")
    assert not set(tr.phantom_id) & set(sel_df.phantom_id)
    bank = pd.read_csv(B.ART / "train_index.csv")
    assert (bank.groupby(["site", "label"]).size() == 6000).all()

    steps = a.crops_per_epoch // a.batch                   # 1,050
    n_items = steps * 2                                    # M-SYNTH items of 16 crops -> 32 crops / step
    if a.probe:
        sel = hv = (torch.zeros(1, 1, 256, 256).half(), torch.zeros(1))
    else:
        sel_ds = Items(sel_df, MODE, make_plan(sel_df, MODE, 256, seed=12345), augment=False)   # = A2's selection crops
        xs, ys = zip(*[sel_ds[k] for k in range(len(sel_ds))])
        sel = (torch.cat(xs), torch.cat(ys))
        hv = hval_set()
    print(f"{tag}: train {len(tr)} M-SYNTH images + bank {len(bank)} hybrid crops; selection train_val {len(sel[1])} + "
          f"hybrid-val {len(hv[1])} crops", flush=True)

    net, _ = acore.build(MODE, ckpt=B.A2_CKPT)
    net = net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler()
    state = {"epoch": 0, "history": [], "best": None, "args": vars(a)}
    last = out / "last.pt"
    if last.exists() and not a.probe:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"resumed after epoch {state['epoch']}", flush=True)
    elif not a.probe:
        e0 = {"msynth": nll(net, sel), "hybrid": nll(net, hv)}
        e0["criterion"] = (e0["msynth"]["nll"] + e0["hybrid"]["nll"]) / 2
        state["start_A2"] = e0
        print("start (A2)", e0, flush=True)

    def save(path):
        d = {"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "state": state,
             "torch_rng": torch.get_rng_state()}
        tmp = path.parent / (path.name + ".tmp")
        torch.save(d, tmp)
        tmp.replace(path)

    t0 = time.time()
    tot = a.epochs * steps
    while state["epoch"] < a.epochs:
        ep = state["epoch"]
        plan = make_plan(tr, MODE, n_items, seed=plan_base + ep)
        dl_m = DataLoader(Items(tr, MODE, plan, augment=True), batch_size=2, shuffle=True, num_workers=a.workers,
                          collate_fn=collate, pin_memory=True, drop_last=True, prefetch_factor=4, worker_init_fn=worker_init,
                          generator=torch.Generator().manual_seed(plan_base + ep))
        dl_h = DataLoader(Hybrid(bank, steps, [a.seed, ep, 77]), batch_size=None, shuffle=False, num_workers=4,
                          pin_memory=True, prefetch_factor=4, worker_init_fn=worker_init)
        run, nrun, tw = 0.0, 0, time.time()
        for k, ((xm, ym), (xh, yh)) in enumerate(zip(dl_m, dl_h)):
            lr = LR * 0.5 * (1 + np.cos(np.pi * (ep * steps + k) / tot))
            for g in opt.param_groups:
                g["lr"] = lr
            x = torch.cat([xm, xh]).cuda(non_blocking=True).float()
            y = torch.cat([ym, yh]).cuda(non_blocking=True)
            Bn = x.shape[0]
            x = x * torch.empty(Bn, 1, 1, 1, device="cuda").uniform_(0.9, 1.1)
            x = x + torch.randn_like(x) * torch.empty(Bn, 1, 1, 1, device="cuda").uniform_(0, 0.1)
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
                print(json.dumps({"sec_per_step": dt, "epoch_min": dt * steps / 60, "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                                  "batch": int(Bn), "pos_frac": float(y.mean())}), flush=True)
                return
            if (k + 1) % 150 == 0:
                print(f"ep {ep} step {k + 1}/{steps} loss {run / nrun:.4f} lr {lr:.2e} {(time.time() - t0) / 60:.1f} min "
                      f"({(time.time() - tw) / (k + 1):.3f} s/step)", flush=True)
                run, nrun = 0.0, 0
        ev = {"msynth": nll(net, sel), "hybrid": nll(net, hv), "epoch": ep, "minutes": (time.time() - t0) / 60}
        ev["criterion"] = (ev["msynth"]["nll"] + ev["hybrid"]["nll"]) / 2
        state["history"].append(ev)
        print("selection", ev, flush=True)
        if state["best"] is None or ev["criterion"] < state["best"]["criterion"]:
            state["best"] = ev
            torch.save({"model": net.state_dict(), "state": state}, out / "best.pt")
        state["epoch"] += 1
        save(last)
    hist = B.EXP / f"train_history_{tag}.json"
    B.jdump(hist, {"selection": "criterion = mean of NLL on A2's 4,096 train_val crops (seed 12345) and on the 2,000 hybrid-val "
                                "crops (hval patients x train_val lesions); declared in advance",
                   "init": "r2C checkpoints/a2/best.pt", "lr": LR, "epochs": a.epochs, "seed": a.seed, "plan_base": plan_base,
                   "start_A2": state.get("start_A2"), "history": state["history"], "best": state["best"]})
    B.sidecar(hist, f"B3a seed {a.seed}: per-epoch selection NLLs (M-SYNTH train_val, hybrid-val) and the chosen epoch",
              "both NLLs far below 0.693; chosen by the declared mean criterion", "scripts/r2b/b_train.py")
    print("done; best", state["best"], flush=True)


if __name__ == "__main__":
    main()
