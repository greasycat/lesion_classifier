# purpose:     round-2 extras training. Phase 2 freeze ladder on the A2 recipe (scripts/r2c/c_train.py: GMIC NYU local-net
#              ResNet-18 init, centre-pixel target, the same per-epoch sampler plans (seed 1000 + epoch), head-only epoch 0 at
#              1e-4 then 3e-5 cosine, AdamW wd 0.01, batch 64, 67,200 crops/epoch, 15 epochs, fp16 AMP, the same contrast/noise
#              jitter, checkpoint = lowest NLL on A2's 4,096 train_val crops) where ONLY the trainable set differs:
#                F1 = conv1+bn1+layer1 frozen (weights AND BN running statistics stay at the NYU values),
#                F2 = conv1..layer2 frozen likewise, F3 = nothing frozen, layer-wise LR decay 0.3 per stage
#                (head 1, layer4 0.3, layer3 0.09, layer2 0.027, layer1 0.0081, stem 0.00243).
#              Phase 3b-2 (user-approved real-mask training): RM = the declared base (selection.json: F* if it beat A2 on
#              the hval slice and passed the guard, else A2) fine-tuned on a 50:50 mix of M-SYNTH crops (the same sampler)
#              and real CBIS Mass-Train crops labelled by the Mass-Train masks (P-CBIS bg patients only), both 1:1
#              class-conditionally uniform; head + layer4 trainable (conv1..layer3 and their BN statistics frozen), AdamW
#              lr 1e-5 cosine, 4 epochs x 1,050 steps; checkpoint = lowest mean of the NLL on A2's train_val crops and on
#              4,096 fixed real crops from P-CBIS hval patients
# expectation: every F net's train_val selection NLL falls far below log 2 = 0.693 (A2 0.0877); frozen stages are bit-identical
#              to the NYU weights / BN statistics after training (else F1/F2 are not the declared ladder and the run stops).
#              RM: the real-hval NLL falls clearly below its start while the train_val NLL stays within about 10% of the
#              base's; a real-hval NLL that does not move means the real labels were not learned
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2X/checkpoints/<tag>/{best,last}.pt and train_history_<tag>.json.
Resumes from last.pt. Run:
  uv run python scripts/r2x/x_train.py --variant F1 [--probe 30]
  uv run python scripts/r2x/x_train.py --variant RM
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
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xshared as X  # noqa: E402
from xshared import acore  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("train_patch", X.PROJECT / "scripts" / "patch_msynth" / "train.py")
_T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_T)                               # scripts/patch_msynth/train.py, unchanged
Items, collate, evaluate, logits_of, make_plan = _T.Items, _T.collate, _T.evaluate, _T.logits_of, _T.make_plan

MODE = "centre"
PB = "scripts/r2x/x_train.py"
RM_LR, RM_EPOCHS = 1e-5, 4


def worker_init(_):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def jitter(x):
    B_ = x.shape[0]
    x = x * torch.empty(B_, 1, 1, 1, device="cuda").uniform_(0.9, 1.1)
    return x + torch.randn_like(x) * torch.empty(B_, 1, 1, 1, device="cuda").uniform_(0, 0.1)


def fixed_set(ds):
    xs, ys = zip(*[ds[k] for k in range(len(ds))])
    return torch.cat(xs), torch.cat(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["F1", "F2", "F3", "RM"], required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--crops-per-epoch", type=int, default=67200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe", type=int, default=0, help="time this many steps and exit")
    a = ap.parse_args()
    v = a.variant
    rm = v == "RM"
    epochs = a.epochs or (RM_EPOCHS if rm else 15)
    tag = v.lower()
    out = X.EXP / "checkpoints" / tag
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(0)

    idx = pd.read_csv(X.EXP_C / "index_masks_a2.csv")
    tr = pd.read_csv(X.MAN / "msynth" / "a2_train.csv").merge(idx.drop(columns=["phantom_id", "lesion_present"]), on="image")
    sel_df = pd.read_csv(X.MAN / "msynth" / "a2_train_val.csv").merge(idx.drop(columns=["phantom_id", "lesion_present"]), on="image")
    assert not set(tr.phantom_id) & set(sel_df.phantom_id)
    steps = a.crops_per_epoch // a.batch                                     # 1,050
    per_item = 2 * X.PER

    # ---- net, trainable set, optimiser groups
    if rm:
        selj = json.loads((X.EXP / "selection.json").read_text())
        base = selj.get("rm_base") or (os.environ["R2X_SMOKE_RMBASE"] if a.probe else selj["rm_base"])   # env: probe only
        net, _ = acore.build(MODE, ckpt=X.ckpt(base))
        frozen = ["conv1", "bn1", "layer1", "layer2", "layer3"]
        ref_state = {k: t.clone() for k, t in net.state_dict().items()}
        ref_name = f"{base} checkpoint"
    else:
        net, info = acore.build(MODE)                                         # GMIC NYU init, as A2
        frozen = X.FROZEN[v]
        ref_state = {k: t.clone() for k, t in net.state_dict().items()}
        ref_name = "GMIC NYU init"
    net = net.cuda()
    X.freeze(net, frozen)
    net.train()
    if v == "F3":
        groups = X.llrd_groups(net)
    else:
        tp = [p for p in net.parameters() if p.requires_grad]
        groups = [{"params": tp, "lr_mult": 1.0, "stage": "all trainable"}]
    opt = torch.optim.AdamW([{"params": g["params"], "lr_mult": g["lr_mult"], "stage": g["stage"]} for g in groups],
                            lr=1e-4, weight_decay=0.01)
    n_tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in net.parameters())
    print(f"{tag}: frozen {frozen}; trainable {n_tr:,} / {n_all:,} params; groups "
          f"{[(g['stage'], g['lr_mult']) for g in groups]}", flush=True)

    # ---- selection sets
    if a.probe:
        sel = hv = (torch.zeros(1, 1, 256, 256).half(), torch.zeros(1))
    else:
        sel = fixed_set(Items(sel_df, MODE, make_plan(sel_df, MODE, 256, seed=12345), augment=False))   # A2's crops
        hv = None
        if rm:
            hval = X.real_index("hval")
            hv = fixed_set(X.RealItems(hval, X.real_plan(hval, 256, seed=12345), augment=False))
    if rm:
        rtab = X.real_index("bg")
        print(f"RM: base {base}; real train {len(rtab)} P-CBIS bg images / {rtab.patient_id.nunique()} patients; "
              f"real hval selection crops {len(hv[1]) if hv is not None else 0}", flush=True)

    scaler = torch.amp.GradScaler()
    state = {"epoch": 0, "history": [], "best": None, "args": vars(a), "frozen": frozen,
             "groups": [(g["stage"], g["lr_mult"]) for g in groups], "n_trainable": n_tr}
    last = out / "last.pt"
    if last.exists() and not a.probe:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"resumed after epoch {state['epoch']}", flush=True)
    elif rm and not a.probe:
        e0 = {"msynth": evaluate(net, sel, MODE), "real": evaluate(net, hv, MODE)}
        net.train()
        e0["criterion"] = (e0["msynth"]["nll"] + e0["real"]["nll"]) / 2
        state["start"] = e0
        print("start", e0, flush=True)

    def save(path):
        d = {"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "state": state,
             "torch_rng": torch.get_rng_state()}
        tmp = path.parent / (path.name + ".tmp")
        torch.save(d, tmp)
        tmp.replace(path)

    t0 = time.time()
    while state["epoch"] < epochs:
        ep = state["epoch"]
        if rm:
            plan = make_plan(tr, MODE, steps * 2, seed=7000 + ep)
            dl_m = DataLoader(Items(tr, MODE, plan, augment=True), batch_size=2, shuffle=True, num_workers=a.workers // 2,
                              collate_fn=collate, pin_memory=True, drop_last=True, prefetch_factor=4, worker_init_fn=worker_init,
                              generator=torch.Generator().manual_seed(7000 + ep))
            rplan = X.real_plan(rtab, steps * 2, seed=8000 + ep)
            dl_r = DataLoader(X.RealItems(rtab, rplan, augment=True), batch_size=2, shuffle=True, num_workers=a.workers // 2,
                              collate_fn=collate, pin_memory=True, drop_last=True, prefetch_factor=4, worker_init_fn=worker_init,
                              generator=torch.Generator().manual_seed(8000 + ep))
            it = zip(dl_m, dl_r)
            head_only = False
        else:
            head_only = ep == 0 and not a.probe
            fz = {id(p) for n in frozen for p in getattr(net.trunk, n).parameters()}
            for p in net.trunk.parameters():
                p.requires_grad_((not head_only) and id(p) not in fz)
            n_items = a.crops_per_epoch // per_item
            plan = make_plan(tr, MODE, n_items, seed=1000 + ep)                 # A2's plans
            dl = DataLoader(Items(tr, MODE, plan, augment=True), batch_size=a.batch // per_item, shuffle=True,
                            num_workers=a.workers, collate_fn=collate, pin_memory=True, drop_last=True, prefetch_factor=4,
                            persistent_workers=False, worker_init_fn=worker_init)
            it = ((b, None) for b in dl)
        run, nrun, tw = 0.0, 0, time.time()
        for k, (bm_, br_) in enumerate(it):
            if rm:
                lr = RM_LR * 0.5 * (1 + np.cos(np.pi * (ep * steps + k) / (epochs * steps)))
                x = torch.cat([bm_[0], br_[0]])
                y = torch.cat([bm_[1], br_[1]])
            else:
                if head_only:
                    lr = 1e-4
                else:
                    tot = (epochs - 1) * steps
                    s = (ep - 1) * steps + k
                    lr = 3e-5 * 0.5 * (1 + np.cos(np.pi * s / tot))
                x, y = bm_
            for g in opt.param_groups:
                g["lr"] = lr if head_only else lr * g["lr_mult"]
            x, y = x.cuda(non_blocking=True).float(), y.cuda(non_blocking=True)
            x = jitter(x)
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
                tp_ = time.time()
            if a.probe and k == a.probe + 4:
                torch.cuda.synchronize()
                dt = (time.time() - tp_) / a.probe
                print(json.dumps({"sec_per_step": dt, "epoch_min": dt * steps / 60, "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                                  "batch": int(x.shape[0]), "pos_frac": float(y.mean())}), flush=True)
                return
            if (k + 1) % 150 == 0:
                print(f"ep {ep} step {k + 1}/{steps} loss {run / nrun:.4f} lr {lr:.2e} {(time.time() - t0) / 60:.1f} min "
                      f"({(time.time() - tw) / (k + 1):.3f} s/step)", flush=True)
                run, nrun = 0.0, 0
        if rm:
            ev = {"msynth": evaluate(net, sel, MODE), "real": evaluate(net, hv, MODE)}
            ev["criterion"] = (ev["msynth"]["nll"] + ev["real"]["nll"]) / 2
        else:
            ev = evaluate(net, sel, MODE)
            ev["criterion"] = ev["nll"]
        net.train()
        ev.update(epoch=ep, minutes=(time.time() - t0) / 60)
        state["history"].append(ev)
        print("selection", ev, flush=True)
        if state["best"] is None or ev["criterion"] < state["best"]["criterion"]:
            state["best"] = ev
            torch.save({"model": net.state_dict(), "state": state}, out / "best.pt")
        state["epoch"] += 1
        save(last)
    # ---- frozen-stage check on the chosen checkpoint
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(best["model"])
    fc = X.frozen_check(net, frozen, ref_state) if frozen else {"modules": [], "n_tensors": 0, "max_abs_diff": 0.0}
    fc["reference"] = ref_name
    hist = X.EXP / f"train_history_{tag}.json"
    X.jdump(hist, {"variant": v, "selection": ("mean of NLL on A2's 4,096 train_val crops (seed 12345) and on 4,096 fixed real crops "
                                               "from P-CBIS hval patients (seed 12345)") if rm else
                   "NLL on A2's 4,096 fixed balanced train_val crops (seed 12345)",
                   "init": ref_name, "frozen": frozen, "groups": state["groups"], "n_trainable": n_tr, "n_params": n_all,
                   "epochs": epochs, "start": state.get("start"), "history": state["history"], "best": state["best"],
                   "frozen_check": fc})
    X.sidecar(hist, f"{v}: per-epoch selection NLL and chosen epoch; frozen-stage check vs {ref_name}",
              "selection NLL far below 0.693; frozen stages unchanged (max abs diff 0)", PB)
    print("frozen check", fc, flush=True)
    print("done; best", state["best"], flush=True)
    if fc["max_abs_diff"] != 0.0:
        raise SystemExit(f"frozen stages changed: {fc}")


if __name__ == "__main__":
    main()
