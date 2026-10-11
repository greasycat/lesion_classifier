# purpose:     round-2 extras inference: centre-FCN cell logits (best.pt) of the r2X nets (F1, F2, F3, RM) on (1) M-SYNTH
#              a2_cal + test + a2_train_val, (2) the real test sets T-CBIS / T-CMMD on the frozen Phase-0 frame, and
#              (3) the labeled P-CBIS slices hval + cal4c from the arm-B frame cache (A2 included there, since A2 has no saved
#              pool logits); one npz per net and set, so a later net (RM) is added without re-running earlier ones
# expectation: the real breast masks equal the Phase-0 masks on every image and A2 re-inferred on the first 20 real images
#              reproduces the r2C A2_s100 logits (max abs difference < 1e-2), else the script stops. Nothing is fitted here
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2X/preds/{msynth,tcbis_real,tcmmd_real,pool}_<tag>.npz and
infer_checks.json. Run:  uv run python scripts/r2x/x_infer.py --nets F1 F2 F3 --stages msynth tcbis tcmmd pool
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xshared as X  # noqa: E402
from xshared import acore  # noqa: E402
import c_infer as CI  # noqa: E402  (Phase-C real frame + Phase-0 loaders, read only)
import r2core as rc  # noqa: E402

PB = "scripts/r2x/x_infer.py"
EXP = X.EXP


class MS(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        raw, bm, _ = acore.load_row(self.df.iloc[i])
        x, bg = acore.standardise(raw, bm)
        return i, x, bg


class PoolDS(Dataset):
    def __init__(self, pids):
        self.pids = list(pids)

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, k):
        x, bg, _, _ = X.real_frame(self.pids[k])
        return k, x, bg


def objarr(v):
    a = np.empty(len(v), dtype=object)
    for j, x in enumerate(v):
        a[j] = x
    return a


def run_msynth(nets):
    df = pd.concat([pd.read_csv(X.MAN / "msynth" / m) for m in ("a2_cal.csv", "test.csv", "a2_train_val.csv")], ignore_index=True)
    df = df.drop_duplicates("image").reset_index(drop=True)
    arr = {}
    t0 = time.time()
    for k, (i, x, bg) in enumerate(DataLoader(MS(df), batch_size=None, num_workers=16, collate_fn=lambda x: x, prefetch_factor=4)):
        for tag, net in nets.items():
            z = X.infer(net, x, bg)
            if tag not in arr:
                arr[tag] = np.zeros((len(df),) + z.shape, np.float32)
            arr[tag][i] = z
        if (k + 1) % 500 == 0:
            print(f"  msynth {k + 1}/{len(df)} {time.time() - t0:.0f}s", flush=True)
    for tag in nets:
        np.savez_compressed(EXP / "preds" / f"msynth_{tag.lower()}.npz", image=df.image.to_numpy().astype(str), z=arr[tag])
    return {"n_images": len(df), "manifests": ["a2_cal.csv", "test.csv", "a2_train_val.csv"], "nets": list(nets)}


def run_real(nets, a2, name):
    man, jobs = CI.real_jobs(name)
    p0 = CI.load_p0(name)
    rc2 = np.load(X.EXP_C / "preds" / f"{name}_real.npz", allow_pickle=True)
    a2ref = {int(i): rc2["A2_s100"][j] for j, i in enumerate(rc2["idx"])}
    rec = {k: [None] * len(man) for k in list(nets) + ["frame_shape"]}
    bad, dmax, nchk = [], 0.0, 0
    t0 = time.time()
    with Pool(12) as pool:
        for c in range(0, len(jobs), 24):
            for i, cr, bm in pool.imap_unordered(CI.prep_real, jobs[c:c + 24]):
                if not np.array_equal(rc.unpack(p0[i]["bm"]), bm):
                    bad.append(man.image[i])
                x, bg = acore.standardise(cr, bm)
                for tag, net in nets.items():
                    rec[tag][i] = X.infer(net, x, bg)
                if i < 20:
                    dmax = max(dmax, float(np.abs(X.infer(a2, x, bg) - a2ref[i]).max()))
                    nchk += 1
                rec["frame_shape"][i] = list(bm.shape)
            print(f"  {name} {min(c + 24, len(jobs))}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    for tag in nets:
        np.savez_compressed(EXP / "preds" / f"{name}_real_{tag.lower()}.npz", image=man.image.to_numpy().astype(str), idx=np.arange(len(man)),
                            z=objarr(rec[tag]), frame_shape=objarr(rec["frame_shape"]))
    chk = {"n": len(man), "breast_mask_mismatch_vs_phase0": len(bad), "A2_s100_max_abs_diff_vs_r2C": dmax, "A2_images_checked": nchk}
    print(name, chk, flush=True)
    assert not bad and dmax < 1e-2, chk
    return chk


def run_pool(nets):
    tab = pd.concat([X.real_index("hval"), X.real_index("cal4c")], ignore_index=True)
    rec = {tag: [None] * len(tab) for tag in nets}
    t0 = time.time()
    for k, x, bg in DataLoader(PoolDS(tab.pid.tolist()), batch_size=None, num_workers=12, collate_fn=lambda x: x, prefetch_factor=4):
        for tag, net in nets.items():
            rec[tag][k] = X.infer(net, x, bg)
    for tag in nets:
        np.savez_compressed(EXP / "preds" / f"pool_{tag.lower()}.npz", pid=tab.pid.to_numpy(), role=tab.role.to_numpy().astype(str), z=objarr(rec[tag]))
    return {"n_images": len(tab), "roles": tab.role.value_counts().to_dict(), "nets": list(nets), "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", required=True)
    ap.add_argument("--stages", nargs="+", default=["msynth", "tcbis", "tcmmd", "pool"])
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    (EXP / "preds").mkdir(parents=True, exist_ok=True)
    nets = {tag: X.load_net(tag) for tag in a.nets}
    a2 = X.load_net("A2")
    chkf = EXP / "infer_checks.json"
    checks = json.loads(chkf.read_text()) if chkf.exists() else {}
    checks.setdefault("checkpoints_best", {})
    for tag in a.nets:
        if tag != "A2":
            checks["checkpoints_best"][tag] = torch.load(X.ckpt(tag), map_location="cpu", weights_only=False)["state"]["best"]
    for s in a.stages:
        key = f"{s}:{'+'.join(a.nets)}"
        if s == "msynth":
            checks[key] = run_msynth({t: n for t, n in nets.items() if t != "A2"})
        elif s == "pool":
            checks[key] = run_pool(nets)
        else:
            checks[key] = run_real({t: n for t, n in nets.items() if t != "A2"}, a2, s)
        X.jdump(chkf, checks)
    X.sidecar(chkf, "r2X inference record: chosen checkpoints, M-SYNTH sets, real breast-mask and A2 reproduction checks, P-CBIS "
              "hval/cal4c passes", "0 mask mismatches and A2 logits within 1e-2 of r2C, else the script stopped", PB)


if __name__ == "__main__":
    main()
