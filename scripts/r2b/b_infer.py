# purpose:     round-2 arm B inference (no fitting): centre-FCN cell logits of
#              (msynth) B3a seeds 0-2 with their own base BN on M-SYNTH a2_cal + test + a2_train_val;
#              (stress) on M-SYNTH test_p10 only, the site deployment states applied to M-SYNTH (B* with the P-CBIS and
#              P-CMMD BN statistics, B1c-site CBIS, B1c-MS): reported as stress rows, never gated;
#              (tcbis, tcmmd) the real test sets on the frozen Phase-0 frame: A2 (reproduction of r2C), B1c-MS, B1c-site,
#              B1c-tent (site = the test set's own site: P-CBIS for T-CBIS, P-CMMD for T-CMMD), B3a s0-s2 (base BN), B*
#              (B3a s0 + site BN)
# expectation: the real breast masks equal the Phase-0 masks on every image and A2 reproduces the r2C A2_s100 logits
#              (max abs difference < 1e-2), else the script stops; site states are fit only on the pools (b_pool.py)
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2B/preds/{msynth_r2b,stress_r2b}.npz, <set>_real_r2b.npz and
infer_checks.json (+ sidecar).
Run:  uv run python scripts/r2b/b_infer.py --stages msynth | stress | tcbis tcmmd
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
import bshared as B  # noqa: E402
from bshared import acore, rc  # noqa: E402
import c_infer as CI  # noqa: E402  (Phase-C real frame + Phase-0 loaders, read only)

PB = "scripts/r2b/b_infer.py"
EXP = B.EXP


def states():
    return torch.load(EXP / "checkpoints" / "pool_states.pt", map_location="cpu", weights_only=False)


class MS(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        raw, bm, _ = acore.load_row(self.df.iloc[i])
        x, bg = acore.standardise(raw, bm)
        return i, x, bg


def run_ms(nets, df, out):
    arr = {}
    t0 = time.time()
    for k, (i, x, bg) in enumerate(DataLoader(MS(df), batch_size=None, num_workers=16, collate_fn=lambda x: x, prefetch_factor=4)):
        for tag, net in nets.items():
            z = B.infer(net, x, bg)
            if tag not in arr:
                arr[tag] = np.zeros((len(df),) + z.shape, np.float32)
            arr[tag][i] = z
        if (k + 1) % 500 == 0:
            print(f"  msynth {k + 1}/{len(df)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(EXP / "preds" / out, image=df.image.to_numpy().astype(str), **arr)
    return {"n_images": len(df), "nets": list(nets)}


def real_nets(site):
    st = states()
    return {"B1cMS": B.load_net(B.A2_CKPT, [st["A2_ms"]]),
            "B1cSite": B.load_net(B.A2_CKPT, [st[f"A2_{site}"]]),
            "B1cTent": B.load_net(B.A2_CKPT, [st[f"A2_{site}"], st[f"A2_tent_{site}"]]),
            "B3a": B.load_net(B.b3a_ckpt(0)), "B3a1": B.load_net(B.b3a_ckpt(1)), "B3a2": B.load_net(B.b3a_ckpt(2)),
            "Bstar": B.load_net(B.b3a_ckpt(0), [st[f"B3a_{site}"]])}


def run_real(name):
    site = "cbis" if name == "tcbis" else "cmmd"
    nets = real_nets(site)
    a2 = B.load_net(B.A2_CKPT)
    man, jobs = CI.real_jobs(name)
    p0 = CI.load_p0(name)
    rc2 = np.load(B.EXP_C / "preds" / f"{name}_real.npz", allow_pickle=True)
    a2ref = {int(i): rc2["A2_s100"][j] for j, i in enumerate(rc2["idx"])}
    rec = {k: [None] * len(man) for k in list(nets) + ["frame_shape"]}
    bad, dmax = [], 0.0
    t0 = time.time()
    with Pool(12) as pool:
        for c in range(0, len(jobs), 24):
            for i, cr, bm in pool.imap_unordered(CI.prep_real, jobs[c:c + 24]):
                if not np.array_equal(rc.unpack(p0[i]["bm"]), bm):
                    bad.append(man.image[i])
                x, bg = acore.standardise(cr, bm)
                for tag, net in nets.items():
                    rec[tag][i] = B.infer(net, x, bg)
                dmax = max(dmax, float(np.abs(B.infer(a2, x, bg) - a2ref[i]).max()))
                rec["frame_shape"][i] = list(bm.shape)
            print(f"  {name} {min(c + 24, len(jobs))}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    obj = {}
    for k, v in rec.items():
        a = np.empty(len(v), dtype=object)
        for j, x in enumerate(v):
            a[j] = x
        obj[k] = a
    np.savez_compressed(EXP / "preds" / f"{name}_real_r2b.npz", image=man.image.to_numpy().astype(str), idx=np.arange(len(man)), **obj)
    chk = {"n": len(man), "site_states": site, "breast_mask_mismatch_vs_phase0": len(bad), "A2_s100_max_abs_diff_vs_r2C": dmax}
    print(name, chk, flush=True)
    assert not bad and dmax < 1e-2, chk
    return chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", required=True)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    (EXP / "preds").mkdir(parents=True, exist_ok=True)
    chkf = EXP / "infer_checks.json"
    checks = json.loads(chkf.read_text()) if chkf.exists() else {}
    for s in a.stages:
        if s == "msynth":
            checks["checkpoints_best"] = {f"b3a_s{k}": torch.load(B.b3a_ckpt(k), map_location="cpu", weights_only=False)["state"]["best"]
                                          for k in range(3)}
            df = pd.concat([pd.read_csv(B.MAN / "msynth" / m) for m in ("a2_cal.csv", "test.csv", "a2_train_val.csv")],
                           ignore_index=True).drop_duplicates("image").reset_index(drop=True)
            checks[s] = run_ms({f"B3a{'' if k == 0 else k}": B.load_net(B.b3a_ckpt(k)) for k in range(3)}, df, "msynth_r2b.npz")
        elif s == "stress":
            st = states()
            nets = {"Bstar_cbis": B.load_net(B.b3a_ckpt(0), [st["B3a_cbis"]]), "Bstar_cmmd": B.load_net(B.b3a_ckpt(0), [st["B3a_cmmd"]]),
                    "B1cSite_cbis": B.load_net(B.A2_CKPT, [st["A2_cbis"]]), "B1cMS": B.load_net(B.A2_CKPT, [st["A2_ms"]])}
            checks[s] = run_ms(nets, pd.read_csv(B.MAN / "msynth" / "test_p10.csv"), "stress_r2b.npz")
        else:
            checks[s] = run_real(s)
        B.jdump(chkf, checks)
    B.sidecar(chkf, "arm B inference record: chosen B3a checkpoints, M-SYNTH sets, stress sets, real breast-mask and A2 reproduction checks",
              "0 mask mismatches and A2 logits within 1e-2 of r2C, else the script stopped", PB)


if __name__ == "__main__":
    main()
