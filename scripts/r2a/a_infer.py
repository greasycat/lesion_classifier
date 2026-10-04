# purpose:     round-2 arm A inference: (1) centre-FCN cell logits of DR-reg s0, DR-phys s0 and DR-phys s1 (best.pt by
#              train_val NLL) on M-SYNTH a2_cal + test + a2_train_val (unperturbed); (2) the 4b calibration pass: A2 and
#              DR-phys s0 on the a2_cal full view (990 images) under the identity + the K = 8 fixed Phi_theta draws of S0,
#              accumulating the L4 (p_full) logit histogram of breast pixels against the warped lesion masks;
#              (3) the real test sets on the frozen Phase-0 frame: the three DR nets on the standard input, and A2 on the
#              H3 input (site gamma from h3.json chosen on the P-pools; per-image gamma as a sensitivity)
# expectation: the real breast masks equal the Phase-0 masks on every image and A2 on the standard input reproduces the
#              r2C A2_s100 logits (max abs difference < 1e-2), else the script stops. Nothing is fitted here; 4b only
#              accumulates M-SYNTH cal histograms
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2A/preds/msynth_r2a.npz, cal4b_hist.npz,
<set>_real_r2a.npz (tcbis, tcmmd), and infer_checks.json (+ .meta.toml).
Run:  uv run python scripts/r2a/a_infer.py [--stages msynth cal4b tcbis tcmmd]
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

PROJECT = Path(__file__).resolve().parents[2]
for d in ("r2a", "r2c", "r2"):
    sys.path.insert(0, str(PROJECT / "scripts" / d))
import aeval as E  # noqa: E402
import aphys  # noqa: E402
import c_infer as CI  # noqa: E402  (Phase-C real frame + Phase-0 loaders, read only)
import r2core as rc  # noqa: E402
from aeval import CA, acore  # noqa: E402

EXP = E.EXP
NETS = {"drreg_s0": "DRreg", "drphys_s0": "DRphys", "drphys_s1": "DRphys1"}
H3 = json.loads((EXP / "h3.json").read_text())
GRID = H3["grid"]
REF = H3["reference_msynth_train"]
C_H3 = REF["C"]
PB = "scripts/r2a/a_infer.py"
LIMIT = 0


def load_net(tag):
    ck = E.EXP_C / "checkpoints" / "a2" / "best.pt" if tag == "A2" else EXP / "checkpoints" / tag / "best.pt"
    m, _ = acore.build("centre", ckpt=ck)
    return m.cuda().eval()


def infer(net, x, bg):
    return acore.infer_image({"centre": net}, x, bg, None)["centre"]


class MS(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        raw, bm, lm = acore.load_row(self.df.iloc[i])
        x, bg = acore.standardise(raw, bm)
        return i, x, bg


def run_msynth(nets):
    df = pd.concat([pd.read_csv(E.MAN / m) for m in ("a2_cal.csv", "test.csv", "a2_train_val.csv")], ignore_index=True)
    df = df.drop_duplicates("image").reset_index(drop=True)
    if LIMIT:
        df = df.head(LIMIT)
    arr = {}
    t0 = time.time()
    for k, (i, x, bg) in enumerate(DataLoader(MS(df), batch_size=None, num_workers=16, collate_fn=lambda x: x, prefetch_factor=4)):
        for tag, net in nets.items():
            z = infer(net, x, bg)
            if tag not in arr:
                arr[tag] = np.zeros((len(df),) + z.shape, np.float32)
            arr[tag][i] = z
        if (k + 1) % 500 == 0:
            print(f"  msynth {k + 1}/{len(df)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(EXP / "preds" / "msynth_r2a.npz", image=df.image.to_numpy().astype(str), **arr)
    return {"n_images": len(df), "manifests": ["a2_cal.csv", "test.csv", "a2_train_val.csv"], "nets": list(nets)}


class Pert(Dataset):
    def __init__(self, df, conds):
        self.df, self.conds = df.reset_index(drop=True), conds
        self.jobs = [(i, c) for c in range(len(conds)) for i in range(len(self.df))]

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, j):
        i, c = self.jobs[j]
        raw, bm, lm = acore.load_row(self.df.iloc[i])
        th = self.conds[c][1]
        x, bg, bm2, lm2 = aphys.apply_whole(raw, bm, lm, th, np.random.default_rng([th["seed"], i]))
        return c, x, bg, bm2, lm2


def run_cal4b(nets):
    cal = pd.read_csv(E.MAN / "a2_cal.csv")
    if LIMIT:
        cal = cal.head(LIMIT)
    draws = aphys.fixed_draws()
    conds = [("id", aphys.identity_theta())] + [(f"full_{k}", t) for k, t in enumerate(draws)]
    H = {tag: np.zeros((len(conds), 2, E.NB)) for tag in nets}
    t0 = time.time()
    dl = DataLoader(Pert(cal, conds), batch_size=None, num_workers=20, collate_fn=lambda x: x, prefetch_factor=2)
    for n, (c, x, bg, bm, lm) in enumerate(dl):
        b = torch.from_numpy(bm).to(E.DEV)
        y = torch.from_numpy(lm).to(E.DEV)[b]
        for tag, net in nets.items():
            p = E.l4_map(infer(net, x, bg), "full", x.shape)
            H[tag][c] += CA.logit_hist(p[b], y)
        if (n + 1) % 1000 == 0:
            print(f"  cal4b {n + 1}/{len(dl.dataset)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(EXP / "preds" / "cal4b_hist.npz", conds=np.array([c for c, _ in conds]), **H)
    return {"n_cal_images": len(cal), "conditions": [c for c, _ in conds], "nets": list(nets),
            "p_full": E.P_FULL_A2, "lesion_px_by_cond": {t: H[t][:, 1].sum(1).tolist() for t in H}}


# ----------------------------------------------------------------------------- real
def gamma_per_image(cr, bm):
    mom = np.array([aphys.breast_moments(aphys.h3(cr, bm, g, C_H3)[bm][:: max(1, int(bm.sum()) // 200000)]) for g in GRID])
    d = ((mom[:, 0] - REF["skew_mean"]) / REF["skew_sd"]) ** 2 + ((mom[:, 1] - REF["logkurt_mean"]) / REF["logkurt_sd"]) ** 2
    return GRID[int(np.argmin(d))]


def prep(job):
    i, cr, bm = CI.prep_real(job)
    return i, cr, bm, gamma_per_image(cr, bm)


def run_real(nets, a2, name):
    man, jobs = CI.real_jobs(name)
    if LIMIT:
        jobs = jobs[:LIMIT]
    p0 = CI.load_p0(name)
    rc2 = np.load(E.EXP_C / "preds" / f"{name}_real.npz", allow_pickle=True)
    a2ref = {int(i): rc2["A2_s100"][j] for j, i in enumerate(rc2["idx"])}
    g_site = H3["sites"]["cbis" if name == "tcbis" else "cmmd"]["gamma"]
    keys = list(nets) + ["A2H3", "A2H3pi", "frame_shape"]
    rec = {k: [None] * len(man) for k in keys}
    gpi = np.zeros(len(man))
    bad, dmax = [], 0.0
    t0 = time.time()
    with Pool(12) as pool:
        for c in range(0, len(jobs), 24):
            for i, cr, bm, g in pool.imap_unordered(prep, jobs[c:c + 24]):
                if not np.array_equal(rc.unpack(p0[i]["bm"]), bm):
                    bad.append(man.image[i])
                x, bg = acore.standardise(cr, bm)
                for tag, net in nets.items():
                    rec[tag][i] = infer(net, x, bg)
                dmax = max(dmax, float(np.abs(infer(a2, x, bg) - a2ref[i]).max()))
                for key, gg in (("A2H3", g_site), ("A2H3pi", g)):
                    xh, bgh = acore.standardise(aphys.h3(cr, bm, gg, C_H3), bm)
                    rec[key][i] = infer(a2, xh, bgh)
                rec["frame_shape"][i] = list(bm.shape)
                gpi[i] = g
            print(f"  {name} {min(c + 24, len(jobs))}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    obj = {}
    for k, v in rec.items():
        a = np.empty(len(v), dtype=object)
        for j, x in enumerate(v):
            a[j] = x
        obj[k] = a
    np.savez_compressed(EXP / "preds" / f"{name}_real_r2a.npz", image=man.image.to_numpy().astype(str), idx=np.arange(len(man)),
                        gamma_per_image=gpi, **obj)
    chk = {"n": len(man), "breast_mask_mismatch_vs_phase0": len(bad), "A2_s100_max_abs_diff_vs_r2C": dmax,
           "h3_gamma_site": g_site, "h3_gamma_per_image_counts": {str(g): int((gpi == g).sum()) for g in GRID}}
    print(name, chk, flush=True)
    assert not bad and dmax < 1e-2, chk
    return chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["msynth", "cal4b", "tcbis", "tcmmd"])
    ap.add_argument("--limit", type=int, default=0, help="smoke test only: first N images per stage")
    a = ap.parse_args()
    global LIMIT
    LIMIT = a.limit
    torch.backends.cudnn.benchmark = False
    (EXP / "preds").mkdir(parents=True, exist_ok=True)
    nets = {tag: load_net(tag) for tag in NETS}
    a2 = load_net("A2")
    chkf = EXP / "infer_checks.json"
    checks = json.loads(chkf.read_text()) if chkf.exists() else {}
    checks["checkpoints_best"] = {tag: torch.load(EXP / "checkpoints" / tag / "best.pt", map_location="cpu", weights_only=False)["state"]["best"]
                                  for tag in NETS}
    for s in a.stages:
        if s == "msynth":
            checks[s] = run_msynth(nets)
        elif s == "cal4b":
            checks[s] = run_cal4b({"A2": a2, "drphys_s0": nets["drphys_s0"]})
        else:
            checks[s] = run_real(nets, a2, s)
        chkf.write_text(json.dumps(checks, indent=1, default=float))
    E.sidecar(chkf, "arm A inference record: chosen checkpoints, M-SYNTH sets, 4b calibration pass counts, real breast-mask and A2 "
              "reproduction checks, H3 gammas", "0 mask mismatches and A2 logits within 1e-2 of r2C, else the script stopped", PB)


if __name__ == "__main__":
    main()
