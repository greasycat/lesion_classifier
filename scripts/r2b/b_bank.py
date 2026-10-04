# purpose:     round-2 arm B hybrid bank (CPU, design [insertion]): M-SYNTH lesion signals s = g * s_unit * (ld - d0)
#              (train phantoms for the bank, train_val phantoms for hybrid-val) inserted into framed, unlabelled P-pool
#              backgrounds (P-CBIS bg / hval patients with complete Mass-Train masks; P-CMMD bg / hval) in the H3 log domain
#              with the site gamma; centres on dense-proxy breast pixels >= 5 mm from the skin and, for P-CBIS, >= 20 mm
#              outside every Mass-Train mask; centre-pixel crops with exact inserted masks, class-conditionally uniform
#              (positives uniform over inserted lesion pixels, negatives uniform over non-lesion breast pixels of the inserted
#              and of the clean copy, P-CBIS masks dilated 20 mm excluded); also the 50 + 50 realism-audit crops
# expectation: exactly 6,000 positive + 6,000 negative crops per site in the bank and 500 + 500 per site in hybrid-val,
#              each stored as a 289 px float16 crop with the target at (144, 144) on the frozen frame's breast
#              standardisation; positives have label 1 at the target by construction (checked), negatives label 0; no test
#              image and no pathology label is read
# created:     2026-10-04
"""Writes /data/1TB/breasts/artifacts/r2B/{bank,hval}.f16 (memmap N x 289 x 289), {bank,hval}_index.csv, audit_crops.npz,
and the 'bank' block of experiments/mammography-lesion-classification-r2B/insertion.json.
Run:  uv run python scripts/r2b/b_bank.py
"""

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bshared as B  # noqa: E402
from bshared import acore  # noqa: E402

cv2.setNumThreads(1)
PB = "scripts/r2b/b_bank.py"
INFO = json.loads((B.EXP / "insertion.json").read_text())
GAMMA = {s: INFO["gamma"]["sites"][s]["gamma"] for s in ("cbis", "cmmd")}
SIGMA_REF = INFO["gamma"]["reference_msynth_train"]["sigma_log_median"]
D0 = INFO["templates"]["d0"]
LDS = (1.0, 1.06, 1.1)
SKIN_PX = int(round(5 / acore.PX_MM))
EXCL_PX = int(round(20 / acore.PX_MM))
LOCAL_PX = int(round(5 / acore.PX_MM))
# per site and bank: (insertions per image, positives per lesion, negatives from the inserted copy, from the clean copy)
RECIPE = {("train", "cbis"): (3, 3, 5, 4), ("train", "cmmd"): (1, 3, 2, 1),
          ("val", "cbis"): (2, 3, 3, 3), ("val", "cmmd"): (1, 2, 1, 1)}
QUOTA = {"train": 6000, "val": 500}
TPL = {}


def templates(name):
    if name not in TPL:
        d = np.load(B.ART / f"templates_{name}.npz", allow_pickle=True)
        TPL[name] = (list(d["s"]), list(d["m"]), d["radius_mm"])
    return TPL[name]


def placement_mask(cr, bm, les):
    dist = cv2.distanceTransform(bm.astype(np.uint8), cv2.DIST_L2, 5)
    k = (2 * LOCAL_PX + 1,) * 2
    num = cv2.blur(np.where(bm, cr, 0).astype(np.float32), k)
    den = cv2.blur(bm.astype(np.float32), k)
    local = num / np.maximum(den, 1e-6)
    ok = bm & (dist >= SKIN_PX) & (local > np.median(cr[bm]))
    excl = np.zeros_like(bm)
    if les is not None and les.any():
        excl = cv2.distanceTransform((~les).astype(np.uint8), cv2.DIST_L2, 5) < EXCL_PX
        ok &= ~excl
    return ok, excl


def choose_centres(ok, radii, rng):
    """Sequential uniform draws from the placement mask with separation r_i + r_j + 10 mm."""
    flat = np.flatnonzero(ok)
    out = []
    for r in radii:
        for _ in range(200):
            if not len(flat):
                break
            p = flat[rng.integers(len(flat))]
            y, x = divmod(int(p), ok.shape[1])
            if all(np.hypot(y - a, x - b) >= (r + rr + 10) / acore.PX_MM for a, b, rr in out):
                out.append((y, x, r))
                break
    return out


def lesion_pixels(bm, y, x, m):
    h, w = m.shape
    r0, c0 = y - h // 2, x - w // 2
    ys, xs = np.nonzero(m)
    ys, xs = ys + r0, xs + c0
    k = (ys >= 0) & (ys < bm.shape[0]) & (xs >= 0) & (xs < bm.shape[1])
    ys, xs = ys[k], xs[k]
    k = bm[ys, xs]
    return ys[k], xs[k]


def std_params(cr, bm):
    v = cr[bm]
    return float(v.mean()), float(max(v.std(), 1e-5))


def standardised(cr, bm, m, s):
    return ((np.where(bm, cr, 0) - m) / s).astype(np.float32), float(-m / s)


def work(job):
    pid, site, bank, n_ins, n_pos, n_ni, n_nc, seed = job
    rng = np.random.default_rng(seed)
    cr, bm, les, _ = B.load_frame(pid)
    sT, mT, rT = templates(bank)
    ok, excl = placement_mask(cr, bm, les)
    picks = rng.integers(0, len(sT), n_ins)
    cents = choose_centres(ok, [float(rT[t]) for t in picks], rng)
    ins, meta = [], []
    for (y, x, _), t in zip(cents, picks):
        ld = float(LDS[rng.integers(3)])
        g = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        ins.append((y, x, (g * (ld - D0)) * sT[t].astype(np.float32), mT[t]))
        meta.append({"template": int(t), "radius_mm": float(rT[t]), "ld": ld, "g": g, "r": y, "c": x})
    mu, sd = std_params(cr, bm)
    x0, bg = standardised(cr, bm, mu, sd)
    cr1, lm = B.insert(cr, bm, ins, GAMMA[site], SIGMA_REF)
    x1, _ = standardised(cr1, bm, mu, sd)
    crops, rows = [], []
    for k, (y, x, s, m) in enumerate(ins):
        ys, xs = lesion_pixels(bm, y, x, m)
        if not len(ys):
            continue
        for j in rng.integers(0, len(ys), n_pos):
            r, c = int(ys[j]), int(xs[j])
            assert lm[r, c]
            crops.append(B.store_crop(x1, bg, r, c))
            rows.append({"label": 1, "kind": "pos", "lesion": k, **{f"les_{kk}": vv for kk, vv in meta[k].items()}, "tr": r, "tc": c})
    for kind, xx, cand, n in (("neg_ins", x1, bm & ~lm & ~excl, n_ni if ins else 0), ("neg_clean", x0, bm & ~excl, n_nc + (n_ni if not ins else 0))):
        flat = np.flatnonzero(cand)
        for p in flat[rng.integers(0, len(flat), n)]:
            r, c = divmod(int(p), bm.shape[1])
            crops.append(B.store_crop(xx, bg, r, c))
            rows.append({"label": 0, "kind": kind, "tr": r, "tc": c})
    for rw in rows:
        rw.update(pid=pid, site=site, n_inserted=len(ins))
    return pid, (np.stack(crops).astype(np.float16) if crops else np.zeros((0, B.S, B.S), np.float16)), rows


def build(bank, table, workers):
    N = 2 * QUOTA[bank] * 2
    mm = np.lib.format.open_memmap(B.ART / f"{bank}.f16.npy", mode="w+", dtype=np.float16, shape=(N, B.S, B.S))
    allrows, w = [], 0
    roles = {"train": "bg", "val": "hval"}
    for site in ("cbis", "cmmd"):
        cand = table[(table.site == site) & (table.role == roles[bank]) & table.usable_bg.astype(bool)]
        order = cand.sample(frac=1, random_state=0).pid.to_numpy()
        n_ins, n_pos, n_ni, n_nc = RECIPE[(bank, site)]
        need = {1: QUOTA[bank], 0: QUOTA[bank]}
        got = {1: 0, 0: 0}
        pat = dict(zip(table.pid, table.patient_id))
        reps = 0
        t0 = time.time()
        while max(need[c] - got[c] for c in (0, 1)) > 0 and reps < 4:
            jobs = [(int(p), site, bank, n_ins, n_pos, n_ni, n_nc, 20261004 + 1000003 * int(p) + 101 * reps + (0 if bank == 'train' else 50) + (0 if site == 'cbis' else 7))
                    for p in order]
            with Pool(workers) as pool:
                for pid, cr, rows in pool.imap(work, jobs, chunksize=2):
                    for k, rw in enumerate(rows):
                        c = rw["label"]
                        if got[c] >= need[c]:
                            continue
                        mm[w] = cr[k]
                        rw.update(row=w, patient_id=pat[pid], bank=bank, rep=reps)
                        allrows.append(rw)
                        got[c] += 1
                        w += 1
                    if max(need[c] - got[c] for c in (0, 1)) <= 0:
                        pool.terminate()
                        break
            reps += 1
            print(f"  {bank} {site}: pos {got[1]} neg {got[0]} after pass {reps} ({time.time() - t0:.0f}s)", flush=True)
        assert got[1] == need[1] and got[0] == need[0], (bank, site, got)
    mm.flush()
    assert w == N
    idx = pd.DataFrame(allrows)
    idx.to_csv(B.ART / f"{bank}_index.csv", index=False)
    return idx


def audit_crops(table):
    """50 real Mass-Train mass crops (cal4c patients, eq. radius 4-11 mm, one per image) and 50 hybrid crops centred on the
    inserted lesion (bg backgrounds), radius matched to the nearest M-SYNTH radius of the real mass. 256 px, centre (128, 128)."""
    rng = np.random.default_rng(7)
    cal = table[(table.site == "cbis") & (table.role == "cal4c") & table.usable_bg.astype(bool)].sample(frac=1, random_state=1)
    real, rmeta = [], []
    for pid in cal.pid:
        cr, bm, les, meta = B.load_frame(int(pid))
        L = [m for m in meta["lesions"] if 4 <= m["eq_radius_mm"] <= 11]
        if not L:
            continue
        m = L[0]
        x, bg = acore.standardise(cr, bm)
        real.append(acore.crop_at(x, bg, int(round(m["r"])), int(round(m["c"]))))
        rmeta.append({"pid": int(pid), "patient_id": table.patient_id[table.pid == pid].iloc[0], "eq_radius_mm": m["eq_radius_mm"]})
        if len(real) == 50:
            break
    sT, mT, rT = templates("train")
    bgp = table[(table.site == "cbis") & (table.role == "bg") & table.usable_bg.astype(bool)].sample(frac=1, random_state=2).pid.to_numpy()
    hyb, hmeta = [], []
    j = 0
    for rm in rmeta:
        want = min((5.0, 7.0, 9.0), key=lambda v: abs(v - rm["eq_radius_mm"]))
        while True:
            pid = int(bgp[j % len(bgp)])
            j += 1
            cr, bm, les, _ = B.load_frame(pid)
            ok, _ = placement_mask(cr, bm, les)
            t = int(rng.choice(np.flatnonzero(rT == want)))
            c = choose_centres(ok, [want], rng)
            if c:
                break
        y, x0, _ = c[0]
        ld = float(LDS[rng.integers(3)])
        g = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        cr1, _ = B.insert(cr, bm, [(y, x0, g * (ld - D0) * sT[t].astype(np.float32), mT[t])], GAMMA["cbis"], SIGMA_REF)
        x, bg = standardised(cr1, bm, *std_params(cr, bm))
        hyb.append(acore.crop_at(x, bg, y, x0))
        hmeta.append({"pid": pid, "patient_id": table.patient_id[table.pid == pid].iloc[0], "radius_mm": want, "ld": ld, "g": g})
    np.savez(B.ART / "audit_crops.npz", real=np.stack(real).astype(np.float32), hybrid=np.stack(hyb).astype(np.float32),
             real_meta=json.dumps(rmeta), hybrid_meta=json.dumps(hmeta))
    return {"n_real": len(real), "n_hybrid": len(hyb), "real_eq_radius_mm_median": float(np.median([m["eq_radius_mm"] for m in rmeta])),
            "hybrid_radius_counts": {str(r): sum(m["radius_mm"] == r for m in hmeta) for r in (5.0, 7.0, 9.0)}}


def main():
    table = pd.read_csv(B.ART / "pool_table.csv")
    out = {"gamma_site": GAMMA, "sigma_ref": SIGMA_REF, "d0": D0, "ld_values": LDS, "gain": "logUniform[0.5, 2]",
           "recipe_(n_ins,pos_per_lesion,neg_inserted,neg_clean)": {f"{b}_{s}": v for (b, s), v in RECIPE.items()},
           "skin_margin_mm": 5, "real_mask_exclusion_mm": 20, "dense_proxy": "5 mm box mean of the framed image > breast median"}
    for bank in ("train", "val"):
        t0 = time.time()
        idx = build(bank, table, 18)
        out[bank] = {"n": int(len(idx)), "by_site_label": {f"{s}_{l}": int(n) for (s, l), n in idx.groupby(["site", "label"]).size().items()},
                     "by_kind": {k: int(n) for k, n in idx.kind.value_counts().items()},
                     "n_background_images": {s: int(g.pid.nunique()) for s, g in idx.groupby("site")},
                     "n_background_patients": {s: int(g.patient_id.nunique()) for s, g in idx.groupby("site")},
                     "pos_radius_counts": {str(k): int(v) for k, v in idx[idx.label == 1].les_radius_mm.value_counts().sort_index().items()},
                     "minutes": (time.time() - t0) / 60}
        print(bank, json.dumps(out[bank]), flush=True)
    out["audit"] = audit_crops(table)
    info = json.loads((B.EXP / "insertion.json").read_text())
    info["bank"] = out
    B.jdump(B.EXP / "insertion.json", info)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
