# purpose:     round-2 arm B pool-side fits (unlabelled P-pools; plus the user-approved Mass-Train masks for the EM truth and
#              4c), never a test image:
#              (adabn) BN running statistics re-estimated by whole-image FCN passes (frozen frame, breast standardisation,
#              BN momentum None = cumulative average, BN in train mode, no grad): A2 on M-SYNTH train (B1c-MS context
#              control), A2 and B3a s0 on all P-CBIS and all P-CMMD images (B1c-site, B*);
#              (tent) from B1c-site: one pass over the shuffled pool, batches of 4 whole images, Adam lr 1e-3 (Tent default)
#              on BN gamma/beta only, loss = mean binary entropy of sigmoid(z) over breast cells; BN normalisation keeps the
#              site running statistics; frozen afterwards (B1c-tent);
#              (em4c) Saerens EM on the pool pixel posteriors (4,096-bin logit histogram of the bilinearly upsampled BCTS
#              probabilities over breast pixels) for B0 (A2, base BN) and B* (B3a s0 + site BN) -> f_pix_site, BBSE cross-check,
#              EM recovery ratio vs the Mass-Train truth on P-CBIS; 4c = logit' = a logit + b of the decl map (B0 = A2_L5,
#              B* decl), fit by W NLL on the P-CBIS cal4c images with complete masks
# expectation: pre-registered (design B): EM f_pix_hat / f_pix_true on P-CBIS <= 0.6 for B0 and rising toward 1 for B*
#              without reaching 0.8 (P6); 4c fits a > 0. Patient disjointness of the pools from the tests is re-asserted here
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2B/checkpoints/pool_states.pt (git-ignored), pool.json (+ sidecar).
Run:  uv run python scripts/r2b/b_pool.py --stages adabn tent em4c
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

PB = "scripts/r2b/b_pool.py"
EXP = B.EXP
STF = EXP / "checkpoints" / "pool_states.pt"
NB = 4096
EDGES = np.linspace(-17, 17, NB + 1)
EDGES_T = torch.tensor(EDGES[1:-1], device=B.DEV, dtype=torch.float32)
CENT = (EDGES[:-1] + EDGES[1:]) / 2
EPS = 1e-7
TENT_LR = 1e-3


def lg(p):
    return float(np.log(p) - np.log1p(-p))


def contamination():
    t = pd.read_csv(B.ART / "pool_table.csv")
    mt = pd.read_csv(B.MAN / "cbis_ddsm" / "mass_test.csv")
    tc = pd.read_csv(B.MAN / "cmmd" / "t_cmmd.csv")
    assert not set(t[t.site == "cbis"].patient_id) & set(mt.patient_id)
    assert not set(t[t.site == "cmmd"].patient_id) & set(tc.patient_id)
    return t


class PoolDS(Dataset):
    def __init__(self, pids, with_les=False):
        self.pids, self.with_les = list(pids), with_les

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, k):
        pid = int(self.pids[k])
        cr, bm, les, _ = B.load_frame(pid)
        x, bg = acore.standardise(cr, bm)
        return pid, x, bg, bm, (les if self.with_les else None)


class MSDS(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        raw, bm, _ = acore.load_row(self.df.iloc[i])
        x, bg = acore.standardise(raw, bm)
        return i, x, bg, bm, None


def loader(ds, workers=12):
    return DataLoader(ds, batch_size=None, num_workers=workers, collate_fn=lambda x: x, prefetch_factor=4)


def fwd(net, x, bg):
    t = torch.from_numpy(x).to(B.DEV)
    H, W = x.shape
    Hp, Wp = -(-H // acore.OS) * acore.OS, -(-W // acore.OS) * acore.OS
    tp = F.pad(t[None, None], (0, Wp - W, 0, Hp - H), value=bg)
    with torch.autocast("cuda", dtype=torch.float16):
        return net(tp)[0].float()


def adabn_prepare(net):
    net.eval()
    for m in B.bn_layers(net):
        m.reset_running_stats()
        m.momentum = None
        m.train()
    return net


@torch.no_grad()
def run_adabn(ds, nets, label):
    for n in nets.values():
        adabn_prepare(n)
    t0 = time.time()
    k = 0
    for k, (_, x, bg, _, _) in enumerate(loader(ds)):
        for n in nets.values():
            fwd(n, x, bg)
        if (k + 1) % 500 == 0:
            print(f"  adabn {label} {k + 1}/{len(ds)} {time.time() - t0:.0f}s", flush=True)
    out = {}
    for name, n in nets.items():
        n.eval()
        out[name] = B.bn_state(n)
    return out, {"n_images": len(ds), "seconds": time.time() - t0}


def bn_shift_summary(base, new):
    """Mean |delta mean| / sqrt(base var) over channels, per layer group (a descriptive size of the BN swap)."""
    d = []
    for k in base:
        if k.endswith("running_mean"):
            v = base[k.replace("running_mean", "running_var")]
            d.append(float(((new[k] - base[k]).abs() / (v.sqrt() + 1e-5)).mean()))
    return {"mean_std_shift": float(np.mean(d)), "first_layer": d[0], "last_layer": d[-1], "n_layers": len(d)}


def stage_adabn(t, st, info):
    a2_base = B.bn_state(B.load_net(B.A2_CKPT))
    b3_base = B.bn_state(B.load_net(B.b3a_ckpt(0)))
    ms = pd.read_csv(B.MAN / "msynth" / "a2_train.csv")
    o, meta = run_adabn(MSDS(ms), {"A2_ms": B.load_net(B.A2_CKPT)}, "msynth")
    st.update(o)
    info["adabn"] = {"msynth_train": {**meta, "A2_shift_vs_base": bn_shift_summary(a2_base, o["A2_ms"])}}
    for site in ("cbis", "cmmd"):
        pids = t[(t.site == site) & t.has_spacing].pid.to_numpy()
        o, meta = run_adabn(PoolDS(pids), {f"A2_{site}": B.load_net(B.A2_CKPT), f"B3a_{site}": B.load_net(B.b3a_ckpt(0))}, site)
        st.update(o)
        info["adabn"][site] = {**meta, "A2_shift_vs_base": bn_shift_summary(a2_base, o[f"A2_{site}"]),
                               "B3a_shift_vs_base": bn_shift_summary(b3_base, o[f"B3a_{site}"])}
    torch.save(st, STF)


def stage_tent(t, st, info):
    info["tent"] = {"optimizer": "Adam", "lr": TENT_LR, "betas": [0.9, 0.999], "batch": 4, "passes": 1,
                    "loss": "mean binary entropy of sigmoid(z) over breast cells (cell centre in the breast)",
                    "bn_normalisation": "site running statistics (eval mode), gamma/beta trained"}
    for site in ("cbis", "cmmd"):
        net = B.load_net(B.A2_CKPT, [st[f"A2_{site}"]])
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        params = []
        for m in B.bn_layers(net):
            m.weight.requires_grad_(True)
            m.bias.requires_grad_(True)
            params += [m.weight, m.bias]
        opt = torch.optim.Adam(params, lr=TENT_LR, betas=(0.9, 0.999))
        pids = t[(t.site == site) & t.has_spacing].pid.to_numpy().copy()
        np.random.default_rng(0).shuffle(pids)
        dl = DataLoader(PoolDS(pids), batch_size=4, num_workers=12, collate_fn=lambda x: x, prefetch_factor=4)
        hist, t0 = [], time.time()
        for k, items in enumerate(dl):
            xb = B.padded_batch([(x, bg) for _, x, bg, _, _ in items])
            with torch.autocast("cuda", dtype=torch.float16):
                z = net(xb)[:, :, :].float()
            masks = torch.zeros_like(z, dtype=torch.bool)
            for j, (_, x, _, bm, _) in enumerate(items):
                cm = B.cell_mask(bm, (-(-bm.shape[0] // acore.OS), -(-bm.shape[1] // acore.OS)))
                masks[j, :cm.shape[0], :cm.shape[1]] = torch.from_numpy(cm).to(B.DEV)
            p = torch.sigmoid(z[masks]).clamp(EPS, 1 - EPS)
            ent = -(p * torch.log(p) + (1 - p) * torch.log1p(-p)).mean()
            opt.zero_grad(set_to_none=True)
            ent.backward()
            opt.step()
            hist.append(float(ent))
            if (k + 1) % 50 == 0:
                print(f"  tent {site} step {k + 1}/{len(dl)} entropy {np.mean(hist[-50:]):.4f} {time.time() - t0:.0f}s", flush=True)
        st[f"A2_tent_{site}"] = B.affine_state(net)
        base_aff = B.affine_state(B.load_net(B.A2_CKPT))
        dmax = max(float((st[f"A2_tent_{site}"][k] - base_aff[k]).abs().max()) for k in base_aff)
        info["tent"][site] = {"n_images": len(pids), "steps": len(hist), "entropy_first50": float(np.mean(hist[:50])),
                              "entropy_last50": float(np.mean(hist[-50:])), "max_abs_affine_change": dmax, "seconds": time.time() - t0}
    torch.save(st, STF)


def hist_logit(p, y=None):
    L = (torch.log(p) - torch.log1p(-p)).float()
    k = torch.bucketize(L, EDGES_T)
    h = [torch.bincount(k, minlength=NB).double()]
    if y is not None:
        h.append(torch.bincount(k, weights=y.double(), minlength=NB))
    return torch.stack(h).cpu().numpy()


def em_hist(h, pi_src, iters=2000):
    n = h[0]
    q = 1 / (1 + np.exp(-CENT))
    pi = pi_src
    for it in range(iters):
        num = pi / pi_src * q
        post = num / (num + (1 - pi) / (1 - pi_src) * (1 - q))
        new = float((n * post).sum() / n.sum())
        if abs(new - pi) < 1e-13:
            break
        pi = new
    return pi, it + 1


def fit_affine_hist(h):
    """Weighted Newton logistic fit of y on (bin-centre logit) -> a, b; W NLL before / after on the binned data."""
    n, s = h
    ok = n > 0
    x = torch.tensor(CENT[ok], device=B.DEV)
    w = torch.tensor(n[ok], device=B.DEV)
    yy = torch.tensor(s[ok] / n[ok], device=B.DEV)
    X = torch.stack([x, torch.ones_like(x)], 1)

    def wnll(a, b):
        s_ = a * x + b
        return float((w * (torch.nn.functional.softplus(s_) - yy * s_)).sum() / w.sum())
    # damped Newton with backtracking from the identity (a, b) = (1, 0): every accepted step lowers the binned W NLL
    th = torch.tensor([1.0, 0.0], device=B.DEV, dtype=torch.float64)
    f = wnll(1.0, 0.0)
    for _ in range(200):
        p = torch.sigmoid(th[0] * x + th[1])
        g = (w * (p - yy)) @ X / w.sum()
        H = torch.einsum("n,ni,nj->ij", w * p * (1 - p), X, X) / w.sum() + 1e-9 * torch.eye(2, device=B.DEV, dtype=torch.float64)
        step = torch.linalg.solve(H, g)
        lam = 1.0
        while lam > 1e-8:
            cand = th - lam * step
            fc = wnll(float(cand[0]), float(cand[1]))
            if fc <= f:
                break
            lam /= 2
        if lam <= 1e-8 or f - fc < 1e-14:
            break
        th, f = cand, fc
    return {"a": float(th[0]), "b": float(th[1]), "W_nll_binned_decl": wnll(1.0, 0.0), "W_nll_binned_fit": wnll(float(th[0]), float(th[1])),
            "n_px": float(n.sum()), "n_lesion_px": float(s.sum()), "fit": "damped Newton with backtracking, start (1, 0)"}


@torch.no_grad()
def stage_em4c(t, st, info):
    fits = json.loads((EXP / "iso_fits_r2b.json").read_text())
    fc = json.loads((B.EXP_C / "iso_full_fits.json").read_text())["fits"]["A2_SS"]
    F_PIX = fits["f_pix"]
    iso = {"B0": {"x": np.asarray(fc["x"]), "y": np.asarray(fc["y"]), "p_full": fc["p_full"]},
           "Bstar": {"x": np.asarray(fits["fits"]["B3a_L5full"]["x"]), "y": np.asarray(fits["fits"]["B3a_L5full"]["y"]),
                     "p_full": fits["fits"]["B3a_L5full"]["p_full"]}}
    bc = {"B0": fits["bcts"]["A2"], "Bstar": fits["bcts"]["B3a"]}
    import importlib.util
    spec = importlib.util.spec_from_file_location("calib_eval_A", B.PROJECT / "scripts" / "patch_msynth" / "calib_eval.py")
    CA = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(CA)

    def decl(z, shape, it):
        zt = torch.as_tensor(np.asarray(z), device=B.DEV).double()
        l4 = acore.upsample_cells(torch.sigmoid(zt + lg(F_PIX * it["p_full"]) - lg(0.5)), shape).clamp(EPS, 1 - EPS)
        return CA.shift_p(CA.iso_apply(it, l4), lg(F_PIX * 1.0) - lg(F_PIX * it["p_full"]))

    def bcts_q(z, shape, f):
        zt = torch.as_tensor(np.asarray(z), device=B.DEV).double()
        return acore.upsample_cells(torch.sigmoid(f["a"] * zt + f["b"]), shape).clamp(EPS, 1 - EPS)

    info["em"], info["fit4c"] = {}, {}
    for site in ("cbis", "cmmd"):
        nets = {"B0": B.load_net(B.A2_CKPT), "Bstar": B.load_net(B.b3a_ckpt(0), [st[f"B3a_{site}"]])}
        sub = t[(t.site == site) & t.has_spacing]
        role = dict(zip(sub.pid, sub.role))
        comp = dict(zip(sub.pid, sub.complete.astype(bool)))
        H = {m: np.zeros((1, NB)) for m in nets}
        Hc = {m: np.zeros((2, NB)) for m in nets}          # complete images, with lesion counts (truth / diagnostic)
        H4 = {m: np.zeros((2, NB)) for m in nets}          # 4c: cal4c complete images, decl map logit
        truth = {"lesion_px": 0.0, "breast_px": 0.0, "ratios": []}
        t0 = time.time()
        for k, (pid, x, bg, bm, les) in enumerate(loader(PoolDS(sub.pid.to_numpy(), with_les=(site == "cbis")))):
            b = torch.from_numpy(bm).to(B.DEV)
            has = site == "cbis" and comp[pid] and les is not None
            y = torch.from_numpy(les).to(B.DEV)[b] if has else None
            if has:
                truth["lesion_px"] += float((les & bm).sum())
                truth["breast_px"] += float(bm.sum())
                truth["ratios"].append(float((les & bm).sum() / bm.sum()))
            for m, net in nets.items():
                z = B.infer(net, x, bg)
                q = bcts_q(z, bm.shape, bc[m])[b]
                H[m] += hist_logit(q)
                if has:
                    Hc[m] += hist_logit(q, y)
                    if role[pid] == "cal4c":
                        H4[m] += hist_logit(decl(z, bm.shape, iso[m])[b], y)
            if (k + 1) % 500 == 0:
                print(f"  em4c {site} {k + 1}/{len(sub)} {time.time() - t0:.0f}s", flush=True)
        np.savez(EXP / "checkpoints" / f"pool_hists_{site}.npz", **{f"H_{m}": H[m] for m in nets}, **{f"Hc_{m}": Hc[m] for m in nets},
                 **{f"H4_{m}": H4[m] for m in nets})
        E = {}
        prev_pool = 1.0 if site == "cbis" else 1152 / 1414
        for m in nets:
            pi, it = em_hist(H[m], bc[m]["pi_src"])
            n = H[m][0]
            frac_pos = float(n[CENT >= 0].sum() / n.sum())
            bbse = (frac_pos - bc[m]["bbse_fpr"]) / (bc[m]["bbse_tpr"] - bc[m]["bbse_fpr"])
            E[m] = {"pi_src": bc[m]["pi_src"], "pi_em_pool": pi, "em_iters": it, "pi_bbse_pool": bbse,
                    "pool_image_prevalence_declared": prev_pool, "f_pix_site": pi / prev_pool, "n_px": float(n.sum())}
            if site == "cbis":
                pic, _ = em_hist(Hc[m][:1], bc[m]["pi_src"])
                ft = truth["lesion_px"] / truth["breast_px"]
                E[m].update({"f_pix_true_pooled": ft, "f_pix_true_mean_of_ratios": float(np.mean(truth["ratios"])),
                             "n_truth_images": len(truth["ratios"]), "em_ratio": pi / ft, "em_ratio_complete_only": pic / ft,
                             "bbse_ratio": bbse / ft,
                             "mean_q_on_lesion_px": float(((1 / (1 + np.exp(-CENT))) * Hc[m][1]).sum() / Hc[m][1].sum()),
                             "mean_q_all_px_complete": float(((1 / (1 + np.exp(-CENT))) * Hc[m][0]).sum() / Hc[m][0].sum())})
                info["fit4c"][m] = fit_affine_hist(H4[m])
        info["em"][site] = {**E, "seconds": time.time() - t0, "n_images": int(len(sub))}
        print(site, json.dumps(info["em"][site], indent=1), flush=True)
    info["fit4c"]["rule"] = ("logit' = a * logit(p_decl) + b, W NLL on breast pixels of P-CBIS cal4c images with complete Mass-Train "
                             "masks (4,096-bin logit histogram), decl = full-view isotonic + shift to prevalence 1")
    info["em"]["rule"] = ("BCTS (a2_cal_p50 cells) posteriors upsampled bilinearly, breast pixels of every pool image, 4,096-bin logit "
                          "histogram, Saerens EM from pi_src; f_pix_site = pi_em / declared pool image prevalence (P-CBIS 1; P-CMMD "
                          "1152/1414 = T-CMMD declared, since P-CMMD labels are not read)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["adabn", "tent", "em4c"])
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    t = contamination()
    st = torch.load(STF, map_location="cpu", weights_only=False) if STF.exists() else {}
    jf = EXP / "pool.json"
    info = json.loads(jf.read_text()) if jf.exists() else {}
    info["contamination_reasserted"] = True
    for s in a.stages:
        {"adabn": stage_adabn, "tent": stage_tent, "em4c": stage_em4c}[s](t, st, info)
        B.jdump(jf, info)
    B.sidecar(jf, "arm B pool-side fits: AdaBN (M-SYNTH context, P-CBIS, P-CMMD), Tent, Saerens EM / BBSE (4a) with the Mass-Train EM "
              "truth, 4c affine fits on P-CBIS cal4c", "P6: EM ratio <= 0.6 for B0, toward 1 but < 0.8 for B*; no test image used", PB)


if __name__ == "__main__":
    main()
