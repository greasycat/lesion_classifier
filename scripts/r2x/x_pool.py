# purpose:     round-2 extras, labeled P-CBIS carve-out (user-approved; Mass-Train patients disjoint from Mass-Test):
#              (1) hval selection: PxAP of each net's real L5 map (own a2_cal full-view isotonic + shift to prevalence 1; A2 =
#              r2C A2_SS) over breast pixels of the 118 hval images with complete masks, all views pooled (CC reported too),
#              patient bootstrap CI; declares F* = highest hval PxAP among F1-F3 that pass the in-silico guard (fallback: the
#              hval-best F, flagged) and the RM base (F* if F* > A2 on hval PxAP and passes the guard, else A2) - written
#              once and never changed by later runs;
#              (2) 4c: logit' = a logit(p_L5) + b fit by binned W NLL (arm B's fit_affine_hist, imported unchanged) on the
#              breast pixels of the 351 cal4c images, for every net with pool logits
# expectation: A2's 4c fit reproduces arm B's B0 fit (a 0.367, b -1.297) to within 1e-3, since the data, map and fitter are the
#              same; a mismatch means the cal4c pass differs from arm B and the script stops. No test image is read
# created:     2026-10-04
"""Reads r2X preds/pool_<tag>.npz, iso_fits_r2x.json, results_msynth.json (guard). Writes selection.json (+ sidecar).
Run:  uv run python scripts/r2x/x_pool.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xshared as X  # noqa: E402
from xshared import acore  # noqa: E402
import b_pool as BP  # noqa: E402  (arm-B 4c fitter and logit histogram, read only)
sys.path.insert(0, str(X.PROJECT / "scripts" / "r2a"))
import aeval as E  # noqa: E402  (pxap_boot, read only)

PB = "scripts/r2x/x_pool.py"
EXP = X.EXP
EPS = 1e-7
def lg(p):
    return float(np.log(p) - np.log1p(-p))


def load_ca():
    import importlib.util
    spec = importlib.util.spec_from_file_location("calib_eval_A", X.PROJECT / "scripts" / "patch_msynth" / "calib_eval.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CA = load_ca()


def fits():
    fc = json.loads((X.EXP_C / "iso_full_fits.json").read_text())
    out = {}
    if (EXP / "iso_fits_r2x.json").exists():
        fx = json.loads((EXP / "iso_fits_r2x.json").read_text())
        assert abs(fx["f_pix"] - fc["f_pix"]) < 1e-12
        out = {k.replace("_L5full", ""): v for k, v in fx["fits"].items()}
    out["A2"] = fc["fits"]["A2_SS"]                     # Phase-C fit (the real-data A2_L5 every arm uses)
    return fc["f_pix"], out


def l5(fit, z, shape, f_pix, prev=1.0):
    pf = fit["p_full"]
    zt = torch.as_tensor(np.asarray(z, np.float32), device=X.DEV).double()
    l4 = acore.upsample_cells(torch.sigmoid(zt + lg(f_pix * pf) - lg(0.5)), shape).clamp(EPS, 1 - EPS)
    it = {"x": np.asarray(fit["x"]), "y": np.asarray(fit["y"])}
    return CA.shift_p(CA.iso_apply(it, l4), lg(f_pix * prev) - lg(f_pix * pf))


class FR(Dataset):
    def __init__(self, pids):
        self.pids = list(pids)

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, k):
        _, _, bm, lm = X.real_frame(self.pids[k])
        return k, bm, lm


def main():
    f_pix, F = fits()
    nets = [t for t in ["A2", "F1", "F2", "F3", "RM"] if (EXP / "preds" / f"pool_{t.lower()}.npz").exists() and t in F]
    P = {t: np.load(EXP / "preds" / f"pool_{t.lower()}.npz", allow_pickle=True) for t in nets}
    ref = P[nets[0]]
    for t in nets:
        assert np.array_equal(P[t]["pid"], ref["pid"])
    pids, roles = ref["pid"], ref["role"]
    tab = {int(r.pid): r for r in X.real_index("hval").itertuples()} | {int(r.pid): r for r in X.real_index("cal4c").itertuples()}
    pats = sorted({tab[int(p)].patient_id for p, r in zip(pids, roles) if r == "hval"})
    pidx = {p: j for j, p in enumerate(pats)}
    hv = {t: np.zeros((len(pats), 3, CA.NB)) for t in nets}            # per hval patient pixel hist (n, psum, y)
    hv_cc = {t: np.zeros((3, CA.NB)) for t in nets}
    h4 = {t: np.zeros((2, BP.NB)) for t in nets}
    for k, bm, lm in DataLoader(FR(pids.tolist()), batch_size=None, num_workers=12, collate_fn=lambda x: x, prefetch_factor=4):
        b = torch.from_numpy(bm).to(X.DEV)
        y = torch.from_numpy(lm).to(X.DEV)[b]
        r = tab[int(pids[k])]
        for t in nets:
            p = l5(F[t], P[t]["z"][k], bm.shape, f_pix)[b]
            if roles[k] == "hval":
                _, h = CA.pixel_stats(p, y, hist=True)
                hv[t][pidx[r.patient_id]] += h
                if r.view == "CC":
                    hv_cc[t] += h
            else:
                h4[t] += BP.hist_logit(p, y)
    Wb = np.random.default_rng(0).multinomial(len(pats), np.full(len(pats), 1 / len(pats)), size=2000).astype(np.float64)
    S = {"rule": "hval PxAP = pooled pixel AP of the net's real L5 map (prevalence 1) over breast pixels of P-CBIS hval images with "
                 "complete Mass-Train masks, all views; CI = 2,000-replicate patient bootstrap (seed 0)",
         "n_hval_images": int((roles == "hval").sum()), "n_hval_patients": len(pats), "n_cal4c_images": int((roles == "cal4c").sum()),
         "hval": {}, "fit4c": {}}
    reps = {}
    for t in nets:
        pt = CA.pxap(hv[t].sum(0))
        _, rb = E.pxap_boot(hv[t], Wb)
        reps[t] = rb
        S["hval"][t] = {"pxap": pt, "pxap_ci95": CA.ci_from(rb), "pxap_cc": CA.pxap(hv_cc[t]),
                        "chance": float(hv[t][:, 2].sum() / hv[t][:, 0].sum())}
        S["fit4c"][t] = BP.fit_affine_hist(h4[t])
    for t in nets:
        if t != "A2":
            d = reps[t] - reps["A2"]
            S["hval"][t]["diff_vs_A2_ci95"] = CA.ci_from(d)
    # A2 4c must reproduce arm B's B0 fit
    b0 = json.loads((X.EXP_B / "pool.json").read_text())["fit4c"]["B0"]
    S["reproduction_A2_4c_vs_armB_B0"] = {"a": [S["fit4c"]["A2"]["a"], b0["a"]], "b": [S["fit4c"]["A2"]["b"], b0["b"]]}
    # declaration (written once)
    old = json.loads((EXP / "selection.json").read_text()) if (EXP / "selection.json").exists() else {}
    if "f_star" in old:
        S["f_star"], S["rm_base"], S["declaration"] = old["f_star"], old["rm_base"], old["declaration"]
    elif all(t in nets for t in ("F1", "F2", "F3")):
        g = json.loads((EXP / "results_msynth.json").read_text())["guard"]["maps"]
        passing = [t for t in ("F1", "F2", "F3") if g[f"{t}_L5"]["pass"]]
        pool_ = passing or ["F1", "F2", "F3"]
        fstar = max(pool_, key=lambda t: S["hval"][t]["pxap"])
        beats = S["hval"][fstar]["pxap"] > S["hval"]["A2"]["pxap"] and fstar in passing
        S["f_star"], S["rm_base"] = fstar, (fstar if beats else "A2")
        S["declaration"] = {"guard_pass": {t: g[f"{t}_L5"]["pass"] for t in ("F1", "F2", "F3")},
                            "f_star_flagged_no_guard_pass": not passing, "f_star_beats_A2_on_hval": bool(beats),
                            "rule": "F* = argmax hval PxAP over F nets passing the in-silico guard (fallback all F, flagged); "
                                    "RM base = F* if it beats A2 on hval PxAP and passes the guard, else A2"}
    X.jdump(EXP / "selection.json", S)
    X.sidecar(EXP / "selection.json", "labeled P-CBIS carve-out: hval PxAP per net (selection), declared F* and RM base, 4c fits on cal4c",
              "A2 4c reproduces arm B's B0 fit (a 0.367, b -1.297); F* declared before any test score", PB)
    print(json.dumps({k: v for k, v in S.items() if k != "fit4c"}, indent=1, default=float))
    print({t: (S["fit4c"][t]["a"], S["fit4c"][t]["b"]) for t in nets})
    r = S["reproduction_A2_4c_vs_armB_B0"]
    if abs(r["a"][0] - r["a"][1]) > 1e-3 or abs(r["b"][0] - r["b"][1]) > 1e-3:
        raise SystemExit(f"A2 4c does not reproduce arm B: {r}")


if __name__ == "__main__":
    main()
