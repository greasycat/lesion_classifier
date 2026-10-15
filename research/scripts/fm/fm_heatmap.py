# purpose:     an A1-style calibrated lesion heatmap from frozen Mammo-FM: the CBIS-fitted mass-present probe applied at
#              every final-map cell (same 20 + 40 mm box pooling as the candidates), then A1's calibration recipe
#              (isotonic on pixel logits + a prior post-shift per prevalence), fitted twice and kept apart: on the
#              VinDr official training split and on the INbreast 'cal' half
# expectation: uncalibrated probe maps far too hot (probe trained near 1:3 positives); each calibrator near O/E 1 on its
#              own site's held-out half, off by a factor ~2 on other sites (lesion-pixel share differs: VinDr box
#              ellipses vs outlines); pixel AP well above A1's on real images (INbreast A1 PxAP ~0.1)
# created:     2026-10-14
"""Training go: user, 2026-10-14 ("do vindr and inbreast but separatedly"): fitting the two calibrators only. The probe
is the fm_probe.py mass-present logistic, re-derived here (same data, same C grid, deterministic; its C and validation
AUROC are checked against fm_probe.json) and saved; Mammo-FM stays frozen.

Map: one Mammo-FM pass per breast frame (fm_extract.py input); for every final-map cell, the projection of the mean of
the cells within 20 mm and 40 mm boxes around its centre (as fm_extract.pool), L2-normalised, concatenated,
standardised, probe logit z. Cell grid back in the frame's orientation (chest wall on top).

Calibration (as msynth_heatmap / score_inbreast): pixel p = bilinear upsampling of sigmoid(z) to a 1 mm grid of the
frame, breast pixels only; isotonic regression of the lesion label on logit p (binned on 4,096 logit bins); prevalence
views p05 / p10 / p20 / p50 by a post-shift in logit space, pi_pix(view) = view prevalence x the calibration set's
lesion share of mass-image breast pixels. Scoring a set: moved to its own mass-image share (as score_inbreast.py).
Lesion label = the frame lesion masks (VinDr: box-inscribed ellipses; others: outlines).

Sets: calibration = VinDr records with the 'training' official split; INbreast 'cal'. Checks: VinDr 'test', INbreast
'holdout', TOMPEI clean + normals, DMID clean + normals (as fm_probe.py), CBIS Mass-Test (masses only).

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/fm/fm_heatmap.py --stage probe
      /data/1TB/envs/fm/bin/python scripts/fm/fm_heatmap.py --stage maps
      uv run --project .. --with scikit-learn --with pandas --with matplotlib python scripts/fm/fm_heatmap.py --stage calib
Out:  experiments/fm_heatmap/{calibrators_mammofm_vindr.json, calibrators_mammofm_inbreast.json, results.json,
      reliability.png}; probe weights + cell maps on the data drive (INbreast maps under <inbreast>/derived/)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "cbm"))
ROOT = Path("/data/1TB/breasts/cbis-ddsm/derived/cbm_r1")
FMD = Path("/data/1TB/breasts/cbis-ddsm/derived/fm_r1")
PROBE = FMD / "mammofm" / "present_probe.npz"
MAPDIR = {"inbreast": Path("/data/1TB/breasts/inbreast/derived/fm_heatmap")}
OUT = HERE.parents[1] / "experiments" / "fm_heatmap"
SPLITS = ("vindr", "inbreast", "tompei", "dmid", "test")
DS = 8                     # 0.125 mm frame -> 1 mm calibration grid
VIEWS = {"p05": 0.05, "p10": 0.10, "p20": 0.20, "p50": 0.50}
EDGES = np.linspace(-16, 16, 4097)
EPS = 1e-7


def map_path(split):
    d = MAPDIR.get(split, FMD / "mammofm" / "heatmap")
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{split}{TAG}.npz"


def outp(name):
    """experiments/fm_heatmap/<stem><TAG><suffix>"""
    p = Path(name)
    return OUT / f"{p.stem}{TAG}{p.suffix}"


def feats(split):
    """point features for the probe: unit-normalised box embeddings (X_BOXES) concatenated, as fm_probe.feats"""
    import pandas as pd
    z = np.load(FMD / "mammofm" / f"{split}{TAG}.npz")
    unit = lambda e: e / np.linalg.norm(e, axis=1, keepdims=True)  # noqa: E731
    X = np.concatenate([unit(z[f"emb{b:g}"]) for b in X_BOXES], 1)
    return pd.DataFrame(X, index=pd.MultiIndex.from_arrays([z["idx"], z["kind"], z["k"]]))


# ----------------------------------------------------------------------------- stage 1: the probe, as fm_probe.py
def stage_probe():
    import eval_cbm as E
    import fm_probe as P
    _, ck = E.load("cbm")
    val_p = set(ck["val_patients"])
    Rtr = [json.loads(l) for l in open(ROOT / "train" / "index.jsonl")]
    Fm = feats("train")
    sc = P.StandardScaler().fit(Fm.to_numpy())
    rows, y, g = [], [], []
    for r in Rtr:                                       # verbatim the 'present' rows of fm_probe.Probes
        v = r["patient_id"] in val_p
        for j, L in enumerate(r["lesions"]):
            if L["cy"] is not None:
                rows.append((r["idx"], "lesion", j)), y.append(1), g.append(v)
        for k, c in enumerate(r["cands"]):
            rows.append((r["idx"], "cand", k)), y.append(int(any(c["hits"]))), g.append(v)
        for k in range(len(r.get("rand", []))):
            rows.append((r["idx"], "rand", k)), y.append(0), g.append(v)
    X, y, g = sc.transform(P.rows_for(Fm, rows)), np.array(y), np.array(g)
    m, info = P.fit_logit(X[~g], y[~g], X[g], y[g])
    if not TAG:
        ref = json.load(open(P.F.OUT / "fm_probe.json"))["probe_fits"]["mammofm"]["present"]
        assert info == ref, (info, ref)
    np.savez(probe_path(), mean=sc.mean_, scale=sc.scale_, coef=m.coef_[0], intercept=m.intercept_[0],
             C=info["C"], val_auroc=info["val_auroc"], train_pos_share=float(y[~g].mean()))
    print("probe saved", info, "positive share", round(float(y[~g].mean()), 3))
    if TAG:
        compare_probes()


def probe_path(tag=None):
    return PROBE.with_name(f"present_probe{TAG if tag is None else tag}.npz")


def compare_probes():
    """candidate AUROC on A1's top-20 (mass images, hit vs miss) and image mass vs normal (max over candidates), this
    probe vs the 20 + 40 mm one, on the sets as fm_probe.py keeps them"""
    from sklearn.metrics import roc_auc_score
    import fm_probe as P
    global TAG, X_BOXES
    mine = (TAG, X_BOXES)
    res = {}
    for ds in ("test", "tompei", "dmid", "vindr"):
        R = [json.loads(l) for l in open(ROOT / ds / "index.jsonl")]
        keep = [r for r in R if ds == "test" or (not r["lesions"] and r.get("multiplicity", "Normal") == "Normal") or
                (r.get("multiplicity") == "Single" and len(r["lesions"]) == 1)]
        k20 = {json.loads(l)["idx"]: json.loads(l)["cands"] for l in open(ROOT / ds / "cands_k20.jsonl")}
        keys = [(r["idx"], "cand", k) for r in keep for k in range(len(k20[r["idx"]]))]
        hit = np.array([int(any(k20[i][k]["hits"])) for i, _, k in keys])
        L = {r["idx"]: bool(r["lesions"]) for r in keep}
        les = np.array([L[i] for i, _, _ in keys])
        idx = np.array([i for i, _, _ in keys])
        row = {}
        for name, (tag, boxes) in {"b20_40": ("", (20.0, 40.0)), f"b{'_'.join(f'{b:g}' for b in mine[1])}": mine}.items():
            TAG, X_BOXES = tag, boxes
            pr = np.load(probe_path(tag))
            s = (P.rows_for(feats(ds), keys) - pr["mean"]) / pr["scale"] @ pr["coef"] + float(pr["intercept"])
            r = {"candidate_auroc": round(float(roc_auc_score(hit[les], s[les])), 4)}
            if (~les).any():
                import pandas as pd
                G = pd.DataFrame({"idx": idx, "s": s, "les": les}).groupby("idx").agg(s=("s", "max"), les=("les", "first"))
                r["image_mass_vs_normal_auroc_max"] = round(float(roc_auc_score(G.les, G.s)), 4)
            row[name] = r
        TAG, X_BOXES = mine
        res[ds] = row
        print(ds, row, flush=True)
    json.dump(res, open(outp("probe_compare.json"), "w"), indent=1)


# ----------------------------------------------------------------------------- stage 2: dense maps (fm env)
def stage_maps(splits):
    import torch
    import fm_extract as X
    enc, proj, *_ = X.load_model("mammofm", "cuda")
    pr = np.load(probe_path())
    w = torch.tensor(pr["coef"] / pr["scale"], dtype=torch.float32, device="cuda")
    b = float(pr["intercept"] - (pr["coef"] * pr["mean"] / pr["scale"]).sum())
    for split in splits:
        R = [json.loads(l) for l in open(ROOT / split / "index.jsonl")]
        out = {}
        for n, r in enumerate(R):
            img = np.load(r["frame"])["img"]
            x = torch.from_numpy(X.to_input(img))[None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                fmap = enc.extract_features(x)[0].float()             # (2048, fh, fw) on the turned frame
            out[str(r["idx"])] = np.rot90(cell_logits(fmap, img.shape, proj, w, b), -1).astype(np.float32)
            if n % 200 == 0:
                print(split, n, len(R), flush=True)
        np.savez_compressed(map_path(split), **out)
        print(split, "maps", len(out), flush=True)


def cell_logits(fmap, hw, proj, w, b):
    """Every cell's 20 + 40 mm box mean (fm_extract.pool rule, via a summed-area table) -> probe logit (fh, fw)."""
    import torch
    C, fh, fw = fmap.shape
    h0, w0 = hw
    cy = (np.arange(fh) + 0.5) / fh * w0                               # turned-frame px (height = frame width)
    cx = (np.arange(fw) + 0.5) / fw * h0
    S = torch.zeros(C, fh + 1, fw + 1, device=fmap.device)
    S[:, 1:, 1:] = fmap.cumsum(1).cumsum(2)
    parts = []
    for box in X_BOXES:
        hb = box / 2 / 0.125
        r0 = np.searchsorted(cy, cy - hb, "left"); r1 = np.searchsorted(cy, cy + hb, "right")
        c0 = np.searchsorted(cx, cx - hb, "left"); c1 = np.searchsorted(cx, cx + hb, "right")
        R0, R1 = np.meshgrid(r0, c0, indexing="ij"), np.meshgrid(r1, c1, indexing="ij")
        a, c = (torch.from_numpy(v).to(fmap.device) for v in R0)
        bb, d = (torch.from_numpy(v).to(fmap.device) for v in R1)
        tot = S[:, bb, d] - S[:, a, d] - S[:, bb, c] + S[:, a, c]
        mean = tot / ((bb - a) * (d - c)).float()
        with torch.no_grad():
            e = proj(mean.permute(1, 2, 0).reshape(-1, C))
        parts.append(e / e.norm(dim=1, keepdim=True))
    z = torch.cat(parts, 1) @ w + b
    return z.reshape(fh, fw).cpu().numpy()


X_BOXES, TAG = (20.0, 40.0), ""


# ----------------------------------------------------------------------------- stage 3: calibrate + check
def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def pixels(split, keep):
    """Per image: (idx, is_mass, logit p on the 1 mm breast grid, lesion label) for the kept records."""
    import cv2
    Z = np.load(map_path(split))
    rows = []
    for r in keep:
        f = np.load(r["frame"])
        h, w = f["img"].shape
        hd, wd = max(1, h // DS), max(1, w // DS)
        bm = cv2.resize(f["breast"].astype(np.float32), (wd, hd), interpolation=cv2.INTER_AREA) >= 0.5
        les = f["lesions"].any(0) if len(f["lesions"]) else np.zeros((h, w), bool)
        y = cv2.resize(les.astype(np.float32), (wd, hd), interpolation=cv2.INTER_AREA) >= 0.5
        p = cv2.resize(1 / (1 + np.exp(-Z[str(r["idx"])].astype(np.float64))), (wd, hd), interpolation=cv2.INTER_LINEAR)
        rows.append((r["idx"], r["patient_id"], bool(r["lesions"]), logit(p[bm]), y[bm]))
    return rows


def fit_calibrator(rows, name):
    from sklearn.isotonic import IsotonicRegression
    L = np.concatenate([r[3] for r in rows])
    Y = np.concatenate([r[4] for r in rows])
    i = np.clip(np.digitize(L, EDGES) - 1, 0, len(EDGES) - 2)
    n = np.bincount(i, minlength=len(EDGES) - 1)
    k = np.bincount(i, weights=Y, minlength=len(EDGES) - 1)
    ok = n > 0
    xb = (np.bincount(i, weights=L, minlength=len(EDGES) - 1)[ok] / n[ok])
    iso = IsotonicRegression(increasing=True, y_min=EPS, y_max=1 - EPS, out_of_bounds="clip")
    iso.fit(xb, k[ok] / n[ok], sample_weight=n[ok])
    xs, ys = iso.X_thresholds_, iso.y_thresholds_
    mass = [r for r in rows if r[2]]
    f_les = float(np.mean([r[4].mean() for r in mass]))                   # lesion share of a mass image's breast
    pi_cal = float(Y.mean())
    views = {v: {"prevalence": p, "pi_pix": p * f_les, "post_shift": float(logit(p * f_les) - logit(pi_cal))}
             for v, p in VIEWS.items()}
    return {"name": name, "model": "Mammo-FM (frozen) + CBIS mass-present probe (scripts/fm/fm_heatmap.py)",
            "grid_mm": 1.0, "n_images": len(rows), "n_mass_images": len(mass), "n_px": int(len(Y)),
            "n_lesion_px": int(Y.sum()), "pi_pix_cal": pi_cal, "f_lesion_share": f_les,
            "image_prevalence_cal": len(mass) / len(rows), "iso_x": xs.tolist(), "iso_y": ys.tolist(), "views": views}


def apply(cal, L, prevalence):
    q = np.interp(L, cal["iso_x"], cal["iso_y"])
    shift = logit(prevalence * cal["f_lesion_share"]) - logit(cal["pi_pix_cal"])
    return 1 / (1 + np.exp(-(logit(q) + shift)))


BINS = np.array([0, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0001])


def check(rows, q_of, rng):
    """Pixel O/E, ECE, reliability bins, pixel AP; image mass vs normal AUROC of max q; patient bootstrap CI of O/E."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    Q = [q_of(r[3]) for r in rows]
    q, y = np.concatenate(Q), np.concatenate([r[4] for r in rows])
    b = np.clip(np.digitize(q, BINS) - 1, 0, len(BINS) - 2)
    n = np.bincount(b, minlength=len(BINS) - 1)
    mq = np.bincount(b, weights=q, minlength=len(BINS) - 1) / np.maximum(n, 1)
    my = np.bincount(b, weights=y, minlength=len(BINS) - 1) / np.maximum(n, 1)
    o, e = np.array([r[4].sum() for r in rows], float), np.array([qq.sum() for qq in Q])
    pids = np.array([r[1] for r in rows])
    up = np.unique(pids)
    G = {p: np.flatnonzero(pids == p) for p in up}
    bs = []
    for _ in range(1000):
        ix = np.concatenate([G[p] for p in rng.choice(up, len(up))])
        bs.append(o[ix].sum() / max(e[ix].sum(), 1e-9))
    res = {"n_images": len(rows), "n_mass_images": int(sum(r[2] for r in rows)), "n_px": int(len(y)),
           "lesion_px_share": round(float(y.mean()), 5), "mean_q": round(float(q.mean()), 5),
           "O_over_E": round(float(o.sum() / e.sum()), 3), "O_over_E_ci": np.percentile(bs, [2.5, 97.5]).round(3).tolist(),
           "ECE": round(float((n / n.sum() * np.abs(mq - my)).sum()), 5),
           "pixel_AP": round(float(average_precision_score(y, q)), 4),
           "reliability": [{"bin": [float(BINS[i]), float(min(BINS[i + 1], 1))], "n": int(n[i]),
                            "mean_q": round(float(mq[i]), 5), "lesion_rate": round(float(my[i]), 5)}
                           for i in range(len(n)) if n[i]]}
    lab = [r[2] for r in rows]
    if 0 < sum(lab) < len(lab):
        res["image_mass_vs_normal_auroc_maxq"] = round(float(roc_auc_score(lab, [qq.max() for qq in Q])), 4)
    return res


def stage_calib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    R = {s: [json.loads(l) for l in open(ROOT / s / "index.jsonl")] for s in SPLITS}
    clean = lambda rs: [r for r in rs if (not r["lesions"] and r.get("multiplicity", "Normal") == "Normal") or  # noqa: E731
                        (r.get("multiplicity") == "Single" and len(r["lesions"]) == 1)]
    sets = {"vindr_train": ("vindr", [r for r in R["vindr"] if vsplit(r) == "training"]),
            "vindr_test": ("vindr", [r for r in R["vindr"] if vsplit(r) == "test"]),
            "inbreast_cal": ("inbreast", [r for r in R["inbreast"] if r["ib_split"] == "cal"]),
            "inbreast_holdout": ("inbreast", [r for r in R["inbreast"] if r["ib_split"] == "holdout"]),
            "tompei_clean": ("tompei", clean(R["tompei"])), "dmid_clean": ("dmid", clean(R["dmid"])),
            "cbis_test_masses": ("test", R["test"])}
    PX = {k: pixels(s, keep) for k, (s, keep) in sets.items()}
    cals = {"vindr": fit_calibrator(PX["vindr_train"], "VinDr-Mammo official training split"),
            "inbreast": fit_calibrator(PX["inbreast_cal"], "INbreast 'cal' half")}
    for k, c in cals.items():
        json.dump(c, open(outp(f"calibrators_mammofm_{k}.json"), "w"))
    pr = np.load(probe_path())
    res = {"probe": {"C": float(pr["C"]), "val_auroc": float(pr["val_auroc"]), "train_pos_share": float(pr["train_pos_share"])},
           "calibrators": {k: {x: c[x] for x in c if x not in ("iso_x", "iso_y")} for k, c in cals.items()}, "checks": {}}
    for k, rows in PX.items():
        prev = sum(r[2] for r in rows) / len(rows)
        out = {"own_image_prevalence": round(prev, 4), "uncalibrated": check(rows, lambda L: 1 / (1 + np.exp(-L)), rng)}
        for c, cal in cals.items():
            out[f"cal_{c}"] = check(rows, lambda L, cal=cal: apply(cal, L, prev), rng)
        res["checks"][k] = out
        print(k, {m: (out[m]["O_over_E"], out[m]["ECE"], out[m]["pixel_AP"]) for m in out if m != "own_image_prevalence"}, flush=True)
    res["boxes_mm"] = list(X_BOXES)
    json.dump(res, open(outp("results.json"), "w"), indent=1)

    names = ["vindr_test", "inbreast_holdout", "tompei_clean", "dmid_clean"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, c in zip(axs, cals):
        for k in names + [{"vindr": "vindr_train", "inbreast": "inbreast_cal"}[c]]:
            rb = res["checks"][k][f"cal_{c}"]["reliability"]
            x = [b["mean_q"] for b in rb if b["n"] > 200]
            y = [b["lesion_rate"] for b in rb if b["n"] > 200]
            ax.plot(x, y, "o-" if "train" not in k and "cal" != k[-3:] else "s--", ms=4,
                    label=f"{k} (O/E {res['checks'][k][f'cal_{c}']['O_over_E']:.2f})")
        ax.plot([1e-4, 1], [1e-4, 1], "k:", lw=1)
        ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(1e-4, 1), ax.set_ylim(1e-4, 1)
        ax.set_title(f"Mammo-FM map, calibrated on {cals[c]['name']}", fontsize=9)
        ax.set_xlabel("calibrated pixel p (1 mm grid)")
        ax.legend(fontsize=7)
    axs[0].set_ylabel("observed lesion-pixel rate")
    fig.text(0.01, 0.005, "Each set scored at its own mass-image share; bins with > 200 pixels.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(outp("reliability.png"), dpi=150)
    examples(R, cals)


def examples(R, cals):
    """Calibrated p10 maps on three mass images (VinDr test with its calibrator; TOMPEI, DMID with INbreast's).
    No INbreast image is drawn (licence)."""
    import cv2
    import matplotlib.pyplot as plt
    picks = [("vindr", "vindr", lambda r: vsplit(r) == "test"), ("tompei", "inbreast", lambda r: True),
             ("dmid", "inbreast", lambda r: True)]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, (split, c, ok) in zip(axs, picks):
        r = next(r for r in R[split] if r.get("multiplicity") == "Single" and len(r["lesions"]) == 1 and ok(r)
                 and 8 <= r["lesions"][0]["r_eq_mm"] <= 15)
        f = np.load(r["frame"])
        img, bm, les = f["img"], f["breast"], f["lesions"][0]
        z = np.load(map_path(split))[str(r["idx"])]
        p = cv2.resize(1 / (1 + np.exp(-z.astype(np.float64))), img.shape[::-1], interpolation=cv2.INTER_LINEAR)
        q = np.where(bm, apply(cals[c], logit(p), 0.10), np.nan)
        ax.imshow(img, cmap="gray")
        im = ax.imshow(q, cmap="inferno", alpha=0.55, vmin=0, vmax=max(0.3, np.nanmax(q)))
        ax.contour(les, [0.5], colors="cyan", linewidths=1)
        ax.set_title(f"{split}: max p {np.nanmax(q):.2f} (calibrator {c}, p10)", fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.03)
    fig.text(0.01, 0.01, "Cyan = annotated mass. Chest wall on top. p = calibrated lesion probability per pixel at a "
             "declared 10 % image prevalence.", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(outp("examples.png"), dpi=130)


def vsplit(r):
    return r.get("vindr_split") or VSPLIT.get(r["image"])


VSPLIT = {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["probe", "maps", "calib"], required=True)
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--boxes", default="20,40", help="pooling boxes in mm (5,10 = the small-box variant, 2026-10-14)")
    ap.add_argument("--tag", default="", help="suffix for probe, maps and outputs (e.g. _b5_10)")
    a = ap.parse_args()
    X_BOXES, TAG = tuple(float(b) for b in a.boxes.split(",")), a.tag
    if a.stage == "probe":
        stage_probe()
    elif a.stage == "maps":
        stage_maps(a.splits.split(","))
    else:
        recs = json.load(open("/data/1TB/breasts/vindr-mammo/derived/records.json"))
        VSPLIT.update({r["image"]: r["vindr_split"] for r in recs})
        stage_calib()
