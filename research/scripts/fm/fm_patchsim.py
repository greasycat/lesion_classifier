# purpose:     patchify a mammogram with frozen Mammo-FM and look at how patches resemble each other: each breast patch's
#              oddness against the rest of its own breast, its cosine to a CBIS lesion prototype, and the pairwise
#              similarity distribution (lesion-lesion / lesion-background / background-background), compared with the
#              calibrated Mammo-FM lesion heatmap (../fm_heatmap/); patches made two ways: final-map cells of one
#              whole-image pass, and 10 mm crops encoded one by one
# expectation: (set before scoring; sets changed to CBIS Mass-Test + 100 M-SYNTH on user request before any result) oddness is a weak, label-free lesion signal: per-image Spearman with the calibrated
#              map ~0.1-0.4, lesion-patch AUROC ~0.6-0.75, below the map (~0.9); the prototype cosine sits closer to the
#              map (it is nearly a probe direction); lesion-background pairs less similar than background-background;
#              crops encoded alone (out of the model's whole-breast distribution) weaker than cells on every measure
# created:     2026-10-20
"""User request 2026-10-20: "patchify an image then compute the distribution of similarity of patches and compare that
with the calibrated heatmap"; choices: similarity to the rest of the breast + to a lesion prototype + the pairwise
distribution; patches as cells and as crops. Nothing is trained; the prototypes are means of CBIS Mass-Training
embeddings (no fitted weights).

Patches (all unit-normalised 512-d Mammo-FM embeddings, fm_extract.py input and projection):
- cell:  each final-map cell alone (~3 x 2 mm on a 29 x 48 grid in the frame's orientation = the heatmap's grid).
- box10: the mean of the cells within a 10 mm box around each cell (fm_extract.pool rule), same grid.
- crop:  10 mm tiles of the frame (stride 10 mm, >= 50 % breast), each turned like to_input, scaled with the frame's
         min-max, resized to 256 x 256 and encoded alone (final map mean, projection). 256 px is ~3x the scale the
         tile has inside the whole-image input, so the encoder's 8 x 8 final map is not degenerate.
Breast patch: >= 50 % breast pixels. Lesion patch: >= 50 % lesion pixels or holds a lesion centre.

Scores per breast patch (higher = more lesion-like):
- odd_mean: 1 - mean cosine to all other breast patches of the image.
- odd_knn:  1 - mean cosine to its 10 most similar patches farther than 20 mm (so a lesion's own neighbours, which
            share its box, do not count; PatchCore-style).
- proto:    cosine to the CBIS Mass-Training lesion prototype (mean of lesion-centre embeddings, same patch mode).
- contrast: proto - cosine to the background prototype (mean of the random breast points).
Pairwise: per image, histograms of all breast-patch pair cosines by pair type (LL / LB / BB).

Compared with: the calibrated Mammo-FM maps of ../fm_heatmap/ (20 + 40 mm and 5 + 10 mm probes; INbreast calibrator,
each set at its own mass-image share); cells
take the map value of their own cell, crops the mean calibrated 1 mm pixel p over the tile.

Sets (user, 2026-10-20: "do CBIS only and an 100 MSYNTH subset"): CBIS Mass-Test (all 348 images, masses only, so no
mass vs normal; prototypes from Mass-Training patients) and 100 M-SYNTH test phantom images (seeded draw at the set's
2:1 mass : normal share). The two probe maps are recomputed here in the same pass (fm_heatmap.cell_logits; no M-SYNTH
map existed; on CBIS checked against ../fm_heatmap's cell maps), calibrated with the INbreast calibrators (outline-
style masks on both sets).

Run:  cd research && /data/1TB/envs/fm/bin/python scripts/fm/fm_patchsim.py --stage extract
      uv run --project .. --with scikit-learn --with pandas --with matplotlib --with scipy python scripts/fm/fm_patchsim.py --stage eval
Out:  scores on the data drive (/data/1TB/breasts/cbis-ddsm/derived/fm_r1/mammofm/patchsim/); experiments/fm_patchsim/
      {results.json, pairwise.png, examples.png}
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path("/data/1TB/breasts/cbis-ddsm/derived/cbm_r1")
FMD = Path("/data/1TB/breasts/cbis-ddsm/derived/fm_r1")
DATA = FMD / "mammofm" / "patchsim"
OUT = HERE.parents[1] / "experiments" / "fm_patchsim"
VINDR = Path("/data/1TB/breasts/vindr-mammo/derived/records.json")
SPLITS = ("test", "msynth")
N_MSYNTH = 100
MAPS = {"map20_40": ("", (20.0, 40.0)), "map5_10": ("_b5_10", (5.0, 10.0))}
MODES = ("cell", "box10", "crop")
SCORES = ("odd_mean", "odd_knn", "proto", "contrast")
PX, TILE_MM, CROP_IN, KNN, EXCL_MM = 0.125, 10.0, 256, 10, 20.0
HBINS = np.linspace(-1, 1, 201)
PAIRS = ("LL", "LB", "BB")
CAL = {"test": "inbreast", "msynth": "inbreast"}
LIMIT = 0


def records(split):
    R = [json.loads(l) for l in open(ROOT / split / "index.jsonl")]
    if split == "vindr":
        V = {r["image"]: r["vindr_split"] for r in json.load(open(VINDR))}
        R = [r for r in R if (r.get("vindr_split") or V.get(r["image"])) == "test"]
    elif split == "msynth":
        rng = np.random.default_rng(0)
        mass, norm = [r for r in R if r["lesions"]], [r for r in R if not r["lesions"]]
        k = round(N_MSYNTH * len(mass) / len(R))
        pick = set(rng.choice([r["idx"] for r in mass], k, replace=False)) | \
            set(rng.choice([r["idx"] for r in norm], N_MSYNTH - k, replace=False))
        R = [r for r in R if r["idx"] in pick]
    elif split not in ("train", "test"):
        R = [r for r in R if (not r["lesions"] and r.get("multiplicity", "Normal") == "Normal") or
             (r.get("multiplicity") == "Single" and len(r["lesions"]) == 1)]
    if LIMIT:                                                          # smoke test: a few mass and normal images
        R = [r for r in R if r["lesions"]][:LIMIT] + [r for r in R if not r["lesions"]][:LIMIT]
    return R


def centres(r):
    return [(L["cy"], L["cx"]) for L in r["lesions"] if L["cy"] is not None]


# ----------------------------------------------------------------------------- stage 1: embeddings + scores (fm env)
def grid_embed(fmap, proj, hw, box):
    """(gh, gw, 512) unit embeddings on the frame-oriented grid; box 0 = the cell alone, else the mean of the cells within
    a box (mm) around each cell (fm_extract.pool rule via a summed-area table, as fm_heatmap.cell_logits)."""
    import torch
    C, fh, fw = fmap.shape
    if box == 0:
        m = fmap.permute(1, 2, 0)
    else:
        h0, w0 = hw
        cy = (np.arange(fh) + 0.5) / fh * w0
        cx = (np.arange(fw) + 0.5) / fw * h0
        S = torch.zeros(C, fh + 1, fw + 1, device=fmap.device)
        S[:, 1:, 1:] = fmap.cumsum(1).cumsum(2)
        hb = box / 2 / PX
        r0, r1 = np.searchsorted(cy, cy - hb, "left"), np.searchsorted(cy, cy + hb, "right")
        c0, c1 = np.searchsorted(cx, cx - hb, "left"), np.searchsorted(cx, cx + hb, "right")
        a, c = (torch.from_numpy(v).to(fmap.device) for v in np.meshgrid(r0, c0, indexing="ij"))
        b, d = (torch.from_numpy(v).to(fmap.device) for v in np.meshgrid(r1, c1, indexing="ij"))
        m = ((S[:, b, d] - S[:, a, d] - S[:, b, c] + S[:, a, c]) / ((b - a) * (d - c)).float()).permute(1, 2, 0)
    with torch.no_grad():
        e = proj(m.reshape(-1, C)).reshape(fh, fw, -1)
    e = e / e.norm(dim=-1, keepdim=True)
    return torch.rot90(e, -1, (0, 1))                                  # turned grid -> frame orientation, as the maps


def grid_masks(f, r, gh, gw):
    """breast / lesion flags on the frame grid (shares by area resampling) and cell-centre coordinates in mm"""
    h, w = f["img"].shape
    br = cv2.resize(f["breast"].astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) >= 0.5
    les = f["lesions"].any(0) if len(f["lesions"]) else np.zeros((h, w), bool)
    ly = cv2.resize(les.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) >= 0.5
    for cy, cx in centres(r):
        ly[min(int(cy / h * gh), gh - 1), min(int(cx / w * gw), gw - 1)] = True
    br |= ly
    yy, xx = np.meshgrid((np.arange(gh) + 0.5) / gh * h * PX, (np.arange(gw) + 0.5) / gw * w * PX, indexing="ij")
    return br, ly, np.stack([yy, xx], -1)


def tiles(f, r):
    """10 mm tiles with >= 50 % breast: (y0, x0) frame px, lesion flag"""
    h, w = f["img"].shape
    T = int(round(TILE_MM / PX))
    les = f["lesions"].any(0) if len(f["lesions"]) else None
    out = []
    for y0 in range(0, h - T + 1, T):
        for x0 in range(0, w - T + 1, T):
            if f["breast"][y0:y0 + T, x0:x0 + T].mean() < 0.5:
                continue
            ly = les is not None and les[y0:y0 + T, x0:x0 + T].mean() >= 0.5
            ly = ly or any(y0 <= cy < y0 + T and x0 <= cx < x0 + T for cy, cx in centres(r))
            out.append((y0, x0, bool(ly)))
    return out


def crop_input(img, y, x, lo, hi):
    """a 10 mm crop centred at frame (y, x), turned and normalised like fm_extract.to_input, at CROP_IN x CROP_IN"""
    import fm_extract as X
    T = int(round(TILE_MM / PX))
    h, w = img.shape
    y0, x0 = int(np.clip(y - T // 2, 0, h - T)), int(np.clip(x - T // 2, 0, w - T))
    a = np.rot90(img[y0:y0 + T, x0:x0 + T], 1).astype(np.float32)
    a = cv2.resize(np.ascontiguousarray(a), (CROP_IN, CROP_IN), interpolation=cv2.INTER_LINEAR)
    a = (a - lo) / max(hi - lo, 1e-6)
    return np.repeat(((a - X.MEAN) / X.STD)[None], 3, 0)


def encode_crops(enc, proj, img, pts, bs=96):
    import torch
    lo, hi = float(img.min()), float(img.max())
    out = []
    for i in range(0, len(pts), bs):
        x = torch.from_numpy(np.stack([crop_input(img, y, x_, lo, hi) for y, x_ in pts[i:i + bs]])).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            fm = enc.extract_features(x).float().mean((2, 3))
        with torch.no_grad():
            e = proj(fm)
        out.append(e / e.norm(dim=1, keepdim=True))
    return torch.cat(out) if out else torch.zeros(0, 512, device="cuda")


def scores(U, xy, P):
    """U (n, 512) unit, xy (n, 2) mm -> per-patch scores and the cosine matrix"""
    import torch
    S = U @ U.T
    n = len(U)
    odd_mean = 1 - (S.sum(1) - 1) / max(n - 1, 1)
    far = torch.cdist(xy, xy) >= EXCL_MM
    S2 = S.masked_fill(~far, float("nan"))
    k = min(KNN, n)
    top = torch.nan_to_num(S2, nan=-9).topk(k, 1).values
    top = top.masked_fill(top < -2, float("nan"))
    odd_knn = 1 - top.nanmean(1)
    pc, pb = U @ P["les"], U @ P["bg"]
    return {"odd_mean": odd_mean, "odd_knn": odd_knn, "proto": pc, "contrast": pc - pb}, S


def pair_hist(S, y):
    """histograms of the upper-triangle cosines by pair type"""
    iu = np.triu_indices(len(y), 1)
    s = S.cpu().numpy()[iu]
    a, b = y[iu[0]], y[iu[1]]
    return np.stack([np.histogram(s[m], HBINS)[0] for m in (a & b, a ^ b, ~a & ~b)]).astype(np.int32)


def stage_extract():
    import torch
    import fm_extract as X
    import fm_heatmap as H
    enc, proj, *_ = X.load_model("mammofm", "cuda")
    DATA.mkdir(parents=True, exist_ok=True)
    probes = {}
    for name, (tag, _) in MAPS.items():
        pr = np.load(H.probe_path(tag))
        probes[name] = (torch.tensor(pr["coef"] / pr["scale"], dtype=torch.float32, device="cuda"),
                        float(pr["intercept"] - (pr["coef"] * pr["mean"] / pr["scale"]).sum()))

    # prototypes: CBIS Mass-Training lesion centres and random breast points, per patch mode
    V = {m: {"les": [], "bg": []} for m in MODES}
    for n, r in enumerate(records("train")):
        f = np.load(r["frame"])
        img = f["img"]
        x = torch.from_numpy(X.to_input(img))[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            fmap = enc.extract_features(x)[0].float()
        G = {"cell": grid_embed(fmap, proj, img.shape, 0), "box10": grid_embed(fmap, proj, img.shape, TILE_MM)}
        gh, gw = G["cell"].shape[:2]
        h, w = img.shape
        pts = {"les": centres(r), "bg": [(c["y"], c["x"]) for c in r.get("rand", [])]}
        for kind, P in pts.items():
            for m in ("cell", "box10"):
                V[m][kind] += [G[m][min(int(y / h * gh), gh - 1), min(int(x_ / w * gw), gw - 1)] for y, x_ in P]
            if P:
                V["crop"][kind] += list(encode_crops(enc, proj, img, P))
        if n % 200 == 0:
            print("train", n, flush=True)
    unit = lambda v: v / v.norm()  # noqa: E731
    PROTO = {m: {k: unit(torch.stack(v).mean(0)) for k, v in d.items()} for m, d in V.items()}
    np.savez(DATA / "prototypes.npz", **{f"{m}_{k}": PROTO[m][k].cpu().numpy() for m in MODES for k in ("les", "bg")},
             **{f"n_{m}_{k}": len(V[m][k]) for m in MODES for k in ("les", "bg")})
    print("prototypes", {m: (len(V[m]["les"]), len(V[m]["bg"])) for m in MODES}, flush=True)

    for split in SPLITS:
        cells = {k: [] for k in ("idx", "i", "j", "lesion")} | {f"{m}_{s}": [] for m in ("cell", "box10") for s in SCORES}
        tl = {k: [] for k in ("idx", "y0", "x0", "gi", "gj", "lesion", "xmode_cos")} | {f"crop_{s}": [] for s in SCORES}
        hist = {m: [] for m in MODES}
        img_idx, maps = [], {m: {} for m in MAPS}
        R = records(split)
        for n, r in enumerate(R):
            f = np.load(r["frame"])
            img = f["img"]
            h, w = img.shape
            x = torch.from_numpy(X.to_input(img))[None].cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                fmap = enc.extract_features(x)[0].float()
            G = {"cell": grid_embed(fmap, proj, img.shape, 0), "box10": grid_embed(fmap, proj, img.shape, TILE_MM)}
            gh, gw = G["cell"].shape[:2]
            for name, (_, boxes) in MAPS.items():
                H.X_BOXES = boxes
                maps[name][str(r["idx"])] = np.rot90(H.cell_logits(fmap, img.shape, proj, *probes[name]), -1).astype(np.float32)
            br, ly, xy = grid_masks(f, r, gh, gw)
            ii, jj = np.nonzero(br)
            y = ly[ii, jj]
            xyt = torch.from_numpy(xy[ii, jj]).float().cuda()
            cells["idx"].append(np.full(len(ii), r["idx"])), cells["i"].append(ii), cells["j"].append(jj)
            cells["lesion"].append(y)
            for m in ("cell", "box10"):
                sc, S = scores(G[m][ii, jj], xyt, PROTO[m])
                for s in SCORES:
                    cells[f"{m}_{s}"].append(sc[s].cpu().numpy())
                hist[m].append(pair_hist(S, y))

            T = tiles(f, r)
            half = int(round(TILE_MM / PX)) // 2
            ctr = [(y0 + half, x0 + half) for y0, x0, _ in T]
            U = encode_crops(enc, proj, img, ctr)
            yt = np.array([t[2] for t in T], bool)
            sc, S = scores(U, torch.tensor(ctr, dtype=torch.float32, device="cuda") * PX, PROTO["crop"])
            gi = np.array([min(int(cy / h * gh), gh - 1) for cy, _ in ctr], int)
            gj = np.array([min(int(cx / w * gw), gw - 1) for _, cx in ctr], int)
            nb = G["box10"][torch.from_numpy(gi).cuda(), torch.from_numpy(gj).cuda()]
            tl["gi"].append(gi), tl["gj"].append(gj)
            tl["idx"].append(np.full(len(T), r["idx"])), tl["lesion"].append(yt)
            tl["y0"].append(np.array([t[0] for t in T], int)), tl["x0"].append(np.array([t[1] for t in T], int))
            tl["xmode_cos"].append((U * nb).sum(1).cpu().numpy())
            for s in SCORES:
                tl[f"crop_{s}"].append(sc[s].cpu().numpy())
            hist["crop"].append(pair_hist(S, yt))
            img_idx.append(r["idx"])
            if n % 200 == 0:
                print(split, n, len(R), flush=True)
        cat = lambda d, p: {f"{p}{k}": np.concatenate(v) for k, v in d.items()}  # noqa: E731
        np.savez_compressed(DATA / f"{split}.npz", img_idx=np.array(img_idx), **cat(cells, "cell__"), **cat(tl, "tile__"),
                            **{f"hist_{m}": np.stack(v) for m, v in hist.items()})
        for name, M in maps.items():
            np.savez_compressed(DATA / f"{split}_{name}.npz", **M)
        print(split, "done", len(img_idx), flush=True)


# ----------------------------------------------------------------------------- stage 2: compare with the map
def stage_eval():
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    import fm_heatmap as H
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    cals = {c: json.load(open(H.OUT / f"calibrators_mammofm_{c}{t}.json")) for c in ("inbreast", "vindr") for t in ("",)}
    cals_s = {c: json.load(open(H.OUT / f"calibrators_mammofm_{c}_b5_10.json")) for c in ("inbreast", "vindr")}
    res = {"settings": {"tile_mm": TILE_MM, "crop_input_px": CROP_IN, "knn": KNN, "knn_exclusion_mm": EXCL_MM,
                        "prototype_counts": {k: int(v) for k, v in np.load(DATA / "prototypes.npz").items() if k.startswith("n_")}},
           "sets": {}}
    for split in SPLITS:
        R = {r["idx"]: r for r in records(split)}
        Z = np.load(DATA / f"{split}.npz")
        prev = float(np.mean([bool(r["lesions"]) for r in R.values()]))
        maps = {"map20_40": (np.load(DATA / f"{split}_map20_40.npz"), cals[CAL[split]]),
                "map5_10": (np.load(DATA / f"{split}_map5_10.npz"), cals_s[CAL[split]])}
        if split == "test":                                     # same maps as ../fm_heatmap's cell maps?
            for name, (tag, _) in MAPS.items():
                ref = np.load(FMD / "mammofm" / "heatmap" / f"test{tag}.npz")
                d = max(float(np.abs(maps[name][0][k] - ref[k]).max()) for k in maps[name][0].files)
                print("map check", name, "max |logit diff| vs fm_heatmap", round(d, 4), flush=True)
                res.setdefault("map_check_vs_fm_heatmap_max_abs_logit_diff", {})[name] = round(d, 4)
        C = pd.DataFrame({k[6:]: Z[k] for k in Z.files if k.startswith("cell__")})
        for name, (M, cal) in maps.items():                     # each cell's own calibrated map value
            C[name] = np.concatenate([H.apply(cal, M[str(i)][g.i.to_numpy(), g.j.to_numpy()].astype(np.float64), prev)
                                      for i, g in C.groupby("idx", sort=False)])
        T = pd.DataFrame({k[6:]: Z[k] for k in Z.files if k.startswith("tile__")})
        for name, (M, cal) in maps.items():                     # mean calibrated 1 mm pixel p over each tile
            vals = []
            for i, g in T.groupby("idx", sort=False):
                hh, ww = np.load(R[i]["frame"])["img"].shape
                p = cv2.resize(1 / (1 + np.exp(-M[str(i)].astype(np.float64))), (ww // H.DS, hh // H.DS),
                               interpolation=cv2.INTER_LINEAR)
                q = H.apply(cal, H.logit(p), prev)
                t = int(TILE_MM)
                vals.append([q[y0 // H.DS:y0 // H.DS + t, x0 // H.DS:x0 // H.DS + t].mean()
                             for y0, x0 in zip(g.y0, g.x0)])
            T[name] = np.concatenate(vals)
        for D in (C, T):
            D["patient"] = [R[i]["patient_id"] for i in D.idx]
            D["mass_img"] = [bool(R[i]["lesions"]) for i in D.idx]

        out = {"n_images": len(R), "n_mass_images": int(sum(bool(r["lesions"]) for r in R.values())),
               "mass_image_share": round(prev, 4), "calibrator": CAL[split],
               "n_patches": {"cell": len(C), "crop": len(T)}, "scores": {}}
        cols = {"cell": [f"cell_{s}" for s in SCORES] + [f"box10_{s}" for s in SCORES] + list(maps),
                "crop": [f"crop_{s}" for s in SCORES] + list(maps)}
        for grid, D in (("cell", C), ("crop", T)):
            for col in cols[grid]:
                out["scores"][f"{grid}:{col}"] = metrics(D, col, list(maps), rng, spearmanr, roc_auc_score)
            print(split, grid, {c: (out["scores"][f"{grid}:{c}"]["lesion_patch_auroc"],
                                    out["scores"][f"{grid}:{c}"]["hit_at_1"]) for c in cols[grid]}, flush=True)

        out["pairwise"] = {}
        for m in MODES:
            Hm = Z[f"hist_{m}"]                                 # (n_images, 3, bins)
            mids = (HBINS[1:] + HBINS[:-1]) / 2
            mass = np.array([bool(R[i]["lesions"]) for i in Z["img_idx"]])
            pw = {}
            for k, pt in enumerate(PAIRS):
                h = Hm[mass, k].sum(0) if pt != "BB" else Hm[:, k].sum(0)
                pw[pt] = {"n_pairs": int(h.sum()), "mean_cos": round(float((h * mids).sum() / max(h.sum(), 1)), 4),
                          "quantiles_5_50_95": [round(float(mids[np.searchsorted(np.cumsum(h), q * h.sum())]), 3)
                                                for q in (0.05, 0.5, 0.95)] if h.sum() else None}
            bb_norm = Hm[~mass, 2].sum(0)
            allp = Hm.sum(1)                                    # every pair of an image, per image
            mu = (allp * mids).sum(1) / np.maximum(allp.sum(1), 1)
            sd = np.sqrt(np.maximum((allp * mids ** 2).sum(1) / np.maximum(allp.sum(1), 1) - mu ** 2, 0))
            if 0 < mass.sum() < len(mass):
                pw["BB_normal_images_mean_cos"] = round(float((bb_norm * mids).sum() / max(bb_norm.sum(), 1)), 4)
                pw["image_mass_vs_normal_auroc"] = {"mean_pair_cos_low": round(float(roc_auc_score(mass, -mu)), 4),
                                                    "pair_cos_sd_high": round(float(roc_auc_score(mass, sd)), 4)}
            out["pairwise"][m] = pw
            np.save(DATA / f"{split}_pairhist_{m}.npy", np.stack([Hm[mass, 0].sum(0), Hm[mass, 1].sum(0),
                                                                    Hm[mass, 2].sum(0), bb_norm]))
        J = T.merge(C[["idx", "i", "j", "box10_odd_knn", "box10_proto"]], left_on=["idx", "gi", "gj"],
                    right_on=["idx", "i", "j"], how="left")
        rho = lambda a, b: np.nanmedian([spearmanr(g[a], g[b], nan_policy="omit")[0]  # noqa: E731
                                         for _, g in J.groupby("idx") if g[b].notna().sum() > 5])
        out["crop_vs_box10"] = {
            "cos_same_place_median_iqr": np.percentile(T.xmode_cos, [50, 25, 75]).round(3).tolist(),
            "per_image_spearman_median": {"odd_knn": round(float(rho("crop_odd_knn", "box10_odd_knn")), 3),
                                          "proto": round(float(rho("crop_proto", "box10_proto")), 3)}}
        res["sets"][split] = out
    json.dump(res, open(OUT / "results.json", "w"), indent=1)
    figures(res)


def stage_figures():
    figures(json.load(open(OUT / "results.json")))


def metrics(D, col, maps, rng, spearmanr, roc_auc_score):
    """lesion-patch AUROC (mass images, pooled patches), hit@1 and median lesion rank per mass image, image mass vs
    normal (max over patches), per-image Spearman with each calibrated map; patient-bootstrap CIs (500) on the image-level
    numbers"""
    M = D[D.mass_img]
    g = M.groupby("idx")
    top = g.apply(lambda x: bool(x.lesion.to_numpy()[np.argmax(x[col].to_numpy())]))
    rank = g.apply(lambda x: float((x[col] < x[col][x.lesion].max()).mean()) if x.lesion.any() else np.nan)
    I = D.groupby("idx").agg(s=(col, "max"), mass=("mass_img", "first"), patient=("patient", "first"))
    pid = I.patient.to_numpy()
    up = np.unique(pid)
    grp = {p: np.flatnonzero(pid == p) for p in up}
    hit = top.reindex(I.index).to_numpy()
    bs_h, bs_a = [], []
    for _ in range(500):
        ix = np.concatenate([grp[p] for p in rng.choice(up, len(up))])
        h = hit[ix]
        bs_h.append(np.nanmean(h[I.mass.to_numpy()[ix]].astype(float)))
        if 0 < I.mass.to_numpy()[ix].sum() < len(ix):
            bs_a.append(roc_auc_score(I.mass.to_numpy()[ix], I.s.to_numpy()[ix]))
    r = {"lesion_patch_auroc": round(float(roc_auc_score(M.lesion, M[col])), 4),
         "hit_at_1": round(float(top.mean()), 4), "hit_at_1_ci": np.percentile(bs_h, [2.5, 97.5]).round(3).tolist(),
         "lesion_rank_percentile_median": round(float(rank.median()), 4)}
    if I.mass.nunique() == 2:
        r["image_mass_vs_normal_auroc"] = round(float(roc_auc_score(I.mass, I.s)), 4)
        r["image_mass_vs_normal_auroc_ci"] = np.percentile(bs_a, [2.5, 97.5]).round(3).tolist()
    for m in maps:
        if m != col:
            rho = D.groupby("idx").apply(lambda x: spearmanr(x[col], x[m])[0] if len(x) > 5 else np.nan)
            r[f"spearman_vs_{m}_median_iqr"] = np.nanpercentile(rho, [50, 25, 75]).round(3).tolist()
    return r


PAIR_STYLE = {"LL": ("#2a78d6", "-", "lesion-lesion (mass images)"), "LB": ("#eb6834", "-", "lesion-background (mass images)"),
              "BB": ("#1baf7a", "-", "background-background (mass images)"), "BBn": ("#6f6e69", "--", "all pairs, normal images")}


def figures(res):
    """pairwise.png: pair-cosine densities by pair type (set x patch mode); examples.png: one mass image per set, the
    calibrated map next to the label-free scores, all shown as within-breast percentile ranks"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mids = (HBINS[1:] + HBINS[:-1]) / 2
    fig, axs = plt.subplots(len(SPLITS), len(MODES), figsize=(11, 7.5))
    for a, split in enumerate(SPLITS):
        for b, m in enumerate(MODES):
            ax = axs[a, b]
            Hm = np.load(DATA / f"{split}_pairhist_{m}.npy")
            for k, key in enumerate(("LL", "LB", "BB", "BBn")):
                if not Hm[k].sum():
                    continue
                c, ls, lab = PAIR_STYLE[key]
                ax.plot(mids, Hm[k] / max(Hm[k].sum(), 1) / (mids[1] - mids[0]), color=c, ls=ls, lw=2, label=lab)
            ax.set_yticks([])
            ax.set_xlim((0.5, 1.0) if m == "crop" else (-1.0, 1.0))
            for sp in ("top", "right", "left"):
                ax.spines[sp].set_visible(False)
            ax.set_title(f"{split} / {m}", fontsize=9, loc="left")
            if a == len(SPLITS) - 1:
                ax.set_xlabel("cosine between two breast patches of one image")
    hs = {l: h for ax in axs.flat for h, l in zip(*ax.get_legend_handles_labels())}
    axs[0, 0].legend(hs.values(), hs.keys(), fontsize=7, frameon=False, loc="upper left")
    fig.text(0.01, 0.005, "Density per pair type. cell = one final-map cell; box10 = 10 mm box mean around each cell "
             "(neighbouring boxes overlap); crop = 10 mm tile encoded alone (x-axis 0.5-1).", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "pairwise.png", dpi=140)
    plt.close(fig)

    cols = [("map5_10", "calibrated map (5+10 mm)"), ("box10_odd_mean", "box10 oddness (mean)"),
            ("box10_odd_knn", "box10 oddness (kNN)"), ("box10_proto", "box10 lesion prototype"),
            ("crop_odd_mean", "crop oddness (mean)")]
    fig, axs = plt.subplots(len(SPLITS), len(cols), figsize=(15, 6.2), layout="constrained")
    for a, split in enumerate(SPLITS):
        R = {r["idx"]: r for r in records(split)}
        Z = np.load(DATA / f"{split}.npz")
        r = min((r for r in R.values() if len(r["lesions"]) == 1), key=lambda r: abs((r["lesions"][0]["r_eq_mm"] or 0) - 10))
        f = np.load(r["frame"])
        img = f["img"]
        c = Z["cell__idx"] == r["idx"]
        t = Z["tile__idx"] == r["idx"]
        M = np.load(DATA / f"{split}_map5_10.npz")[str(r["idx"])]
        gh, gw = M.shape
        for b, (key, title) in enumerate(cols):
            ax = axs[a, b]
            g = np.full((gh, gw), np.nan) if not key.startswith("crop") else np.full(img.shape, np.nan)
            if key == "map5_10":
                v = M[Z["cell__i"][c], Z["cell__j"][c]]
            else:
                v = Z[f"{'tile' if key.startswith('crop') else 'cell'}__{key}"][t if key.startswith("crop") else c]
            rk = (np.argsort(np.argsort(v)) + 0.5) / len(v)
            if key.startswith("crop"):
                T = int(round(TILE_MM / PX))
                for y0, x0, q in zip(Z["tile__y0"][t], Z["tile__x0"][t], rk):
                    g[y0:y0 + T, x0:x0 + T] = q
            else:
                g[Z["cell__i"][c], Z["cell__j"][c]] = rk
                g = cv2.resize(g, img.shape[::-1], interpolation=cv2.INTER_NEAREST)
            ax.imshow(img, cmap="gray")
            im = ax.imshow(np.ma.masked_invalid(g), cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            ax.contour(f["lesions"][0], [0.5], colors="cyan", linewidths=1)
            ax.axis("off")
            ax.set_title(f"{split}: {title}" if b == 0 else title, fontsize=8)
    fig.colorbar(im, ax=axs, fraction=0.012, label="percentile within the breast")
    fig.text(0.01, 0.01, "Cyan = annotated mass. Chest wall on top. Every panel is ranked within its own breast, so "
             "spatial patterns compare; absolute values do not.", fontsize=8)
    fig.savefig(OUT / "examples.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "eval", "figures"], required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many mass + normal images per set")
    ap.add_argument("--data", default=str(DATA), help="score directory (smoke tests elsewhere)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    LIMIT, DATA, OUT = a.limit, Path(a.data), Path(a.out)
    {"extract": stage_extract, "eval": stage_eval, "figures": stage_figures}[a.stage]()
