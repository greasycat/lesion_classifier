"""Build the real-image candidates viewer (A1 + concept model + Mammo-FM second opinions): site/candidates/* + data ->
site/_build_candidates/ (deployed next to the M-SYNTH viewer, e.g. website/static/candidates/).

Sets: only images whose licence allows redistribution: CBIS-DDSM Mass-Test (TCIA, CC BY 3.0), TOMPEI-CMMD (TCIA,
CC BY 4.0), DMID (figshare 24522883, CC BY 4.0). Not VinDr-Mammo (PhysioNet credentialed) and never INbreast.
Images as research/scripts/fm/fm_probe.py keeps them (CBIS all; TOMPEI / DMID clean single-mass + normals), a fixed
seeded sample per set, mass images stratified by whether A1's and the full fusion's top candidates hit the mass.

Per image: the 0.125 mm breast frame (prep_cbm.py) downsampled for display (JPEG) + breast mask (PNG), mass
outlines; A1's cell logits (recomputed on A's 0.085 mm frame with the frozen A1, checked against the stored
candidate scores); the Mammo-FM probe's cell logits (fm_heatmap.py --stage maps), both the small-box (5 + 10 mm,
default; added 2026-10-14) and the 20 + 40 mm map; Mammo-FM's own top-20 peaks (local maxima) of the small-box map
(same 10 mm separation; scored like A1's candidates, A1's score = its cell at the peak); A1's top-20 candidates with A1's
score, the concept model's mass-present logit and concepts (shape, margin, size; malignancy from the CBIS task head on
the predicted concepts, as fm_probe.py's 'bottleneck'), and both Mammo-FM probe logits (the fusions use the 20 + 40 mm
one, as their weights were fitted). Fusion weights, calibrators
(Mammo-FM: the VinDr and INbreast calibrators, aggregates only; A1 is drawn as raw sigmoid(z), because its M-SYNTH
calibrator flattens real images) go in meta; the browser
calibrates, fuses, ranks and draws. Nothing is fitted here beyond re-deriving fm_probe.py's malignancy head
(deterministic, same rows).

Run:  cd research && PYTHONPATH=../third_party/GMIC uv run --project .. --with pydicom --with scipy \\
        --with scikit-learn --with pandas --with matplotlib python ../site/build_candidates.py [--n 36]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "research" / "scripts" / "cbm"))
sys.path.insert(0, str(REPO / "research" / "scripts" / "fm"))
import eval_cbm as E  # noqa: E402
import fm_eval as F  # noqa: E402
import fm_probe as P  # noqa: E402
import prep_cbm as PC  # noqa: E402
import train_cbm as T  # noqa: E402

OUT = HERE / "_build_candidates"
SETS = {"test": "CBIS-DDSM Mass-Test", "tompei": "TOMPEI-CMMD", "dmid": "DMID"}
LICENCE = {"test": "TCIA CBIS-DDSM, CC BY 3.0", "tompei": "TCIA CMMD / TOMPEI-CMMD, CC BY 4.0",
           "dmid": "DMID (Oza et al. 2024), figshare, CC BY 4.0"}
RESULT_KEY = {"test": "cbis_test", "tompei": "tompei_clean", "dmid": "dmid_clean"}
FMD = Path("/data/1TB/breasts/cbis-ddsm/derived/fm_r1/mammofm")
FMCAL = REPO / "research" / "experiments" / "fm_heatmap"
SMALL, SMALL_BOXES = "_b5_10", (5.0, 10.0)   # small-box probe / map / calibrators (fm_heatmap.py --tag _b5_10)
VIEWS = ("p05", "p10", "p20", "p50")
MAX_W = 1000                # display width cap (px)
CMAPS = ("inferno", "magma", "plasma", "viridis", "turbo", "hot", "jet", "Reds")
SCORERS = {"z": "A1", "pc": "Concept model (mass present)", "probe_small": "Mammo-FM probe (5 + 10 mm)",
           "probe_mammofm": "Mammo-FM probe (20 + 40 mm)",
           "A1+CBM": "A1 + concept", "A1+probe_mammofm": "A1 + Mammo-FM probe",
           "A1+CBM+probe_mammofm": "A1 + concept + Mammo-FM probe"}


def keep_of(ds, R):
    return [r for r in R if ds == "test" or (not r["lesions"] and r.get("multiplicity", "Normal") == "Normal") or
            (r.get("multiplicity") == "Single" and len(r["lesions"]) == 1)]


def cal_entry(shift, xs, ys, post):
    return {"shift": round(float(shift), 5), "post_shift": round(float(post), 5),
            "iso_x": [round(float(x), 4) for x in xs], "iso_y": [float(f"{y:.5g}") for y in ys]}


def calibrators():
    """fm_* = the small-box (5 + 10 mm) map's calibrators, fm2040_* = the 20 + 40 mm map's; A1 is drawn raw (its
    M-SYNTH calibrator flattens real images)"""
    out = {}
    for pre, tag in (("fm", SMALL), ("fm2040", "")):
        for k in ("inbreast", "vindr"):
            c = json.load(open(FMCAL / f"calibrators_mammofm_{k}{tag}.json"))
            out[f"{pre}_{k}"] = {v: cal_entry(0.0, c["iso_x"], c["iso_y"], c["views"][v]["post_shift"]) for v in VIEWS}
    return out


def probe_logits(ds, keys, tag=""):
    """the Mammo-FM mass-present probe at points: 20 + 40 mm (tag '') or the small-box one (tag SMALL)"""
    pr = np.load(FMD / f"present_probe{tag}.npz")
    if tag:
        z = np.load(FMD / f"{ds}{tag}.npz")
        unit = lambda e: e / np.linalg.norm(e, axis=1, keepdims=True)  # noqa: E731
        Fm = pd.DataFrame(np.concatenate([unit(z[f"emb{b:g}"]) for b in SMALL_BOXES], 1),
                          index=pd.MultiIndex.from_arrays([z["idx"], z["kind"], z["k"]]))
    else:
        Fm = P.feats("mammofm", ds)
    X = (P.rows_for(Fm, keys) - pr["mean"]) / pr["scale"]
    return X @ pr["coef"] + float(pr["intercept"])


def bilinear(zf, h, w, y, x):
    """map value at a 0.125 mm frame point, as cv2.resize INTER_LINEAR of the cell grid to the frame"""
    gh, gw = zf.shape
    fy = min(max((y + 0.5) * gh / h - 0.5, 0), gh - 1)
    fx = min(max((x + 0.5) * gw / w - 0.5, 0), gw - 1)
    r0, c0 = int(fy), int(fx)
    r1, c1 = min(r0 + 1, gh - 1), min(c0 + 1, gw - 1)
    ty, tx = fy - r0, fx - c0
    return float((1 - ty) * ((1 - tx) * zf[r0, c0] + tx * zf[r0, c1]) + ty * ((1 - tx) * zf[r1, c0] + tx * zf[r1, c1]))


def malig_head():
    _, ck = E.load("cbm")
    val_p = set(ck["val_patients"])
    Rtr = [json.loads(l) for l in open(T.ROOT / "train" / "index.jsonl")]
    pos, _ = T.samples(Rtr)
    fit = [p for p in pos if p["pid"] not in val_p]
    return LogisticRegression(C=1.0, max_iter=2000).fit(E.truevec(fit), [p["malig"] for p in fit])


def sample(ds, keep, D, fits, n, rng):
    """mass images stratified by (A1 top-1 hits, full-fusion top-1 hits); normals ~ n/4 where the set has them"""
    D = D.assign(full=F.fused(D, fits["A1+CBM+probe_mammofm"]))
    les = {r["idx"] for r in keep if r["lesions"]}
    M = D[D.idx.isin(les)]
    a = M.loc[M.groupby("idx").z.idxmax()].set_index("idx").hit
    f = M.loc[M.groupby("idx").full.idxmax()].set_index("idx").hit
    cell = pd.Series(list(zip(a, f.loc[a.index])), index=a.index)
    n_norm = n // 4 if len(les) < len(keep) else 0
    per = -(-(n - n_norm) // 4)
    pick = []
    for c in ((1, 1), (0, 1), (1, 0), (0, 0)):
        ids = cell.index[cell.map(lambda t: t == c)].to_numpy()
        pick += list(rng.choice(ids, min(per, len(ids)), replace=False))
    pick = pick[:n - n_norm]
    norms = np.array(sorted({r["idx"] for r in keep} - les))
    if n_norm:
        pick += list(rng.choice(norms, min(n_norm, len(norms)), replace=False))
    return sorted(int(i) for i in pick)


def a1_cells(net, rec):
    r, cr, _ = PC.load(rec)
    bm = r.pop("_bm") if "_bm" in r else PC.rc.breast_mask(cr)
    x, bg = PC.core.standardise(cr, bm)
    return PC.core.cell_logits(net, x, bg), cr.shape


def fm_peaks(zf, bm, lesions, za, k=20, sep_mm=10.0):
    """Mammo-FM map peaks: local maxima of the cell map (3 x 3, cells mostly inside the breast; the bilinear map peaks
    at cell centres), strongest first, >= sep_mm apart (A1's candidate rule), up to k; hit = centre within HIT_MM of a
    mass; A1's cell score at the peak for the fusions. Local maxima only, so one blob gives one peak."""
    from scipy.ndimage import maximum_filter
    h, w = bm.shape
    gh, gw = zf.shape
    inb = cv2.resize(bm.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) > 0.5
    zz = np.where(inb, zf, -np.inf)
    loc = inb & (zz >= maximum_filter(zz, size=3, mode="constant", cval=-np.inf))
    hz = [cv2.dilate(m.astype(np.uint8), PC.fm.disk(PC.HIT_MM / PC.PX2)).astype(bool) for m in lesions]
    pts = []
    for o in np.argsort(np.where(loc, zz, -np.inf).ravel())[::-1]:
        rr, cc = divmod(int(o), gw)
        if not loc[rr, cc] or len(pts) >= k:
            break
        y, x = (rr + 0.5) * h / gh - 0.5, (cc + 0.5) * w / gw - 0.5
        if any(np.hypot(y - p["y"], x - p["x"]) * PC.PX2 < sep_mm for p in pts):
            continue
        yi, xi = min(int(round(y)), h - 1), min(int(round(x)), w - 1)
        ay, ax = int(y / (PC.PX / PC.PX2)) // PC.OS, int(x / (PC.PX / PC.PX2)) // PC.OS
        pts.append({"y": y, "x": x, "probe": float(zf[rr, cc]),
                    "z": float(za[min(ay, za.shape[0] - 1), min(ax, za.shape[1] - 1)]),
                    "hit": int(any(m[yi, xi] for m in hz))})
    return pts


def read_points(cbm, head, r, frames, pts, s):
    """concept model at each point (mass present, concepts, malignancy via the task head) -> viewer records"""
    it = E.cand_items([r | {"cands": [{"y": p["y"], "x": p["x"], "z": p["z"], "hits": [p["hit"]]} for p in pts]}])
    o = T.predict(cbm, it, frames)
    C = E.cvec(o)
    pm = head.predict_proba(C)[:, 1]
    return [{"k": k + 1, "y": round(p["y"] * s, 1), "x": round(p["x"] * s, 1), "hit": p["hit"], "z": round(p["z"], 4),
             "pc": round(float(o["present"][k]), 4), "probe_mammofm": round(p["probe"], 4),
             "probe_small": round(p["probe_small"], 4),
             "shape": [round(float(v), 3) for v in C[k, :7]], "margin": [round(float(v), 3) for v in C[k, 7:12]],
             "size_mm": round(float(np.exp(C[k, 12])), 1), "malig": round(float(pm[k]), 3)} for k, p in enumerate(pts)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=36, help="images per set")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(HERE / "candidates", OUT)
    shutil.copy(HERE / "static" / "style.css", OUT / "base.css")
    for d in ("img", "mask"):
        (OUT / "data" / d).mkdir(parents=True)
    import matplotlib
    luts = {c: (matplotlib.colormaps[c](np.linspace(0, 1, 256))[:, :3] * 255).round().astype(int).tolist() for c in CMAPS}

    cbm, _ = E.load("cbm")
    head = malig_head()
    net = PC.core.load_model()
    fits = {k: v for k, v in json.load(open(F.OUT / "fm_probe.json"))["fusion_fits"].items() if k in SCORERS}
    ref = json.load(open(F.OUT / "fm_probe.json"))
    items, summary = [], {}
    for ds, name in SETS.items():
        R = [json.loads(l) for l in open(T.ROOT / ds / "index.jsonl")]
        keep = keep_of(ds, R)
        k20 = {json.loads(l)["idx"]: json.loads(l)["cands"] for l in open(T.ROOT / ds / "cands_k20.jsonl")}
        # probe on every kept candidate: checked against fm_probe.json before anything is sampled
        rows = [(r["idx"], "cand", k) for r in keep for k in range(len(k20[r["idx"]]))]
        Dp = pd.DataFrame(rows, columns=["idx", "kind", "k"])
        Dp["probe_mammofm"] = probe_logits(ds, rows)
        Dp["probe_small"] = probe_logits(ds, rows, SMALL)
        Dp["hit"] = [int(any(k20[i][k]["hits"])) for i, _, k in rows]
        les = {r["idx"] for r in keep if r["lesions"]}
        Mp = Dp[Dp.idx.isin(les)]
        got, want = roc_auc_score(Mp.hit, Mp.probe_mammofm), ref[RESULT_KEY[ds]]["scorers"]["probe_mammofm"]["candidate_auroc"]
        assert abs(got - want) < 6e-4, (ds, got, want)
        frames = {r["idx"]: np.load(r["frame"])["img"] for r in keep}
        Dall = F.cand_table(ds, keep, frames, cbm, {}, k20)        # concept model on all kept candidates (for the sample)
        Dall = Dall.merge(Dp[["idx", "k", "probe_mammofm"]], on=["idx", "k"])
        ids = sample(ds, keep, Dall, fits, a.n, rng)
        recs = PC.records(ds)
        Zfm = np.load(FMD / "heatmap" / f"{ds}{SMALL}.npz")
        Z40 = np.load(FMD / "heatmap" / f"{ds}.npz")
        cmp_ = json.load(open(FMCAL / f"probe_compare{SMALL}.json"))[ds]
        byidx = {r["idx"]: r for r in keep}
        summary[ds] = {"name": name, "licence": LICENCE[ds], "n_images_set": len(keep), "n_mass_images_set": len(les),
                       "candidate_auroc": {s: ref[RESULT_KEY[ds]]["scorers"][s]["candidate_auroc"] for s in SCORERS if s != "probe_small"}
                       | {"probe_small": cmp_[f"b{SMALL[2:]}"]["candidate_auroc"]}}
        for i in ids:
            r = byidx[i]
            f = np.load(r["frame"])
            img, bm = f["img"], f["breast"]
            h, w = img.shape
            s = min(1.0, MAX_W / w)
            W, H = int(round(w * s)), int(round(h * s))
            iid = f"{ds}_{i:05d}"
            cv2.imwrite(str(OUT / "data" / "img" / f"{iid}.jpg"), cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            bmd = cv2.resize(bm.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(OUT / "data" / "mask" / f"{iid}.png"), np.where(bmd >= 128, 255, 0).astype(np.uint8))
            outline = []
            for L in f["lesions"]:
                cnts, _ = cv2.findContours(L.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                outline += [[[round(float(y) * s, 1), round(float(x) * s, 1)] for x, y in c[:, 0, :][::3]] for c in cnts]
            zf, z40 = Zfm[str(i)], Z40[str(i)]
            # A1 cells on A's 0.085 mm frame; check the stored top candidate's score
            za, (Ha, Wa) = a1_cells(net, recs[i])
            assert abs(round(Ha * PC.PX / PC.PX2) - h) <= 1 and abs(round(Wa * PC.PX / PC.PX2) - w) <= 1, (iid, Ha, Wa, h, w)
            c0 = k20[i][0]
            ay, ax = min(int(round(c0["y"] / (PC.PX / PC.PX2))), Ha - 1), min(int(round(c0["x"] / (PC.PX / PC.PX2))), Wa - 1)
            assert abs(za[ay // PC.OS, ax // PC.OS] - c0["z"]) < 2e-2 or abs(za.max() - c0["z"]) < 2e-2, (iid, c0["z"])
            # A1's candidates and Mammo-FM's own map peaks, both read by the concept model
            pf = Dp[Dp.idx == i].set_index("k")
            a1pts = [{"y": c["y"], "x": c["x"], "z": c["z"], "hit": int(any(c["hits"])), "probe": float(pf.probe_mammofm.loc[k]),
                      "probe_small": float(pf.probe_small.loc[k])} for k, c in enumerate(k20[i])]
            fmpts = fm_peaks(zf, bm, f["lesions"], za)          # peaks of the small-box map
            for p_ in fmpts:                                    # map values: small-box = the peak; 20 + 40 mm read there
                p_["probe_small"], p_["probe"] = p_["probe"], bilinear(z40, h, w, p_["y"], p_["x"])
            cands = read_points(cbm, head, r, frames, a1pts, s)
            fm_cands = read_points(cbm, head, r, frames, fmpts, s)
            items.append({"id": iid, "set": ds, "view": r["view"], "w": W, "h": H, "px_mm": round(PC.PX2 / s, 5),
                          "image": r["image"].split("/")[1] if ds == "test" else Path(r["image"]).name,
                          "lesions": [{k: L[k] for k in ("shape", "margins", "pathology", "label") if k in L and L[k] not in ("N/A", None)}
                                      | {"r_mm": round(L["r_eq_mm"], 1)} for L in r["lesions"]],
                          "outline": outline,
                          "a1": {"cell_mm": PC.OS * PC.PX, "z": np.round(za, 3).tolist()},
                          "fm": {"cell_mm": [h * PC.PX2 / zf.shape[0], w * PC.PX2 / zf.shape[1]], "z": np.round(zf, 3).tolist()},
                          "fm2040": {"cell_mm": [h * PC.PX2 / z40.shape[0], w * PC.PX2 / z40.shape[1]], "z": np.round(z40, 3).tolist()},
                          "cands": cands, "fm_cands": fm_cands})
            print(f"[{len(items)}] {iid}", flush=True)
    meta = {"sets": summary, "scorers": SCORERS, "fusion": fits, "calibrators": calibrators(), "cmaps": luts,
            "shapes": T.SHAPES, "margins": T.MARGINS, "views": {v: float(v[1:]) / 100 for v in VIEWS},
            "hit_mm": PC.HIT_MM, "box_mm": 20.0}
    (OUT / "data" / "items.json").write_text(json.dumps({"meta": meta, "items": items}, separators=(",", ":"), allow_nan=False))
    print(f"{len(items)} images -> {OUT}")


if __name__ == "__main__":
    main()
