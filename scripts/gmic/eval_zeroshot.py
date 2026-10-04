"""GMIC zero-shot baseline on real CC mammograms (round-1 plan, phase 1).

Purpose: score every CC image of the CBIS-DDSM mass test split and of the CMMD mass
cases with the released NYU GMIC-ResNet-18 weights (no training, no calibration), and
report image-level AUROC for malignancy with a 95% patient-level bootstrap CI.

Expectation: GMIC was trained on NYU screening exams, so on these real external sets it
should rank malignant above benign clearly better than chance (published external
evaluations put it roughly in the 0.75-0.85 AUROC range), and it is the reference our
M-SYNTH-trained models are compared against. A number near 0.5 would point at a
preprocessing bug (orientation, intensity, crop) before it points at the model.

Recipe (third_party/GMIC, upstream files unmodified, imported as a library):
  1. DICOM -> float32 pixel array (MONOCHROME1 inverted; none occur in these sets).
  2. Orientation: GMIC expects every view to face right (chest wall on the left);
     upstream flips R-* views (horizontal_flip='NO'). We orient by image content
     (the chest wall is the brighter image half) and log whether that agrees with the
     laterality rule; disagreements are counted in the results.
  3. Crop: src/cropping/crop_mammogram.crop_img_from_largest_connected
     (mask >0, 100 erosions, largest component, 100 dilations, 50 px buffer).
  4. Window: src/optimal_centers extract_center (best 2944x1920 window centre,
     CC rightmost-pixel constraint) then src/data_loading/loading.process_image
     (2944x1920 window, zero padding when the crop is smaller, no crop/size noise,
     per-image standardisation: subtract mean, divide by std).
     Upstream does NOT resize: the window is taken at native resolution. That is the
     primary variant ('native'). A sensitivity variant ('fit') resizes the cropped
     breast (aspect-preserving, cv2 INTER_AREA/CUBIC) to fit inside 2944x1920 first.
  5. Model: src/modeling/gmic.GMIC with run_model.py's parameters; the five released
     models (sample_model_{1..5}.p, percent_t from constants.PERCENT_T_DICT) are
     averaged ("ensemble" in the README). Score = malignant output (index 1).

`--selftest` runs the upstream sample exams through this code with model 1 and the
upstream best centres and compares against the README's predictions table.

Run:  uv run scripts/gmic/eval_zeroshot.py [--selftest] [--limit N]
Writes experiments/gmic_zeroshot/{predictions_<set>.csv, results.json, qc_<set>.png}
"""

import argparse
import json
import subprocess
import sys
import time
import types
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402

GMIC_DIR = PROJECT / "third_party" / "GMIC"
OUT = PROJECT / "experiments" / "gmic_zeroshot"
SETS = {
    "cbis_ddsm": PROJECT / "manifests" / "cbis_ddsm" / "mass_test_cc.csv",
    "cmmd": PROJECT / "manifests" / "cmmd" / "mass_cc.csv",
}
INPUT_SIZE = (2944, 1920)
N_BOOT = 2000
SEED = 0

# upstream utilities import imageio/h5py at module level only for PNG/HDF5 IO we do
# not use; stub them instead of adding dependencies.
for _m in ("imageio", "h5py"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.path.insert(0, str(GMIC_DIR))
from src.constants import PERCENT_T_DICT  # noqa: E402
from src.cropping import crop_mammogram  # noqa: E402
from src.data_loading import loading  # noqa: E402
from src.modeling import gmic  # noqa: E402
from src.optimal_centers import get_optimal_centers  # noqa: E402

# run_model.py parameters (verbatim)
PARAMS = {
    "device_type": "gpu", "gpu_number": 0,
    "max_crop_noise": (100, 100), "max_crop_size_noise": 100,
    "cam_size": (46, 30), "K": 6, "crop_shape": (256, 256),
    "post_processing_dim": 256, "num_classes": 2, "use_v1_global": False,
}


def read_dicom(path):
    d = pydicom.dcmread(path)
    img = d.pixel_array.astype(np.float32)
    if d.PhotometricInterpretation == "MONOCHROME1":
        img = img.max() - img
    return img, d.PhotometricInterpretation


def chest_wall_on_right(img):
    """Content rule: the chest wall side carries more breast tissue (brighter half)."""
    lo, hi = np.percentile(img, [1, 99])
    x = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    w = x.shape[1]
    return x[:, w // 2:].mean() > x[:, : w // 2].mean()


def gmic_input(cropped, rightmost, variant):
    """Cropped, right-facing image -> normalised 2944x1920 GMIC input (upstream code)."""
    meta = {"full_view": "L-CC", "view": "CC", "horizontal_flip": "NO"}  # L-CC + NO: no flip
    if variant == "fit":
        h, w = cropped.shape
        s = min(INPUT_SIZE[0] / h, INPUT_SIZE[1] / w)
        nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
        cropped = cv2.resize(cropped, (nw, nh), interpolation=interp)
        rightmost = (rightmost[0], min(int(round(rightmost[1] * s)), nw))
    meta["rightmost_points"] = rightmost
    center = get_optimal_centers.extract_center(meta, cropped)
    x = loading.process_image(cropped.astype(np.float32), "L-CC", center)
    return x.astype(np.float32), center


def preprocess(job):
    """Worker: one DICOM -> GMIC inputs for both variants + provenance."""
    idx, path, laterality = job
    img, photometric = read_dicom(path)
    lat_flip = str(laterality).upper().startswith("R")  # upstream rule (R views flipped)
    content_flip = bool(chest_wall_on_right(img))
    if content_flip:
        img = np.ascontiguousarray(np.fliplr(img))
    rec = {"idx": idx, "photometric": photometric, "orig_shape": img.shape,
           "flip_content": content_flip, "flip_laterality": lat_flip}
    try:
        info = crop_mammogram.crop_img_from_largest_connected(img, "right", True, 100, 50, 1 / 3)
    except Exception as e:  # noqa: BLE001 - upstream discards such images; we keep and log
        rec["crop_error"] = repr(e)
        info = ((0, img.shape[0], 0, img.shape[1]), ((0, img.shape[0] - 1), img.shape[1]), None, 0)
    t, b, l, r = info[0]
    cropped = img[t:b, l:r]
    rec.update(crop_window=(int(t), int(b), int(l), int(r)), crop_shape=cropped.shape,
               distance_from_starting_side=int(info[3]))
    inputs = {}
    for v in ("native", "fit"):
        inputs[v], c = gmic_input(cropped, info[1], v)
        rec[f"center_{v}"] = (int(c[0]), int(c[1]))
    return rec, inputs


def load_models(device_type="gpu"):
    models = []
    for i in range(1, 6):
        p = dict(PARAMS, device_type=device_type, percent_t=PERCENT_T_DICT[str(i)])
        m = gmic.GMIC(p)
        sd = torch.load(GMIC_DIR / "models" / f"sample_model_{i}.p", map_location="cpu", weights_only=True)
        res = m.load_state_dict(sd, strict=False)  # upstream uses strict=False; we log mismatches
        if res.missing_keys or res.unexpected_keys:
            print(f"model {i}: missing {res.missing_keys} unexpected {res.unexpected_keys}")
        models.append((m.cuda().eval() if device_type == "gpu" else m.eval(), res))
    return models


@torch.no_grad()
def predict(models, x):
    t = torch.from_numpy(x)[None, None].cuda()
    return np.stack([m(t).float().cpu().numpy()[0] for m, _ in models])  # (5, 2) benign, malignant


def bootstrap_auc(y, s, groups, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in uniq}
    aucs, skipped = [], 0
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([rows[g] for g in pick])
        if y[ix].min() == y[ix].max():
            skipped += 1
            continue
        aucs.append(roc_auc_score(y[ix], s[ix]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi), len(aucs), skipped


def qc_sheet(thumbs, path):
    tiles = [cv2.resize(np.clip((t - t.min()) / (np.ptp(t) + 1e-6) * 255, 0, 255).astype(np.uint8), (160, 245))
             for t in thumbs]
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    cv2.imwrite(str(path), np.vstack(rows))


def run_set(name, models, limit, workers):
    df = pd.read_csv(SETS[name])
    if limit:
        df = df.head(limit)
    root = dataset_dir(name)
    jobs = [(i, str(root / p), lat) for i, (p, lat) in enumerate(zip(df.image, df.laterality))]
    recs, preds, thumbs = [], {}, []
    t0 = time.time()
    def stream(pool):
        # bounded: preprocessing outruns the GPU, and each result holds ~45 MB of inputs
        for c in range(0, len(jobs), 2 * workers):
            yield from pool.imap_unordered(preprocess, jobs[c:c + 2 * workers])

    with Pool(workers) as pool:
        for k, (rec, inputs) in enumerate(stream(pool)):
            for v, x in inputs.items():
                preds[(rec["idx"], v)] = predict(models, x)
            if len(thumbs) < 32:
                thumbs.append(cv2.resize(inputs["native"], (240, 368), interpolation=cv2.INTER_AREA))
            recs.append(rec)
            if (k + 1) % 50 == 0:
                print(f"  {name}: {k + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    meta = pd.DataFrame(recs).set_index("idx").sort_index()
    out = df[["image", "patient_id", "laterality", "malignant"]].copy()
    for v in ("native", "fit"):
        p = np.stack([preds[(i, v)] for i in range(len(df))])  # (N, 5, 2)
        pre = "" if v == "native" else "fit_"
        out[f"{pre}malignant_pred"] = p[:, :, 1].mean(1)
        out[f"{pre}benign_pred"] = p[:, :, 0].mean(1)
        for j in range(5):
            out[f"{pre}malignant_pred_m{j + 1}"] = p[:, j, 1]
    for c in ["photometric", "orig_shape", "flip_content", "flip_laterality", "crop_window", "crop_shape",
              "distance_from_starting_side", "center_native", "center_fit"] + (["crop_error"] if "crop_error" in meta else []):
        out[c] = meta[c].values
    out.to_csv(OUT / f"predictions_{name}.csv", index=False, float_format="%.6f")
    qc_sheet(thumbs, OUT / f"qc_{name}.png")
    return out


def summarize(name, out):
    y = out.malignant.to_numpy().astype(int)
    g = out.patient_id.astype(str).to_numpy()
    res = {"n_images": int(len(out)), "n_patients": int(len(np.unique(g))),
           "n_malignant": int(y.sum()), "n_benign": int((1 - y).sum()),
           "orientation_disagree_with_laterality": int((out.flip_content != out.flip_laterality).sum()),
           "crop_errors": int(out["crop_error"].notna().sum()) if "crop_error" in out else 0}
    for col, key in [("malignant_pred", "native_ensemble"), ("fit_malignant_pred", "fit_ensemble")] + \
            [(f"malignant_pred_m{j}", f"native_model{j}") for j in range(1, 6)]:
        s = out[col].to_numpy()
        lo, hi, nb, sk = bootstrap_auc(y, s, g)
        res[key] = {"auroc": float(roc_auc_score(y, s)), "ci95": [lo, hi], "n_boot_used": nb, "n_boot_skipped": sk}
    # orientation by the upstream laterality rule only, for transparency
    return res


def selftest(models):
    """Upstream sample exams, model 1, upstream best centres vs the README table (CC only)."""
    import pickle
    expected = {"0_L-CC": 0.0081, "0_R-CC": 0.3259, "1_L-CC": 0.0168, "1_R-CC": 0.9910,
                "2_L-CC": 0.0227, "2_R-CC": 0.0603, "3_L-CC": 0.9326, "3_R-CC": 0.1603}
    exams = pickle.load(open(GMIC_DIR / "sample_data" / "exam_list_before_cropping.pkl", "rb"))
    m1 = [models[0]]
    rows = []
    for ex in exams:
        for view in ("L-CC", "R-CC"):
            name = ex[view][0]
            img = cv2.imread(str(GMIC_DIR / "sample_data" / "images" / f"{name}.png"), cv2.IMREAD_UNCHANGED)
            img = img.astype(np.float32)
            side = view[0]
            info = crop_mammogram.crop_img_from_largest_connected(
                img, crop_mammogram.image_orientation(ex["horizontal_flip"], side), True, 100, 50, 1 / 3)
            t, b, l, r = info[0]
            cropped = loading.flip_image(img[t:b, l:r], view, ex["horizontal_flip"])
            meta = {"full_view": view, "view": "CC", "horizontal_flip": ex["horizontal_flip"],
                    "rightmost_points": info[1], "bottommost_points": info[2]}
            center = get_optimal_centers.extract_center(meta, img[t:b, l:r])
            x = loading.process_image(cropped, view, center).astype(np.float32)
            p = predict(m1, x)[0, 1]
            rows.append({"image": name, "malignant_pred": round(float(p), 4), "readme": expected[name],
                         "center": center})
    df = pd.DataFrame(rows)
    df["abs_diff"] = (df.malignant_pred - df.readme).abs()
    print(df.to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False  # full fp32, as in the 2020 reference run
    torch.backends.cuda.matmul.allow_tf32 = False
    models = load_models("gpu")
    commit = subprocess.run(["git", "-C", str(GMIC_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    st = selftest(models)
    st.to_csv(OUT / "selftest_sample_data.csv", index=False)
    if args.selftest:
        return
    results = {"gmic_commit": commit, "weights": [f"third_party/GMIC/models/sample_model_{i}.p" for i in range(1, 6)],
               "percent_t": PERCENT_T_DICT, "input_size": INPUT_SIZE, "score": "mean over 5 models of malignant output",
               "primary": "native_ensemble", "bootstrap": {"n": N_BOOT, "unit": "patient_id", "seed": SEED,
                                                          "ci": "percentile 2.5/97.5"},
               "load_state_dict": [{"missing": r.missing_keys, "unexpected": r.unexpected_keys} for _, r in models],
               "selftest_max_abs_diff_vs_readme": float(st.abs_diff.max()),
               "torch": torch.__version__, "limit": args.limit, "sets": {}}
    for name in args.sets:
        out = run_set(name, models, args.limit, args.workers)
        results["sets"][name] = summarize(name, out)
        print(name, json.dumps(results["sets"][name], indent=1))
    if not args.limit:
        with open(OUT / "results.json", "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
