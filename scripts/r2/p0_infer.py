# purpose:     round-2 Phase 0 inference: run the frozen round-1 models with their own saved code and checkpoints on
#              the real test sets, on one common 0.085 mm frame per image: A1 centre FCN (cell logits), B main GMIC
#              retrained on M-SYNTH (saliency + fusion logit via bcore.to_gmic on the frame), released NYU GMIC
#              zero-shot (5 models, eval_zeroshot preprocessing 'native'/'fit', saliency + outputs) and the
#              non-learned DoG blob map; also the lesion masks brought into the frame
# expectation: r2core.selftest passes (frame and zero-shot inputs identical to the round-1 pipelines); breast
#              fraction of the frame between 5% and 95% for (almost) every image; outputs are deterministic. Real data
#              is scored only, never fitted. Round-1 checkpoints are read, never written
# created:     2026-10-04
"""Writes experiments/mammography-lesion-classification-r2-phase0/preds/<set>_part<k>.npz (chunks of 200 images; an
existing part is skipped, so a crashed run resumes) with object arrays per image:
  geom (json), bm (packed bits), A_centre (cells), B_sal (46,30 malignant-channel logit), B_geom (json), B_z (fusion
  logit), ZS_<v>_sal (5,2,46,30 saliency), ZS_<v>_y (5,2 outputs), ZS_<v>_geom (json), blob (float16, 0.34 mm grid),
  les (list of packed lesion masks in the frame), les_area_orig_px
Sets: tcbis (Mass-Test, corrected spacing, all models), tcbis_legacy005 (spacing forced to 0.05 mm, A only),
      tcmmd (T-CMMD, all models, zero-shot 'fit' only), tcdd (skipped while the JPEGs are missing)
Run:  uv run python scripts/r2/p0_infer.py [--sets tcbis tcbis_legacy005 tcmmd tcdd] [--selftest-only]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2core as rc  # noqa: E402
from r2core import EXP, PROJECT, acore, ez  # noqa: E402
import bcore  # noqa: E402
from common.config import dataset_dir  # noqa: E402

PRED = EXP / "preds"
CHUNK = 200
SETS = {
    "tcbis": {"zs": ("native", "fit"), "B": True},
    "tcbis_legacy005": {"zs": (), "B": False},
    "tcmmd": {"zs": ("fit",), "B": True},
    "tcdd": {"zs": ("fit",), "B": True},
}


def jobs_for(name):
    if name.startswith("tcbis"):
        root = dataset_dir("cbis_ddsm")
        man = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "mass_test.csv")
        sp = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "spacing.csv").set_index("image").spacing_mm
        les = pd.read_csv(EXP / "lesions_tcbis.csv")
        jobs = []
        for i, r in man.iterrows():
            L = les[les.image == r.image].sort_values("lesion_idx")
            jobs.append({"idx": i, "path": str(root / r.image),
                         "spacing": 0.05 if name == "tcbis_legacy005" else float(sp[r.image]),
                         "zs_variants": SETS[name]["zs"],
                         "lesions": [(str(root / f), s == "rescaled") for f, s in zip(L.mask_file, L.mask_status)]})
        return man, jobs
    if name == "tcmmd":
        root = dataset_dir("cmmd")
        man = pd.read_csv(PROJECT / "manifests" / "cmmd" / "t_cmmd.csv")
        return man, [{"idx": i, "path": str(root / r.image), "spacing": float(r.pixel_spacing_mm),
                      "zs_variants": SETS[name]["zs"], "lesions": []} for i, r in man.iterrows()]
    if name == "tcdd":
        root = dataset_dir("cdd_cesm")
        man = pd.read_csv(PROJECT / "manifests" / "cdd_cesm" / "t_cdd.csv")
        man = man[man.tcdd_label.notna()].reset_index(drop=True)
        if not man.image_present.astype(bool).all():
            return man, None
        raise NotImplementedError("T-CDD: spacing inference from vendor/JPEG size must be added once the images exist")
    raise KeyError(name)


def load_models():
    A, _ = acore.build("centre", ckpt=acore.EXP / "checkpoints" / "centre" / "best.pt")
    A = A.cuda().eval()
    g = bcore.build_gmic(weights=None)
    ck = torch.load(bcore.EXP / "checkpoints" / "main" / "best.pt", map_location="cpu", weights_only=False)
    g.load_state_dict(ck["model"])
    zs = ez.load_models("gpu")
    return {"A": A, "B": g.cuda().eval(), "ZS": [m for m, _ in zs]}


@torch.no_grad()
def run_one(models, o, cfg):
    rec = {"geom": rc.jdump(o["geom"]), "bm": rc.pack(o["bm"]), "blob": o["blob"].astype(np.float16),
           "les": [rc.pack(L["mask"]) for L in o["lesions"]], "les_area_orig_px": [L["area_orig_px"] for L in o["lesions"]]}
    x, bg = acore.standardise(o["cr"], o["bm"])
    rec["A_centre"] = acore.infer_image({"centre": models["A"]}, x, bg, None)["centre"]  # fp16 autocast, as round 1
    if cfg["B"]:
        xb, gb = bcore.to_gmic(o["cr"], o["bm"])
        out = bcore.gmic_forward(models["B"], torch.from_numpy(xb)[None, None].cuda(), train=False, amp=False)
        rec["B_sal"] = out["sal_logit"][0, 1].cpu().numpy()
        rec["B_z"] = float(out["fusion_logit"][0, 1])
        rec["B_geom"] = json.dumps(gb)
    for v, (xz, gz) in o["zs"].items():
        t = torch.from_numpy(xz)[None, None].cuda()
        ys, ss = [], []
        for m in models["ZS"]:
            ys.append(m(t).float().cpu().numpy()[0])
            ss.append(m.saliency_map.float().cpu().numpy()[0])
        rec[f"ZS_{v}_y"], rec[f"ZS_{v}_sal"], rec[f"ZS_{v}_geom"] = np.stack(ys), np.stack(ss), json.dumps(gz)
    return rec


def run_set(name, models, workers):
    man, jobs = jobs_for(name)
    if jobs is None:
        print(f"{name}: images missing ({int((~man.image_present.astype(bool)).sum())}/{len(man)}); skipped", flush=True)
        return
    cfg = SETS[name]
    PRED.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for k, c0 in enumerate(range(0, len(jobs), CHUNK)):
        part = PRED / f"{name}_part{k:02d}.npz"
        if part.exists():
            print(f"{name} part {k} exists, skipped", flush=True)
            continue
        sub = jobs[c0:c0 + CHUNK]
        recs = {}
        with Pool(workers) as pool:
            # bounded, as eval_zeroshot: each prepared image holds ~70 MB, and preprocessing outruns the GPU
            for c in range(0, len(sub), 2 * workers):
                for o in pool.imap_unordered(rc.prepare, sub[c:c + 2 * workers]):
                    recs[o["idx"]] = run_one(models, o, cfg)
                    del o
        idx = sorted(recs)
        keys = sorted(set().union(*[recs[i].keys() for i in idx]))
        arr = {}
        for kk in keys:
            a = np.empty(len(idx), dtype=object)
            for j, i in enumerate(idx):
                a[j] = recs[i].get(kk)
            arr[kk] = a
        np.savez_compressed(part, idx=np.array(idx), image=man.image.iloc[idx].to_numpy().astype(str), **arr)
        bf = [rc.unpack(recs[i]["bm"]).mean() for i in idx]
        print(f"{name} part {k}: {len(idx)} images, {time.time() - t0:.0f}s; breast frac median {np.median(bf):.3f} "
              f"<0.05: {sum(b < 0.05 for b in bf)} >0.95: {sum(b > 0.95 for b in bf)}", flush=True)


def selftest():
    root = dataset_dir("cbis_ddsm")
    man = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "mass_test.csv")
    sp = pd.read_csv(PROJECT / "manifests" / "cbis_ddsm" / "spacing.csv").set_index("image").spacing_mm
    cm = pd.read_csv(PROJECT / "manifests" / "cmmd" / "t_cmmd.csv")
    picks = [(str(root / r.image), float(sp[r.image])) for _, r in man.iloc[[0, 1, 200]].iterrows()]
    picks += [(str(dataset_dir("cmmd") / r.image), float(r.pixel_spacing_mm)) for _, r in cm.iloc[[0, 700]].iterrows()]
    res = rc.selftest(picks)
    out = EXP / "selftest_frame.json"
    out.write_text(json.dumps(res, indent=1, default=str))
    Path(str(out) + ".meta.toml").write_text(
        'purpose     = "r2core.prepare reproduces acore.real_preprocess (frame, breast mask) and eval_zeroshot.preprocess '
        '(native/fit inputs) exactly; zero-shot window geometry per image"\n'
        'expectation = "all equal; otherwise the maps would not sit on the mask pixels"\n'
        'created     = 2026-10-04\nproduced_by = "scripts/r2/p0_infer.py (selftest)"\n')
    print("selftest ok:", [{k: v for k, v in r.items() if k not in ("geom", "zs")} for r in res], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["tcbis", "tcbis_legacy005", "tcmmd", "tcdd"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--selftest-only", action="store_true")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    selftest()
    if a.selftest_only:
        return
    models = load_models()
    for s in a.sets:
        run_set(s, models, a.workers)


if __name__ == "__main__":
    main()
