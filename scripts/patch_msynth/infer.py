# purpose:     arm A inference: run the selected centre-pixel FCN and Wu-label window net on M-SYNTH cal+test
#              (raw cell / lattice-window logits, stitched later by calib_eval.py) and on the real CC test
#              sets (CBIS-DDSM Mass-Test, CMMD mass) resampled to the 0.085 mm grid, where the top-N
#              (5 mm disc) values of the prior-shifted L2/L4 maps are kept for the image score
# expectation: deterministic outputs; real data is scored with eval_zeroshot's read/flip/crop and never
#              fitted; a real breast mask covering <5% or >95% of the crop flags a preprocessing failure
# created:     2026-10-03
"""Writes experiments/mammography-lesion-classification-r1A/preds/
  <tag>.npz            image (str), centre (N,47,94) cell logits, wu (N,12,24) window logits, wu_pop (N,12,24)
  real_<set>.npz       (tag main only) per image: centre/wu/wu_pop as object arrays, shape, breast_frac,
                       topN_L4 / topN_L2 (descending top-N probabilities of the maps shifted to the 'full'
                       declared prevalence), N
  --manifest A.csv [B.csv ...]  (M-SYNTH only) run on the union of these manifests (deduplicated by image, in
                       the given order) instead of cal+test; --pred-tag names the output (default: --tag), e.g.
                       preds/unseen.npz with the main nets. Default behaviour is unchanged.
Run:  uv run python scripts/patch_msynth/infer.py --tag main [--sets msynth cbis_ddsm cmmd]
      uv run python scripts/patch_msynth/infer.py --tag holdout_ld1 --sets msynth
      uv run python scripts/patch_msynth/infer.py --tag main --sets msynth --pred-tag unseen \
          --manifest manifests/msynth/unseen_r9.csv manifests/msynth/unseen_ld11_lowdose.csv
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from acore import (EXP, MAN, PROJECT, PX_MM, build, declared_priors, infer_image, lattice, load_row, logit,
                   real_preprocess, standardise, stitch_windows, upsample_cells, view_prevalence, window_sets)

sys.path.insert(0, str(PROJECT / "scripts" / "gmic"))
import eval_zeroshot as ez  # noqa: E402

TAGS = {"main": {"centre": "centre", "wu": "wu"}, "holdout_ld1": {"centre": "centre_holdout_ld1"},
        "smoke": {"centre": "centre", "wu": "wu"}}
TOPN = int(round(np.pi * (5.0 / PX_MM) ** 2))


class MS(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        im, bm, lm = load_row(self.df.iloc[i])
        x, bg = standardise(im, bm)
        pop, _ = window_sets(bm, np.zeros_like(bm))
        return x, bg, pop, i


def load_nets(tag):
    nets, best = {}, {}
    for mode, ck in TAGS[tag].items():
        p = EXP / "checkpoints" / ck / "best.pt"
        if tag == "smoke" and not p.exists():  # pipeline smoke test only: untrained head
            m, _ = build(mode)
            nets[mode], best[mode] = m.cuda().eval(), None
            continue
        m, _ = build(mode, ckpt=p)
        nets[mode] = m.cuda().eval()
        best[mode] = torch.load(p, map_location="cpu", weights_only=False)["state"]["best"]
    return nets, best


def run_msynth(nets, tag, workers, limit=0, manifest=None):
    if manifest:
        df = pd.concat([pd.read_csv(m) for m in manifest], ignore_index=True).drop_duplicates("image").reset_index(drop=True)
    else:
        df = pd.concat([pd.read_csv(MAN / "cal.csv"), pd.read_csv(MAN / "test.csv")], ignore_index=True)
    sub = df if (not limit or manifest) else pd.concat([df[df.image.isin(set(pd.read_csv(MAN / f"{v}.csv").image[:limit]))]
                                          for v in ("cal_p05", "cal_p10", "cal_p20", "cal_p50", "test_p05", "test_p10", "test_p20", "test_p50")]).drop_duplicates("image")
    dl = DataLoader(MS(sub), batch_size=None, num_workers=workers, collate_fn=lambda x: x, prefetch_factor=4)
    N = len(df)
    rr, cc = lattice((1500, 3000))
    C = np.zeros((N, 47, 94), np.float32)
    Wz = np.full((N, len(rr), len(cc)), np.nan, np.float32)
    Wp = np.zeros((N, len(rr), len(cc)), bool)
    t0 = time.time()
    for k, (x, bg, pop, i) in enumerate(dl):
        i = int(sub.index[i])
        o = infer_image(nets, x, bg, pop)
        C[i] = o["centre"]
        if "wu" in o:
            Wz[i], Wp[i] = o["wu"], o["wu_pop"]
        if (k + 1) % 300 == 0:
            print(f"  msynth {k + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(EXP / "preds" / f"{tag}.npz", image=df.image.to_numpy().astype(str), centre=C, wu=Wz, wu_pop=Wp)


def topn(p_map, bm_t, n=TOPN):
    v = p_map[bm_t]
    v = v[torch.isfinite(v)]
    k = min(n, len(v))
    return torch.topk(v, k).values.cpu().numpy().astype(np.float32)


def run_real(nets, name, workers, limit=0):
    df = pd.read_csv(ez.SETS[name])
    if limit:
        df = df.head(limit)
    root = ez.dataset_dir(name)
    sp = df.pixel_spacing_mm.to_numpy(float) if "pixel_spacing_mm" in df else np.full(len(df), 0.05)
    jobs = [(i, str(root / p), float(s)) for i, (p, s) in enumerate(zip(df.image, sp))]
    idx = pd.read_csv(EXP / "index_masks.csv")
    f_pix, f_win = declared_priors(idx)
    p_full = view_prevalence("full")
    sh_pix = float(logit(p_full * f_pix) - logit(0.5))
    sh_win = float(logit(p_full * f_win) - logit(0.5))
    rec = {k: [None] * len(df) for k in ("centre", "wu", "wu_pop", "shape", "breast_frac", "topN_L4", "topN_L2")}
    t0 = time.time()
    with Pool(workers) as pool:
        for c in range(0, len(jobs), 2 * workers):
            for i, cr, bm in pool.imap_unordered(real_preprocess, jobs[c:c + 2 * workers]):
                x, bg = standardise(cr, bm)
                pop, _ = window_sets(bm, np.zeros_like(bm))
                o = infer_image(nets, x, bg, pop)
                bm_t = torch.from_numpy(bm).cuda()
                p4 = upsample_cells(torch.sigmoid(torch.from_numpy(o["centre"]).cuda().double() + sh_pix), bm.shape)
                zw = torch.from_numpy(o["wu"]).cuda().double()
                pw = torch.sigmoid(zw + sh_win)
                p2 = stitch_windows(pw, torch.from_numpy(o["wu_pop"]).cuda(), bm.shape, "hann")
                rec["centre"][i], rec["wu"][i], rec["wu_pop"][i] = o["centre"], o["wu"], o["wu_pop"]
                rec["shape"][i], rec["breast_frac"][i] = bm.shape, float(bm.mean())
                rec["topN_L4"][i], rec["topN_L2"][i] = topn(p4, bm_t), topn(p2, bm_t)
            print(f"  {name} {min(c + 2 * workers, len(jobs))}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    obj = {k: np.empty(len(df), dtype=object) for k in rec}
    for k in rec:
        for i, v in enumerate(rec[k]):
            obj[k][i] = v
    np.savez_compressed(EXP / "preds" / f"real_{name}{'_smoke' if limit else ''}.npz", image=df.image.to_numpy().astype(str), N=TOPN,
                        shift_pix=sh_pix, shift_win=sh_win, spacing=sp, **obj)
    bf = np.array(rec["breast_frac"])
    print(f"{name}: breast fraction median {np.median(bf):.3f}, <0.05: {(bf < 0.05).sum()}, >0.95: {(bf > 0.95).sum()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main", choices=list(TAGS))
    ap.add_argument("--sets", nargs="+", default=["msynth", "cbis_ddsm", "cmmd"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N images per view/set")
    ap.add_argument("--manifest", nargs="+", default=None, help="M-SYNTH manifests to run instead of cal+test")
    ap.add_argument("--pred-tag", default=None, help="output name under preds/ (default: --tag)")
    a = ap.parse_args()
    out_tag = a.pred_tag or a.tag
    torch.backends.cudnn.benchmark = False
    (EXP / "preds").mkdir(parents=True, exist_ok=True)
    nets, best = load_nets(a.tag)
    (EXP / "preds" / f"checkpoint_{out_tag}.json").write_text(json.dumps(best, indent=1))
    for s in a.sets:
        if s == "msynth":
            run_msynth(nets, out_tag, a.workers, a.limit, a.manifest)
        else:
            run_real(nets, s, a.workers, a.limit)


if __name__ == "__main__":
    main()
