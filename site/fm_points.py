"""Mammo-FM 20 + 40 mm region embeddings at every place of the second-opinions viewer (A1 candidates and Mammo-FM peaks),
pooled exactly as research/scripts/fm/fm_extract.py does, so fm_concepts.py can apply the CBIS-fitted Mammo-FM concept
probes there. Inference only (frozen Mammo-FM).

Run (after build_candidates.py, fm env):  /data/1TB/envs/fm/bin/python site/fm_points.py
Out:  site/_fm_points.npz (git-ignored): "<item id>|<a1|fm>|emb20" / "|emb40" -> (n places, 512)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research" / "scripts" / "fm"))
import fm_extract as X  # noqa: E402

ROOT = Path("/data/1TB/breasts/cbis-ddsm/derived/cbm_r1")


def main():
    J = json.load(open(HERE / "_build_candidates" / "data" / "items.json"))
    frames = {}
    for ds in {it["set"] for it in J["items"]}:
        for l in open(ROOT / ds / "index.jsonl"):
            r = json.loads(l)
            frames[f"{ds}_{r['idx']:05d}"] = r["frame"]
    enc, proj, *_ = X.load_model("mammofm", "cuda")
    out = {}
    for n, it in enumerate(J["items"]):
        img = np.load(frames[it["id"]])["img"]
        x = torch.from_numpy(X.to_input(img))[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            fmap = enc.extract_features(x)[0].float()
        f = it["px_mm"] / X.PX2                                   # display px -> 0.125 mm frame px
        for src, L in (("a1", it["cands"]), ("fm", it["fm_cands"])):
            pts = [("p", k, c["y"] * f, c["x"] * f) for k, c in enumerate(L)]
            pooled = X.pool(fmap, img.shape, pts)
            with torch.no_grad():
                for b in X.BOXES:
                    out[f"{it['id']}|{src}|emb{b:g}"] = proj(torch.stack(pooled[b])).cpu().numpy().astype(np.float32)
        if n % 20 == 0:
            print(n, len(J["items"]), flush=True)
    np.savez(HERE / "_fm_points.npz", **out)
    print("done", len(out))


if __name__ == "__main__":
    main()
