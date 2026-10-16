"""Mammo-FM 20 + 40 mm region embeddings at every place of the second-opinions viewer (A1 candidates and Mammo-FM peaks),
pooled exactly as research/scripts/fm/fm_extract.py does, so fm_concepts.py can apply the CBIS-fitted Mammo-FM concept
probes there. Inference only (frozen Mammo-FM).
Also runs Mammo-FM's RetinaNet detector (research/scripts/fm/fm_detect.py, trained 2026-10-16 on CBIS with the encoder
frozen) on each image and writes its top-20 boxes into items.json as "det_cands" (centre y / x and box in display px,
detector score, hit = centre within 4 mm of the mass, probe_small = the 5 + 10 mm Mammo-FM map at the centre); the
20 + 40 mm embeddings at the box centres go into the npz as "<id>|det|...".

Run (after build_candidates.py, fm env):  /data/1TB/envs/fm/bin/python site/fm_points.py
Out:  site/_fm_points.npz (git-ignored): "<item id>|<a1|fm|det>|emb20" / "|emb40" -> (n places, 512);
      items.json gains "det_cands"
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research" / "scripts" / "fm"))
import fm_detect as D  # noqa: E402
import fm_extract as X  # noqa: E402

ROOT = Path("/data/1TB/breasts/cbis-ddsm/derived/cbm_r1")


def bilinear(grid, y_mm, x_mm):
    Z = np.asarray(grid["z"], np.float64)
    cy, cx = grid["cell_mm"]
    fy = min(max(y_mm / cy - 0.5, 0), Z.shape[0] - 1)
    fx = min(max(x_mm / cx - 0.5, 0), Z.shape[1] - 1)
    r0, c0 = int(fy), int(fx)
    r1, c1 = min(r0 + 1, Z.shape[0] - 1), min(c0 + 1, Z.shape[1] - 1)
    ty, tx = fy - r0, fx - c0
    return float((1 - ty) * ((1 - tx) * Z[r0, c0] + tx * Z[r0, c1]) + ty * ((1 - tx) * Z[r1, c0] + tx * Z[r1, c1]))


def det_cands(net, r, it):
    img, _, les = D.load_frame(r)
    les = les[: len(r["lesions"])] if r["lesions"] else les[:0]
    hz = D.hit_masks(les)
    (b, sc), = net.detect(torch.from_numpy(D.to_input(img))[None].cuda())
    s = X.PX2 / it["px_mm"]                                    # frame px -> display px
    out = []
    for k, (bb, v) in enumerate(zip(b, sc)):
        y0, x0, y1, x1 = map(float, D.to_box_frame(bb, img.shape))
        y, x = (y0 + y1) / 2, (x0 + x1) / 2
        out.append({"k": k + 1, "y": round(y * s, 1), "x": round(x * s, 1),
                    "box": [round(y0 * s, 1), round(x0 * s, 1), round(y1 * s, 1), round(x1 * s, 1)],
                    "det": round(float(v), 4), "hit": int(bool(D.hits_at(hz, y, x))),
                    "probe_small": round(bilinear(it["fm"], y * X.PX2, x * X.PX2), 4)})
    return out


def main():
    J = json.load(open(HERE / "_build_candidates" / "data" / "items.json"))
    recs = {}
    for ds in {it["set"] for it in J["items"]}:
        for l in open(ROOT / ds / "index.jsonl"):
            r = json.loads(l)
            recs[f"{ds}_{r['idx']:05d}"] = r
    frames = {k: r["frame"] for k, r in recs.items()}
    enc, proj, *_ = X.load_model("mammofm", "cuda")
    net = D.build("cuda")
    ck = torch.load(D.ART / "retinanet.pt", map_location="cpu", weights_only=False)
    res = net.load_state_dict(ck["model"], strict=False)
    assert all(k.startswith("efficientnet.") for k in res.missing_keys) and not res.unexpected_keys
    net.eval()
    out = {}
    for n, it in enumerate(J["items"]):
        it["det_cands"] = det_cands(net, recs[it["id"]], it)
        img = np.load(frames[it["id"]])["img"]
        x = torch.from_numpy(X.to_input(img))[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            fmap = enc.extract_features(x)[0].float()
        f = it["px_mm"] / X.PX2                                   # display px -> 0.125 mm frame px
        for src, L in (("a1", it["cands"]), ("fm", it["fm_cands"]), ("det", it["det_cands"])):
            pts = [("p", k, c["y"] * f, c["x"] * f) for k, c in enumerate(L)]
            pooled = X.pool(fmap, img.shape, pts)
            with torch.no_grad():
                for b in X.BOXES:
                    out[f"{it['id']}|{src}|emb{b:g}"] = proj(torch.stack(pooled[b])).cpu().numpy().astype(np.float32)
        if n % 20 == 0:
            print(n, len(J["items"]), flush=True)
    np.savez(HERE / "_fm_points.npz", **out)
    (HERE / "_build_candidates" / "data" / "items.json").write_text(json.dumps(J, separators=(",", ":"), allow_nan=False))
    print("done", len(out))


if __name__ == "__main__":
    main()
