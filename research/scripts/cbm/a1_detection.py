# purpose:     A1's own detection performance from its top-20 candidates on CBIS Mass-Test and TOMPEI: candidate-level
#              AUROC of its score (on a mass vs not), FROC (mass sensitivity vs false regions per image, threshold on
#              A1's score across images), recall at k, and image-level mass-vs-normal AUROC (TOMPEI normals)
# expectation: candidate AUROC well above 0.5 but FROC sensitivity low at <= 1 false region per image; mass vs normal
#              about 0.67 (eval_external.py)
# created:     2026-10-12
"""Candidates: <split>/cands_k20.jsonl (prep_cbm.py --cands 20); hit = peak within 4 mm of a lesion mask. Mass sets as
hitl_topk.py (CBIS all masses; TOMPEI clean single-mass images, plus normal breasts for false regions and the image
AUROC). FROC: one threshold on A1's score z over all candidates of all images; a mass counts as found when a kept
candidate hits it; false regions = kept candidates that hit nothing, per image (normals included on TOMPEI).

Run:  cd research && uv run --project .. --with scikit-learn --with pandas python scripts/cbm/a1_detection.py
Out:  experiments/cbm_r1/a1_detection.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cbm as T  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "experiments" / "cbm_r1"
FP = (0.25, 0.5, 1, 2, 4, 8)

res = {}
for ds in ("test", "tompei", "dmid", "vindr", "msynth"):
    R = {json.loads(l)["idx"]: json.loads(l) for l in open(T.ROOT / ds / "index.jsonl")}
    K = {json.loads(l)["idx"]: json.loads(l)["cands"] for l in open(T.ROOT / ds / "cands_k20.jsonl")}
    keep = [i for i, r in R.items() if (not r["lesions"] and r.get("multiplicity", "Normal") == "Normal") or ds == "test" or
            (r.get("multiplicity") == "Single" and len(r["lesions"]) == 1)]
    rows = [{"idx": i, "k": k + 1, "z": c["z"], "hit": int(any(c["hits"])), "les": bool(R[i]["lesions"]),
             "hits": c["hits"]} for i in keep for k, c in enumerate(K[i])]
    D = pd.DataFrame(rows)
    M = D[D.les]
    n_img, n_mass = len(keep), sum(len(R[i]["lesions"]) for i in keep)
    out = {"n_images": n_img, "n_mass_images": int(M.idx.nunique()), "n_normal_images": int(n_img - M.idx.nunique()),
           "n_masses": n_mass,
           "candidate_auroc_on_mass_images": round(float(roc_auc_score(M.hit, M.z)), 4),
           "candidate_hit_rate_by_rank": {k: round(float(M[M.k == k].hit.mean()), 3) for k in (1, 2, 3, 5, 10, 20)}}
    # FROC by threshold on z across images
    zs = np.sort(D.z.unique())[::-1]
    froc = []
    for fp in FP:
        for t in zs:                               # smallest threshold with false regions/image <= fp
            if ((D.z >= t) & (D.hit == 0)).sum() / n_img > fp:
                break
            thr = t
        kept = D[D.z >= thr]
        found = sum(any(h[j] for h in kept[kept.idx == i].hits) for i in keep for j in range(len(R[i]["lesions"])))
        froc.append({"false_per_image": fp, "threshold_z": float(thr), "mass_sensitivity": round(found / n_mass, 3),
                     "kept_per_image": round(len(kept) / n_img, 2)})
    out["froc"] = froc
    if out["n_normal_images"]:
        G = D.groupby("idx").agg(z=("z", "max"), les=("les", "first"))
        out["image_mass_vs_normal_auroc_max_z"] = round(float(roc_auc_score(G.les, G.z)), 4)
    res[{"test": "cbis_test", "tompei": "tompei_clean", "dmid": "dmid_clean", "vindr": "vindr_clean", "msynth": "msynth_test"}[ds]] = out
json.dump(res, open(OUT / "a1_detection.json", "w"), indent=1)
print(json.dumps(res, indent=1))
