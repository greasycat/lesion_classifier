"""Mammo-FM's own reading of every place in the second-opinions viewer: the CBIS-fitted Mammo-FM concept probes of
research/scripts/fm/fm_probe.py (shape 7 + margin 5 one-vs-rest logistic, ridge log radius, direct malignancy logistic;
20 + 40 mm embeddings), re-derived here (deterministic, same rows; checked against fm_probe.json) and applied to the
embeddings from fm_points.py (A1 candidates, Mammo-FM peaks, Mammo-FM detector boxes). Writes fm_shape, fm_margin, fm_size_mm, fm_malig into each place of items.json.
Check: at A1's candidates the recomputed 20 + 40 mm mass-present probe matches the stored one.

Run (after fm_points.py):  cd research && uv run --project .. --with scikit-learn --with pandas python ../site/fm_concepts.py
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research" / "scripts" / "cbm"))
sys.path.insert(0, str(HERE.parent / "research" / "scripts" / "fm"))
import eval_cbm as E  # noqa: E402
import fm_probe as P  # noqa: E402
import train_cbm as T  # noqa: E402

DATA = HERE / "_build_candidates" / "data"


def main():
    _, ck = E.load("cbm")
    val_p = set(ck["val_patients"])
    Rtr, _ = [json.loads(l) for l in open(T.ROOT / "train" / "index.jsonl")], None
    pr = P.Probes("mammofm", Rtr, val_p)
    ref = json.load(open(P.F.OUT / "fm_probe.json"))["probe_fits"]["mammofm"]
    assert pr.info == ref, "probes differ from fm_probe.json"
    Z = np.load(HERE / "_fm_points.npz")
    J = json.load(open(DATA / "items.json"))
    dev = []
    for it in J["items"]:
        for src, L in (("a1", it["cands"]), ("fm", it["fm_cands"]), ("det", it["det_cands"])):
            Xf = np.c_[P.F.unit(Z[f"{it['id']}|{src}|emb20"]), P.F.unit(Z[f"{it['id']}|{src}|emb40"])]
            Xs = pr.sc.transform(Xf)
            c = pr.concepts(Xs)
            pm = pr.malig.predict_proba(Xs)[:, 1]
            if src == "a1":
                dev += list(pr.present.decision_function(Xs) - np.array([p["probe_mammofm"] for p in L]))
            for k, p in enumerate(L):
                p["fm_shape"] = [round(float(v), 3) for v in c["shape"][k]]
                p["fm_margin"] = [round(float(v), 3) for v in c["margin"][k]]
                p["fm_size_mm"] = round(float(np.exp(c["size"][k])), 1)
                p["fm_malig"] = round(float(pm[k]), 3)
    dev = np.abs(dev)
    print("A1 candidates: |recomputed - stored| 20+40 mm probe logit: median", np.median(dev).round(4), "max", dev.max().round(4))
    assert np.median(dev) < 0.05, "recomputed embeddings do not match fm_extract"
    (DATA / "items.json").write_text(json.dumps(J, separators=(",", ":"), allow_nan=False))
    print("written", len(J["items"]))


if __name__ == "__main__":
    main()
