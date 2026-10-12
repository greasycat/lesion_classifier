# purpose:     inputs for site-recalibrated reports: for the clean images of an external site, the region the CBIS
#              re-rank picks and its concepts twice, as CBIS gives them ('cbis') and after per-concept Platt maps
#              fitted on the site's calibration half ('site'); verbalize.py then writes and checks reports for both
# expectation: 'site' reports name the readers' shape/margin far more often than 'cbis' reports, and their stated
#              probabilities match how often the stated word is right
# created:     2026-10-12
"""Calibration half = one random patient halving (seed 0); maps fitted on lesion-centred crops of those patients (as in
recal_external.py), applied to the re-ranked region of the other half's clean images. Shape maps cover the 4 BI-RADS
shapes and margin maps the 5 margins; the 3 non-mass shapes keep CBIS probabilities. Malignancy = the fixed CBIS head
(results.json task_head_weights) on each arm's concepts, so every report input stays self-consistent.

Run:  cd research && uv run --project .. --with scikit-learn --with pandas --with scipy python scripts/cbm/prep_site_reports.py --dataset tompei
Out:  experiments/cbm_r1/site_reports_<dataset>_input.csv (one row per image and arm)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_cbm as E  # noqa: E402
import recal_external as R  # noqa: E402
import train_cbm as T  # noqa: E402

CN = [f"c_shape:{s}" for s in T.SHAPES] + [f"c_margin:{m}" for m in T.MARGINS] + ["c_log_radius"]


def main(ds):
    cbm, _ = E.load("cbm")
    Rall, Fx = T.load_split(ds)
    clean = [r for r in Rall if r["lesions"] and r.get("multiplicity") == "Single" and len(r["lesions"]) == 1]
    pts = np.unique([r["patient_id"] for r in clean])
    cal_p = set(np.random.default_rng(0).permutation(pts)[: len(pts) // 2])

    # maps from lesion-centred crops of the calibration half
    pos, _ = T.samples([r for r in clean if r["patient_id"] in cal_p])
    o = T.predict(cbm, pos, Fx)
    ys, ms = np.stack([p["shape"][R.SH] for p in pos]), np.array([p["m_shape"] for p in pos]) > 0
    ym, mm = np.stack([p["margin"] for p in pos]), np.array([p["m_margin"] for p in pos]) > 0
    map_s = R.Maps("platt", o["shape"][:, R.SH], ys, ms)
    map_m = R.Maps("platt", o["margin"], ym, mm)

    # re-ranked region of the test half's clean images
    test = [r for r in clean if r["patient_id"] not in cal_p]
    alpha = json.load(open(E.OUT / "results.json"))["rerank_A1_top5"]["alpha"]["pc"]
    sd = json.load(open(E.OUT / f"external_{ds}.json"))["fixed_from_cbis"]["sd"]
    it = E.cand_items(test)
    oc = T.predict(cbm, it, Fx)
    s = np.array([q["z"] for q in it]) / sd["z"] + alpha * oc["present"] / sd["pc"]
    best = pd.DataFrame({"idx": [q["idx"] for q in it], "s": s}).groupby("idx").s.idxmax()

    Wd = json.load(open(E.OUT / "results.json"))["task_head_weights"]
    W = np.array([Wd[c[2:]] for c in CN[:-1]] + [Wd["log_radius"]])
    rows = []
    for r in test:
        n = int(best[r["idx"]])
        q, L = it[n], r["lesions"][0]
        c_cbis = E.cvec(oc, n)
        c_site = c_cbis.copy()
        c_site[R.SH] = map_s.prob(oc["shape"][n][None, R.SH])[0]
        c_site[7:12] = map_m.prob(oc["margin"][n][None])[0]
        for arm, c in (("cbis", c_cbis), ("site", c_site)):
            rows.append({"idx": r["idx"], "arm": arm, "patient_id": r["patient_id"], "view": r["view"],
                         "region_k": q["k"] + 1, "hit": q["hit"], "p_present": float(R.sig(oc["present"][n])),
                         "p_malig": float(R.sig(Wd["intercept"] + W @ c)), "y_malig": int(L["pathology"] == "MALIGNANT"),
                         "lab_shape": L["shape"], "lab_margin": L["margins"]} | dict(zip(CN, map(float, c))))
    D = pd.DataFrame(rows)
    D.to_csv(E.OUT / f"site_reports_{ds}_input.csv", index=False)
    print(ds, "calibration patients", len(cal_p), "| test images", len(test), "| region on lesion", int(D[D.arm == "cbis"].hit.sum()))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cdd", "tompei"], default="tompei")
    main(ap.parse_args().dataset)
