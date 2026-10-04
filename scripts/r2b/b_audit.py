# purpose:     round-2 arm B realism audit (design protocol (6)), run before any real scoring: can a small CNN tell the 50
#              hybrid crops (M-SYNTH lesion inserted into P-CBIS bg backgrounds, centred on the lesion) from 50 real
#              Mass-Train mass crops (P-CBIS cal4c patients, eq. radius 4-11 mm, radius-matched)? Classifier = ResNet-18
#              trunk (GMIC NYU local net, frozen; A2's trunk as a secondary) -> global average pool -> L2 logistic head,
#              5-fold cross-validation grouped by patient; pooled out-of-fold AUROC (fold seed 0 declared; seeds 1-9 spread)
# expectation: the design wants an AUROC near 0.5; an AUROC above 0.9 flags the hybrid as separable, and every B3a gain
#              is then reported with that caveat. Nothing is fitted on test data; the audit does not feed any model
# created:     2026-10-04
"""Reads /data/1TB/breasts/artifacts/r2B/audit_crops.npz. Writes experiments/mammography-lesion-classification-r2B/audit.json.
Run:  uv run python scripts/r2b/b_audit.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bshared as B  # noqa: E402
from bshared import acore  # noqa: E402

PB = "scripts/r2b/b_audit.py"


@torch.no_grad()
def feats(net, X):
    out = []
    for k in range(0, len(X), 25):
        x = torch.from_numpy(X[k:k + 25])[:, None].to(B.DEV)
        out.append(net.trunk(x).mean((2, 3)).float().cpu().numpy())
    return np.concatenate(out)


def cv_auc(F, y, groups, seed):
    oof = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(F, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        clf.fit(F[tr], y[tr])
        oof[te] = clf.predict_proba(F[te])[:, 1]
    return float(roc_auc_score(y, oof))


def main():
    d = np.load(B.ART / "audit_crops.npz", allow_pickle=True)
    rm, hm = json.loads(str(d["real_meta"])), json.loads(str(d["hybrid_meta"]))
    X = np.concatenate([d["hybrid"], d["real"]]).astype(np.float32)
    y = np.r_[np.ones(len(d["hybrid"])), np.zeros(len(d["real"]))]
    groups = np.array([f"bg_{m['patient_id']}" for m in hm] + [f"real_{m['patient_id']}" for m in rm])
    R = {"n_hybrid": int(y.sum()), "n_real": int((1 - y).sum()), "label": "1 = hybrid, 0 = real Mass-Train mass",
         "classifier": "frozen ResNet-18 trunk -> GAP (512) -> standardised L2 logistic (C = 1); StratifiedGroupKFold(5) by patient",
         "trunks": {}}
    gm, _ = acore.build("centre")
    a2, _ = acore.build("centre", ckpt=B.A2_CKPT)
    for name, net in (("gmic_nyu", gm), ("a2", a2)):
        F = feats(net.to(B.DEV).eval(), X)
        aucs = [cv_auc(F, y, groups, s) for s in range(10)]
        R["trunks"][name] = {"auroc_seed0": aucs[0], "auroc_seeds_0_9": aucs, "auroc_mean": float(np.mean(aucs)),
                             "auroc_range": [float(min(aucs)), float(max(aucs))]}
    # crop-level intensity summary (a trivial separability check)
    R["centre_10mm_mean_std"] = {"hybrid": float(d["hybrid"][:, 88:168, 88:168].mean()), "real": float(d["real"][:, 88:168, 88:168].mean())}
    prim = R["trunks"]["gmic_nyu"]["auroc_seed0"]
    R["declared_primary"] = "gmic_nyu, fold seed 0"
    R["separable_flag_gt_0.9"] = bool(prim > 0.9)
    B.jdump(B.EXP / "audit.json", R)
    B.sidecar(B.EXP / "audit.json", "arm B realism audit: hybrid vs real Mass-Train mass crops, frozen-trunk logistic, patient-grouped 5-fold CV AUROC",
              "about 0.5 wanted; > 0.9 flags separability (every B3a gain then carries the caveat)", PB)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
