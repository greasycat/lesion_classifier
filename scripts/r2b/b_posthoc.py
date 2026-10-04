# purpose:     round-2 arm B POST HOC diagnostic (added after the real scores were seen; not pre-registered): do the B3a nets
#              score real masses lower than hybrid lesions? Centre-cell logits of A2 and B3a seeds 0-2 (base BN) on the 50
#              real Mass-Train mass crops (P-CBIS cal4c) and the 50 radius-matched hybrid crops of the realism audit; the
#              statistic is the max FCN logit over the 2 x 2 cells around the crop centre (mass centre at pixel 128)
# expectation: if B3a learned the insertion signature rather than the mass, its real-crop logits fall relative to A2 while
#              its hybrid-crop logits rise; no fitting, no test image
# created:     2026-10-04
"""Reads /data/1TB/breasts/artifacts/r2B/audit_crops.npz. Writes experiments/mammography-lesion-classification-r2B/posthoc_crops.json.
Run:  uv run python scripts/r2b/b_posthoc.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bshared as B  # noqa: E402

PB = "scripts/r2b/b_posthoc.py"


@torch.no_grad()
def centre_logit(net, X):
    z = []
    for k in range(0, len(X), 25):
        with torch.autocast("cuda", dtype=torch.float16):
            o = net(torch.from_numpy(X[k:k + 25])[:, None].to(B.DEV)).float()
        z.append(o[:, 3:5, 3:5].amax((1, 2)).cpu().numpy())
    return np.concatenate(z)


def main():
    d = np.load(B.ART / "audit_crops.npz", allow_pickle=True)
    nets = {"A2": B.load_net(B.A2_CKPT), **{f"B3a_s{k}": B.load_net(B.b3a_ckpt(k)) for k in range(3)}}
    R = {"post_hoc": True, "statistic": "max centre-cell logit (cells 3-4 x 3-4), crops of the realism audit", "nets": {}}
    for n, net in nets.items():
        zr, zh = centre_logit(net, d["real"]), centre_logit(net, d["hybrid"])
        R["nets"][n] = {"real_median": float(np.median(zr)), "real_frac_pos": float((zr > 0).mean()),
                        "hybrid_median": float(np.median(zh)), "hybrid_frac_pos": float((zh > 0).mean())}
    B.jdump(B.EXP / "posthoc_crops.json", R)
    B.sidecar(B.EXP / "posthoc_crops.json", "POST HOC: A2 vs B3a centre logits on the realism-audit real mass and hybrid crops",
              "added after real scoring; descriptive only", PB)
    print(R)


if __name__ == "__main__":
    main()
