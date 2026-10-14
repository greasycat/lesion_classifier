# purpose:     one table and figure of candidate AUROC (A1's top-20 on mass images, hit vs miss) for every scorer on
#              every set we hold: CBIS Mass-Test, TOMPEI, DMID, VinDr, M-SYNTH test (added 2026-10-14)
# expectation: none (collation of fm_eval.json / fm_probe.json; nothing re-run)
# created:     2026-10-14
"""Values copied from experiments/fm_r1/fm_probe.json (A1, concept model, probes, fusions) and fm_eval.json (zero-shot,
20 mm box). Point estimates only (the JSONs hold no AUROC CIs). CBIS Mass-Test is in-site for everything fitted on CBIS
(concept model, probes, fusion weights); Mammo-CLIP saw VinDr in pretraining, so its VinDr cells are not external.
M-SYNTH test = held-out phantoms of A1's own training domain (synthetic); external for everything else.

Run:  cd research && uv run --project .. --with matplotlib --with pandas python scripts/fm/candidate_auroc.py
Out:  experiments/fm_r1/candidate_auroc.{csv,png}
"""

import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "experiments" / "fm_r1"
SETS = {"cbis_test": "CBIS Mass-Test\n(in-site)", "tompei_clean": "TOMPEI-CMMD", "dmid_clean": "DMID",
        "vindr_clean": "VinDr-Mammo",
        "msynth_test": "M-SYNTH test\n(A1's domain)"}
ROWS = [  # (label, source file, scorer key)
    ("A1 (heatmap)", "probe", "z"),
    ("Concept model, mass-present", "probe", "pc"),
    ("Mammo-CLIP zero-shot", "eval", "mammoclip_mass_20"),
    ("Mammo-FM zero-shot", "eval", "mammofm_mass_20"),
    ("Mammo-CLIP probe", "probe", "probe_mammoclip"),
    ("Mammo-FM probe", "probe", "probe_mammofm"),
    ("A1 + concept model", "probe", "A1+CBM"),
    ("A1 + concept + Mammo-FM zero-shot", "probe", "A1+CBM+mammofm_mass_20"),
    ("A1 + Mammo-FM probe", "probe", "A1+probe_mammofm"),
    ("A1 + concept + Mammo-FM probe", "probe", "A1+CBM+probe_mammofm"),
]


def main():
    J = {"probe": json.load(open(OUT / "fm_probe.json")), "eval": json.load(open(OUT / "fm_eval.json"))}
    T = pd.DataFrame({SETS[d]: [J[f][d]["scorers"][k]["candidate_auroc"] for _, f, k in ROWS] for d in SETS},
                     index=[r[0] for r in ROWS])
    n = {SETS[d]: (J["probe"][d]["n_masses"], J["probe"][d]["n_images"]) for d in SETS}
    T.rename(columns=lambda c: c.replace("\n", " ")).to_csv(OUT / "candidate_auroc.csv", float_format="%.3f")

    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    im = ax.imshow(T.to_numpy(), cmap="RdYlGn", vmin=0.2, vmax=1.0, aspect="auto")
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            v = T.iat[i, j]
            star = "*" if T.index[i].startswith("Mammo-CLIP") and "VinDr" in T.columns[j] else ""
            bold = v == T.iloc[:, j].max()
            ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=10,
                    fontweight="bold" if bold else "normal")
    ax.set_xticks(range(T.shape[1]), [f"{c}\n{n[c][0]} masses\n{n[c][1]} images" for c in T.columns], fontsize=9)
    ax.set_yticks(range(T.shape[0]), T.index, fontsize=9)
    ax.xaxis.tick_top()
    for y in (0.5, 1.5, 5.5):
        ax.axhline(y, color="white", lw=2.5)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="candidate AUROC (0.5 = chance)")
    fig.text(0.01, 0.01, "A1's top-20 candidates on mass images, hit vs miss; bold = best per set. Fitted parts "
             "(concept model, probes, fusion weights) on CBIS Mass-Training only.\n* Mammo-CLIP saw VinDr in "
             "pretraining (not external). Mammo-CLIP zero-shot is inverted (< 0.5) on every real set.", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "candidate_auroc.png", dpi=160)
    print(T.to_string())


if __name__ == "__main__":
    main()
