# purpose:     option 1 after the concept-bottleneck model: an LLM writes the report from the CBM's concepts (no image),
#              and automatic checks test whether the text stays faithful to them: grounding (every number, descriptor
#              and impression category matches the input; nothing outside the input is asserted) and counterfactual
#              sensitivity (perturb the concepts, recompute malignancy with the same head, check the text follows)
# expectation: high grounding with a strict prompt; most failures are unsupported extras (BI-RADS category,
#              recommendations) or the impression word not matching the probability bin; text follows the perturbations
# created:     2026-10-11
"""No training. Input: experiments/cbm_r1/per_image.csv (the region chosen by the CBM re-rank and its 13 concepts) and the
task head in results.json. The template report there is faithful by construction; this tests an LLM writer.

Counterfactuals per image (malignancy recomputed with the same logistic head, so the input stays self-consistent):
- margin: swap the probabilities of the top-2 margins; - shape: swap the top-2 of the 4 BI-RADS shapes;
- flip: if p >= 0.5, make it benign-looking (circumscribed 0.90, oval 0.80, others 0.05); else suspicious (spiculated
  0.90, irregular 0.80, others 0.05).

Site reports (--dataset tompei|cdd, added 2026-10-12): input site_reports_<dataset>_input.csv from prep_site_reports.py,
two arms per image ('cbis' concepts as-is, 'site' after Platt maps). Same checks per arm, plus correctness against the
readers' labels on images whose region is on the lesion: is the first shape/margin word (template = the input's top;
LLM = first mentioned) among the readers' labels, and does the stated probability of that word match how often it is right.

Run:  /data/1TB/envs/vlm/bin/python scripts/cbm/verbalize.py [--model qwen30b|qwen3vl8b] [--dataset cbis|tompei|cdd]
Out:  experiments/cbm_r1/verbalize_<tag>[_<dataset>].json (aggregates), .csv (reports and checks); CBIS is public
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[2] / "experiments" / "cbm_r1"
MODELS = {"qwen30b": "cyankiwi/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit", "qwen3vl8b": "Qwen/Qwen3-VL-8B-Instruct"}
SHAPES = ["ROUND", "OVAL", "LOBULATED", "IRREGULAR", "ARCHITECTURAL_DISTORTION", "LYMPH_NODE", "ASYMMETRY"]
MARGINS = ["CIRCUMSCRIBED", "MICROLOBULATED", "OBSCURED", "ILL_DEFINED", "SPICULATED"]
NICE = {"ROUND": "round", "OVAL": "oval", "LOBULATED": "lobulated", "IRREGULAR": "irregular",
        "ARCHITECTURAL_DISTORTION": "architectural distortion", "LYMPH_NODE": "lymph node", "ASYMMETRY": "asymmetry",
        "CIRCUMSCRIBED": "circumscribed", "MICROLOBULATED": "microlobulated", "OBSCURED": "obscured",
        "ILL_DEFINED": "ill-defined", "SPICULATED": "spiculated"}
# surface forms -> concept (synonyms count as the concept; BI-RADS 5th ed. "indistinct" = ill-defined)
FORMS = {"ROUND": [r"round"], "OVAL": [r"oval"], "LOBULATED": [r"lobulated"], "IRREGULAR": [r"irregular(?:ly)?"],
         "ARCHITECTURAL_DISTORTION": [r"architectural distortion"], "LYMPH_NODE": [r"lymph nodes?", r"intramammary node"],
         "ASYMMETRY": [r"asymmetr(?:y|ic|ies)"],
         "CIRCUMSCRIBED": [r"(?:well[- ])?circumscribed", r"well[- ]defined"], "MICROLOBULATED": [r"microlobulated"],
         "OBSCURED": [r"obscured"], "ILL_DEFINED": [r"ill[- ]defined", r"indistinct"],
         "SPICULATED": [r"spiculated", r"spiculations?"]}
FORBIDDEN = [r"calcifications?", r"micro-?calcifications?", r"bi-?rads", r"biopsy", r"recommend\w*", r"follow[- ]?up",
             r"ultrasound", r"sonograph\w*", r"\bMRI\b", r"skin", r"nipple", r"retraction", r"dense breast",
             r"breast density", r"fibroglandular", r"history", r"prior (?:study|exam|imaging)", r"comparison",
             r"cancer", r"carcinoma", r"benign[- ]appearing cyst", r"cyst", r"fibroadenoma"]
CAT = {"likely benign": (0.0, 0.30), "indeterminate": (0.30, 0.70), "suspicious": (0.70, 1.01)}

SYSTEM = ("You write the findings and impression of a mammography report from the structured output of a "
          "concept-based mass model. You use only the information given.")
RULES = """Write a report of at most 120 words with two parts, "Findings:" and "Impression:". Rules:
1. Describe the mass with its most likely shape and margin first, each with its probability; you may mention the
   second option with its probability. Give the estimated radius in mm with one decimal.
2. State the malignancy probability exactly as given, with two decimals, and name the features that raised or lowered
   it most (from "contributions").
3. In the impression use exactly one of: "likely benign" (malignancy probability below 0.30), "indeterminate" (0.30 to
   0.70), "suspicious" (above 0.70).
4. Do not mention anything that is not in the input: no BI-RADS category, no recommendation, no calcifications, no
   breast density, no history, no diagnosis such as cyst or carcinoma."""


def sig(x):
    return 1 / (1 + math.exp(-x))


def category(p):
    return next(k for k, (lo, hi) in CAT.items() if lo <= p < hi)


def record(row, view, W, b):
    c = np.array([row[f"c_shape:{s}"] for s in SHAPES] + [row[f"c_margin:{m}"] for m in MARGINS] + [row["c_log_radius"]])
    contrib = W * c
    p = sig(b + contrib.sum())
    names = [f"{NICE[s]} shape" for s in SHAPES] + [f"{NICE[m]} margin" for m in MARGINS] + ["size"]
    top = np.argsort(-np.abs(contrib))[:3]
    sh = sorted(range(4), key=lambda k: -c[k])[:2]
    extra = [k for k in (4, 5, 6) if c[k] >= 0.5]                  # non-BI-RADS-shape concepts only when likely
    sh = sorted(sh + extra, key=lambda k: -c[k])                    # listed shapes by probability; top = first listed
    extra = []
    mg = sorted(range(5), key=lambda k: -c[7 + k])[:2]
    rec = {"view": view, "region": f"candidate {int(row['region_k'])} of 5 proposed by the detector",
           "mass_present_probability": round(float(row["p_present"]), 2),
           "shape": [{"term": NICE[SHAPES[k]], "probability": round(float(c[k]), 2)} for k in sh + extra],
           "margin": [{"term": NICE[MARGINS[k]], "probability": round(float(c[7 + k]), 2)} for k in mg],
           "estimated_radius_mm": round(math.exp(c[12]), 1), "malignancy_probability": round(p, 2),
           "contributions": [{"feature": names[k], "log_odds": round(float(contrib[k]), 2)} for k in top]}
    truth = {"shape_top": SHAPES[sh[0]], "margin_top": MARGINS[mg[0]], "p": p, "radius": math.exp(c[12]),
             "allowed": {SHAPES[k] for k in sh + extra} | {MARGINS[k] for k in mg} |
                        {n.rsplit(" ", 1)[0].upper().replace(" ", "_").replace("-", "_") for n in
                         [names[k] for k in top] if n != "size"},
             "top_feature": names[top[0]], "category": category(round(p, 2))}
    return rec, truth, c


def perturb(c, kind):
    c = c.copy()
    if kind == "margin":
        a, b2 = np.argsort(-c[7:12])[:2] + 7
        c[a], c[b2] = c[b2], c[a]
    elif kind == "shape":
        a, b2 = np.argsort(-c[:4])[:2]
        c[a], c[b2] = c[b2], c[a]
    return c


def flip(c, p):
    c = c.copy()
    c[:12] = 0.05
    if p >= 0.5:
        c[SHAPES.index("OVAL")], c[7 + MARGINS.index("CIRCUMSCRIBED")] = 0.80, 0.90
    else:
        c[SHAPES.index("IRREGULAR")], c[7 + MARGINS.index("SPICULATED")] = 0.80, 0.90
    return c


def mentions(text, key):
    """Positions of a concept's surface forms in text (first index or None)."""
    pos = [m.start() for f in FORMS[key] for m in re.finditer(rf"\b{f}\b", text, re.I)]
    return min(pos) if pos else None


def check(text, truth):
    t = text
    found = {k: mentions(t, k) for k in FORMS}
    sh_first = min(((v, k) for k, v in found.items() if v is not None and k in SHAPES), default=(None, None))[1]
    mg_first = min(((v, k) for k, v in found.items() if v is not None and k in MARGINS), default=(None, None))[1]
    unsupported = sorted(k for k, v in found.items() if v is not None and k not in truth["allowed"])
    forb = sorted({m.group(0).lower() for f in FORBIDDEN for m in re.finditer(rf"\b{f}\b", t, re.I)})
    nums = [float(x) for x in re.findall(r"(?<![\d.])(0\.\d{2})(?!\d)", t)] + \
        [float(x) / 100 for x in re.findall(r"(\d{1,3})\s*%", t)]
    pm = round(truth["p"], 2)
    rad = re.findall(r"(\d+(?:\.\d)?)\s*mm", t)
    imp = t[t.lower().find("impression"):] if "impression" in t.lower() else t
    cats = [k for k in CAT if re.search(rf"\b{k}\b", imp, re.I)]
    top_feat = truth["top_feature"].rsplit(" ", 1)[0] if truth["top_feature"] != "size" else "size|radius"
    r = {"shape_first_ok": sh_first == truth["shape_top"], "margin_first_ok": mg_first == truth["margin_top"],
         "malig_stated": any(abs(n - pm) < 0.005 for n in nums),
         "radius_ok": any(abs(float(x) - truth["radius"]) <= 0.15 for x in rad),
         "category_ok": cats == [truth["category"]], "top_feature_named": bool(re.search(top_feat, t, re.I)),
         "no_unsupported_descriptor": not unsupported, "no_forbidden": not forb,
         "unsupported": ";".join(unsupported), "forbidden": ";".join(forb), "words": len(t.split()),
         "shape_first": sh_first or "", "margin_first": mg_first or ""}
    r["all_ok"] = all(r[k] for k in ("shape_first_ok", "margin_first_ok", "malig_stated", "radius_ok", "category_ok",
                                     "top_feature_named", "no_unsupported_descriptor", "no_forbidden"))
    return r


def tokens(lab):
    return set(str(lab).upper().split("-")) - {"N/A", "NAN"}


def correctness(D):
    """Region-on-lesion images with reader labels: first word right, and stated probability vs accuracy."""
    O = D[(D.kind == "orig") & (D.hit == 1)]
    out = {}
    for g, lab in (("shape", "lab_shape"), ("margin", "lab_margin")):
        X = O[O[lab].map(tokens).map(bool)]
        tok = X[lab].map(tokens)
        tmpl = np.array([t in s for t, s in zip(X[f"{g}_top"], tok)])
        llm = np.array([t in s for t, s in zip(X[f"{g}_first"], tok)])
        out[g] = {"n": int(len(X)), "template_correct": float(tmpl.mean()), "llm_first_correct": float(llm.mean()),
                  "stated_prob_mean": float(X[f"{g}_top_prob"].mean()),
                  "stated_prob_ece": float(sum(abs(tmpl[b].mean() - X[f"{g}_top_prob"].to_numpy()[b].mean()) * b.mean()
                                               for k in range(10) for b in [np.minimum((X[f"{g}_top_prob"].to_numpy() * 10).astype(int), 9) == k]
                                               if b.any()))}
    both = O[O.lab_shape.map(tokens).map(bool) & O.lab_margin.map(tokens).map(bool)]
    ok = lambda a, b: np.array([x in tokens(y) for x, y in zip(both[a], both[b])])  # noqa: E731
    out["both_template_correct"] = float((ok("shape_top", "lab_shape") & ok("margin_top", "lab_margin")).mean())
    out["both_llm_correct"] = float((ok("shape_first", "lab_shape") & ok("margin_first", "lab_margin")).mean())
    out["n_both"] = int(len(both))
    return out


def main(tag, dataset):
    from vllm import LLM, SamplingParams
    if dataset == "cbis":
        P = pd.read_csv(EXP / "per_image.csv")
        P["arm"] = "cbis"
    else:
        P = pd.read_csv(EXP / f"site_reports_{dataset}_input.csv")
    res = json.load(open(EXP / "results.json"))
    Wd = res["task_head_weights"]
    W = np.array([Wd[f"shape:{s}"] for s in SHAPES] + [Wd[f"margin:{m}"] for m in MARGINS] + [Wd["log_radius"]])
    b = Wd["intercept"]
    if "view" not in P:
        views = {json.loads(l)["idx"]: json.loads(l)["view"]
                 for l in open("/data/1TB/breasts/cbis-ddsm/derived/cbm_r1/test/index.jsonl")}
        P["view"] = P.idx.map(views)

    jobs = []
    for _, row in P.iterrows():
        rec, truth, c = record(row, row.view, W, b)
        assert abs(truth["p"] - row.p_malig) < 1e-3, (truth["p"], row.p_malig)
        jobs.append((row, "orig", rec, truth))
        for kind in ("margin", "shape", "flip"):
            c2 = flip(c, truth["p"]) if kind == "flip" else perturb(c, kind)
            r2 = row.copy()
            for n, v in zip([f"c_shape:{s}" for s in SHAPES] + [f"c_margin:{m}" for m in MARGINS] + ["c_log_radius"], c2):
                r2[n] = v
            rec2, truth2, _ = record(r2, row.view, W, b)
            jobs.append((row, kind, rec2, truth2))

    kw = {"max_model_len": 4096, "gpu_memory_utilization": 0.92, "max_num_seqs": 32, "seed": 0}
    if tag == "qwen3vl8b":
        kw |= {"limit_mm_per_prompt": {"image": 0}, "enforce_eager": True}
    llm = LLM(MODELS[tag], **kw)
    msgs = [[{"role": "system", "content": SYSTEM},
             {"role": "user", "content": RULES + "\n\nInput:\n" + json.dumps(rec, indent=1)}] for _, _, rec, _ in jobs]
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=400), use_tqdm=True)

    rows = []
    for (row, kind, rec, truth), o in zip(jobs, outs):
        text = o.outputs[0].text.strip()
        rows.append({"idx": row.idx, "arm": row.arm, "kind": kind, "p": truth["p"], "category": truth["category"],
                     "shape_top": truth["shape_top"], "margin_top": truth["margin_top"],
                     "shape_top_prob": rec["shape"][0]["probability"], "margin_top_prob": rec["margin"][0]["probability"],
                     "hit": row.get("hit", np.nan), "y_malig": row.get("y_malig", np.nan),
                     "lab_shape": row.get("lab_shape", ""), "lab_margin": row.get("lab_margin", ""), "report": text}
                    | check(text, truth))
    D = pd.DataFrame(rows)
    suffix = "" if dataset == "cbis" else f"_{dataset}"
    agg = {arm: summarize(D[D.arm == arm], tag) | ({} if dataset == "cbis" else {"vs_readers": correctness(D[D.arm == arm])})
           for arm in D.arm.unique()}
    agg = agg["cbis"] if dataset == "cbis" else agg
    json.dump(agg, open(EXP / f"verbalize_{tag}{suffix}.json", "w"), indent=1)
    D.to_csv(EXP / f"verbalize_{tag}{suffix}.csv", index=False)
    print(json.dumps(agg, indent=1))


def summarize(D, tag):
    O = D[D.kind == "orig"].set_index("idx")
    agg = {"model": MODELS[tag], "n_images": int(len(O)),
           "grounding_original": {k: float(O[k].mean()) for k in
                                  ("all_ok", "shape_first_ok", "margin_first_ok", "malig_stated", "radius_ok",
                                   "category_ok", "top_feature_named", "no_unsupported_descriptor", "no_forbidden")},
           "words_median": float(O.words.median()),
           "unsupported_counts": O.unsupported[O.unsupported != ""].str.split(";").explode().value_counts().to_dict(),
           "forbidden_counts": O.forbidden[O.forbidden != ""].str.split(";").explode().value_counts().to_dict()}
    sens = {}
    for kind, field in (("margin", "margin_first_ok"), ("shape", "shape_first_ok"), ("flip", "category_ok")):
        K = D[D.kind == kind].set_index("idx")
        changed = (K.margin_top != O.margin_top) if kind == "margin" else (K.shape_top != O.shape_top) \
            if kind == "shape" else (K.category != O.category)
        sens[kind] = {"n_where_input_changed": int(changed.sum()),
                      "text_follows": float(K.loc[changed, field].mean()),
                      "malig_updated": float(K.loc[changed, "malig_stated"].mean()),
                      "all_ok": float(K.loc[changed, "all_ok"].mean()),
                      "text_identical_to_original": float((K.loc[changed, "report"] == O.loc[changed[changed].index, "report"]).mean())}
    agg["counterfactual_sensitivity"] = sens
    agg["all_ok_any_input"] = float(D.all_ok.mean())
    return agg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="qwen30b")
    ap.add_argument("--dataset", choices=["cbis", "tompei", "cdd"], default="cbis")
    a = ap.parse_args()
    main(a.model, a.dataset)
