"""Plain-language paraphrase of every place in the second-opinions viewer, written by a local LLM (Qwen3-30B-A3B AWQ,
as research/scripts/cbm/verbalize.py) from ONE model's output for that place, then checked; a text that fails a check is
replaced by a template sentence built from the same numbers. One model per box source (2026-10-15, user): A1's
candidates are described by the concept model; Mammo-FM's peaks by Mammo-FM's own probes (mass present 5 + 10 mm;
shape, margin, size, malignancy from the 20 + 40 mm concept probes, fm_concepts.py); Mammo-FM's detector boxes
(fm_detect.py, 2026-10-16) by the same Mammo-FM probes at the box centre, plus the detector's own box score.

Input per place: the reading model's name and mass probability; when it calls a mass likely (>= 0.5), its top-2 shapes
and margins with probabilities, radius and malignancy probability with verbalize.py's category words. No ground truth,
no rank (ranks change with the viewer's settings), no other model.
Checks: every probability in the text (0.xx or xx %) is one of the input's or a rule cut-off (0.30 / 0.50 / 0.70); no
other model named; no input field names; no forbidden word (verbalize.FORBIDDEN: BI-RADS, recommendations, diagnoses,
...); shape / margin words only those given; the fixed no-mass sentence when the model calls a mass unlikely; at most
70 words.

Run (after build_candidates.py, fm_points.py, fm_concepts.py):  /data/1TB/envs/vlm/bin/python site/paraphrase_candidates.py
Out:  site/_build_candidates/data/text.json {item id: {"a1": [text per candidate k], "fm": [...]}, "_summary": {...}}
"""

import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research" / "scripts" / "cbm"))
import verbalize as V  # noqa: E402

DATA = HERE / "_build_candidates" / "data"
MODEL = V.MODELS["qwen30b"]
SHAPES, MARGINS = V.SHAPES, V.MARGINS
THRESHOLDS = {0.30, 0.50, 0.70}            # the rule's cut-offs may be quoted
# one model per box source: A1's candidates are read by the concept model, Mammo-FM's peaks by Mammo-FM's own probes
READER = {"a1": {"name": "the concept model", "intro": "A1 proposed this region and the concept model read it.",
                 "p": "pc", "shape": "shape", "margin": "margin", "size": "size_mm", "malig": "malig",
                 "malig_how": "from its shape, margin and size reading"},
          "fm": {"name": "Mammo-FM", "intro": "This region is a peak of the Mammo-FM heatmap.",
                 "p": "probe_small", "shape": "fm_shape", "margin": "fm_margin", "size": "fm_size_mm", "malig": "fm_malig",
                 "malig_how": "from its malignancy probe"},
          "det": {"name": "Mammo-FM", "intro": "Mammo-FM's detector drew this box.",
                  "p": "probe_small", "shape": "fm_shape", "margin": "fm_margin", "size": "fm_size_mm", "malig": "fm_malig",
                  "malig_how": "from its malignancy probe"}}
SYSTEM = ("You explain, in plain language for a researcher browsing a mammogram viewer, what one model says about one "
          "marked region. You use only the information given.")
RULES = """Write 2 or 3 sentences, at most 60 words, no headings, no lists. Rules:
1. Start with how likely {name} thinks a mass is in this region: give its mass probability with two decimals.{det}
2. If there is a "mass_description", describe the most likely shape and margin with their probabilities, the estimated
   radius in mm, and the malignancy probability with two decimals and its category word exactly as given.
3. If there is no "mass_description", end with exactly this sentence: "{No_mass}" Say nothing about shape, margin,
   size or malignancy, and do not say that anything is missing or absent.
4. Talk only about {name}; mention no other model.
5. Write every probability as a decimal with two digits (0.81), never as a percentage. Never name the input fields
   (no "mass_description", no underscores).
6. Mention nothing that is not in the input: no BI-RADS category, no recommendation, no diagnosis, no calcifications,
   no breast density, no statement about whether the region is truly a mass."""
OTHER = {"a1": r"mammo-?fm|foundation model", "fm": r"concept model|\bA1\b", "det": r"concept model|\bA1\b"}
DET_RULE = (" If there is a \"detector_score\", also say that Mammo-FM's detector drew this box and give that score\n"
            "   with two decimals, as the second sentence; it is a box score, not a probability. Rule 3's ending sentence still\n"
            "   comes last.")


def sig(x):
    return 1 / (1 + math.exp(-x))


def no_mass(src):
    return f"{READER[src]['name'][0].upper() + READER[src]['name'][1:]} sees no mass here."


def record(c, src):
    R = READER[src]
    p = sig(c[R["p"]])
    rec = {"model": R["name"], "mass_probability": round(p, 2)}
    if src == "det":
        rec["detector_score"] = round(c["det"], 2)
    if p >= 0.5:
        sh = sorted(range(7), key=lambda i: -c[R["shape"]][i])[:2]
        mg = sorted(range(5), key=lambda i: -c[R["margin"]][i])[:2]
        rec["mass_description"] = {
            "shape": [{"name": V.NICE[SHAPES[i]], "probability": round(c[R["shape"]][i], 2)} for i in sh],
            "margin": [{"name": V.NICE[MARGINS[i]], "probability": round(c[R["margin"]][i], 2)} for i in mg],
            "radius_mm": round(c[R["size"]], 1), "malignancy_probability": round(c[R["malig"]], 2),
            "malignancy_category": V.category(c[R["malig"]]), "malignancy_source": R["malig_how"]}
    return rec


def allowed(rec):
    nums = {rec["mass_probability"]} | THRESHOLDS | ({rec["detector_score"]} if "detector_score" in rec else set())
    words = set()
    r = rec.get("mass_description")
    if r:
        nums |= {x["probability"] for x in r["shape"] + r["margin"]} | {r["malignancy_probability"]}
        inv = {v: k for k, v in V.NICE.items()}
        words = {inv[x["name"]] for x in r["shape"] + r["margin"]}
    return nums, words


def check(text, rec, src):
    nums, words = allowed(rec)
    said = [float(x) for x in re.findall(r"(?<![\d.])(0\.\d{1,2}|1\.00?)(?![\d.]*\s*mm)(?!\d)", text)]
    said += [float(x) / 100 for x in re.findall(r"(\d{1,3}(?:\.\d)?)\s*%", text)]
    bad_num = [x for x in said if not any(abs(x - n) < 0.005 for n in nums)]
    forb = sorted({m.group(0).lower() for f in V.FORBIDDEN for m in re.finditer(rf"\b{f}\b", text, re.I)})
    desc = {k for k in V.FORMS if V.mentions(text, k) is not None}
    extra = desc - words
    other = bool(re.search(OTHER[src], text, re.I))
    leaks = bool(re.search(r"_|mass[ _]description|\b(?:absent|missing|not (?:present|provided|available))\b", text, re.I))
    no_mass_ok = ("mass_description" in rec) or no_mass(src).lower() in text.lower()
    ok = not bad_num and not forb and not extra and not other and not leaks and no_mass_ok and len(text.split()) <= 70
    return ok, {"bad_numbers": bad_num, "forbidden": forb, "unsupported": sorted(extra), "other_model": other,
                "field_names": leaks, "no_mass_sentence": not no_mass_ok}


def template(rec, src):
    name = READER[src]["name"]
    t = f"{name[0].upper() + name[1:]} gives this region a mass probability of {rec['mass_probability']:.2f}."
    if "detector_score" in rec:
        t = f"Mammo-FM's detector drew this box (box score {rec['detector_score']:.2f}). " + t
    r = rec.get("mass_description")
    if r:
        t += (f" It reads it as {r['shape'][0]['name']} ({r['shape'][0]['probability']:.2f}) with "
              f"{r['margin'][0]['name']} margins ({r['margin'][0]['probability']:.2f}), about {r['radius_mm']} mm in "
              f"radius, malignancy probability {r['malignancy_probability']:.2f} ({r['malignancy_category']}).")
    else:
        t += " " + no_mass(src)
    return t


def main():
    from vllm import LLM, SamplingParams
    J = json.load(open(DATA / "items.json"))
    jobs = [(it["id"], src, k, record(c, src)) for it in J["items"] for src, L in (("a1", it["cands"]), ("fm", it["fm_cands"]),
                                                                       ("det", it["det_cands"])) for k, c in enumerate(L)]
    llm = LLM(MODEL, max_model_len=4096, gpu_memory_utilization=0.92, max_num_seqs=64, seed=0)
    msgs = [[{"role": "system", "content": SYSTEM},
             {"role": "user", "content": RULES.format(name=READER[src]["name"], No_mass=no_mass(src), det=DET_RULE if src == "det" else "") +
              "\n\nInput:\n" + json.dumps(rec, indent=1)}] for _, src, _, rec in jobs]
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=200), use_tqdm=True)
    keys = ("bad_numbers", "forbidden", "unsupported", "other_model", "field_names", "no_mass_sentence")
    T, fails, log = {}, {"n": len(jobs), "fallback": 0, "too_long": 0} | {k: 0 for k in keys}, []
    for (iid, src, k, rec), o in zip(jobs, outs):
        text = o.outputs[0].text.strip()
        ok, why = check(text, rec, src)
        if not ok:
            fails["fallback"] += 1
            for key in keys:
                fails[key] += bool(why[key])
            fails["too_long"] += len(text.split()) > 70
            log.append({"id": iid, "src": src, "k": k, "text": text, "why": why, "input": rec})
            text = template(rec, src)
        T.setdefault(iid, {"a1": [], "fm": [], "det": []})[src].append({"text": text, "llm": ok})
    T["_summary"] = fails | {"model": MODEL}
    (DATA / "text.json").write_text(json.dumps(T, separators=(",", ":")))
    (HERE / "_paraphrase_failures.json").write_text(json.dumps(log, indent=1, default=float))
    print(json.dumps(fails, indent=1))


if __name__ == "__main__":
    main()
