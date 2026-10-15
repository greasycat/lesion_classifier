"""Plain-language paraphrase of every place in the second-opinions viewer (A1 candidates and Mammo-FM peaks), written
by a local LLM (Qwen3-30B-A3B AWQ, as research/scripts/cbm/verbalize.py) from that place's model outputs only, then
checked; a text that fails a check is replaced by a template sentence built from the same numbers.

Input per place: Mammo-FM mass probability (5 + 10 mm probe), concept-model mass probability, A1's raw score
sigmoid(z); when the concept model calls a mass likely (>= 0.5), its top-2 shapes and margins with probabilities, radius
and malignancy probability (from the concepts) with verbalize.py's category words. No ground truth, no rank (ranks
change with the viewer's settings).
Checks: every probability in the text (0.xx or xx %) is one of the input's or a rule cut-off (0.30 / 0.50 / 0.70);
the agree / disagree statement matches the input (precomputed, so the LLM only restates it); no input field names; no forbidden word (verbalize.FORBIDDEN:
BI-RADS, recommendations, diagnoses, ...); shape / margin words only those given; none at all when the concept model
calls a mass unlikely; at most 80 words.

Run (after build_candidates.py):  /data/1TB/envs/vlm/bin/python site/paraphrase_candidates.py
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
SYSTEM = ("You explain, in plain language for a researcher browsing a mammogram viewer, what several models say about "
          "one marked region. You use only the information given.")
RULES = """Write 2 or 3 sentences, at most 70 words, no headings, no lists. Rules:
1. First say how likely the models think a mass is in this region: give the Mammo-FM and the concept-model mass
   probabilities with two decimals, then state the "agreement" exactly as given. You may add that A1's score is high
   or low as given in "A1_level".
2. If there is a "mass_description", describe the most likely shape and margin with their probabilities, the estimated
   radius in mm, and the malignancy probability with two decimals and its category word exactly as given.
3. If there is no "mass_description", end with exactly this sentence: "The concept model sees no mass here." Say
   nothing else about shape, margin, size or malignancy, and do not say that anything is missing or absent.
4. Write every probability as a decimal with two digits (0.81), never as a percentage. Never name the input fields
   (no "mass_description", no underscores).
5. Mention nothing that is not in the input: no BI-RADS category, no recommendation, no diagnosis, no calcifications,
   no breast density, no statement about whether the region is truly a mass."""
SHAPES, MARGINS = V.SHAPES, V.MARGINS
AGREE = {2: "the two models agree that a mass is likely", 0: "the two models agree that a mass is unlikely",
         "split": "the two models disagree"}
THRESHOLDS = {0.30, 0.50, 0.70}            # the rule's cut-offs may be quoted


def sig(x):
    return 1 / (1 + math.exp(-x))


def record(c):
    pc = sig(c["pc"])
    f, a = sig(c["probe_small"]), sig(c["z"])
    rec = {"mammo_fm_mass_probability": round(f, 2), "concept_model_mass_probability": round(pc, 2),
           "agreement": AGREE[(f >= 0.5) + (pc >= 0.5)] if (f >= 0.5) == (pc >= 0.5) else AGREE["split"],
           "A1_score": round(a, 2), "A1_level": "high" if a >= 0.5 else "low"}
    if pc >= 0.5:
        sh = sorted(range(7), key=lambda i: -c["shape"][i])[:2]
        mg = sorted(range(5), key=lambda i: -c["margin"][i])[:2]
        rec["mass_description"] = {
            "shape": [{"name": V.NICE[SHAPES[i]], "probability": round(c["shape"][i], 2)} for i in sh],
            "margin": [{"name": V.NICE[MARGINS[i]], "probability": round(c["margin"][i], 2)} for i in mg],
            "radius_mm": round(c["size_mm"], 1), "malignancy_probability": round(c["malig"], 2),
            "malignancy_category": V.category(c["malig"])}
    return rec


def allowed(rec):
    nums = {rec["mammo_fm_mass_probability"], rec["concept_model_mass_probability"], rec["A1_score"]} | THRESHOLDS
    words = set()
    r = rec.get("mass_description")
    if r:
        nums |= {x["probability"] for x in r["shape"] + r["margin"]} | {r["malignancy_probability"]}
        inv = {v: k for k, v in V.NICE.items()}
        words = {inv[x["name"]] for x in r["shape"] + r["margin"]}
    return nums, words


def check(text, rec):
    nums, words = allowed(rec)
    said = [float(x) for x in re.findall(r"(?<![\d.])(0\.\d{1,2}|1\.00?)(?![\d.]*\s*mm)(?!\d)", text)]
    said += [float(x) / 100 for x in re.findall(r"(\d{1,3}(?:\.\d)?)\s*%", text)]
    bad_num = [x for x in said if not any(abs(x - n) < 0.005 for n in nums)]
    disagree = bool(re.search(r"\bdisagree", text, re.I))
    split = rec["agreement"] == AGREE["split"]
    agree_ok = disagree if split else (bool(re.search(r"\bagree", text, re.I)) and not disagree)
    leaks = bool(re.search(r"_|mass[ _]description|concept[ _]reading|\b(?:absent|missing|not (?:present|provided|available))\b",
                           text, re.I))
    forb = sorted({m.group(0).lower() for f in V.FORBIDDEN for m in re.finditer(rf"\b{f}\b", text, re.I)})
    desc = {k for k in V.FORMS if V.mentions(text, k) is not None}
    extra = desc - words
    ok = not bad_num and not forb and not extra and agree_ok and not leaks and len(text.split()) <= 80
    return ok, {"bad_numbers": bad_num, "forbidden": forb, "unsupported": sorted(extra), "agreement": not agree_ok,
                "field_names": leaks}


def template(rec):
    f, cm = rec["mammo_fm_mass_probability"], rec["concept_model_mass_probability"]
    t = f"Mammo-FM gives a mass probability of {f:.2f} and the concept model {cm:.2f}, so {rec['agreement']}."
    r = rec.get("mass_description")
    if r:
        t += (f" The concept model reads it as {r['shape'][0]['name']} ({r['shape'][0]['probability']:.2f}) with "
              f"{r['margin'][0]['name']} margins ({r['margin'][0]['probability']:.2f}), about {r['radius_mm']} mm in "
              f"radius, malignancy probability {r['malignancy_probability']:.2f} ({r['malignancy_category']}).")
    else:
        t += " The concept model sees no mass here."
    return t


def main():
    from vllm import LLM, SamplingParams
    J = json.load(open(DATA / "items.json"))
    jobs = [(it["id"], src, k, record(c)) for it in J["items"] for src, L in (("a1", it["cands"]), ("fm", it["fm_cands"]))
            for k, c in enumerate(L)]
    llm = LLM(MODEL, max_model_len=4096, gpu_memory_utilization=0.92, max_num_seqs=64, seed=0)
    msgs = [[{"role": "system", "content": SYSTEM},
             {"role": "user", "content": RULES + "\n\nInput:\n" + json.dumps(rec, indent=1)}] for *_, rec in jobs]
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=200), use_tqdm=True)
    T, fails, log = {}, {"n": len(jobs), "fallback": 0, "bad_numbers": 0, "forbidden": 0, "unsupported": 0,
                         "agreement": 0, "field_names": 0, "too_long": 0}, []
    for (iid, src, k, rec), o in zip(jobs, outs):
        text = o.outputs[0].text.strip()
        ok, why = check(text, rec)
        if not ok:
            fails["fallback"] += 1
            for key in ("bad_numbers", "forbidden", "unsupported", "agreement", "field_names"):
                fails[key] += bool(why[key])
            fails["too_long"] += len(text.split()) > 80
            log.append({"id": iid, "src": src, "k": k, "text": text, "why": why, "input": rec})
            text = template(rec)
        T.setdefault(iid, {"a1": [], "fm": []})[src].append({"text": text, "llm": ok})
    T["_summary"] = fails | {"model": MODEL}
    (DATA / "text.json").write_text(json.dumps(T, separators=(",", ":")))
    (DATA.parent.parent / "_paraphrase_failures.json").write_text(json.dumps(log, indent=1, default=float))
    print(json.dumps(fails, indent=1))


if __name__ == "__main__":
    main()
