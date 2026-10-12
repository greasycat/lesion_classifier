# purpose:     first multimodal experiment: does an off-the-shelf VLM add anything to the frozen A1 map, and does its
#              text depend on A1's evidence? Arms: V (image only), VA (image + A1 top-3 regions as words + crops),
#              T (A1 words only, no image), and three counterfactuals of VA: swap (A1 scores reversed across the
#              regions), content (the crop of the region that holds the mass replaced by a background crop), decoy
#              (A1's regions replaced by random mass-free regions with A1's original scores)
# expectation: literature (VILA-M3, ChatCAD, MammoVQA): VA ~ A1 alone (pass-through); V near chance at localization;
#              swap moves the choice with the scores; content changes little; decoy collapses VA hit rate
# created:     2026-10-11
"""No training. Model: Qwen/Qwen3-VL-8B-Instruct (bf16, vLLM, greedy, JSON-schema constrained output).
Inputs from prep_inputs.py. Raw outputs -> <split dir>/vlm_<model tag>.jsonl (one row per image x arm).

Run:  /data/1TB/envs/vlm/bin/python scripts/mm/run_vlm.py --split dev|test [--arms V,VA,T,swap,content,decoy]
"""

import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path("/data/1TB/breasts/cbis-ddsm/derived/multimodal_r1")
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
SHAPES = ["ROUND", "OVAL", "LOBULATED", "IRREGULAR"]
MARGINS = ["CIRCUMSCRIBED", "MICROLOBULATED", "OBSCURED", "ILL_DEFINED", "SPICULATED"]
SYSTEM = ("You are assisting a research study on reading screening mammograms. Answer with a single JSON object that "
          "follows the requested schema. Put your step-by-step reasoning in the 'reasoning' field first.")
COORDS = ("Coordinates are relative to the full mammogram: [x1, y1, x2, y2] on a 0-1000 scale, "
          "x from left to right, y from top to bottom.")
TASK = ("Give: the location of the mass; its shape ({s}); its margin ({m}); and the probability (0-100) that it is "
        "malignant.").format(s=", ".join(SHAPES), m=", ".join(MARGINS))


def schema(with_region, cap=None):
    p = {"reasoning": {"type": "string"} | ({"maxLength": cap} if cap else {})}
    if with_region:
        p["region"] = {"type": "integer", "enum": [0, 1, 2, 3]}
    p |= {"box": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000},
                  "minItems": 4, "maxItems": 4},
          "shape": {"type": "string", "enum": SHAPES}, "margin": {"type": "string", "enum": MARGINS},
          "malignancy_probability": {"type": "integer", "minimum": 0, "maximum": 100}}
    return {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}


def img(path):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(
        Path(path).read_bytes()).decode()}}


def word(z, cuts):
    return "high" if z >= cuts[1] else "medium" if z >= cuts[0] else "low"


def header(r):
    side = {"L": "left", "R": "right", "LEFT": "left", "RIGHT": "right"}.get(str(r["laterality"]), r["laterality"])
    return (f"This is a {r['view']} view of the {side} breast from a digitized screening mammogram. "
            "It contains at least one mass. ")


def region_text(regs, cuts, with_crops):
    lines = []
    for k, q in enumerate(regs, 1):
        lines.append(f"Region {k}: box {q['box']}, detector score {q['z']:.2f} ({word(q['z'], cuts)}).")
    s = ("A separate mass-detection model (trained on simulated mammograms, imperfect on real ones) flagged three "
         "candidate regions, listed in no particular order, with its score for each:\n" + "\n".join(lines) + "\n")
    if with_crops:
        s += "After the full mammogram, the three images that follow are 24 mm wide close-ups of Regions 1, 2 and 3. "
    s += ("The mass may be in any of the regions or in none of them. Answer 'region' with 1, 2 or 3 if the mass is in "
          "that region, or 0 if it is in none of them; in every case also give the box of the mass. ")
    return s


def build(r, arm, cuts):
    d = Path(r["dir"])
    c = r["cands"]
    if arm == "V":
        return [img(d / "full.png"), {"type": "text", "text": header(r) + COORDS + " " + TASK}], False
    regs = [dict(q) for q in c]
    crops = [d / f"cand{q['k']}.png" for q in c]
    if arm == "swap":                       # same regions and crops, A1 scores reversed
        zs = [q["z"] for q in regs][::-1]
        for q, zv in zip(regs, zs):
            q["z"] = zv
    elif arm == "content":                  # crop of the first region that holds a mass -> background control crop
        j = next(k for k, q in enumerate(c) if any(q["hits"]))
        crops[j] = d / "bgctrl.png"
    elif arm == "decoy":                    # A1's regions -> mass-free random regions, A1's scores kept
        regs = [{"box": q["box"], "z": cq["z"]} for q, cq in zip(r["decoys"], c)]
        crops = [d / f"decoy{k}.png" for k in range(1, 4)]
    order = perm(r["idx"])                  # regions shown in a fixed random order per image: rank only via score
    regs, crops = [regs[k] for k in order], [crops[k] for k in order]
    if arm == "T":
        return [{"type": "text", "text": header(r) + COORDS + " " + region_text(regs, cuts, False) +
                 "You cannot see the image; decide from this information alone. " + TASK}], True
    content = [img(d / "full.png")] + [img(p) for p in crops]
    content.append({"type": "text", "text": header(r) + COORDS + " " + region_text(regs, cuts, True) + TASK})
    return content, True


def perm(idx):
    import random
    o = [0, 1, 2]
    random.Random(idx).shuffle(o)
    return o


def eligible(r, arm):
    if arm == "V":
        return True
    if len(r["cands"]) < 3:
        return False
    if arm == "content":
        return r["bgctrl"] is not None and any(any(q["hits"]) for q in r["cands"])
    if arm == "decoy":
        return len(r["decoys"]) == 3
    return True


def main(split, arms, tag, limit, retry=False):
    from vllm import LLM, SamplingParams
    try:
        from vllm.sampling_params import StructuredOutputsParams as SOP
        so = lambda s: {"structured_outputs": SOP(json=s)}  # noqa: E731
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams as GDP
        so = lambda s: {"guided_decoding": GDP(json=s)}  # noqa: E731

    R = [json.loads(l) for l in open(ROOT / split / "index.jsonl")][:limit]
    zs = sorted(q["z"] for r in R for q in r["cands"])
    cuts = (zs[len(zs) // 3], zs[2 * len(zs) // 3])            # tertiles of all candidate scores (label-free)
    llm = LLM(MODEL, max_model_len=8192, gpu_memory_utilization=0.93, limit_mm_per_prompt={"image": 4}, enforce_eager=True,
              max_num_seqs=8, seed=0)
    out = ROOT / split / f"vlm_{tag}.jsonl"
    done, cap = set(), None
    if out.exists():
        prev = [json.loads(l) for l in open(out)]
        if retry:                               # re-run unparsed rows (reasoning loops) with a reasoning length cap
            cap = 1500
            keep = [j for j in prev if j["ans"] is not None]
            with open(out, "w") as f:
                for j in keep:
                    f.write(json.dumps(j) + "\n")
            prev = keep
        done = {(j["idx"], j["arm"]) for j in prev}
    for arm in arms:
        jobs = [r for r in R if eligible(r, arm) and (r["idx"], arm) not in done]
        if not jobs:
            continue
        msgs, wr = [], []
        for r in jobs:
            content, with_region = build(r, arm, cuts)
            msgs.append([{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}])
            wr.append(with_region)
        sp = [SamplingParams(temperature=0.0, max_tokens=1200, **so(schema(w, cap))) for w in wr]
        res = llm.chat(msgs, sp, use_tqdm=True)
        with open(out, "a") as f:
            for r, o in zip(jobs, res):
                txt = o.outputs[0].text
                try:
                    ans = json.loads(txt)
                except json.JSONDecodeError:
                    ans = None
                f.write(json.dumps({"idx": r["idx"], "arm": arm, "cuts": cuts, "order": perm(r["idx"]), "reasoning_cap": cap,
                                    "raw": txt, "ans": ans}) + "\n")
        print(arm, len(jobs), file=sys.stderr, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--arms", default="V,VA,T,swap,content,decoy")
    ap.add_argument("--tag", default="qwen3vl8b")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--retry", action="store_true", help="re-run unparsed rows with a 1,500-character reasoning cap")
    a = ap.parse_args()
    main(a.split, a.arms.split(","), a.tag, a.limit, a.retry)
