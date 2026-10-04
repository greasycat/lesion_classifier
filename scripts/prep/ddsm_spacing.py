"""Per-image digitizer and pixel spacing for CBIS-DDSM, from the original DDSM .ics headers.

Purpose: round-2 plan, Phase 0 ("Real pixel spacing is the first thing to fix"):
CBIS-DDSM DICOMs carry no pixel spacing and round 1 assumed 0.05 mm. The original
DDSM .ics header of each case names the digitizer and gives, per view, LINES,
PIXELS_PER_LINE, BITS_PER_PIXEL and RESOLUTION (microns).
Expectation: CBIS full mammograms keep the DDSM LJPEG size, so a CBIS image matches
the .ics view (laterality, view, LINES x PIXELS_PER_LINE) it came from. The CBIS
P_xxxxx number is NOT the DDSM case number (first 62 cases: 0 of 37
same-number images had the same size, while 46 images matched other cases by size,
both views of a patient to the same case; full run: 0 of 1527 uniquely matched
images share the number). So the match is by size: a patient's
DDSM case must have a same-size view for every CBIS image of that patient; if no
case does, the image is matched alone. Spacing is assigned when all candidate cases
share one RESOLUTION, so a non-unique case match still gives a spacing. DDSM
documentation gives DBA 42 um, Howtek 43.5 um and Lumisys 50 um; the table reports
the .ics RESOLUTION as found.
Created: 2026-10-04 (round 2, data task 1b).

Source: the USF DDSM servers (www.eng.usf.edu/cvprg, marathon/figment.csee.usf.edu)
did not answer on 2026-10-04 (connection timeout / host not found). The per-case
thumbnail pages of the DDSM site print the full .ics header, and they are archived
in the Internet Archive Wayback Machine. This script lists those pages with the
Wayback CDX API, fetches each non-normal case page once (raw capture, `id_`), and
parses the .ics block. CBIS-DDSM contains no normal cases, and normal case numbers
overlap non-normal ones (A-0016 normal vs C-0016 cancer), so normal volumes are skipped.

Cache (resumable, under the CBIS root, not in git):
    <cbis>/ddsm_ics/cdx_<host>.txt      Wayback URL listings ("timestamp original"; one capture per URL)
    <cbis>/ddsm_ics/pages/<case>.html   raw archived case pages
Writes <project>/manifests/cbis_ddsm/ddsm_ics.csv   one row per DDSM case x view
       <project>/manifests/cbis_ddsm/spacing.csv    one row per CBIS full mammogram on disk
       a .meta.toml sidecar next to each
"""

import argparse
import re
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import pydicom
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT, dataset_dir  # noqa: E402

HOSTS = ["marathon.csee.usf.edu", "figment.csee.usf.edu", "www.eng.usf.edu/cvprg"]
CDX = "https://web.archive.org/cdx/search/cdx"
WB = "https://web.archive.org/web/{ts}id_/{url}"   # exact capture: no redirect, one request per page
PAGE = re.compile(r"thumbnails/(?P<vtype>[a-z_]+)/(?P<vol>[a-z_0-9]+)/case(?P<num>\d+)/(?P<name>[A-D]-\d+-\d)\.html$")
VIEW = re.compile(r"^(LEFT|RIGHT)_(CC|MLO)\s+LINES\s+(\d+)\s+PIXELS_PER_LINE\s+(\d+)\s+BITS_PER_PIXEL\s+(\d+)"
                  r"\s+RESOLUTION\s+([\d.]+)", re.M)


def get(url, params=None, tries=6):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=(30, 180))
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(min(120, 5 * 2 ** k))   # 429 / 5xx / network: back off
    return None


def case_urls(cache):
    urls = {}
    for host in HOSTS:
        f = cache / f"cdx_{host.replace('/', '_')}.txt"
        if f.exists() and len(f.read_text().split("\n", 1)[0].split()) != 2:
            f.unlink()                      # old listing without timestamps
        if not f.exists():
            r = get(CDX, {"url": host, "matchType": "prefix", "filter": "statuscode:200",
                          "collapse": "urlkey", "fl": "timestamp,original", "limit": 200000})
            if r is None:
                sys.exit(f"Wayback CDX listing failed for {host}")
            f.write_text(r.text)
        for line in f.read_text().splitlines():
            ts, u = line.split()
            m = PAGE.search(u)
            if m and m["vtype"] != "normals":
                urls.setdefault(m["name"], WB.format(ts=ts, url=u))  # first host wins; same case in two volumes = same page name
    return urls


def parse(html, name):
    pre = re.search(r"ics_version.*?</TD>", html, re.S)
    if not pre:
        return []
    txt = pre.group(0)
    dig = re.search(r"^DIGITIZER\s+(.+)$", txt, re.M)
    rows = []
    for lat, view, lines, ppl, bits, res in VIEW.findall(txt):
        rows.append({"ddsm_case": name, "case_num": int(name.split("-")[1]), "scanner_letter": name[0],
                     "digitizer": dig.group(1).strip() if dig else "", "laterality": lat[0], "view": view,
                     "lines": int(lines), "pixels_per_line": int(ppl), "bits": int(bits),
                     "resolution_um": float(res)})
    return rows


def write_meta(path, purpose, expectation, extra):
    lines = [f'purpose     = "{purpose}"', f'expectation = "{expectation}"',
             f"created     = {date.today().isoformat()}", 'produced_by = "scripts/prep/ddsm_spacing.py"']
    lines += [f'{k} = "{v}"' if isinstance(v, str) else f"{k} = {v}" for k, v in extra.items()]
    Path(str(path) + ".meta.toml").write_text("\n".join(lines) + "\n")


def cbis_full_images(root):
    """Full mammograms on disk: series whose description is 'full mammogram images'."""
    rows = []
    for d in sorted((root / "dicom").glob("Mass-*_P_*_*_*")):
        if d.name.count("_") != 4:      # ROI series live under ..._CC_1 etc.
            continue
        for f in sorted(f for s in d.glob("*/series.json") for f in s.parent.glob("*.dcm")):  # completed series only
            h = pydicom.dcmread(f, stop_before_pixels=True)
            if "full" not in str(h.get("SeriesDescription", "")).lower():
                continue
            split, _, num, lat, view = d.name.split("_")
            rows.append({"image": str(f.relative_to(root)), "patient_id": d.name, "split": split,
                         "case_num": int(num), "laterality": lat[0], "view": view,
                         "rows": int(h.Rows), "cols": int(h.Columns)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=None, help="CBIS-DDSM root (default: config)")
    ap.add_argument("--out", type=Path, default=PROJECT / "manifests" / "cbis_ddsm")
    ap.add_argument("--delay", type=float, default=5.0, help="seconds between Wayback page requests")
    ap.add_argument("--no-fetch", action="store_true", help="only parse the pages already cached")
    a = ap.parse_args()
    root = a.root or dataset_dir("cbis_ddsm")
    cache = root / "ddsm_ics"
    a.out.mkdir(parents=True, exist_ok=True)
    (cache / "pages").mkdir(parents=True, exist_ok=True)

    urls = case_urls(cache)
    print(f"archived non-normal DDSM case pages: {len(urls)}")
    missing = []
    for i, (name, u) in enumerate(sorted(urls.items()), 1):
        f = cache / "pages" / f"{name}.html"
        if f.exists() or a.no_fetch:
            continue
        r = get(u)
        if r is None or "ics_version" not in r.text:
            missing.append(name)
        else:
            f.write_text(r.text, errors="replace")
        time.sleep(a.delay)
        if i % 100 == 0:
            print(f"  {i}/{len(urls)} pages", flush=True)
    rows = []
    for f in sorted((cache / "pages").glob("*.html")):
        r = parse(f.read_text(errors="replace"), f.stem)
        if not r:
            missing.append(f.stem)
        rows += r
    ics = pd.DataFrame(rows).drop_duplicates()
    ics.to_csv(a.out / "ddsm_ics.csv", index=False)
    write_meta(a.out / "ddsm_ics.csv", "DDSM .ics header per non-normal case x view, parsed from archived DDSM case pages",
               "one digitizer per case; RESOLUTION 42 (DBA), 43.5 (Howtek), 50 (Lumisys) um",
               {"source": "web.archive.org captures of " + ", ".join(HOSTS), "n_cases": int(ics.ddsm_case.nunique()),
                "n_unparsed_or_missing": len(set(missing))})
    print(f"parsed {ics.ddsm_case.nunique()} cases, {len(ics)} views; missing/unparsed {sorted(set(missing))[:20]}")
    print("digitizer x resolution_um:\n", ics.drop_duplicates("ddsm_case").groupby(["scanner_letter", "digitizer"])
          .size().to_string(), "\n", ics.groupby(["digitizer", "resolution_um"]).size().to_string())
    dup = ics.drop_duplicates("ddsm_case").case_num.duplicated(keep=False)
    print(f"case numbers shared by more than one non-normal case page: {int(dup.sum())}")

    img = cbis_full_images(root)
    img["cbis_patient"] = img.case_num        # CBIS P_xxxxx; Mass-Test/Mass-Train patients are disjoint
    key = ["laterality", "view", "rows", "cols"]
    cand = img.merge(ics.rename(columns={"lines": "rows", "pixels_per_line": "cols"}), on=key, how="left")
    per_img = cand.groupby("image").ddsm_case.agg(lambda c: set(c.dropna()))
    img["n_image_candidates"] = img.image.map(per_img).map(len)
    img["n_patient_images"] = img.groupby("cbis_patient").image.transform("size")  # 1 = patient match is single-image
    # patient level: DDSM cases that have a same-size view for every CBIS image of the patient
    pat = {}
    for p, g in img.groupby("cbis_patient"):
        sets = [per_img[i] for i in g.image]
        pat[p] = set.intersection(*sets) if all(sets) else set()
    res = ics.drop_duplicates("ddsm_case").set_index("ddsm_case")
    out = []
    for _, r in img.iterrows():
        cases = pat[r.cbis_patient]
        level = "patient"
        if not cases:                       # fall back to this image alone
            cases, level = per_img[r.image], "image"
        rs = sorted({res.resolution_um[c] for c in cases})
        ds = sorted({res.digitizer[c] for c in cases})
        out.append({"ddsm_case": ";".join(sorted(cases)), "n_cases": len(cases),
                    "match_level": level if cases else "none", "digitizer": ";".join(ds),
                    "resolution_um": rs[0] if len(rs) == 1 else None,
                    "spacing_mm": rs[0] / 1000 if len(rs) == 1 else None})
    m = pd.concat([img.drop(columns="case_num").reset_index(drop=True), pd.DataFrame(out)], axis=1)
    m.to_csv(a.out / "spacing.csv", index=False)
    ok = m.spacing_mm.notna()
    write_meta(a.out / "spacing.csv", "CBIS-DDSM full mammogram -> DDSM case(s), digitizer and pixel spacing (mm)",
               "spacing_mm set only where every candidate DDSM case (same-size view, all of the patient's views "
               "if possible) has one RESOLUTION; else empty (fall back to the round-1 0.05 mm and flag)",
               {"n_images": len(m), "n_with_spacing": int(ok.sum()),
                "n_unique_case": int(((m.n_cases == 1) & (m.match_level == "patient")).sum()),
                "n_cached_ddsm_cases": int(ics.ddsm_case.nunique())})
    print(f"CBIS full images {len(m)} ({m.split.value_counts().to_dict()}); match level "
          f"{m.match_level.value_counts().to_dict()}; unique case at patient level "
          f"{int(((m.n_cases == 1) & (m.match_level == 'patient')).sum())}; spacing assigned {int(ok.sum())}; "
          f"conflicting resolutions {int(((m.n_cases > 0) & ~ok).sum())}")
    print("images by split x digitizer x spacing_mm:\n",
          m.fillna({"spacing_mm": -1}).groupby(["split", "digitizer", "spacing_mm"]).size().to_string())
    u = m[m.n_cases == 1].groupby("ddsm_case").cbis_patient.nunique()
    print(f"  uniquely matched DDSM cases {len(u)}; claimed by more than one CBIS patient {int((u > 1).sum())} "
          f"(0 expected if size matching is one-to-one); images of single-image patients {int((m.n_patient_images == 1).sum())}")
    # cross-check of the CBIS-number = DDSM-number idea (refuted on the first pages: report it)
    same = m[m.n_cases == 1].apply(lambda r: int(r.ddsm_case.split("-")[1]) == r.cbis_patient, axis=1)
    print(f"  uniquely matched images whose DDSM case number equals the CBIS P number: {int(same.sum())}/{len(same)}")

if __name__ == "__main__":
    main()
