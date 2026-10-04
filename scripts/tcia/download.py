"""Download a TCIA collection (or a PatientID-prefixed subset) as DICOM series.

Purpose: the real test sets of the round-1 plan (CBIS-DDSM Mass-Test, CMMD), placed
under the dataset roots of config/datasets.yml. Dataset-specific settings (TCIA
collection name, PatientID prefixes, metadata files) live in that file under
datasets.<name>.tcia, so this script stays generic for future TCIA datasets.

Uses the public NBIA REST API (no login; public collections only):
    getSeries?Collection=<c>              series list with PatientID, ImageCount, FileSize
    getImage?SeriesInstanceUID=<uid>      one zip of the series' DICOM files

Output (<out> defaults to the dataset root from config/datasets.yml):
    <out>/dicom/<PatientID>/<SeriesInstanceUID>/*.dcm
    <out>/dicom/<PatientID>/<SeriesInstanceUID>/series.json   written last = completion marker
    <out>/series.json        the filtered series list as returned by TCIA
    <out>/manifest.csv       one row per completed series
    <out>/metadata/<file>    case-description / clinical files listed in the config

Resumable: each series is streamed to a temp zip, extracted, its file count checked
against TCIA's ImageCount, and only then marked complete; a rerun skips completed
series and redoes partial ones. Failed series are retried, then listed. The total
size (TCIA FileSize) is checked against free disk space first (--force to override,
--dry-run to only print the plan).

Usage:
    python scripts/tcia/download.py cbis_ddsm            # Mass-Test, per config
    python scripts/tcia/download.py cmmd
    python scripts/tcia/download.py cbis_ddsm --prefix Mass-Training_ --dry-run

Requires: the project uv environment (pyproject.toml); run with `uv run`.
"""

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import dataset_dir, load  # noqa: E402

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
RETRIES = 3
TIMEOUT = (30, 600)  # connect, read seconds
CHUNK = 1 << 20


def get_series(collection):
    r = requests.get(f"{API}/getSeries", params={"Collection": collection}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def series_dir(out, s):
    return out / "dicom" / s["PatientID"] / s["SeriesInstanceUID"]


def done(d):
    return (d / "series.json").exists()


def fetch_series(s, out):
    d = series_dir(out, s)
    for attempt in range(1, RETRIES + 1):
        try:
            if d.exists():
                shutil.rmtree(d)  # partial from an earlier run
            d.mkdir(parents=True)
            with tempfile.NamedTemporaryFile(dir=d, suffix=".zip.tmp", delete=False) as tmp:
                with requests.get(f"{API}/getImage", params={"SeriesInstanceUID": s["SeriesInstanceUID"]},
                                  stream=True, timeout=TIMEOUT) as r:
                    r.raise_for_status()
                    for chunk in r.iter_content(CHUNK):
                        tmp.write(chunk)
            with zipfile.ZipFile(tmp.name) as z:
                names = [n for n in z.namelist() if not n.endswith("/")]
                for n in names:
                    (d / Path(n).name).write_bytes(z.read(n))
            os.remove(tmp.name)
            n_dcm = sum(1 for p in d.iterdir() if p.suffix.lower() == ".dcm")
            want = int(s.get("ImageCount") or 0)
            if want and n_dcm != want:
                raise RuntimeError(f"{n_dcm} DICOM files, TCIA says {want}")
            tmp_json = d / "series.json.tmp"
            tmp_json.write_text(json.dumps({**s, "n_files": n_dcm}))
            os.replace(tmp_json, d / "series.json")
            return
        except Exception as e:  # network, zip or count error: retry from scratch
            if attempt == RETRIES:
                raise RuntimeError(f"{s['PatientID']} {s['SeriesInstanceUID']}: {e!r}") from e


def fetch_metadata(urls, out):
    mdir = out / "metadata"
    mdir.mkdir(parents=True, exist_ok=True)
    for url in urls:
        dst = mdir / url.rsplit("/", 1)[-1]
        if dst.exists():
            continue
        try:
            r = requests.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            if "html" in r.headers.get("content-type", ""):
                raise RuntimeError(f"got an HTML page, not a file ({r.headers.get('content-type')})")
            tmp = dst.with_name(dst.name + ".tmp")
            tmp.write_bytes(r.content)
            os.replace(tmp, dst)
            print(f"metadata: {dst.name} ({len(r.content) / 1e6:.1f} MB)")
        except Exception as e:  # a broken URL should not stop the image download
            print(f"metadata FAILED {url}: {e!r} — fix the URL in config/datasets.yml")


def write_manifest(out):
    rows = []
    for p in sorted((out / "dicom").glob("*/*/series.json")):
        s = json.loads(p.read_text())
        rows.append({"path": str(p.parent.relative_to(out)), "PatientID": s["PatientID"],
                     "StudyInstanceUID": s.get("StudyInstanceUID"), "SeriesInstanceUID": s["SeriesInstanceUID"],
                     "SeriesDescription": s.get("SeriesDescription", ""), "Modality": s.get("Modality"),
                     "n_files": s.get("n_files")})
    if rows:
        with open(out / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"manifest: {len(rows)} series -> {out / 'manifest.csv'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dataset", help="key under datasets: in config/datasets.yml (e.g. cbis_ddsm, cmmd)")
    p.add_argument("--out", type=Path, default=None, help="output root (default: the dataset root from config)")
    p.add_argument("--prefix", nargs="*", default=None,
                   help="PatientID prefixes to keep (default: tcia.patient_prefix from config; none = all)")
    p.add_argument("--series-desc", nargs="*", default=None,
                   help="keep only these SeriesDescription values (default: all)")
    p.add_argument("--limit", type=int, default=0, help="first N series only (testing)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-metadata", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true", help="skip the free-space check")
    a = p.parse_args()

    cfg = load()["datasets"][a.dataset]
    tcia = cfg.get("tcia") or sys.exit(f"datasets.{a.dataset} has no tcia: section")
    out = a.out or dataset_dir(a.dataset)
    prefixes = a.prefix if a.prefix is not None else tcia.get("patient_prefix") or []

    series = get_series(tcia["collection"])
    if prefixes:
        series = [s for s in series if s["PatientID"].startswith(tuple(prefixes))]
    if a.series_desc:
        series = [s for s in series if s.get("SeriesDescription") in a.series_desc]
    series.sort(key=lambda s: (s["PatientID"], s["SeriesInstanceUID"]))
    if a.limit:
        series = series[:a.limit]

    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in series if not done(series_dir(out, s))]
    need = sum(float(s.get("FileSize") or 0) for s in todo) / 1e9
    free = shutil.disk_usage(out).free / 1e9
    print(f"{tcia['collection']} prefixes={prefixes or 'all'}: {len(series)} series, "
          f"{len({s['PatientID'] for s in series})} patients, "
          f"{sum(int(s.get('ImageCount') or 0) for s in series)} images; "
          f"{len(todo)} series to fetch, {need:.1f} GB; free {free:.0f} GB at {out}")
    if a.dry_run:
        return
    if need > free * 0.9 and not a.force:
        sys.exit("not enough free space; narrow the selection or pass --force")

    (out / "series.json").write_text(json.dumps(series, indent=1))
    if not a.no_metadata:
        fetch_metadata(tcia.get("metadata") or [], out)

    failed = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_series, s, out) for s in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except RuntimeError as e:
                failed.append(str(e))
                print(f"  FAILED {e}", flush=True)
            if n % 25 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)} series", flush=True)
    write_manifest(out)
    if failed:
        print(f"{len(failed)} series failed; rerun to retry them:", *failed, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
