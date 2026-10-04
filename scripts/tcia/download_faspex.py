"""Download a TCIA collection that is distributed as an IBM Aspera Faspex package (not NBIA).

Purpose: CDD-CESM low-energy images for the round-2 plan (T-CDD test set and P-CDD
pool; research/mammography-lesion-classification/round-2/plan.md). The images exist
only in one Faspex public package (datasets.<name>.tcia.faspex_url), so the generic
NBIA downloader (scripts/tcia/download.py) cannot fetch them.
Expectation: <root>/images/low_energy/ holds exactly the 1003 Type=DM images listed
in Radiology-manual-annotations.xlsx; no subtracted (CM) image is kept.
Created: 2026-10-04 (round 2, data task 2a).

How: the Aspera CLI (ascli) is run from its container image (docker.io/martinlaurent/ascli),
so nothing is installed on the host. ascli authenticates on the public link and pulls
the package with FASP. Per-file selection is not possible: the package's browse endpoint
returns HTTP 500 (code 1202), so the whole package (~1.49 GB) is pulled into
<root>/_staging, then only files (or zip members) whose name contains
tcia.keep_name_pattern ("_DM_") are kept and the staging dir is deleted.

STATUS 2026-10-04: TCIA's Faspex storage node fails for every package tried (621
CDD-CESM, 1308 CMB-CRC): browse -> 500/1202, transfer_spec -> 400/1228 "Check that
the files are available on the server", package field files_on_server = "no".
The script therefore has not completed end to end; the steps after the transfer
are written against the package description (JPGs, possibly inside zips).

Output:
    <root>/images/low_energy/<Image_name>.jpg
    <root>/metadata/<file>               annotation files listed in the config
    <root>/images/low_energy.meta.toml   provenance sidecar

Usage:
    uv run python scripts/tcia/download_faspex.py cdd_cesm
    uv run python scripts/tcia/download_faspex.py cdd_cesm --probe   # only test the server
"""

import argparse
import base64
import datetime
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import dataset_dir, load  # noqa: E402
from tcia.download import fetch_metadata  # noqa: E402

IMAGE = "docker.io/martinlaurent/ascli:latest"


def ascli(url, args, mount=None):
    cmd = ["docker", "run", "--rm", "--network", "host", "-e", "HOME=/tmp",
           "--user", f"{os.getuid()}:{os.getgid()}"]
    if mount:
        cmd += ["-v", f"{mount}:/out"]
    cmd += [IMAGE, "faspex5", "packages", *args, f"--url={url}"]
    return subprocess.run(cmd, capture_output=True, text=True)


def package_id(url):
    ctx = url.split("context=", 1)[1]
    return str(json.loads(base64.b64decode(ctx + "=" * (-len(ctx) % 4)))["package_id"])


def keep(staging, dst, pattern):
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(staging.rglob("*")):
        if f.suffix.lower() == ".zip":
            with zipfile.ZipFile(f) as z:
                for m in z.namelist():
                    name = Path(m).name
                    if pattern in name and name.lower().endswith((".jpg", ".jpeg")):
                        tmp = dst / (name + ".tmp")
                        tmp.write_bytes(z.read(m))
                        os.replace(tmp, dst / name)
                        n += 1
        elif f.is_file() and pattern in f.name and f.suffix.lower() in (".jpg", ".jpeg"):
            os.replace(f, dst / f.name)
            n += 1
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dataset", help="key under datasets: in config/datasets.yml (e.g. cdd_cesm)")
    p.add_argument("--probe", action="store_true", help="only check that the package can be listed")
    a = p.parse_args()

    tcia = load()["datasets"][a.dataset]["tcia"]
    if tcia.get("access") != "faspex":
        sys.exit(f"datasets.{a.dataset}.tcia.access is not 'faspex'; use scripts/tcia/download.py")
    root = dataset_dir(a.dataset)
    url, pattern = tcia["faspex_url"], tcia["keep_name_pattern"]

    pkg = package_id(url)
    r = ascli(url, ["browse", pkg, "--format=csv"])
    if r.returncode != 0 or "ERRR" in r.stderr:
        print("Faspex browse failed (server side):", r.stderr.strip().splitlines()[-4:], sep="\n  ")
        if a.probe:
            sys.exit(1)
    elif a.probe:
        print(r.stdout)
        return

    fetch_metadata(tcia.get("metadata") or [], root)
    staging = root / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    r = ascli(url, ["receive", pkg, "--to-folder=/out", "--progress-bar=no"], mount=staging)
    if r.returncode != 0 or "ERRR" in r.stderr:
        sys.exit("Faspex receive failed:\n  " + "\n  ".join(r.stderr.strip().splitlines()[-6:]))

    dst = root / "images" / "low_energy"
    n = keep(staging, dst, pattern)
    shutil.rmtree(staging)
    (root / "images" / "low_energy.meta.toml").write_text(
        f'purpose     = "CDD-CESM low-energy (Type=DM) JPEGs; subtracted images discarded"\n'
        f'expectation = "1003 files, one per Type=DM row of Radiology-manual-annotations.xlsx"\n'
        f'created     = {datetime.date.today().isoformat()}\n'
        f'produced_by = "scripts/tcia/download_faspex.py"\n'
        f'source      = "{tcia["faspex_url"][:80]}..."\n'
        f'n_files     = {n}\n')
    print(f"kept {n} low-energy images -> {dst}")


if __name__ == "__main__":
    main()
