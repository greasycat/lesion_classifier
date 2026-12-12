"""Fetch a subset of the EMBED open data mammograms, re-encoded as JPEG-LS lossless DICOM.

EMBED (Emory Breast Imaging Dataset; Jeong et al. 2023, Radiology: AI) is
2.4 TiB on s3://embed-dataset-open, readable with the `emory-embed` AWS
profile. Its DICOMs are already lossless JPEG (process 14); JPEG-LS lossless
stores the same pixels in ~74% of the bytes. Every file is decoded again after
re-encoding and compared with the original, pixels and every other element, so
nothing is written unless it is exact. Only the transfer syntax changes; all tags and UIDs are kept.

Two image sets, both 2D (not C-View), CC or MLO, no spot or magnification view:
  screening  Selenia Dimensions screening exams with exactly one image per
             breast and view (the standard 4 views), at most one exam per
             patient, --exams-per-density exams of each BI-RADS density 1-4.
  roi        every image with a radiologist ROI (lesion box), any exam or device.

Output (S3 key layout kept, so `anon_dicom_path` in the tables still resolves):
    <out>/images/cohort_<n>/<patient>/<study>/<series>/<image>.dcm
    <out>/tables/*.csv          the source tables, unchanged
    <out>/manifest.csv          one row per selected image: metadata + density + set

Resumable: each file is written to a temp name and renamed, so a file that
exists is complete; rerunning fetches only what is missing. Failed images are
retried, then listed.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import boto3
import pandas as pd

from compress_dicom import reencode

# Defaults (copied from the ddm project's experiments/lib/config.py, where this script began).
# The subset is too large for the data workspace; it lives on its own disk, overridable with EMBED_DIR.
EMBED_DIR = Path(os.environ.get("EMBED_DIR", "/data/256G/embed"))
SEED = 42

BUCKET = "embed-dataset-open"
REGION = "us-west-2"
PROFILE = "emory-embed"
TABLES = ("AWS_Open_Data_Clinical_Legend.csv", "EMBED_OpenData_clinical.csv",
          "EMBED_OpenData_clinical_reduced.csv", "EMBED_OpenData_metadata.csv",
          "EMBED_OpenData_metadata_reduced.csv")
DENSITIES = (1, 2, 3, 4)  # BI-RADS A-D; 5 is "normal male"
RETRIES = 3


def s3():
    return boto3.Session(profile_name=PROFILE, region_name=REGION).client("s3")


def fetch_tables(out):
    client = s3()
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        path = out / "tables" / name
        if not path.exists():
            print(f"table {name}", flush=True)
            client.download_file(BUCKET, f"tables/{name}", str(path) + ".tmp")
            os.replace(str(path) + ".tmp", path)


def select(out, exams_per_density, seed):
    meta = pd.read_csv(out / "tables" / "EMBED_OpenData_metadata_reduced.csv", low_memory=False)
    clin = pd.read_csv(out / "tables" / "EMBED_OpenData_clinical_reduced.csv", low_memory=False)
    # Density is recorded per finding row but never differs within an exam.
    exam = clin.groupby("acc_anon").agg(tissueden=("tissueden", "first"), desc=("desc", "first"))
    meta = meta.join(exam, on="acc_anon")
    plain = meta[(meta.FinalImageType == "2D") & meta.spot_mag.isna()
                 & meta.ViewPosition.isin(["CC", "MLO"])]

    s = plain[(plain.ManufacturerModelName == "Selenia Dimensions")
              & plain.desc.str.contains("screen", case=False, na=False)
              & plain.tissueden.isin(DENSITIES)]
    views = s.groupby("acc_anon").apply(
        lambda g: sorted(zip(g.ImageLateralityFinal, g.ViewPosition)), include_groups=False)
    four = views[views.apply(lambda v: v == [("L", "CC"), ("L", "MLO"), ("R", "CC"), ("R", "MLO")])]
    exams = s[s.acc_anon.isin(four.index)].drop_duplicates("acc_anon")
    exams = exams.sample(frac=1, random_state=seed).drop_duplicates("empi_anon")
    picked = exams.groupby("tissueden").head(exams_per_density).acc_anon
    screening = s[s.acc_anon.isin(picked)].assign(set="screening")

    roi = plain[plain.num_ROI > 0].assign(set="roi")
    both = pd.concat([screening, roi])
    both["set"] = both.groupby("anon_dicom_path").set.transform(lambda v: "+".join(sorted(set(v))))
    return both.drop_duplicates("anon_dicom_path").drop(columns="desc")


def convert(key, out):
    """Download one DICOM, re-encode as JPEG-LS lossless, verify, write. Returns bytes in, out."""
    path = out / key
    for attempt in range(1, RETRIES + 1):
        try:
            raw = s3().get_object(Bucket=BUCKET, Key=key)["Body"].read()
            data = reencode(raw)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            return len(raw), len(data)
        except Exception as e:  # network or codec error: retry from the download
            if attempt == RETRIES:
                raise RuntimeError(f"{key}: {e!r}") from e


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=EMBED_DIR)
    p.add_argument("--exams-per-density", type=int, default=1500,
                   help="screening exams (4 images each) per BI-RADS density, at most")
    p.add_argument("--no-roi", action="store_true", help="skip the ROI image set")
    p.add_argument("--dry-run", action="store_true", help="select and write the manifest only")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()

    fetch_tables(a.out)
    sel = select(a.out, a.exams_per_density, a.seed)
    if a.no_roi:
        sel = sel[sel.set.str.contains("screening")]
    sel.to_csv(a.out / "manifest.csv", index=False)
    print(f"manifest: {len(sel)} images -> {a.out / 'manifest.csv'}")
    print(sel.groupby("set").size().to_string())
    print(sel[sel.set.str.contains("screening")].groupby("tissueden").acc_anon.nunique()
          .rename("screening exams").to_string())
    if a.dry_run:
        return

    keys = [k for k in sel.anon_dicom_path if not (a.out / k).exists()]
    print(f"{len(sel) - len(keys)} already fetched, {len(keys)} to fetch", flush=True)
    failed, n_in, n_out = [], 0, 0
    with ProcessPoolExecutor(a.workers) as ex:
        futures = [ex.submit(convert, k, a.out) for k in keys]
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                i, o = fut.result()
                n_in, n_out = n_in + i, n_out + o
            except RuntimeError as e:
                failed.append(str(e))
                print(f"  FAILED {e}", flush=True)
            if n % 200 == 0 or n == len(keys):
                ratio = f", {n_out / n_in:.0%} of source size" if n_in else ""
                print(f"  {n}/{len(keys)}: {n_in / 1e9:.1f} GB -> {n_out / 1e9:.1f} GB{ratio}",
                      flush=True)
    if failed:
        print(f"{len(failed)} images failed; rerun to retry them:", *failed, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
