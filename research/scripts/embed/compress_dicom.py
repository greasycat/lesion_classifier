"""Copy a DICOM dataset folder, re-encoding every image as JPEG-LS lossless.

Written for VinDr-Mammo (uncompressed DICOM; JPEG-LS stores it in ~10% of the
bytes). Every file under <src> is copied to the same relative path under <dst>:
DICOM files (--ext) are re-encoded, everything else is copied unchanged. Each
re-encoded file is decoded again and compared with the original pixel array, so
nothing is written unless it is exact. Only the transfer syntax changes; all
tags and UIDs are kept. Files already compressed are copied as they are.

--verify rereads both trees instead and checks, for every DICOM, that the pixels
and every non-pixel element match. Run it before deleting <src>.

Resumable: each file is written to a temp name and renamed, so a file that
exists is complete; rerunning converts only what is missing.
"""

import argparse
import io
import os
import shutil
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pydicom
from pydicom.uid import JPEGLSLossless

RETRIES = 2


def quiet():
    # VinDr uses hex strings as UIDs; pydicom warns on every read but keeps them.
    warnings.filterwarnings("ignore", message="Invalid value for VR UI")


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def differences(a, b):
    """What differs between two datasets other than the pixel encoding, or None."""
    if not np.array_equal(a.pixel_array, b.pixel_array):
        return "pixels differ"
    # PixelData's encoding is what changed, with the transfer syntax naming it
    # and the meta group length, which grows with the longer syntax UID.
    skip = {0x7FE00010, 0x00020010, 0x00020000}
    diff = []
    for x, y in ((a.file_meta, b.file_meta), (a, b)):
        tx = {e.tag: e.value for e in x if e.tag not in skip}
        ty = {e.tag: e.value for e in y if e.tag not in skip}
        diff += [str(t) for t in sorted(tx.keys() | ty.keys()) if tx.get(t) != ty.get(t)]
    return f"elements differ: {diff[:5]}" if diff else None


def reencode(raw):
    """DICOM bytes -> JPEG-LS lossless DICOM bytes, checked against the original."""
    ds = pydicom.dcmread(io.BytesIO(raw))
    ds.compress(JPEGLSLossless, ds.pixel_array, generate_instance_uid=False)
    buf = io.BytesIO()
    ds.save_as(buf)
    data = buf.getvalue()
    problem = differences(pydicom.dcmread(io.BytesIO(raw)), pydicom.dcmread(io.BytesIO(data)))
    if problem:
        raise ValueError(problem)
    return data


def convert(src, dst):
    """Re-encode one file. Returns bytes in, out."""
    quiet()
    raw = src.read_bytes()
    if pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True).file_meta.TransferSyntaxUID.is_compressed:
        write_atomic(dst, raw)
        return len(raw), len(raw)
    data = reencode(raw)
    write_atomic(dst, data)
    return len(raw), len(data)


def verify(src, dst):
    """Pixels and every other element identical. Returns a problem or None."""
    quiet()
    return differences(pydicom.dcmread(src), pydicom.dcmread(dst))


def run(fn, pairs, workers, label):
    failed, n_in, n_out = [], 0, 0
    with ProcessPoolExecutor(workers) as ex:
        futures = {ex.submit(fn, s, d): s for s, d in pairs}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                r = fut.result()
                if label == "convert":
                    n_in, n_out = n_in + r[0], n_out + r[1]
                elif r:
                    failed.append(f"{futures[fut]}: {r}")
            except Exception as e:
                failed.append(f"{futures[fut]}: {e!r}")
            if n % 500 == 0 or n == len(pairs):
                size = f", {n_in / 1e9:.1f} GB -> {n_out / 1e9:.1f} GB" if n_in else ""
                print(f"  {label} {n}/{len(pairs)}{size}, {len(failed)} failed", flush=True)
    return failed


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--ext", nargs="+", default=[".dicom", ".dcm"], help="DICOM file suffixes")
    p.add_argument("--verify", action="store_true", help="compare dst with src instead of converting")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()

    files = sorted(f for f in a.src.rglob("*") if f.is_file())
    dicoms = [f for f in files if f.suffix.lower() in a.ext]
    others = [f for f in files if f.suffix.lower() not in a.ext]
    pairs = [(f, a.dst / f.relative_to(a.src)) for f in dicoms]

    if a.verify:
        missing = [str(d) for s, d in pairs if not d.exists()]
        missing += [str(a.dst / f.relative_to(a.src)) for f in others
                    if not (a.dst / f.relative_to(a.src)).exists()]
        print(f"{len(dicoms)} DICOM, {len(others)} other files; {len(missing)} missing in dst")
        failed = missing + run(verify, pairs, a.workers, "verify")
    else:
        for f in others:
            d = a.dst / f.relative_to(a.src)
            if not d.exists():
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, d)
        todo = [(s, d) for s, d in pairs if not d.exists()]
        print(f"{len(others)} other files copied; {len(pairs) - len(todo)} DICOM done, "
              f"{len(todo)} to convert", flush=True)
        failed = run(convert, todo, a.workers, "convert")
    if failed:
        print(f"{len(failed)} failed:", *failed[:50], sep="\n  ")
        sys.exit(1)
    print("ok")


if __name__ == "__main__":
    main()
