# EMBED subset

Real screening mammograms from the open release of
[EMBED](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/), the
Emory Breast Imaging Dataset (Jeong et al. 2023, *Radiology: AI*), on
`s3://embed-dataset-open` (us-west-2). Access is by data use agreement; the
key is the `emory-embed` profile in `~/.aws/credentials`. The full set is
2.4 TiB, so `fetch_embed.py` (this folder) downloads a subset:

| Set | Images | What |
|---|---|---|
| `screening` | 4 per exam | Selenia Dimensions screening exams with exactly the 4 standard 2D views (L/R CC/MLO), one exam per patient, up to 1500 exams per BI-RADS density (fewer exist for density 1 and 4: 1034 and 704) |
| `roi` | 9336 | every 2D CC/MLO image (no spot or magnification view) with a radiologist lesion box, any exam or device |

The source files are already lossless JPEG; they are re-encoded as JPEG-LS
lossless DICOM (~75% of the size), verified pixel for pixel against the
original, with every tag and UID kept (`compress_dicom.py`). 27,438 images:
182 GB on S3, ~137 GB here.

```
embed/images/cohort_<n>/<patient>/<study>/<series>/<image>.dcm   S3 key layout, matches anon_dicom_path
embed/tables/*.csv     source tables, unchanged (clinical, metadata, legend)
embed/manifest.csv     selected images: metadata row + tissueden + set
```

The output goes to `$EMBED_DIR` (default `/data/256G/embed`, its own disk).
Rerunning `fetch_embed.py` resumes; `--dry-run` writes only the manifest.

```sh
python research/scripts/embed/fetch_embed.py
python research/scripts/embed/fetch_embed.py --dry-run
```

Requirements beyond this project's `pyproject.toml`:

```
boto3==1.43.115
pydicom==3.0.2
pylibjpeg==2.1.0
pylibjpeg-libjpeg==2.2.0
pyjpegls==1.4.0
```

These scripts were first written in the ddm project (2026-10-21) and moved
here; ddm works with M-SYNTH only.
