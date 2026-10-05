# Artifacts kept outside git

Large binaries (checkpoints, saved predictions, result CSVs over 5 MB, third-party weights) are not committed.
Each snapshot is copied to the data drive and its SHA-256 list is committed here.

| Snapshot | Location | Files | Size | Contents |
|---|---|---|---|---|
| 2026-10-04 | `/data/1TB/breasts/artifacts/classifiers/2026-10-04/` | 69 | 1.4 GB | round-1 checkpoints (arm A centre/wu/centre_holdout_ld1, arm B main/holdout_ld1; best + last), all `preds/`, arm A `froc_candidates.csv` and `map_per_image_stats.csv`, Shen 2019 End2end weights |
| 2026-10-04-r2 | `/data/1TB/breasts/artifacts/classifiers/2026-10-04-r2/` | 83 | 3.1 GB | round-2 checkpoints (r2A drphys_s0/s1, drreg_s0; r2B b3a_s0..s2 + `pool_states.pt`; r2C a2; r2X f1/f2/f3/rm; best + last), all r2 `preds/`, and every other file over 5 MB under `experiments/*-r2*`; SHA-256 list `artifacts/2026-10-04-r2.sha256` |

Verify a snapshot against the working tree or restore from it:

```
sha256sum -c artifacts/2026-10-04.sha256                      # working tree matches the snapshot
(cd /data/1TB/breasts/artifacts/classifiers/2026-10-04 && sha256sum -c ~/WorkSpace/phd/vision/classifiers/artifacts/2026-10-04.sha256)
rsync -a /data/1TB/breasts/artifacts/classifiers/2026-10-04/ ./   # restore
```

All ten checkpoints were load-tested with `torch.load` on 2026-10-04 (arm A nets 11.18 M parameters each,
arm B GMIC 14.12 M). All 23 round-2 `.pt` files were load-tested with `torch.load` on 2026-10-04 (22 nets at 11.18 M parameters each; `r2B/checkpoints/pool_states.pt` holds no tensors).

## Third-party code (not vendored; `third_party/` is git-ignored)

| Path | Source | Pin |
|---|---|---|
| `third_party/GMIC` | https://github.com/nyukat/GMIC | commit `594029efe6184bcca3a151fa1dd46c5fd620cb25`, unmodified; weights `models/sample_model_{1..5}.p` ship with the repo |
| `third_party/end2end/ddsm_resnet50_s10_[512-512-1024]x2.h5` | Shen et al. 2019 End2end (lishen/end2end-all-conv) | 303,137,128 bytes; sha256 in `artifacts/2026-10-04.sha256` |

Restore GMIC with `git clone https://github.com/nyukat/GMIC third_party/GMIC && git -C third_party/GMIC checkout 594029e`.
