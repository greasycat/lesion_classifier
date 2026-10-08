"""Resolve dataset locations from config/datasets.yml.

Purpose: one place for data paths, so every script finds datasets under the same
data_root (currently /data/1TB/breasts) and a move needs one edit.
"""

from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT / "config" / "datasets.yml"


def load(path=CONFIG):
    with open(path) as f:
        return yaml.safe_load(f)


def data_root(path=CONFIG):
    return Path(load(path)["data_root"])


def dataset_dir(name, path=CONFIG):
    """Absolute directory of dataset `name`; `root` is taken relative to data_root unless absolute."""
    cfg = load(path)
    try:
        root = Path(cfg["datasets"][name]["root"])
    except KeyError:
        raise KeyError(f"dataset {name!r} is not in {path}") from None
    return root if root.is_absolute() else Path(cfg["data_root"]) / root
