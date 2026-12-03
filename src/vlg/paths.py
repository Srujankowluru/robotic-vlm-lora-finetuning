"""Resolve dataset/work/run directories from config + environment, with explicit errors."""

from __future__ import annotations

import os
from pathlib import Path

from vlg.config import resolve_path

DEFAULTS = {"VLG_WORK": "~/vlg-work", "VLG_RUNS": "~/vlg-runs"}


def _expand(value: str) -> str:
    for k, v in DEFAULTS.items():
        os.environ.setdefault(k, os.path.expanduser(v))
    return value


def dir_from_cfg(value: str, what: str, must_exist: bool = False) -> Path:
    for var, example in (("OCID_ROOT", "~/datasets/ocid/OCID-dataset"), ("YCBV_ROOT", "~/datasets/ycbv/ycbv")):
        if "${%s}" % var in value and not os.environ.get(var):
            raise SystemExit(f"{what}: set {var} to the extracted dataset, e.g. export {var}={example}")
    p = resolve_path(_expand(value))
    if "$" in str(p):
        raise SystemExit(f"{what}: unresolved environment variable in {p}")
    if must_exist and not p.exists():
        raise SystemExit(f"{what}: {p} does not exist")
    return p


def dataset_root(cfg: dict) -> Path:
    """Root of the raw dataset named by `data.dataset` (ocid | ycbv)."""
    p = dir_from_cfg(cfg["data"]["dataset_root"], "data.dataset_root", must_exist=True)
    if cfg["data"].get("dataset", "ocid") == "ocid":
        from vlg.data.ocid import find_dataset_root

        return find_dataset_root(p)
    return p


def work_dir(cfg: dict, must_exist: bool = False) -> Path:
    return dir_from_cfg(cfg["data"]["work_dir"], "data.work_dir", must_exist=must_exist)
