"""Config-driven construction of QA datasets for training and evaluation."""

from __future__ import annotations

import numpy as np

from vlg.models.vlm import QADataset
from vlg.paths import dataset_root, work_dir
from vlg.utils import read_jsonl, stable_seed


def qa_rows(cfg: dict, split: str) -> list[dict]:
    path = work_dir(cfg, must_exist=True) / "qa" / f"{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} missing; run the prepare and generate_qa scripts for this dataset first")
    return read_jsonl(path)


def seeded_subset(rows: list[dict], n: int | None, seed: int, tag: str) -> list[dict]:
    """Fixed random subset (not the first n rows, which would come from one subset only)."""
    if not n or n >= len(rows):
        return rows
    idx = np.random.default_rng(stable_seed(seed, tag)).permutation(len(rows))[:n]
    return [rows[i] for i in sorted(idx)]


def make_dataset(cfg: dict, rows: list[dict]) -> QADataset:
    return QADataset(rows, work_dir(cfg, must_exist=True), dataset_root(cfg),
                     depth_input=cfg.get("model_input", {}).get("depth"))
