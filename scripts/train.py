"""Train a LoRA/QLoRA adapter on the OCID grounding QA data.

    python scripts/train.py --config configs/qwen3vl_4b_qlora.yaml --smoke          # 4 steps, tiny data
    python scripts/train.py --config configs/qwen3vl_4b_qlora.yaml                   # V2 baseline recipe
    python scripts/train.py --config configs/exp/a_rgb.yaml                          # Phase 2/3 experiments

Adapters go to $VLG_RUNS/<run_name>/{best,final}; the training log (loss, accuracy, VRAM,
throughput) to results/runs/<run_name>/training_log.json.
"""

from __future__ import annotations

import argparse

from vlg.config import PROJECT_ROOT, load_config
from vlg.models.data import make_dataset, qa_rows, seeded_subset
from vlg.models.train import train
from vlg.paths import dir_from_cfg

SMOKE = ["training.max_train_samples=16", "training.max_val_samples=8", "training.max_steps=4",
         "training.grad_accum_steps=2", "training.warmup_steps=0", "training.log_every=1",
         "training.eval_every=2", "training.accuracy_eval_every=2", "training.max_accuracy_samples=16",
         "training.num_workers=0"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "qwen3vl_4b_qlora.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, (SMOKE if args.smoke else []) + args.set)
    if args.smoke:
        cfg["run_name"] = f"smoke_{cfg['run_name']}"
    t = cfg["training"]
    train_rows = seeded_subset(qa_rows(cfg, "train"), t["max_train_samples"], cfg["seed"], "train")
    val_rows = seeded_subset(qa_rows(cfg, "val"), t["max_val_samples"], cfg["seed"], "val_loss")
    acc_ds = None
    if t.get("select_metric", "val_loss") == "val_accuracy":
        acc_rows = seeded_subset(qa_rows(cfg, "val"), t.get("max_accuracy_samples"), cfg["seed"], "val_accuracy")
        acc_ds = make_dataset(cfg, acc_rows)
    out_dir = dir_from_cfg(cfg["runs_dir"], "runs_dir") / cfg["run_name"]
    log_path = PROJECT_ROOT / "results" / "runs" / cfg["run_name"] / "training_log.json"
    print(f"[train] {len(train_rows)} train / {len(val_rows)} val-loss / "
          f"{len(acc_ds) if acc_ds is not None else 0} val-accuracy questions -> {out_dir}")
    train(cfg, make_dataset(cfg, train_rows), make_dataset(cfg, val_rows), out_dir, log_path, acc_ds=acc_ds)


if __name__ == "__main__":
    main()
