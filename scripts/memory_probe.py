"""Single-sample forward, backward and generation check with peak-VRAM measurement.

    python scripts/memory_probe.py --config configs/qwen3vl_4b_qlora.yaml --batch-sizes 1 2

Writes results/runs/memory_probe_<family>.json. Run this before any training job.
"""

from __future__ import annotations

import argparse
import time

import torch

from vlg.config import PROJECT_ROOT, load_config
from vlg.models.data import make_dataset, qa_rows, seeded_subset
from vlg.models.vlm import EvalCollator, TrainCollator, apply_lora, forward_loss, generate, load_model, parameter_counts
from vlg.utils import hardware_report, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "qwen3vl_4b_qlora.yaml"))
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    rows = seeded_subset(qa_rows(cfg, "train"), 8, cfg["seed"], "probe")
    ds = make_dataset(cfg, rows)
    report = {"model": cfg["model"]["name"], "hardware": hardware_report(), "results": []}
    t0 = time.time()
    processor, model = load_model(cfg["model"])
    report["load_s"] = round(time.time() - t0, 1)
    report["after_load_gb"] = round(torch.cuda.memory_allocated() / 1024**3, 2)
    model = apply_lora(model, cfg["lora"], cfg["training"].get("gradient_checkpointing", True))
    report["parameters"] = parameter_counts(model)
    tc, ec = TrainCollator(processor), EvalCollator(processor)
    sample = tc([ds[0]])
    report["sequence_length"] = int(sample["input_ids"].shape[1])
    report["answer_tokens"] = int((sample["labels"] != -100).sum())
    for bs in args.batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rec = {"batch_size": bs}
        try:
            batch = tc([ds[i] for i in range(bs)])
            model.train()
            t = time.time()
            loss = forward_loss(model, batch)
            loss.backward()
            torch.cuda.synchronize()
            rec.update(loss=round(loss.item(), 4), fwd_bwd_s=round(time.time() - t, 2),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                       reserved_gb=round(torch.cuda.max_memory_reserved() / 1024**3, 2),
                       grad_ok=any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
                                   if p.requires_grad))
            model.zero_grad(set_to_none=True)
        except torch.OutOfMemoryError:
            rec["oom"] = True
            model.zero_grad(set_to_none=True)
        report["results"].append(rec)
        print(f"[probe] {rec}")
    model.eval()
    enc, meta = ec([ds[0]])
    t = time.time()
    out = generate(model, processor, enc, cfg["evaluation"]["max_new_tokens"])
    report["generation"] = {"seconds": round(time.time() - t, 2), "prompt": meta[0]["prompt"],
                            "output": out[0], "gold": meta[0]["answer_text"]}
    print(f"[probe] generation: {report['generation']}")
    write_json(PROJECT_ROOT / "results" / "runs" / f"memory_probe_{cfg['model']['family']}.json", report)


if __name__ == "__main__":
    main()
