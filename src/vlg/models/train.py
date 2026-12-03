"""LoRA/QLoRA training loop with checkpoint selection, early stopping and VRAM/throughput logging.

Two selection modes (`training.select_metric`):
  val_loss      answer-token loss on a fixed validation subset, every `eval_every` steps (V2 default)
  val_accuracy  exact-match accuracy on the full validation split, generated every
                `accuracy_eval_every` steps; the loss subset is still logged for the curve
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from vlg.evaluation.metrics import score_prediction
from vlg.models.vlm import (IGNORE_INDEX, EvalCollator, TrainCollator, apply_lora, forward_loss, generate,
                            load_model, parameter_counts)
from vlg.utils import hardware_report, set_seed, write_json, write_jsonl


@torch.no_grad()
def validation_loss(model, loader) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        n_tok = int((batch["labels"] != IGNORE_INDEX).sum())
        total += forward_loss(model, batch).item() * n_tok
        n += n_tok
    model.train()
    return total / max(n, 1)


@torch.no_grad()
def validation_accuracy(model, processor, loader, max_new_tokens: int) -> tuple[float, dict, list[dict]]:
    model.eval()
    rows = []
    for enc, meta in loader:
        for m, raw in zip(meta, generate(model, processor, enc, max_new_tokens)):
            rows.append({"qa_id": m["qa_id"], "task": m["task"], "scene_group": m["scene_group"], "raw_output": raw,
                         **score_prediction(m, raw)})
    model.config.use_cache = False
    model.train()
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r["correct"])
    return (sum(r["correct"] for r in rows) / len(rows),
            {t: round(sum(v) / len(v), 4) for t, v in sorted(by_task.items())}, rows)


def plot_log(log: dict, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    acc = log.get("val_accuracy") or []
    fig, ax = plt.subplots(figsize=(7, 4))
    if log["train"]:
        ax.plot([r["step"] for r in log["train"]], [r["train_loss"] for r in log["train"]], label="train (window mean)")
    ax.plot([0] + [r["step"] for r in log["val"]], [log["initial_val_loss"]] + [r["val_loss"] for r in log["val"]],
            "o-", label="validation loss (subset)")
    if log.get("best_step") is not None:
        ax.axvline(log["best_step"], color="gray", ls="--", lw=1, label=f"best step {log['best_step']}")
    ax.set(xlabel="optimizer step", ylabel="cross-entropy (answer tokens)", yscale="log", title=title)
    ax.grid(alpha=0.3)
    if acc:
        ax2 = ax.twinx()
        ax2.plot([r["step"] for r in acc], [r["accuracy"] for r in acc], "s-", color="tab:green",
                 label="validation accuracy (full)")
        ax2.set_ylabel("exact-match accuracy")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8)
    else:
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train(cfg: dict, train_ds, val_ds, out_dir: Path, log_path: Path, acc_ds=None) -> dict:
    """`val_ds` is the loss subset; `acc_ds` the full validation split (required for val_accuracy)."""
    tcfg = cfg["training"]
    select = tcfg.get("select_metric", "val_loss")
    if select not in ("val_loss", "val_accuracy"):
        raise ValueError(f"unknown training.select_metric {select!r}")
    if select == "val_accuracy" and acc_ds is None:
        raise ValueError("select_metric=val_accuracy needs the full validation dataset")
    seed = tcfg.get("seed", cfg["seed"])
    set_seed(seed)
    hw = hardware_report()
    processor, model = load_model(cfg["model"])
    model = apply_lora(model, cfg["lora"], tcfg.get("gradient_checkpointing", True))
    params = parameter_counts(model)
    print(f"[train] {cfg['model']['name']} trainable {params['trainable'] / 1e6:.2f}M ({params['trainable_pct']}%)")
    collator = TrainCollator(processor)
    bs, accum = tcfg["batch_size"], tcfg["grad_accum_steps"]
    workers = tcfg.get("num_workers", 2)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collator, num_workers=workers,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, collate_fn=collator, num_workers=workers)
    acc_loader = None
    if acc_ds is not None:
        acc_loader = DataLoader(acc_ds, batch_size=cfg["evaluation"]["batch_size"], shuffle=False,
                                collate_fn=EvalCollator(processor), num_workers=workers)
    steps_per_epoch = math.ceil(len(train_loader) / accum)
    total = tcfg["max_steps"] if tcfg["max_steps"] > 0 else steps_per_epoch * tcfg["epochs"]
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

    sched_fn = {"cosine": get_cosine_schedule_with_warmup,
                "linear": get_linear_schedule_with_warmup}[tcfg.get("schedule", "cosine")]
    sched = sched_fn(opt, tcfg["warmup_steps"], max(total, 1))
    log = {"run_name": cfg["run_name"], "model": cfg["model"]["name"], "family": cfg["model"]["family"],
           "quantization": "nf4" if cfg["model"].get("load_in_4bit") else "bf16", "seed": seed,
           "select_metric": select, "model_input": cfg.get("model_input", {}),
           "hardware": hw, "parameters": params, "n_train": len(train_ds), "n_val_loss_subset": len(val_ds),
           "n_val_accuracy": len(acc_ds) if acc_ds is not None else None,
           "micro_batch": bs, "grad_accum": accum, "effective_batch": bs * accum, "total_steps": total,
           "steps_per_epoch": steps_per_epoch, "config": cfg, "train": [], "val": [], "val_accuracy": [],
           "status": "running"}
    max_new = cfg["evaluation"]["max_new_tokens"]

    def save(name: str) -> None:
        model.save_pretrained(out_dir / name)

    torch.cuda.reset_peak_memory_stats()
    model.train()
    log["initial_val_loss"] = validation_loss(model, val_loader)
    print(f"[train] step 0 val_loss={log['initial_val_loss']:.4f}", flush=True)
    if select == "val_accuracy":
        t_acc = time.time()
        a, per_task, rows = validation_accuracy(model, processor, acc_loader, max_new)
        write_jsonl(log_path.parent / "val_predictions_step0.jsonl", rows)
        log["val_accuracy"].append({"step": 0, "accuracy": a, "by_task": per_task, "eval_s": round(time.time() - t_acc, 1)})
        print(f"[train] step 0 val_acc={a:.4f} ({time.time() - t_acc:.0f}s)", flush=True)
        best = a
        log["best_val_accuracy"] = a
    else:
        best = log["initial_val_loss"]
        log["best_val_loss"] = best
    log["best_step"] = 0
    bad_evals = 0
    patience = tcfg.get("early_stopping_patience", 10**9)
    every_acc = tcfg.get("accuracy_eval_every", 250)
    step = micro = 0
    run_loss, run_n, samples = 0.0, 0, 0
    t0 = time.time()
    done = False
    epoch = 0
    while not done:
        epoch += 1
        for batch in train_loader:
            loss = forward_loss(model, batch)
            if not torch.isfinite(loss):
                log["status"] = f"failed: non-finite loss at step {step}"
                write_json(log_path, log)
                raise RuntimeError(log["status"])
            (loss / accum).backward()
            run_loss += loss.item()
            run_n += 1
            samples += batch["input_ids"].shape[0]
            micro += 1
            if micro % accum:
                continue
            torch.nn.utils.clip_grad_norm_(trainable, tcfg["max_grad_norm"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            # epoch counts passes started; the last optimizer step can borrow micro-batches from the next pass
            if step % tcfg["log_every"] == 0 or step == total:
                el = time.time() - t0
                rec = {"step": step, "epoch": epoch, "train_loss": run_loss / run_n, "lr": sched.get_last_lr()[0],
                       "elapsed_s": round(el, 1), "samples_per_s": round(samples / el, 3),
                       "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}
                log["train"].append(rec)
                print(f"[train] step {step}/{total} ep {epoch} loss={rec['train_loss']:.4f} "
                      f"{rec['samples_per_s']} samp/s peak={rec['peak_vram_gb']}GB {el:.0f}s", flush=True)
                run_loss, run_n = 0.0, 0
            stop = False
            if step % tcfg["eval_every"] == 0 or step == total:
                v = validation_loss(model, val_loader)
                log["val"].append({"step": step, "val_loss": v, "elapsed_s": round(time.time() - t0, 1)})
                print(f"[train] step {step} val_loss={v:.4f}", flush=True)
                if select == "val_loss":
                    if v < best - tcfg.get("min_delta", 0.0):
                        best, bad_evals = v, 0
                        log["best_step"], log["best_val_loss"] = step, v
                        save("best")
                    else:
                        bad_evals += 1
                    stop = bad_evals >= patience
            if select == "val_accuracy" and (step % every_acc == 0 or step == total):
                t_acc = time.time()
                a, per_task, rows = validation_accuracy(model, processor, acc_loader, max_new)
                log["val_accuracy"].append({"step": step, "accuracy": a, "by_task": per_task,
                                            "eval_s": round(time.time() - t_acc, 1)})
                write_jsonl(log_path.parent / f"val_predictions_step{step}.jsonl", rows)
                print(f"[train] step {step} val_acc={a:.4f} (best {best:.4f}) ({time.time() - t_acc:.0f}s)", flush=True)
                if a > best + tcfg.get("min_delta", 0.0):
                    best, bad_evals = a, 0
                    log["best_step"], log["best_val_accuracy"] = step, a
                    save("best")
                else:
                    bad_evals += 1
                stop = bad_evals >= patience
            write_json(log_path, log)
            if stop:
                log["stopped_early"] = f"no {select} improvement for {bad_evals} evaluations"
                print(f"[train] early stop at step {step}")
                done = True
                break
            if step >= total:
                done = True
                break
    save("final")
    log["steps_done"] = step
    log["epochs_started"] = epoch
    log["train_time_s"] = round(time.time() - t0, 1)
    log["samples_seen"] = samples
    log["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    log["peak_vram_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
    log["status"] = "completed"
    if log["best_step"] == 0:
        log["note"] = f"{select} never improved on the pretrained model; no 'best' adapter was saved"
    write_json(log_path, log)
    plot_log(log, log_path.with_suffix(".png"), f"{cfg['run_name']}: {cfg['model']['name']}")
    print(f"[train] done {step} steps in {log['train_time_s']}s, best {select} {best:.4f} @ {log['best_step']}, "
          f"peak {log['peak_vram_gb']} GB")
    return log
