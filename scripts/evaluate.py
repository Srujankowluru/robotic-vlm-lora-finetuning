"""Evaluate the pretrained VLM and (optionally) a LoRA adapter on one held-out split.

Both models are scored on the same questions with the same prompt and parser. The pretrained
model is the adapter-disabled base, so weights and quantisation are identical.

    python scripts/evaluate.py --split val  --adapter ~/vlg-runs/qwen3vl4b_qlora/best --max-samples 300
    python scripts/evaluate.py --split test --adapter ~/vlg-runs/qwen3vl4b_qlora/best
    python scripts/evaluate.py --split test --models base

Writes results/reports/<tag>/{metrics.json,predictions.jsonl}. Use --split test only for the
final comparison; model selection uses val.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from vlg.config import PROJECT_ROOT, load_config
from vlg.evaluation.metrics import score_prediction, summarize
from vlg.models.data import make_dataset, qa_rows, seeded_subset
from vlg.evaluation.uncertainty import answer_confidence
from vlg.models.vlm import EvalCollator, generate, generate_with_scores, load_adapter, load_model
from vlg.paths import work_dir
from vlg.utils import hardware_report, write_json, write_jsonl


def predict(model, processor, ds, batch_size: int, max_new_tokens: int, label: str, confidence: bool = False,
            work: Path | None = None) -> tuple[list[dict], float]:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=EvalCollator(processor), num_workers=2)
    rows, t0 = [], time.time()
    model.eval()
    for i, (enc, meta) in enumerate(loader):
        if confidence:
            gens = generate_with_scores(model, processor, enc, max_new_tokens)
            outs = [(g["text"], answer_confidence(g["tokens"], g["logprobs"])) for g in gens]
        else:
            outs = [(raw, {}) for raw in generate(model, processor, enc, max_new_tokens)]
        for m, (raw, conf) in zip(meta, outs):
            rows.append({**m, "raw_output": raw, **score_prediction(m, raw, work), **conf})
        if (i + 1) % 20 == 0 or i + 1 == len(loader):
            acc = sum(r["correct"] for r in rows) / len(rows)
            print(f"[eval:{label}] {len(rows)}/{len(ds)} acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
    return rows, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "qwen3vl_4b_qlora.yaml"))
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--models", nargs="+", default=["base", "adapter"], choices=["base", "adapter"])
    ap.add_argument("--max-samples", type=int, default=None, help="seeded subset of the split")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--confidence", action="store_true",
                    help="also record the probability of the answer tokens (feeds scripts/evaluate_uncertainty.py)")
    ap.add_argument("--qa-file", default=None, help="QA file stem in <work>/qa, default: the split name "
                    "(e.g. val_predmask for predicted-mask questions, test_task for the task-grounding families)")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    if "adapter" in args.models and not args.adapter:
        args.models = [m for m in args.models if m != "adapter"]
        print("[eval] no --adapter given; evaluating the pretrained model only")
    rows = seeded_subset(qa_rows(cfg, args.qa_file or args.split), args.max_samples, cfg["seed"], f"eval_{args.split}")
    work = work_dir(cfg, must_exist=True)
    ds = make_dataset(cfg, rows)
    tag = args.tag or f"{cfg['run_name']}_{args.qa_file or args.split}" + (f"_n{args.max_samples}" if args.max_samples else "")
    out_dir = PROJECT_ROOT / "results" / "reports" / tag
    processor, model = load_model(cfg["model"])
    if args.adapter:
        model = load_adapter(model, Path(args.adapter).expanduser())
    torch.cuda.reset_peak_memory_stats()
    ecfg = cfg["evaluation"]
    report = {"split": args.split, "n_questions": len(rows), "model": cfg["model"]["name"],
              "quantization": "nf4" if cfg["model"].get("load_in_4bit") else "bf16",
              "adapter": str(args.adapter).replace(str(Path.home()), "~") if args.adapter else None,
              "seed": cfg["seed"],
              "hardware": hardware_report(),
              "masks": ("predicted (see qa file)" if args.qa_file and "predmask" in args.qa_file else
                        "oracle (OCID ground-truth instance masks)") if cfg["data"]["dataset"] == "ocid"
              else "oracle (YCB-Video visible masks; pixels claimed by more than one object are left unlabelled)",
              "models": {}}
    all_preds = []
    for name in args.models:
        if name == "base" and args.adapter:
            with model.disable_adapter():
                preds, secs = predict(model, processor, ds, ecfg["batch_size"], ecfg["max_new_tokens"], name, args.confidence, work)
        else:
            preds, secs = predict(model, processor, ds, ecfg["batch_size"], ecfg["max_new_tokens"], name, args.confidence, work)
        report["models"][name] = {"runtime_s": round(secs, 1), **summarize(preds)}
        all_preds += [{"model": name, **{k: v for k, v in p.items() if k not in ("candidates",)}} for p in preds]
        print(f"[eval] {name}: accuracy={report['models'][name]['accuracy']:.3f} "
              f"invalid={report['models'][name]['invalid_rate']:.3f} CI95={report['models'][name]['accuracy_ci95_scene_bootstrap']}")
    report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    write_json(out_dir / "metrics.json", report)
    write_jsonl(out_dir / "predictions.jsonl", all_preds)
    print(f"[eval] -> {out_dir}")


if __name__ == "__main__":
    main()
