"""Paired comparison of training runs on the full validation split, at each run's selected checkpoint.

    python scripts/compare_runs.py exp_a_rgb exp_b_depth
    python scripts/compare_runs.py exp_a_rgb exp_b_depth --step-b 0     # B's zero-shot (pretrained) row

Reads results/runs/<run>/val_predictions_step<N>.jsonl written by select_metric=val_accuracy
runs; N defaults to the run's best step. Every comparison is against the first run, on identical
questions, with scene-group resampling. Writes results/reports/compare/<a>__vs__<b>.json.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

from vlg.config import PROJECT_ROOT
from vlg.evaluation.metrics import cluster_bootstrap_ci, paired_bootstrap
from vlg.utils import read_json, read_jsonl, write_json


def load(run: str, step: int | None) -> tuple[list[dict], dict]:
    d = PROJECT_ROOT / "results" / "runs" / run
    log = read_json(d / "training_log.json")
    step = log["best_step"] if step is None else step
    path = d / f"val_predictions_step{step}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} missing (run selected on {log.get('select_metric')}; steps with predictions: "
                         f"{sorted(int(p.stem.split('step')[1]) for p in d.glob('val_predictions_step*.jsonl'))})")
    return read_jsonl(path), {"run": run, "step": step, "best_step": log["best_step"], "seed": log["seed"],
                              "model_input": log.get("model_input"), "status": log.get("status")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--step-a", type=int, default=None)
    ap.add_argument("--step-b", type=int, default=None, help="applies to every run after the first")
    args = ap.parse_args()
    a_rows, a_info = load(args.runs[0], args.step_a)
    out = {"reference": a_info, "split": "val", "comparisons": []}
    for run in args.runs[1:]:
        b_rows, b_info = load(run, args.step_b)
        tasks = sorted({r["task"] for r in a_rows})
        by_task = {}
        for t in tasks:
            by_task[t] = paired_bootstrap([r for r in a_rows if r["task"] == t], [r for r in b_rows if r["task"] == t])
        out["comparisons"].append({"run": b_info, "overall": paired_bootstrap(a_rows, b_rows),
                                   "acc_ci95_a": cluster_bootstrap_ci(a_rows), "acc_ci95_b": cluster_bootstrap_ci(b_rows),
                                   "by_task": by_task})
        o = out["comparisons"][-1]["overall"]
        print(f"[compare] {args.runs[0]}@{a_info['step']} {o['acc_a']:.4f} vs {run}@{b_info['step']} {o['acc_b']:.4f}: "
              f"diff {o['diff_b_minus_a']:+.4f} [{o['diff_ci95'][0]:+.4f}, {o['diff_ci95'][1]:+.4f}]")
        for t, p in by_task.items():
            print(f"    {t:15} n={p['n']:4} {p['acc_a']:.3f} -> {p['acc_b']:.3f}  "
                  f"[{p['diff_ci95'][0]:+.3f}, {p['diff_ci95'][1]:+.3f}]")
    name = "__vs__".join(f"{r}" for r in args.runs)
    write_json(PROJECT_ROOT / "results" / "reports" / "compare" / f"{name}.json", out)


if __name__ == "__main__":
    main()
