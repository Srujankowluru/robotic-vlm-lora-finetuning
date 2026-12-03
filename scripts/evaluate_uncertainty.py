"""Calibration and abstention from a run of `scripts/evaluate.py --confidence`.

    python scripts/evaluate.py --split val --adapter ~/vlg-runs/exp_b_r32/best --models adapter --confidence --tag exp_b_r32_val_conf
    python scripts/evaluate_uncertainty.py --report results/reports/exp_b_r32_val_conf

Reads predictions.jsonl, takes the rows that carry `confidence` (the probability the model gave its own
answer tokens), and reports ECE, Brier score, AUROC of confidence for correctness, risk-coverage and
the coverage that still reaches 90% / 95% accuracy. Writes uncertainty.json and uncertainty.png next to
the predictions. Choose any confidence threshold on validation, never on the split you report.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vlg.evaluation.uncertainty import calibration_report, risk_coverage
from vlg.utils import read_jsonl, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", required=True, help="directory containing predictions.jsonl")
    ap.add_argument("--model", default="adapter", choices=["base", "adapter"])
    args = ap.parse_args()
    d = Path(args.report)
    rows = [r for r in read_jsonl(d / "predictions.jsonl") if r["model"] == args.model]
    have = [r for r in rows if r.get("confidence") is not None]
    if not have:
        raise SystemExit("no row has a confidence value; re-run scripts/evaluate.py with --confidence")
    conf = np.array([r["confidence"] for r in have])
    ok = np.array([r["correct"] for r in have], float)
    report = {"model": args.model, "n_rows": len(rows), "n_with_confidence": len(have), "overall": calibration_report(conf, ok),
              "by_task": {t: calibration_report(conf[idx], ok[idx]) for t in sorted({r["task"] for r in have})
                          if (idx := np.array([r["task"] == t for r in have])).sum() >= 30}}
    write_json(d / "uncertainty.json", report)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    edges = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, 9)
    xs = [conf[which == b].mean() for b in range(10) if (which == b).any()]
    ys = [ok[which == b].mean() for b in range(10) if (which == b).any()]
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].plot(xs, ys, "o-")
    ax[0].set(xlabel="confidence", ylabel="accuracy", title=f"reliability (ECE {report['overall']['ece']:.3f})")
    cov, risk = risk_coverage(conf, ok)
    ax[1].plot(cov, 1 - risk)
    ax[1].set(xlabel="coverage (most confident first)", ylabel="accuracy of answered", title="selective accuracy")
    fig.tight_layout()
    fig.savefig(d / "uncertainty.png", dpi=120)
    o = report["overall"]
    print(f"[uncertainty] n={o['n']} acc={o['accuracy']:.3f} ECE={o['ece']:.3f} AUROC={o['auroc_confidence_predicts_correct']} "
          f"acc@50%={o['accuracy_at_coverage']['0.5']:.3f}")


if __name__ == "__main__":
    main()
