"""Does the geometric reliability score predict where the 3D position is wrong?

Uses only the stored per-object localisation (robust depth estimate) and the organised-cloud
reference position, so it needs no model and no GPU:

    python scripts/evaluate_geometry_reliability.py --fit-split train --eval-split val
    python scripts/evaluate_geometry_reliability.py --fit-split train --eval-split val --eval-split test

The reliability thresholds (`min_area_px`, `max_iqr_m`) are fixed on --fit-split. Reported numbers
come from the evaluation splits with those thresholds untouched. The error is the distance between
the robust position and the mean of the object's own cloud points (the reference, not an external
measurement; see docs/methodology.md).
"""

from __future__ import annotations

import argparse
from itertools import product

import numpy as np

from vlg.config import PROJECT_ROOT, load_config
from vlg.evaluation.uncertainty import auroc, geometric_reliability
from vlg.paths import work_dir
from vlg.utils import read_jsonl, write_json


def collect(work, split: str, kw: dict) -> tuple[np.ndarray, np.ndarray]:
    scores, errs = [], []
    for s in read_jsonl(work / "scenes" / f"{split}.jsonl"):
        for o in s["objects"]:
            d, gt = o["depth"], o.get("gt_position_camera_m")
            if d["status"] != "success" or gt is None:
                continue
            scores.append(geometric_reliability(d, **kw).score)
            errs.append(float(np.linalg.norm(np.asarray(d["position_camera_m"]) - np.asarray(gt))))
    return np.asarray(scores), np.asarray(errs)


def summarize(scores: np.ndarray, errs: np.ndarray, bad_m: float) -> dict:
    q = np.quantile(scores, [0.25, 0.5, 0.75])
    bins = np.digitize(scores, q)
    return {"n": int(len(errs)), "median_error_mm": float(np.median(errs) * 1000), "p90_error_mm": float(np.percentile(errs, 90) * 1000),
            f"share_error_above_{int(bad_m * 1000)}mm": float((errs > bad_m).mean()),
            "auroc_low_reliability_flags_bad_estimate": auroc(1.0 - scores, (errs > bad_m).astype(float)),
            "by_reliability_quartile": {f"Q{b + 1}": {"n": int((bins == b).sum()), "median_error_mm": float(np.median(errs[bins == b]) * 1000),
                                                      "share_error_above": float((errs[bins == b] > bad_m).mean())} for b in range(4)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ocid.yaml"))
    ap.add_argument("--fit-split", default="train")
    ap.add_argument("--eval-split", action="append", default=None)
    ap.add_argument("--bad-mm", type=float, default=10.0, help="an estimate more than this far from the reference is 'bad'")
    args = ap.parse_args()
    cfg = load_config(args.config)
    work = work_dir(cfg, must_exist=True)
    bad = args.bad_mm / 1000.0
    best, best_auc = None, -1.0
    for area, iqr in product((50, 100, 200, 400), (0.05, 0.08, 0.12, 0.2)):
        kw = {"min_area_px": area, "full_area_px": area * 6, "max_iqr_m": iqr}
        sc, er = collect(work, args.fit_split, kw)
        a = auroc(1.0 - sc, (er > bad).astype(float))
        if a is not None and a > best_auc:
            best, best_auc = kw, a
    report = {"fit_split": args.fit_split, "chosen_params": best, "fit_auroc": best_auc, "bad_estimate_mm": args.bad_mm, "eval": {}}
    for sp in args.eval_split or ["val"]:
        sc, er = collect(work, sp, best)
        report["eval"][sp] = summarize(sc, er, bad)
        r = report["eval"][sp]
        print(f"[reliability] {sp}: n={r['n']} median {r['median_error_mm']:.1f} mm, AUROC {r['auroc_low_reliability_flags_bad_estimate']:.3f}, "
              f"bad share by quartile " + " ".join(f"{k}={v['share_error_above']:.2f}" for k, v in r["by_reliability_quartile"].items()))
    report["note"] = "Reference is the mean of the object's own cloud points. Thresholds are fixed on the fit split only."
    write_json(PROJECT_ROOT / "results" / "reports" / "geometry_reliability.json", report)


if __name__ == "__main__":
    main()
