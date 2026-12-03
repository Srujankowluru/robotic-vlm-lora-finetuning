"""Error analysis of saved predictions. Reads predictions.jsonl and scene files; runs no model.

    python scripts/analyze_errors.py --report qwen3vl4b_qlora_val
    python scripts/analyze_errors.py --report qwen3vl4b_qlora_test        # descriptive only
    python scripts/analyze_errors.py --report qwen3vl4b_qlora_ycbv_test --config configs/ycbv.yaml

Validation is the selection set. Test reports are analysed for description and must not drive
model or prompt changes. Writes results/reports/error_analysis/<report>.json and example
figures under results/figures/error_analysis/<report>/.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from vlg.config import PROJECT_ROOT, load_config
from vlg.evaluation.metrics import paired_bootstrap
from vlg.grounding.qa import SELECTION_TASKS
from vlg.paths import work_dir
from vlg.utils import read_jsonl, stable_seed, write_json

CORNERS = {"top-left": (0, 0), "top-right": (1, 0), "bottom-left": (0, 1), "bottom-right": (1, 1)}
EXTREME = {"leftmost": (0, 1), "rightmost": (0, -1), "topmost": (1, 1), "bottommost": (1, -1)}


def acc(rows):
    return {"n": len(rows), "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4) if rows else None}


def by(rows, fn):
    g = defaultdict(list)
    for r in rows:
        g[fn(r)].append(r)
    return {k: acc(v) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}


def bucket(x, edges, unit=""):
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= x < hi:
            return f"{lo}-{hi}{unit}" if math.isfinite(hi) else f">={lo}{unit}"
    return f"<{edges[0]}{unit}"


def rule_scores(row, objs, w, h):
    """Score each candidate under the question's rule; the gold candidate is the best (lowest) score."""
    t, v, cand = row["task"], row["variant"], {int(c): i for c, i in row["candidates"].items()}
    o = {c: objs[i] for c, i in cand.items() if i in objs}
    if t == "extreme":
        axis, sign = EXTREME[v]
        return {c: sign * x["centroid_2d"][axis] for c, x in o.items()}
    if t == "closest_center":
        return {c: math.dist(x["centroid_2d"], ((w - 1) / 2, (h - 1) / 2)) for c, x in o.items()}
    if t == "closest_corner":
        cx, cy = CORNERS[v]
        return {c: math.dist(x["centroid_2d"], (cx * (w - 1), cy * (h - 1))) for c, x in o.items()}
    if t == "depth_extreme":
        sign = 1 if v == "nearest" else -1
        return {c: sign * x["depth"]["depth_median_m"] for c, x in o.items() if x["depth"].get("depth_median_m")}
    if t == "depth_pair":
        refs = row["provenance"]["refs"]
        return {c: o[c]["depth"]["depth_median_m"] for c in refs if c in o}
    if t == "neighbor":
        ref = row["provenance"]["refs"][0]
        side = -1 if v == "left" else 1
        return {c: math.dist(x["centroid_2d"], o[ref]["centroid_2d"]) for c, x in o.items()
                if c != ref and side * (x["centroid_2d"][0] - o[ref]["centroid_2d"][0]) > 0}
    return {}


def selection_detail(row, scene):
    objs = {x["instance_id"]: x for x in scene["objects"]}
    cand = {int(c): i for c, i in row["candidates"].items()}
    gold_c = row["gold_value"]
    tgt = objs[cand[gold_c]]
    d = {"target_area": tgt["mask_area"], "target_touching": tgt["touching"],
         "target_split_mask": tgt["n_components"] > 1,
         "target_valid_depth": tgt["depth"].get("valid_fraction")}
    if row["parse_status"] != "ok":
        return d | {"pred_rank": "invalid"}
    scores = rule_scores(row, objs, scene["width"], scene["height"])
    pred_c = row["pred_value"]
    if pred_c == gold_c:
        return d | {"pred_rank": 1}
    if pred_c not in scores:
        d["pred_rank"] = "outside_rule"      # e.g. the reference object itself, or the wrong side
    else:
        order = sorted(scores, key=scores.get)
        d["pred_rank"] = order.index(pred_c) + 1
    po = objs.get(cand.get(pred_c))
    if po and row["task"] in ("depth_extreme", "depth_pair"):
        gz, pz = tgt["depth"].get("depth_median_m"), po["depth"].get("depth_median_m")
        if gz and pz:
            d["depth_gap_pred_vs_gold_m"] = abs(pz - gz)
    if po:
        d["image_dist_pred_vs_gold_px"] = math.dist(po["centroid_2d"], tgt["centroid_2d"])
    return d


def depth_margin(row):
    p = row["provenance"]
    if row["task"] == "depth_extreme":
        return p.get("margin_m")
    if row["task"] == "depth_pair":
        return abs(p["depth_a_m"] - p["depth_b_m"])
    return None


def lowest_in_image(row, scene):
    """Candidate whose centroid is lowest in the image (largest v): a monocular 'nearer' cue."""
    objs = {x["instance_id"]: x for x in scene["objects"]}
    cand = {int(c): i for c, i in row["candidates"].items()}
    pool = row["provenance"]["refs"] if row["task"] == "depth_pair" else list(cand)
    return max(pool, key=lambda c: objs[cand[c]]["centroid_2d"][1])


def analyse(rows, scenes):
    out = {"overall": acc(rows), "parse_status": dict(Counter(r["parse_status"] for r in rows)),
           "by_task": by(rows, lambda r: r["task"])}

    cnt = [r for r in rows if r["task"] == "count"]
    if cnt:
        valid = [r for r in cnt if r["parse_status"] == "ok"]
        err = [r["pred_value"] - r["gold_value"] for r in valid]
        for r in cnt:
            s = scenes[r["scene_id"]]
            r["_min_area"] = min(o["mask_area"] for o in s["objects"])
            r["_touch_frac"] = np.mean([o["touching"] for o in s["objects"]])
            r["_split"] = any(o["n_components"] > 1 for o in s["objects"])
        out["count"] = {
            "n": len(cnt), "n_valid": len(valid),
            "signed_error_histogram": dict(sorted(Counter(err).items())),
            "mean_signed_error": float(np.mean(err)) if err else None,
            "mean_abs_error": float(np.mean(np.abs(err))) if err else None,
            "within_1": float(np.mean(np.abs(err) <= 1)) if err else None,
            "undercount_share_of_errors": float(np.mean([e < 0 for e in err if e != 0])) if any(err) else None,
            "by_gold_count": by(cnt, lambda r: bucket(r["gold_value"], [1, 2, 4, 7, 11, 16, math.inf])),
            "by_smallest_object_area_px": by(cnt, lambda r: bucket(r["_min_area"], [300, 1000, 2000, 4000, math.inf])),
            "by_touching_fraction": by(cnt, lambda r: bucket(r["_touch_frac"], [0, 0.01, 0.5, 1.01])),
            "by_any_split_mask": by(cnt, lambda r: str(r["_split"])),
            "abs_error_by_gold_count": {k: float(np.mean([abs(r["pred_value"] - r["gold_value"]) for r in valid
                                                          if bucket(r["gold_value"], [1, 2, 4, 7, 11, 16, math.inf]) == k]))
                                        for k in {bucket(r["gold_value"], [1, 2, 4, 7, 11, 16, math.inf]) for r in valid}},
        }

    sel = [r for r in rows if r["task"] in SELECTION_TASKS]
    for r in sel:
        r["_d"] = selection_detail(r, scenes[r["scene_id"]])
    wrong = [r for r in sel if not r["correct"]]
    out["selection"] = {
        "n": len(sel), "n_wrong": len(wrong),
        "wrong_pred_rank_under_rule": {t: dict(Counter(str(r["_d"]["pred_rank"]) for r in wrong if r["task"] == t))
                                       for t in SELECTION_TASKS},
        "by_target_area_px": by(sel, lambda r: bucket(r["_d"]["target_area"], [300, 1000, 2000, 4000, 8000, math.inf])),
        "by_target_touching": by(sel, lambda r: str(r["_d"]["target_touching"])),
        "by_target_split_mask": by(sel, lambda r: str(r["_d"]["target_split_mask"])),
        "by_n_candidates": by(sel, lambda r: bucket(len(r["candidates"]), [2, 3, 5, 8, 12, math.inf])),
        "by_task_and_n_candidates": {t: by([r for r in sel if r["task"] == t],
                                           lambda r: bucket(len(r["candidates"]), [2, 3, 5, 8, 12, math.inf]))
                                     for t in SELECTION_TASKS},
    }
    px = [r for r in sel if r["task"] in ("extreme", "closest_center", "closest_corner", "neighbor")]
    out["selection"]["by_rule_margin_px"] = {
        t: by([r for r in px if r["task"] == t],
              lambda r: bucket(r["provenance"].get("margin_px", math.inf), [15, 30, 60, 120, math.inf], "px"))
        for t in ("extreme", "closest_center", "closest_corner", "neighbor")}

    dep = [r for r in sel if r["task"] in ("depth_extreme", "depth_pair")]
    if dep:
        for r in dep:
            r["_low"] = lowest_in_image(r, scenes[r["scene_id"]])
        gaps = [r["_d"]["depth_gap_pred_vs_gold_m"] for r in dep if "depth_gap_pred_vs_gold_m" in r["_d"]]
        out["depth"] = {
            "by_task_variant": by(dep, lambda r: f"{r['task']}:{r['variant']}"),
            "by_depth_margin_m": {t: by([r for r in dep if r["task"] == t],
                                        lambda r: bucket(round(depth_margin(r), 3), [0.03, 0.05, 0.1, 0.2, math.inf], "m"))
                                  for t in ("depth_extreme", "depth_pair")},
            "by_target_valid_depth": by(dep, lambda r: bucket(r["_d"]["target_valid_depth"] or 0, [0, 0.5, 0.8, 0.95, 1.01])),
            "wrong_depth_gap_pred_vs_gold_m": {"n": len(gaps), "median": float(np.median(gaps)) if gaps else None,
                                               "share_under_10cm": float(np.mean(np.array(gaps) < 0.10)) if gaps else None},
            # how often the answer is simply the object lowest in the image, for gold and for the model
            "lowest_in_image_heuristic": {
                f"{t}:{v}": {
                    "n": len(g),
                    "gold_is_lowest": round(float(np.mean([r["gold_value"] == r["_low"] for r in g])), 3),
                    "pred_is_lowest": round(float(np.mean([r["pred_value"] == r["_low"] for r in g
                                                           if r["parse_status"] == "ok"])), 3),
                    "acc_when_gold_is_lowest": acc([r for r in g if r["gold_value"] == r["_low"]])["accuracy"],
                    "acc_when_gold_not_lowest": acc([r for r in g if r["gold_value"] != r["_low"]])["accuracy"],
                }
                for (t, v), g in sorted(_group(dep, lambda r: (r["task"], r["variant"])).items())},
        }

    rel = [r for r in rows if r["task"] in ("relative_lr", "relative_ab")]
    if rel:
        out["relations"] = {
            "confusion": {t: dict(Counter(f"gold={r['gold_value']}|pred={r['pred_value'] if r['parse_status'] == 'ok' else 'invalid'}"
                                          for r in rel if r["task"] == t)) for t in ("relative_lr", "relative_ab")},
            "by_offset_px": {t: by([r for r in rel if r["task"] == t],
                                   lambda r: bucket(abs(r["provenance"]["delta_px"]), [40, 80, 160, math.inf], "px"))
                             for t in ("relative_lr", "relative_ab")},
        }

    out["scene_complexity"] = {
        "by_n_objects": by(rows, lambda r: bucket(r["n_objects"], [1, 2, 4, 7, 11, 16, math.inf])),
        "by_subset_location": by(rows, lambda r: f"{r['subset']}/{r['location']}"),
        "by_view": by(rows, lambda r: r["view"]),
    }
    for r in rows:
        for k in [k for k in r if k.startswith("_")]:
            del r[k]
    return out


def _group(rows, fn):
    g = defaultdict(list)
    for r in rows:
        g[fn(r)].append(r)
    return g


def example_figure(rows, scenes, work, task, out_path, n_wrong=6, n_right=3, seed=0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    pool = [r for r in rows if r["task"] == task]
    if not pool:
        return None
    rng = np.random.default_rng(stable_seed(seed, task, "examples"))
    wrong = [pool[i] for i in rng.permutation(len(pool)) if not pool[i]["correct"]][:n_wrong]
    right = [pool[i] for i in rng.permutation(len(pool)) if pool[i]["correct"]][:n_right]
    picks = [(r, False) for r in wrong] + [(r, True) for r in right]
    if not picks:
        return None
    cols = 3
    fig, axes = plt.subplots(math.ceil(len(picks) / cols), cols, figsize=(cols * 4.6, math.ceil(len(picks) / cols) * 3.9))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (r, ok) in zip(np.atleast_1d(axes).ravel(), picks):
        img_rel = r["image_overlay"] if r["image_kind"] == "overlay" else None
        img = np.asarray(Image.open(work / img_rel).convert("RGB")) if img_rel else None
        if img is None:
            continue
        ax.imshow(img)
        s = scenes[r["scene_id"]]
        objs = {o["instance_id"]: o for o in s["objects"]}
        cand = {int(c): i for c, i in r["candidates"].items()}
        g = objs[cand[r["gold_value"]]]["centroid_2d"]
        ax.plot(*g, "o", ms=16, mfc="none", mec="lime", mew=2.5)
        if r["parse_status"] == "ok" and r["pred_value"] in cand and not ok:
            p = objs[cand[r["pred_value"]]]["centroid_2d"]
            ax.plot(*p, "x", ms=14, color="red", mew=3)
        ax.set_title(f"{'CORRECT' if ok else 'WRONG'}  {r['variant']}  gold={r['gold_value']} pred={r['pred_value']}\n"
                     f"{r['question'][:70]}", fontsize=7)
    fig.suptitle(f"{task}: green ring = gold answer, red x = model answer (seeded sample, not hand-picked)", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
    return str(out_path.relative_to(PROJECT_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "qwen3vl_4b_qlora.yaml"))
    ap.add_argument("--report", required=True, help="results/reports/<report>/predictions.jsonl")
    ap.add_argument("--model", default="adapter", help="which model's rows to analyse (base | adapter)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    work = work_dir(cfg, must_exist=True)
    preds = read_jsonl(PROJECT_ROOT / "results" / "reports" / args.report / "predictions.jsonl")
    split = preds[0]["split"]
    scenes = {s["scene_id"]: s for s in read_jsonl(work / "scenes" / f"{split}.jsonl")}
    qa = {q["qa_id"]: q for q in read_jsonl(work / "qa" / f"{split}.jsonl")}
    missing = {r["qa_id"] for r in preds} - set(qa)
    if missing:
        raise SystemExit(f"{len(missing)} predicted questions are not in {work / 'qa' / f'{split}.jsonl'}")
    preds = [{**qa[r["qa_id"]], **r} for r in preds]
    models = sorted({r["model"] for r in preds})
    if args.model not in models:
        raise SystemExit(f"model {args.model!r} not in report (has {models})")
    report = {"report": args.report, "split": split, "dataset": cfg["data"]["dataset"], "model_analysed": args.model,
              "note": "descriptive only; validation is the selection set" if split == "test" else
              "validation split: may inform model and prompt choices",
              "models": {m: analyse([dict(r) for r in preds if r["model"] == m], scenes) for m in models}}
    if {"base", "adapter"} <= set(models):
        base = [r for r in preds if r["model"] == "base"]
        ada = [r for r in preds if r["model"] == "adapter"]
        report["paired_adapter_vs_base"] = {"overall": paired_bootstrap(base, ada)}
        for t in sorted({r["task"] for r in preds}):
            report["paired_adapter_vs_base"][t] = paired_bootstrap([r for r in base if r["task"] == t],
                                                                   [r for r in ada if r["task"] == t])
    if not args.no_figures:
        rows = [r for r in preds if r["model"] == args.model]
        figs = {}
        for t in SELECTION_TASKS:
            p = example_figure(rows, scenes, work, t, PROJECT_ROOT / "results" / "figures" / "error_analysis" / args.report / f"{t}.png")
            if p:
                figs[t] = p
        report["figures"] = figs
    out = PROJECT_ROOT / "results" / "reports" / "error_analysis" / f"{args.report}.json"
    write_json(out, report)
    print(f"[errors] -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
