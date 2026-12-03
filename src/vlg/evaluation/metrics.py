"""Metrics for VLM grounding predictions and geometric localisation."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable

import numpy as np

from vlg.grounding.parsing import parse_output
from vlg.grounding.qa import ANSWER_KEY


def score_prediction(row: dict, raw: str, work_dir=None) -> dict:
    """Parse one raw model output against its QA row. Invalid output is wrong, never re-interpreted.

    ``grasp_point`` answers are scored against the gold safe-region mask stored beside the QA file
    (`row["gold_region_png"]`, relative to `work_dir`); the answer must fall inside it.
    """
    key = ANSWER_KEY[row["task"]]
    valid_ids = {int(c) for c in row["candidates"]} if key == "selected_instance_id" else None
    size = (row["image_width"], row["image_height"]) if key == "grasp_point" and "image_width" in row else None
    p = parse_output(raw, key, valid_ids=valid_ids, task=row["task"], image_size=size)
    gold = row["answer"][key]
    if key == "grasp_point":
        out = {"parse_status": p.status, "pred_value": p.value, "gold_value": gold, "correct": False}
        if p.ok:
            if work_dir is None or not row.get("gold_region_png"):
                raise ValueError("grasp_point scoring needs work_dir and row['gold_region_png']")
            from pathlib import Path

            from PIL import Image

            from vlg.grounding.tasks import score_grasp_point

            region = np.asarray(Image.open(Path(work_dir) / row["gold_region_png"])) > 0
            out.update(score_grasp_point(p.value, region))
        return out
    return {"parse_status": p.status, "pred_value": p.value, "gold_value": gold, "correct": bool(p.ok and p.value == gold)}


def clutter_level(row: dict) -> str:
    """ARID20 is built up so that 1-9 objects are separated, 10-16 touch and 17-20 are stacked.

    Counted from the instance masks, because floor sequences already hold one object in frame 0,
    so the frame index is not the object count.
    """
    n = row["n_objects"]
    if row["subset"] == "ARID20":
        band = "free(1-9)" if n <= 9 else "touching(10-16)" if n <= 16 else "stacked(17-20)"
        return f"ARID20:{band}"
    return f"{row['subset']}:{'1-3' if n <= 3 else '4-6' if n <= 6 else '7+'} objects"


def chance_accuracy(row: dict) -> float:
    key = ANSWER_KEY[row["task"]]
    if key == "selected_instance_id":
        return 1.0 / len(row["candidates"])
    if key == "relation":
        return 0.5
    return float("nan")      # count has no well-defined uniform chance level


def _acc(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, "accuracy": sum(r["correct"] for r in rows) / n if n else None,
            "invalid_rate": sum(r["parse_status"] != "ok" for r in rows) / n if n else None}


def cluster_bootstrap_ci(rows: list[dict], key: str = "scene_group", n_boot: int = 2000, seed: int = 0,
                         stat: Callable[[list[dict]], float] | None = None) -> list[float]:
    """95% CI resampling whole scene groups (frames of one scene are strongly correlated)."""
    stat = stat or (lambda rs: sum(r["correct"] for r in rs) / len(rs))
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    keys = sorted(groups)
    if len(keys) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        sample = [r for k in rng.choice(len(keys), len(keys), replace=True) for r in groups[keys[k]]]
        vals.append(stat(sample))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_bootstrap(rows_a: list[dict], rows_b: list[dict], key: str = "scene_group", n_boot: int = 2000,
                     seed: int = 0) -> dict:
    """Accuracy difference b - a on the same questions, resampling whole scene groups.

    Both lists must score the same qa_ids. `p_b_not_better` is the share of resamples with
    b - a <= 0, a one-sided bootstrap check rather than an exact test.
    """
    a = {r["qa_id"]: r for r in rows_a}
    b = {r["qa_id"]: r for r in rows_b}
    if set(a) != set(b):
        raise ValueError(f"paired comparison needs identical questions ({len(set(a) ^ set(b))} differ)")
    groups: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for q, ra in a.items():
        groups[ra[key]].append((bool(ra["correct"]), bool(b[q]["correct"])))
    keys = sorted(groups)
    sums = np.array([[sum(x for x, _ in groups[k]), sum(y for _, y in groups[k]), len(groups[k])] for k in keys],
                    dtype=np.float64)
    diff = (sums[:, 1].sum() - sums[:, 0].sum()) / sums[:, 2].sum()
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        s = sums[rng.integers(0, len(keys), len(keys))].sum(axis=0)
        boots.append((s[1] - s[0]) / s[2])
    boots = np.asarray(boots)
    pairs = [p for g in groups.values() for p in g]
    return {"n": len(pairs), "n_scene_groups": len(keys), "acc_a": float(sums[:, 0].sum() / sums[:, 2].sum()),
            "acc_b": float(sums[:, 1].sum() / sums[:, 2].sum()), "diff_b_minus_a": float(diff),
            "diff_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_b_not_better": float((boots <= 0).mean()),
            "both_correct": sum(x and y for x, y in pairs), "only_a_correct": sum(x and not y for x, y in pairs),
            "only_b_correct": sum(y and not x for x, y in pairs), "both_wrong": sum(not x and not y for x, y in pairs)}


def summarize(rows: list[dict], n_boot: int = 2000) -> dict:
    """`rows` are QA rows merged with score_prediction output."""
    out = _acc(rows)
    out["accuracy_ci95_scene_bootstrap"] = cluster_bootstrap_ci(rows, n_boot=n_boot) if rows else None
    out["n_scene_groups"] = len({r["scene_group"] for r in rows})
    chance = [chance_accuracy(r) for r in rows if not np.isnan(chance_accuracy(r))]
    out["chance_accuracy_excluding_count"] = float(np.mean(chance)) if chance else None
    out["parse_status"] = dict(Counter(r["parse_status"] for r in rows))
    breakdowns = {
        "task": lambda r: r["task"], "task_variant": lambda r: f"{r['task']}:{r['variant']}",
        "subset": lambda r: r["subset"], "location": lambda r: r["location"], "view": lambda r: r["view"],
        "clutter": clutter_level,
        "target_contact": lambda r: ("touching" if r["target_touching"] else "separated")
        if r.get("target_touching") is not None else "n/a",
        "n_candidates": lambda r: str(len(r["candidates"])) if len(r["candidates"]) < 10 else "10+",
    }
    for name, fn in breakdowns.items():
        groups = defaultdict(list)
        for r in rows:
            groups[fn(r)].append(r)
        out[f"by_{name}"] = {k: _acc(v) for k, v in sorted(groups.items())}
    conf = defaultdict(Counter)
    for r in rows:
        if r["task"] in ("relative_lr", "relative_ab"):
            conf[r["task"]][f"gold={r['gold_value']}|pred={r['pred_value'] if r['parse_status'] == 'ok' else 'invalid'}"] += 1
    out["relation_confusion"] = {k: dict(v) for k, v in conf.items()}
    cnt = [r for r in rows if r["task"] == "count" and r["parse_status"] == "ok"]
    if cnt:
        err = np.array([r["pred_value"] - r["gold_value"] for r in cnt])
        out["count_error"] = {"n_valid": len(cnt), "mean_abs_error": float(np.abs(err).mean()),
                              "mean_signed_error": float(err.mean()), "within_1": float((np.abs(err) <= 1).mean())}
    return out


def error_stats_m(errors_m: np.ndarray) -> dict:
    e = np.asarray(errors_m, dtype=np.float64)
    if len(e) == 0:
        return {"n": 0}
    return {"n": int(len(e)), "mean_mm": float(e.mean() * 1000), "median_mm": float(np.median(e) * 1000),
            "p90_mm": float(np.percentile(e, 90) * 1000), "max_mm": float(e.max() * 1000),
            "mean_m": float(e.mean()), "median_m": float(np.median(e))}
