"""Match predicted instance masks to ground-truth masks and summarise segmentation quality."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(pred: list[np.ndarray], gold: list[np.ndarray]) -> np.ndarray:
    """(n_pred, n_gold) intersection-over-union."""
    out = np.zeros((len(pred), len(gold)), np.float64)
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            inter = float(np.logical_and(p, g).sum())
            if inter:
                out[i, j] = inter / float(np.logical_or(p, g).sum())
    return out


@dataclass
class MatchResult:
    pairs: list[tuple[int, int, float]]   # (pred index, gold index, IoU) with IoU >= threshold
    n_pred: int
    n_gold: int
    iou: np.ndarray

    @property
    def matched_gold(self) -> set[int]:
        return {j for _, j, _ in self.pairs}

    def pred_for_gold(self) -> dict[int, int]:
        return {j: i for i, j, _ in self.pairs}


def match_instances(pred: list[np.ndarray], gold: list[np.ndarray], iou_threshold: float = 0.5) -> MatchResult:
    """One-to-one assignment maximising total IoU; pairs below the threshold are dropped."""
    iou = iou_matrix(pred, gold)
    pairs: list[tuple[int, int, float]] = []
    if iou.size:
        rows, cols = linear_sum_assignment(-iou)
        pairs = [(int(i), int(j), float(iou[i, j])) for i, j in zip(rows, cols) if iou[i, j] >= iou_threshold]
    return MatchResult(pairs=pairs, n_pred=len(pred), n_gold=len(gold), iou=iou)


def segmentation_summary(res: MatchResult, min_overlap: float = 0.1) -> dict:
    """Per-frame counts. Merged = one prediction overlapping >= 2 gold objects; split = one gold covered by >= 2 predictions."""
    iou = res.iou
    merged = int(((iou >= min_overlap).sum(axis=1) >= 2).sum()) if iou.size else 0
    split = int(((iou >= min_overlap).sum(axis=0) >= 2).sum()) if iou.size else 0
    tp = len(res.pairs)
    return {"n_gold": res.n_gold, "n_pred": res.n_pred, "matched": tp,
            "recall": tp / res.n_gold if res.n_gold else None,
            "precision": tp / res.n_pred if res.n_pred else None,
            "mean_matched_iou": float(np.mean([p[2] for p in res.pairs])) if res.pairs else None,
            "merged_predictions": merged, "split_gold_objects": split}


@dataclass
class AggregateSegmentation:
    frames: int
    gold_objects: int
    pred_objects: int
    matched: int
    recall: float
    precision: float
    f1: float
    mean_matched_iou: float | None
    frames_all_matched: float
    merged_predictions: int
    split_gold_objects: int

    def to_dict(self) -> dict:
        return asdict(self)


def aggregate(per_frame: list[dict]) -> AggregateSegmentation:
    g = sum(r["n_gold"] for r in per_frame)
    p = sum(r["n_pred"] for r in per_frame)
    tp = sum(r["matched"] for r in per_frame)
    ious = [r["mean_matched_iou"] * r["matched"] for r in per_frame if r["mean_matched_iou"] is not None]
    rec, prec = (tp / g if g else 0.0), (tp / p if p else 0.0)
    return AggregateSegmentation(
        frames=len(per_frame), gold_objects=g, pred_objects=p, matched=tp, recall=rec, precision=prec,
        f1=(2 * rec * prec / (rec + prec) if rec + prec else 0.0),
        mean_matched_iou=(sum(ious) / tp if tp else None),
        frames_all_matched=(sum(r["matched"] == r["n_gold"] for r in per_frame) / len(per_frame) if per_frame else 0.0),
        merged_predictions=sum(r["merged_predictions"] for r in per_frame),
        split_gold_objects=sum(r["split_gold_objects"] for r in per_frame))
