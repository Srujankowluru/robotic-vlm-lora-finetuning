"""Instance-mask scores against oracle masks. No model is loaded here.

Matching is one-to-one and greedy: the highest IoU pair is taken first, then the next, and a
prediction counts as a hit only when its IoU with the matched oracle mask is at least the
threshold. Average precision ranks predictions by score across every frame together, which is
the COCO instance-segmentation protocol at a single IoU threshold.
"""

from __future__ import annotations

import numpy as np


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def _iou_matrix(pred: list[np.ndarray], gt: list[np.ndarray]) -> np.ndarray:
    m = np.zeros((len(pred), len(gt)), dtype=np.float64)
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            m[i, j] = mask_iou(p, g)
    return m


def match_masks(pred: list[np.ndarray], gt: list[np.ndarray], iou_threshold: float = 0.5) -> dict:
    """Greedy one-to-one matching. Returns the hits and the masks left on each side."""
    if iou_threshold <= 0 or iou_threshold > 1:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")
    pairs = [(float(iou), i, j) for (i, j), iou in np.ndenumerate(_iou_matrix(pred, gt))]
    pairs.sort(reverse=True)
    used_p, used_g, matches = set(), set(), []
    for iou, i, j in pairs:
        if iou < iou_threshold or i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append({"pred": i, "gt": j, "iou": iou})
    n_pred, n_gt = len(pred), len(gt)
    n_hit = len(matches)
    return {
        "matches": matches,
        "n_pred": n_pred,
        "n_gt": n_gt,
        "n_hit": n_hit,
        "unmatched_pred": [i for i in range(n_pred) if i not in used_p],
        "unmatched_gt": [j for j in range(n_gt) if j not in used_g],
        "precision": n_hit / n_pred if n_pred else None,
        "recall": n_hit / n_gt if n_gt else None,
        "mean_matched_iou": float(np.mean([m["iou"] for m in matches])) if matches else None,
    }


def _greedy_hits(order: list[tuple[int, int]], iou: np.ndarray, threshold: float) -> list[bool]:
    """`order` is (frame, pred_index) sorted by score. A hit consumes one ground-truth mask."""
    used: dict[int, set[int]] = {}
    hits = []
    for frame, i in order:
        row = iou[frame][i]
        choices = [(float(row[j]), j) for j in range(len(row)) if j not in used.get(frame, ())]
        iou_j, j = max(choices, default=(-1.0, -1))
        hit = iou_j >= threshold
        if hit:
            used.setdefault(frame, set()).add(j)
        hits.append(hit)
    return hits


def average_precision(frames: list[dict], iou_threshold: float = 0.5) -> dict:
    """COCO-style average precision at one IoU threshold.

    Each frame dict has `pred` (masks), `scores` (one per prediction, higher is better) and
    `gt` (oracle masks). Frames with no oracle object and no prediction contribute nothing.
    """
    ious, order, n_gt = [], [], 0
    for f, frame in enumerate(frames):
        pred, gt = frame["pred"], frame["gt"]
        scores = frame["scores"]
        if len(scores) != len(pred):
            raise ValueError(f"frame {f}: {len(scores)} scores for {len(pred)} predictions")
        ious.append(_iou_matrix(pred, gt))
        order.extend((float(s), f, i) for i, s in enumerate(scores))
        n_gt += len(gt)
    order.sort(reverse=True)
    hits = _greedy_hits([(f, i) for _, f, i in order], ious, iou_threshold)
    if n_gt == 0:
        return {"ap": None, "n_gt": 0, "n_pred": len(order), "iou_threshold": iou_threshold}
    tp = np.cumsum(hits)
    fp = np.cumsum([not h for h in hits])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1)
    # precision envelope, then the mean at 101 recall levels (COCO)
    envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    levels = np.linspace(0, 1, 101)
    ap = float(np.mean([envelope[recall >= t].max(initial=0.0) for t in levels])) if len(envelope) else 0.0
    return {"ap": ap, "n_gt": n_gt, "n_pred": len(order), "iou_threshold": iou_threshold,
            "precision": float(precision[-1]) if len(precision) else None,
            "recall": float(recall[-1]) if len(recall) else None}
