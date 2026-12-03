"""Confidence, calibration and abstention for grounding answers.

Two independent sources of doubt are kept apart:

* **Model confidence**: the probability the VLM assigned to the tokens of its answer value
  (the digits of a candidate number, the coordinates of a point, ...), from the generation scores.
* **Geometric reliability**: how trustworthy the 3D estimate of the chosen mask is (valid-depth
  fraction, depth spread, mask size), from `Localization3D`.

`decide` accepts an answer only when both clear a threshold, and says which one failed. The
calibration functions measure whether confidence predicts correctness; none of this is useful
until it has been measured on a model's predictions, and no such measurement exists yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- model confidence

def value_token_indices(tokens: list[str]) -> list[int]:
    """Indices of the generated tokens that spell the answer value in a one-key JSON object.

    Everything after the first token containing ':' and before the closing brace. Tokens that are
    only punctuation or whitespace are skipped. Returns [] when no value is found.
    """
    colon = next((i for i, t in enumerate(tokens) if ":" in t), None)
    if colon is None:
        return []
    out = []
    for i in range(colon + 1, len(tokens)):
        t = tokens[i]
        core = t.replace("}", "").replace('"', "").replace("]", "").replace("[", "").replace(",", "").strip()
        if core:
            out.append(i)
        if "}" in t:
            break
    return out


def answer_confidence(tokens: list[str], logprobs: list[float]) -> dict:
    """Joint probability of the answer-value tokens, plus the weakest single token."""
    if len(tokens) != len(logprobs):
        raise ValueError(f"{len(tokens)} tokens but {len(logprobs)} log-probabilities")
    idx = value_token_indices(tokens)
    if not idx:
        return {"confidence": None, "min_token_prob": None, "n_value_tokens": 0}
    lp = np.asarray([logprobs[i] for i in idx], np.float64)
    return {"confidence": float(math.exp(lp.sum())), "min_token_prob": float(math.exp(lp.min())),
            "n_value_tokens": len(idx)}


# --------------------------------------------------------------------------- calibration

def _arrays(conf, correct) -> tuple[np.ndarray, np.ndarray]:
    c, y = np.asarray(conf, np.float64), np.asarray(correct, np.float64)
    if c.shape != y.shape or c.ndim != 1:
        raise ValueError("confidence and correctness must be 1-D arrays of the same length")
    if len(c) == 0:
        raise ValueError("no predictions")
    return c, y


def auroc(scores, labels) -> float | None:
    """P(score of a positive > score of a negative), ties counted half. None if one class is empty."""
    s, y = _arrays(scores, labels)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = _average_ranks(s)
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), np.float64)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def expected_calibration_error(conf, correct, n_bins: int = 10) -> float:
    """Weighted mean |accuracy - confidence| over equal-width confidence bins."""
    c, y = _arrays(conf, correct)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.clip(np.digitize(c, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        sel = which == b
        if sel.any():
            ece += sel.mean() * abs(y[sel].mean() - c[sel].mean())
    return float(ece)


def brier_score(conf, correct) -> float:
    c, y = _arrays(conf, correct)
    return float(np.mean((c - y) ** 2))


def risk_coverage(conf, correct) -> tuple[np.ndarray, np.ndarray]:
    """Answer the most confident predictions first. Returns (coverage, error rate among answered)."""
    c, y = _arrays(conf, correct)
    order = np.argsort(-c, kind="mergesort")
    err = 1.0 - y[order]
    n = np.arange(1, len(c) + 1)
    return n / len(c), np.cumsum(err) / n


def area_under_risk_coverage(conf, correct) -> float:
    """Mean error over all coverage levels (lower is better; equals the base error for random confidence)."""
    _, risk = risk_coverage(conf, correct)
    return float(risk.mean())


def selective_accuracy(conf, correct, coverage: float) -> float:
    """Accuracy on the most confident `coverage` fraction of predictions."""
    c, y = _arrays(conf, correct)
    k = max(1, int(round(coverage * len(c))))
    order = np.argsort(-c, kind="mergesort")[:k]
    return float(y[order].mean())


def coverage_at_accuracy(conf, correct, target: float) -> float:
    """Largest coverage whose answered subset still reaches `target` accuracy (0 if none)."""
    cov, risk = risk_coverage(conf, correct)
    ok = np.nonzero(1.0 - risk >= target)[0]
    return float(cov[ok.max()]) if len(ok) else 0.0


def calibration_report(conf, correct, n_bins: int = 10) -> dict:
    c, y = _arrays(conf, correct)
    return {"n": int(len(c)), "accuracy": float(y.mean()), "mean_confidence": float(c.mean()),
            "ece": expected_calibration_error(c, y, n_bins), "brier": brier_score(c, y),
            "auroc_confidence_predicts_correct": auroc(c, y), "aurc": area_under_risk_coverage(c, y),
            "accuracy_at_coverage": {str(q): selective_accuracy(c, y, q) for q in (0.5, 0.75, 0.9)},
            "coverage_at_accuracy": {str(a): coverage_at_accuracy(c, y, a) for a in (0.9, 0.95)}}


# --------------------------------------------------------------------------- geometric reliability

@dataclass
class GeometryReliability:
    score: float                 # 0..1, product of the three terms below
    valid_term: float
    spread_term: float
    size_term: float
    reasons: list[str]


def geometric_reliability(loc: dict, min_area_px: int = 100, full_area_px: int = 600, max_iqr_m: float = 0.12,
                          min_valid_fraction: float = 0.5) -> GeometryReliability:
    """Reliability of a `Localization3D.to_dict()` result.

    valid term:  share of mask pixels with usable depth, scaled to 1 at 100%
    spread term: 1 for a flat mask, falling to 0 as the depth IQR reaches `max_iqr_m`
    size term:   0 below `min_area_px`, rising to 1 at `full_area_px` (small masks are noisy)
    A failed localisation scores 0.

    The defaults were chosen by grid search on the OCID *train* split (scripts/evaluate_geometry_reliability.py),
    maximising how well a low score flags position estimates more than 10 mm from the cloud reference.
    """
    reasons: list[str] = []
    if loc.get("status") != "success":
        return GeometryReliability(0.0, 0.0, 0.0, 0.0, [f"localisation:{loc.get('status', 'missing')}"])
    valid = float(loc.get("valid_fraction", 0.0))
    iqr = float(loc.get("depth_iqr_m") or 0.0)
    area = int(loc.get("n_mask_pixels", 0))
    v_term = min(valid, 1.0)
    s_term = max(0.0, 1.0 - iqr / max_iqr_m)
    a_term = float(np.clip((area - min_area_px) / max(full_area_px - min_area_px, 1), 0.0, 1.0))
    if valid < min_valid_fraction:
        reasons.append(f"valid_depth_fraction={valid:.2f}<{min_valid_fraction}")
    if iqr > 0.7 * max_iqr_m:
        reasons.append(f"depth_spread_iqr={iqr:.3f}m")
    if area < min_area_px:
        reasons.append(f"small_mask={area}px")
    return GeometryReliability(v_term * s_term * a_term, v_term, s_term, a_term, reasons)


def decide(model_confidence: float | None, geometry: GeometryReliability | None, min_model: float = 0.8,
           min_geometry: float = 0.3) -> dict:
    """Accept or abstain. `failed` lists thresholds that were not met; `notes` lists softer warnings.

    Missing evidence counts as failing.
    """
    failed, notes = [], []
    if model_confidence is None:
        failed.append("model_confidence_unavailable")
    elif model_confidence < min_model:
        failed.append(f"model_confidence={model_confidence:.2f}<{min_model}")
    if geometry is None:
        failed.append("geometry_unavailable")
    else:
        if geometry.score < min_geometry:
            failed.append(f"geometry_reliability={geometry.score:.2f}<{min_geometry}")
        notes.extend(geometry.reasons)
    return {"action": "abstain" if failed else "accept", "failed": failed, "notes": notes}
