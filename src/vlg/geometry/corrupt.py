"""Seeded synthetic depth corruptions applied inside one object mask (robustness tests only)."""

from __future__ import annotations

import numpy as np

CORRUPTIONS = {"clean": None, "invalid_30pct": ("invalid", 0.3), "invalid_70pct": ("invalid", 0.7),
               "foreground_outliers_15pct": ("outlier", 0.15)}


def corrupt_depth(depth: np.ndarray, mask: np.ndarray, kind: str, frac: float, seed: int) -> np.ndarray:
    """Drop `frac` of the valid mask pixels to 0 ("invalid"), or move them 0.2-0.5 m nearer ("outlier")."""
    d = depth.copy()
    rng = np.random.default_rng(seed)
    vs, us = np.nonzero(mask & (depth > 0))
    k = int(round(frac * len(vs)))
    if k == 0:
        return d
    idx = rng.choice(len(vs), k, replace=False)
    if kind == "invalid":
        d[vs[idx], us[idx]] = 0.0
    elif kind == "outlier":    # a nearer surface (occluder / mixed pixels) in front of the object
        d[vs[idx], us[idx]] = np.maximum(depth[vs[idx], us[idx]] - rng.uniform(0.2, 0.5, k), 0.25)
    else:
        raise ValueError(f"unknown corruption {kind!r}")
    return d
