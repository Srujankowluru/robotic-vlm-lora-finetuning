"""Colour names for object masks, from pixels only.

OCID label images carry instance ids, not names, so a colour is the one attribute that can be
read from the data without inventing labels. The namer is deliberately conservative: it
returns None unless one named hue dominates the object, and the question generator skips any
object whose colour is None or is shared with another object in the frame.
"""

from __future__ import annotations

import cv2
import numpy as np

COLOR_NAMES = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "white", "gray", "black")

# OpenCV hue is 0..179. Chromatic bins; (lo, hi) is half open, red wraps around.
_HUE_BINS = (("red", 0, 8), ("orange", 8, 20), ("yellow", 20, 34), ("green", 34, 85), ("blue", 85, 132),
             ("purple", 132, 158), ("pink", 158, 172), ("red", 172, 180))


def _erode(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    inner = cv2.erode(mask.astype(np.uint8), np.ones((2 * px + 1,) * 2, np.uint8)).astype(bool)
    return inner if inner.sum() >= 20 else mask


def pixel_color_names(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel colour index into COLOR_NAMES, for an (N, 3) uint8 RGB array."""
    hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    h, s, v = hsv[:, 0], hsv[:, 1] / 255.0, hsv[:, 2] / 255.0
    out = np.full(len(h), -1, np.int16)
    achromatic = s < 0.20
    out[achromatic & (v > 0.72)] = COLOR_NAMES.index("white")
    out[achromatic & (v < 0.22)] = COLOR_NAMES.index("black")
    out[achromatic & (v >= 0.22) & (v <= 0.72)] = COLOR_NAMES.index("gray")
    dark = ~achromatic & (v < 0.18)
    out[dark] = COLOR_NAMES.index("black")
    chromatic = ~achromatic & ~dark
    for name, lo, hi in _HUE_BINS:
        sel = chromatic & (h >= lo) & (h < hi)
        out[sel] = COLOR_NAMES.index(name)
    # orange or red hue that is dark and unsaturated reads as brown
    brown = chromatic & (h >= 4) & (h < 24) & (v < 0.55)
    out[brown] = COLOR_NAMES.index("brown")
    return out


def name_color(rgb: np.ndarray, mask: np.ndarray, min_share: float = 0.55, erode_px: int = 2) -> tuple[str | None, float]:
    """(colour name, share of mask pixels with that name). Name is None when no colour reaches `min_share`.

    The mask is eroded first so boundary pixels, which mix object and background, do not vote.
    """
    m = _erode(mask, erode_px)
    pix = rgb[m]
    if len(pix) < 20:
        return None, 0.0
    idx = pixel_color_names(pix)
    idx = idx[idx >= 0]
    if len(idx) == 0:
        return None, 0.0
    counts = np.bincount(idx, minlength=len(COLOR_NAMES))
    best = int(np.argmax(counts))
    share = float(counts[best] / len(idx))
    return (COLOR_NAMES[best] if share >= min_share else None), share
