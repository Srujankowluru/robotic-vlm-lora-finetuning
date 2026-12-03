"""Numbered instance overlays (VLM input) and result visualisations.

Candidate numbers are a seeded random permutation of the instances, so a number carries no
information about position, size or placement order.
"""

from __future__ import annotations

import cv2
import numpy as np

from vlg.utils import stable_seed

# tab20-like palette, saturated enough to read against wood, carpet and printed table sheets
PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
           (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207), (174, 199, 232),
           (255, 187, 120), (152, 223, 138), (255, 152, 150), (197, 176, 213), (196, 156, 148),
           (247, 182, 210), (199, 199, 199), (219, 219, 141), (158, 218, 229)]


def assign_candidate_ids(instance_ids: list[int], key: str, seed: int) -> dict[int, int]:
    """Return {candidate_id (1..N): instance_id}, deterministic for a given (key, seed)."""
    ids = sorted(int(i) for i in instance_ids)
    perm = np.random.default_rng(stable_seed(seed, key, "candidate_ids")).permutation(len(ids))
    return {c + 1: ids[p] for c, p in enumerate(perm)}


def label_anchor(mask: np.ndarray) -> tuple[int, int]:
    """Pixel (u, v) deepest inside the mask (max distance transform), so the tag sits on the object."""
    dist = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    v, u = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(u), int(v)


def _tag(img: np.ndarray, text: str, u: int, v: int, color: tuple[int, int, int], scale: float = 0.5) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    r = max(tw, th) // 2 + 4
    h, w = img.shape[:2]
    u, v = int(np.clip(u, r, w - r - 1)), int(np.clip(v, r, h - r - 1))
    cv2.circle(img, (u, v), r, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (u, v), r, color, 2, cv2.LINE_AA)
    cv2.putText(img, text, (u - tw // 2, v + th // 2), font, scale, (0, 0, 0), 1, cv2.LINE_AA)


def draw_candidates(rgb: np.ndarray, masks: dict[int, np.ndarray], fill_alpha: float = 0.0,
                    outline_px: int = 2, tag_scale: float = 0.5,
                    outline_color: tuple[int, int, int] | None = None) -> np.ndarray:
    """Outline each candidate mask and print its number at the mask interior.

    Outlines use the candidate's palette colour unless `outline_color` is given, which keeps
    a colour-coded depth image free of colours that could be read as depth.
    """
    out = rgb.copy()
    if fill_alpha > 0:
        layer = out.copy()
        for cid, m in masks.items():
            layer[m] = PALETTE[(cid - 1) % len(PALETTE)]
        out = cv2.addWeighted(layer, fill_alpha, out, 1 - fill_alpha, 0)
    for cid, m in masks.items():
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, outline_color or PALETTE[(cid - 1) % len(PALETTE)], outline_px, cv2.LINE_AA)
    for cid, m in masks.items():
        u, v = label_anchor(m)
        _tag(out, str(cid), u, v, PALETTE[(cid - 1) % len(PALETTE)], tag_scale)
    return out


def draw_selection(rgb: np.ndarray, mask: np.ndarray | None, bbox: list[int] | None,
                   centroid: list[float] | None, lines: list[str], ok: bool) -> np.ndarray:
    """Highlight the selected mask with bbox and centroid, and print result lines underneath."""
    img = rgb.copy()
    color = (0, 200, 0) if ok else (220, 0, 0)
    if mask is not None:
        layer = img.copy()
        layer[mask] = color
        img = cv2.addWeighted(layer, 0.35, img, 0.65, 0)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, color, 2, cv2.LINE_AA)
    if bbox is not None:
        cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 255, 0), 2)
    if centroid is not None:
        cv2.drawMarker(img, (int(round(centroid[0])), int(round(centroid[1]))), (255, 0, 255),
                       cv2.MARKER_CROSS, 16, 2)
    pad = np.full((18 * len(lines) + 10, img.shape[1], 3), 255, np.uint8)
    for k, line in enumerate(lines):
        cv2.putText(pad, line, (6, 18 * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([img, pad], axis=0)
