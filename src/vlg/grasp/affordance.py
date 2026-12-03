"""Geometric grasp-safety map for one object from its mask and the depth image.

This is a hand-built relevance map, not a learned affordance model. A pixel scores high when it
is well inside the mask (far from the silhouette), sits on locally flat depth (no occluding
edge or steep slope) and keeps its distance from other objects. The three terms are returned
separately so a failure can be traced to one of them.

It answers "where on this object is it safest to put a gripper?" in the image plane. It does
not predict a 6-DoF grasp, and nothing here is trained.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from vlg.geometry.localize import GeometryConfig, valid_depth


@dataclass
class AffordanceConfig:
    edge_px_full: float = 12.0       # distance from the silhouette (px) at which the edge term saturates
    flat_window_px: int = 5          # local depth range is taken over this window
    flat_sigma_m: float = 0.02       # local depth range (m) at which the flatness term falls to 1/e
    clearance_px_full: float = 15.0  # distance from other objects (px) at which the clearance term saturates
    w_edge: float = 1.0
    w_flat: float = 0.5
    w_clear: float = 0.5
    region_fraction: float = 0.7     # the safe region keeps pixels scoring >= this share of the maximum
    smooth_px: float = 2.0           # Gaussian smoothing of the score before picking the best point
    min_region_px: int = 25


def _fill_invalid(depth_m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not valid.any():
        return depth_m
    out = depth_m.astype(np.float32).copy()
    out[~valid] = float(np.median(depth_m[valid]))
    return out


def safety_components(mask: np.ndarray, depth_m: np.ndarray, others_mask: np.ndarray | None = None,
                      cfg: AffordanceConfig | None = None, geometry: GeometryConfig | None = None) -> dict[str, np.ndarray]:
    """Per-pixel terms in [0, 1], zero outside the mask: edge, flat, clearance, valid."""
    cfg = cfg or AffordanceConfig()
    geometry = geometry or GeometryConfig()
    if mask.shape != depth_m.shape:
        raise ValueError(f"mask {mask.shape} and depth {depth_m.shape} differ")
    m = mask.astype(bool)
    others = np.zeros_like(m) if others_mask is None else others_mask.astype(bool) & ~m
    valid = valid_depth(depth_m, geometry)
    edge = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    edge = np.clip(edge / cfg.edge_px_full, 0.0, 1.0)
    # Local depth range over the whole frame, so an occluding edge at the silhouette registers.
    # Invalid pixels are filled with the median so holes do not alias as edges.
    filled = _fill_invalid(depth_m, valid)
    k = int(cfg.flat_window_px)
    local_range = ndimage.maximum_filter(filled, size=k) - ndimage.minimum_filter(filled, size=k)
    flat = np.exp(-((local_range / cfg.flat_sigma_m) ** 2))
    if others.any():
        d_other = cv2.distanceTransform((~others).astype(np.uint8), cv2.DIST_L2, 5)
        clearance = np.clip(d_other / cfg.clearance_px_full, 0.0, 1.0)
    else:
        clearance = np.ones(m.shape, np.float32)
    zero = ~m
    out = {"edge": edge, "flat": flat, "clearance": clearance, "valid": valid.astype(np.float32)}
    return {k_: np.where(zero, 0.0, v).astype(np.float32) for k_, v in out.items()}


def safety_map(mask: np.ndarray, depth_m: np.ndarray, others_mask: np.ndarray | None = None,
               cfg: AffordanceConfig | None = None, geometry: GeometryConfig | None = None) -> tuple[np.ndarray, dict]:
    """Weighted geometric mean of the terms (zero wherever depth is invalid or any term is zero)."""
    cfg = cfg or AffordanceConfig()
    comp = safety_components(mask, depth_m, others_mask, cfg, geometry)
    eps = 1e-6
    wsum = cfg.w_edge + cfg.w_flat + cfg.w_clear
    score = np.exp((cfg.w_edge * np.log(comp["edge"] + eps) + cfg.w_flat * np.log(comp["flat"] + eps)
                    + cfg.w_clear * np.log(comp["clearance"] + eps)) / wsum)
    score = np.where(mask & (comp["valid"] > 0) & (comp["edge"] > 0), score, 0.0).astype(np.float32)
    return score, comp


@dataclass
class SafeRegion:
    mask: np.ndarray                 # bool, subset of the object mask
    best_point_uv: tuple[int, int]   # (u, v) of the smoothed maximum, always inside `mask`
    peak_score: float
    area_px: int


def safe_region(score: np.ndarray, mask: np.ndarray, cfg: AffordanceConfig | None = None) -> SafeRegion | None:
    """The connected region around the best point. None when the object has no usable surface."""
    cfg = cfg or AffordanceConfig()
    if not mask.any() or float(score.max()) <= 0:
        return None
    smooth = ndimage.gaussian_filter(score, cfg.smooth_px) * mask
    v, u = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    peak = float(score[mask].max())
    region = (score >= cfg.region_fraction * peak) & mask
    labels, _ = ndimage.label(region)
    lab = labels[v, u]
    if lab == 0:                          # smoothed maximum fell on a pixel just under the threshold
        ys, xs = np.nonzero(region)
        if len(xs) == 0:
            return None
        j = int(np.argmin((ys - v) ** 2 + (xs - u) ** 2))
        lab = labels[ys[j], xs[j]]
        v, u = int(ys[j]), int(xs[j])
    region = labels == lab
    if int(region.sum()) < cfg.min_region_px:
        return None
    # The score is flat inside the region wherever every term has saturated, so the argmax is arbitrary.
    # Take the point deepest inside the region instead, which is deterministic and central.
    depth_in = ndimage.gaussian_filter(cv2.distanceTransform(np.pad(region, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1], 1.0) * region
    v, u = np.unravel_index(int(np.argmax(depth_in)), depth_in.shape)
    return SafeRegion(mask=region, best_point_uv=(int(u), int(v)), peak_score=peak, area_px=int(region.sum()))


def draw_safety_map(rgb: np.ndarray, score: np.ndarray, region: SafeRegion | None, alpha: float = 0.55) -> np.ndarray:
    """Heat-map overlay (turbo) on the object, with the safe region outlined and the best point marked."""
    out = rgb.copy()
    on = score > 0
    if on.any():
        heat = cv2.applyColorMap((np.clip(score / max(float(score.max()), 1e-6), 0, 1) * 255).astype(np.uint8),
                                 cv2.COLORMAP_TURBO)[..., ::-1]
        out[on] = (alpha * heat[on] + (1 - alpha) * out[on]).astype(np.uint8)
    if region is not None:
        cnts, _ = cv2.findContours(region.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(out, region.best_point_uv, (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
    return out
