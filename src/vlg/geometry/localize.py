"""Mask + depth -> 2D and 3D (camera-frame) object location with explicit failure reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from vlg.geometry.camera import Intrinsics, backproject

MAD_TO_SIGMA = 1.4826


@dataclass
class GeometryConfig:
    min_valid_pixels: int = 30
    min_valid_fraction: float = 0.05
    depth_min_m: float = 0.2      # below the working range of the structured-light sensors used
    depth_max_m: float = 6.0
    mad_k: float = 3.0            # inlier band: |z - median| <= max(mad_k * sigma, abs_floor_m)
    abs_floor_m: float = 0.01


@dataclass
class Localization2D:
    bbox_xyxy: list[int]          # inclusive pixel bounds
    centroid_2d: list[float]      # mean (u, v) of mask pixels
    mask_area: int


@dataclass
class Localization3D:
    status: str                   # "success" | "no_intrinsics" | "insufficient_valid_depth" | "empty_mask"
    coordinate_frame: str = "camera"
    position_camera_m: list[float] | None = None
    depth_median_m: float | None = None
    depth_iqr_m: float | None = None
    n_mask_pixels: int = 0
    n_valid_depth: int = 0
    n_inliers: int = 0
    valid_fraction: float = 0.0
    message: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def localize_2d(mask: np.ndarray) -> Localization2D:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("empty mask")
    return Localization2D(bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                          centroid_2d=[float(xs.mean()), float(ys.mean())], mask_area=int(len(xs)))


def valid_depth(depth_m: np.ndarray, cfg: GeometryConfig) -> np.ndarray:
    return np.isfinite(depth_m) & (depth_m >= cfg.depth_min_m) & (depth_m <= cfg.depth_max_m)


def localize_3d(mask: np.ndarray, depth_m: np.ndarray, intr: Intrinsics | None,
                cfg: GeometryConfig | None = None) -> Localization3D:
    """Robust 3D position of a masked object surface.

    Back-projects every valid-depth mask pixel, rejects depth outliers with a median/MAD band
    (occluding edges, mixed pixels), and returns the component-wise median of the inliers. A
    single centroid pixel is never trusted on its own.
    """
    cfg = cfg or GeometryConfig()
    if mask.shape != depth_m.shape:
        raise ValueError(f"mask {mask.shape} and depth {depth_m.shape} differ")
    n_mask = int(mask.sum())
    if n_mask == 0:
        return Localization3D(status="empty_mask", message="mask has no pixels")
    if intr is None:
        return Localization3D(status="no_intrinsics", n_mask_pixels=n_mask,
                              message="camera intrinsics unavailable; 3D position not computed")
    if (intr.width, intr.height) != (depth_m.shape[1], depth_m.shape[0]):
        raise ValueError(f"intrinsics are for {intr.width}x{intr.height}, depth is "
                         f"{depth_m.shape[1]}x{depth_m.shape[0]}")
    sel = mask & valid_depth(depth_m, cfg)
    n_valid = int(sel.sum())
    frac = n_valid / n_mask
    if n_valid < cfg.min_valid_pixels or frac < cfg.min_valid_fraction:
        return Localization3D(status="insufficient_valid_depth", n_mask_pixels=n_mask, n_valid_depth=n_valid,
                              valid_fraction=frac,
                              message=f"{n_valid} valid depth pixels ({frac:.1%}); need >= "
                                      f"{cfg.min_valid_pixels} and >= {cfg.min_valid_fraction:.0%}")
    vs, us = np.nonzero(sel)
    z = depth_m[sel].astype(np.float64)
    med = float(np.median(z))
    sigma = MAD_TO_SIGMA * float(np.median(np.abs(z - med)))
    inl = np.abs(z - med) <= max(cfg.mad_k * sigma, cfg.abs_floor_m)
    pts = backproject(us[inl], vs[inl], z[inl], intr)
    q25, q75 = np.percentile(z[inl], [25, 75])
    return Localization3D(status="success", position_camera_m=[float(c) for c in np.median(pts, axis=0)],
                          depth_median_m=float(np.median(z[inl])), depth_iqr_m=float(q75 - q25),
                          n_mask_pixels=n_mask, n_valid_depth=n_valid, n_inliers=int(inl.sum()),
                          valid_fraction=frac)


def localize_centroid_pixel(mask: np.ndarray, depth_m: np.ndarray, intr: Intrinsics,
                            cfg: GeometryConfig | None = None) -> Localization3D:
    """Naive baseline: back-project the depth at the rounded 2D centroid pixel only."""
    cfg = cfg or GeometryConfig()
    loc = localize_2d(mask)
    u, v = (int(round(c)) for c in loc.centroid_2d)
    z = float(depth_m[v, u])
    if not valid_depth(np.array([z]), cfg)[0]:
        return Localization3D(status="insufficient_valid_depth", n_mask_pixels=loc.mask_area,
                              message=f"invalid depth {z:.3f} m at centroid pixel ({u}, {v})")
    p = backproject(np.array([u]), np.array([v]), np.array([z]), intr)[0]
    return Localization3D(status="success", position_camera_m=[float(c) for c in p], depth_median_m=z,
                          n_mask_pixels=loc.mask_area, n_valid_depth=1, n_inliers=1,
                          extra={"on_mask": bool(mask[v, u])})
