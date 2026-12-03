"""Pinhole camera model in the OpenCV optical frame (X right, Y down, Z forward, metres).

Pixel coordinates (u, v) are column and row indices of the pixel centre; (0, 0) is the
top-left pixel.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    source: str = "unspecified"

    def __post_init__(self) -> None:
        if not (self.fx > 0 and self.fy > 0):
            raise ValueError(f"focal lengths must be positive, got fx={self.fx}, fy={self.fy}")
        if not (0 <= self.cx < self.width and 0 <= self.cy < self.height):
            raise ValueError(f"principal point ({self.cx}, {self.cy}) outside {self.width}x{self.height}")

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        return cls(**{k: d[k] for k in ("fx", "fy", "cx", "cy", "width", "height")},
                   source=d.get("source", "unspecified"))

    @classmethod
    def from_K(cls, K, width: int, height: int, source: str) -> "Intrinsics":
        K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        return cls(float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), width, height, source)


def backproject(u: np.ndarray, v: np.ndarray, z: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """X = (u - cx) Z / fx, Y = (v - cy) Z / fy. Returns (N, 3) in metres."""
    u, v, z = (np.asarray(a, dtype=np.float64) for a in (u, v, z))
    return np.stack([(u - intr.cx) * z / intr.fx, (v - intr.cy) * z / intr.fy, z], axis=-1)


def project(points: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """(N, 3) camera-frame points -> (N, 2) pixel coordinates. Points must have Z > 0."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if np.any(p[:, 2] <= 0):
        raise ValueError("cannot project points with Z <= 0")
    return np.stack([intr.fx * p[:, 0] / p[:, 2] + intr.cx, intr.fy * p[:, 1] / p[:, 2] + intr.cy], axis=-1)


@dataclass
class IntrinsicsFit:
    intrinsics: Intrinsics
    n_points: int
    rms_px_u: float
    rms_px_v: float
    max_px: float


def fit_intrinsics_from_organized_cloud(xyz: np.ndarray, source: str, max_points: int = 200_000,
                                        seed: int = 0) -> IntrinsicsFit:
    """Least-squares pinhole fit u = fx X/Z + cx, v = fy Y/Z + cy from an organised (H, W, 3) cloud.

    This only recovers the projection that generated the cloud. A sub-pixel residual means the
    cloud is consistent with a pinhole model; it says nothing about lens distortion that was
    already removed or never modelled.
    """
    h, w, _ = xyz.shape
    vv, uu = np.mgrid[0:h, 0:w]
    valid = np.isfinite(xyz).all(-1) & (xyz[..., 2] > 0)
    u, v, p = uu[valid].astype(np.float64), vv[valid].astype(np.float64), xyz[valid].astype(np.float64)
    if len(u) < 100:
        raise ValueError(f"only {len(u)} valid points; cannot fit intrinsics")
    if len(u) > max_points:
        idx = np.random.default_rng(seed).choice(len(u), max_points, replace=False)
        u, v, p = u[idx], v[idx], p[idx]
    a, b = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    (fx, cx), *_ = np.linalg.lstsq(np.stack([a, np.ones_like(a)], 1), u, rcond=None)
    (fy, cy), *_ = np.linalg.lstsq(np.stack([b, np.ones_like(b)], 1), v, rcond=None)
    ru, rv = u - (fx * a + cx), v - (fy * b + cy)
    intr = Intrinsics(float(fx), float(fy), float(cx), float(cy), w, h, source)
    return IntrinsicsFit(intr, len(u), float(np.sqrt(np.mean(ru**2))), float(np.sqrt(np.mean(rv**2))),
                         float(max(np.abs(ru).max(), np.abs(rv).max())))
