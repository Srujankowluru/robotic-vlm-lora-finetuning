"""Instance-mask proposers that need no ground-truth labels.

The VLM pipeline so far used OCID's own instance masks (oracle). These proposers produce masks
from RGB-D alone, so the cost of dropping the oracle can be measured.

* `DepthPlaneProposer` is a classical baseline: fit the dominant support plane, keep what rises
  above it, split at depth discontinuities and take connected components. It is cheap and
  deterministic, and it cannot separate touching objects whose depths agree.
* `SamProposer` wraps a promptable segmentation model (SAM through `transformers`) and keeps the
  masks that sit on the support plane. It needs downloaded weights and is not exercised by the
  offline tests.
* `Sam2Proposer` is the same plane-filtered path with SAM 2.1 (`facebook/sam2.1-hiera-tiny` by default).
* `OracleProposer` returns the dataset's labels, for the matched oracle row of every table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
from scipy import ndimage

from vlg.geometry.camera import Intrinsics, backproject
from vlg.geometry.localize import GeometryConfig, valid_depth


class MaskProposer(Protocol):
    name: str

    def propose(self, rgb: np.ndarray, depth_m: np.ndarray, intr: Intrinsics) -> list[np.ndarray]: ...


@dataclass
class Plane:
    normal: np.ndarray       # unit, oriented to point toward the camera
    d: float                 # plane: normal . x + d = 0
    n_inliers: int

    def height(self, pts: np.ndarray) -> np.ndarray:
        """Signed distance in metres; positive = on the camera side of the plane."""
        return pts @ self.normal + self.d


def fit_plane_ransac(points: np.ndarray, iters: int = 200, tol_m: float = 0.015, seed: int = 0) -> Plane | None:
    """Dominant plane of an (N, 3) cloud, normal oriented toward the camera at the origin."""
    n = len(points)
    if n < 100:
        return None
    rng = np.random.default_rng(seed)
    best, best_count = None, 0
    for _ in range(iters):
        a, b, c = points[rng.choice(n, 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(nrm))
        if norm < 1e-9:
            continue
        nrm /= norm
        d = -float(nrm @ a)
        count = int((np.abs(points @ nrm + d) < tol_m).sum())
        if count > best_count:
            best, best_count = (nrm, d), count
    if best is None:
        return None
    nrm, d = best
    inl = np.abs(points @ nrm + d) < tol_m          # refine with least squares on the inliers
    pts = points[inl]
    centroid = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centroid, full_matrices=False)
    nrm = vt[2]
    d = -float(nrm @ centroid)
    if d < 0:                                       # the camera (origin) must be on the positive side
        nrm, d = -nrm, -d
    return Plane(normal=nrm, d=d, n_inliers=int(inl.sum()))


@dataclass
class DepthPlaneConfig:
    min_height_m: float = 0.008      # above the support plane by at least this much
    max_height_m: float = 0.40
    plane_tol_m: float = 0.015
    ransac_iters: int = 200
    max_points: int = 20000
    edge_range_m: float = 0.015      # 3x3 depth range that counts as a depth discontinuity
    open_px: int = 1
    min_area_px: int = 150
    max_area_fraction: float = 0.25  # larger components are walls or the surround, not objects
    seed: int = 0


class DepthPlaneProposer:
    name = "depth_plane"

    def __init__(self, cfg: DepthPlaneConfig | None = None, geometry: GeometryConfig | None = None):
        self.cfg = cfg or DepthPlaneConfig()
        self.geometry = geometry or GeometryConfig()
        self.last_plane: Plane | None = None

    def propose(self, rgb: np.ndarray, depth_m: np.ndarray, intr: Intrinsics) -> list[np.ndarray]:
        cfg = self.cfg
        h, w = depth_m.shape
        valid = valid_depth(depth_m, self.geometry)
        vs, us = np.nonzero(valid)
        if len(us) < 500:
            return []
        z = depth_m[vs, us].astype(np.float64)
        pts = backproject(us, vs, z, intr)
        sub = np.random.default_rng(cfg.seed).choice(len(pts), min(len(pts), cfg.max_points), replace=False)
        plane = fit_plane_ransac(pts[sub], cfg.ransac_iters, cfg.plane_tol_m, cfg.seed)
        self.last_plane = plane
        if plane is None:
            return []
        height = np.full((h, w), np.nan, np.float32)
        height[vs, us] = plane.height(pts)
        above = np.nan_to_num(height, nan=-1.0)
        cand = (above >= cfg.min_height_m) & (above <= cfg.max_height_m)
        filled = depth_m.copy()
        filled[~valid] = float(np.median(depth_m[valid]))
        edge = (ndimage.maximum_filter(filled, size=3) - ndimage.minimum_filter(filled, size=3)) > cfg.edge_range_m
        core = cand & ~edge
        if cfg.open_px:
            core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2 * cfg.open_px + 1,) * 2, np.uint8)).astype(bool)
        labels, n = ndimage.label(core)
        if n == 0:
            return []
        # give the discontinuity pixels back to the nearest core component, so masks keep their boundary
        _, idx = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        grown = labels[idx[0], idx[1]]
        grown = np.where(cand & (ndimage.distance_transform_edt(labels == 0) <= 3), grown, labels)
        out = []
        for k in range(1, n + 1):
            m = grown == k
            area = int(m.sum())
            if area < cfg.min_area_px or area > cfg.max_area_fraction * h * w:
                continue
            out.append(m)
        return out


class OracleProposer:
    """Ground-truth masks from a label image (set `label` before `propose`)."""

    name = "oracle"

    def __init__(self, support_labels: list[int]):
        self.support_labels = list(support_labels)
        self.label: np.ndarray | None = None

    def propose(self, rgb, depth_m, intr) -> list[np.ndarray]:
        if self.label is None:
            raise RuntimeError("OracleProposer.label must be set to the frame's label image")
        ids = [int(i) for i in np.unique(self.label) if int(i) not in self.support_labels]
        return [self.label == i for i in ids]


class SamProposer:
    """Automatic SAM masks, filtered to those standing on the support plane.

    Needs `transformers` plus downloaded weights (default `facebook/sam-vit-base`). Not run in the
    offline test suite; the plane filter is the same code path as `DepthPlaneProposer`.
    """

    name = "sam"

    def __init__(self, model: str = "facebook/sam-vit-base", device: int | str = 0, points_per_batch: int = 64,
                 min_height_m: float = 0.008, min_above_fraction: float = 0.6,
                 plane_cfg: DepthPlaneConfig | None = None,
                 pred_iou_thresh: float = 0.88, stability_score_thresh: float = 0.95,
                 crops_n_layers: int = 0, seed: int = 0):
        from transformers import pipeline

        self.model_id = model
        self.device = device
        self.pipe = pipeline("mask-generation", model=model, device=device, points_per_batch=points_per_batch)
        self.points_per_batch = points_per_batch
        self.pred_iou_thresh = pred_iou_thresh
        self.stability_score_thresh = stability_score_thresh
        self.crops_n_layers = crops_n_layers
        self.seed = seed
        self.plane_cfg = plane_cfg or DepthPlaneConfig()
        self.min_height_m, self.min_above_fraction = min_height_m, min_above_fraction
        self._plane_finder = DepthPlaneProposer(self.plane_cfg)

    def config_dict(self) -> dict:
        """Checkpoint + AMG + plane-filter knobs for reproducibility reports."""
        return {
            "proposer": self.name,
            "checkpoint": self.model_id,
            "device": self.device,
            "points_per_batch": self.points_per_batch,
            "pred_iou_thresh": self.pred_iou_thresh,
            "stability_score_thresh": self.stability_score_thresh,
            "crops_n_layers": self.crops_n_layers,
            "seed": self.seed,
            "min_height_m": self.min_height_m,
            "min_above_fraction": self.min_above_fraction,
            "plane": {
                "min_height_m": self.plane_cfg.min_height_m,
                "max_height_m": self.plane_cfg.max_height_m,
                "plane_tol_m": self.plane_cfg.plane_tol_m,
                "min_area_px": self.plane_cfg.min_area_px,
                "max_area_fraction": self.plane_cfg.max_area_fraction,
                "seed": self.plane_cfg.seed,
            },
        }

    def propose(self, rgb: np.ndarray, depth_m: np.ndarray, intr: Intrinsics) -> list[np.ndarray]:
        from PIL import Image

        self._plane_finder.propose(rgb, depth_m, intr)
        plane = self._plane_finder.last_plane
        if plane is None:
            return []
        valid = valid_depth(depth_m, self._plane_finder.geometry)
        vs, us = np.nonzero(valid)
        height = np.full(depth_m.shape, -1.0, np.float32)
        height[vs, us] = plane.height(backproject(us, vs, depth_m[vs, us].astype(np.float64), intr))
        raw = self.pipe(
            Image.fromarray(rgb),
            points_per_batch=self.points_per_batch,
            pred_iou_thresh=self.pred_iou_thresh,
            stability_score_thresh=self.stability_score_thresh,
            crops_n_layers=self.crops_n_layers,
        )["masks"]
        out, h, w = [], *depth_m.shape
        for m in raw:
            m = np.asarray(m, bool)
            on = m & valid
            area = int(m.sum())
            if area < self.plane_cfg.min_area_px or area > self.plane_cfg.max_area_fraction * h * w or not on.any():
                continue
            if float((height[on] >= self.min_height_m).mean()) < self.min_above_fraction:
                continue
            out.append(m)
        return out


class Sam2Proposer(SamProposer):
    """SAM 2.1 automatic masks + the same support-plane filter as `SamProposer` / depth-plane."""

    name = "sam2"

    def __init__(self, model: str = "facebook/sam2.1-hiera-tiny", **kwargs):
        super().__init__(model=model, **kwargs)


def make_proposer(name: str, **kwargs) -> MaskProposer:
    if name == "depth_plane":
        return DepthPlaneProposer(**kwargs)
    if name == "sam":
        return SamProposer(**kwargs)
    if name == "sam2":
        return Sam2Proposer(**kwargs)
    raise ValueError(f"unknown proposer {name!r}; choose depth_plane, sam, or sam2 (oracle needs a label image)")
