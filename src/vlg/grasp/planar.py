"""Planar grasp candidates and a transparent ranking, from one object's mask and the depth image.

A candidate is a closing line through a point on the object: a centre (u, v), an in-plane angle,
and the jaw width the object has along that line. Candidates are scored by four named terms
(antipodal contact normals, how deep inside the object the centre is, local flatness, and
spare jaw opening) and are rejected when the jaw does not fit or a finger footprint would land
on another object.

Scope, stated plainly:
  * This is a heuristic ranker over image-plane grasps seen from one camera. It is not a 6-DoF
    grasp predictor and it is not a trained model.
  * The approach direction is the camera's optical axis. Converting it to a robot-frame grasp
    needs a camera-to-robot calibration that the data here does not provide.
  * Nothing here measures physical grasp success. A learned ranker (e.g. on GraspNet) would
    replace `score_candidate`, not the candidate generator.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from vlg.geometry.camera import Intrinsics, backproject
from vlg.geometry.localize import GeometryConfig, valid_depth
from vlg.grasp.affordance import AffordanceConfig, SafeRegion, safety_map, safe_region


@dataclass
class GripperConfig:
    max_opening_m: float = 0.085     # parallel jaw, fully open
    min_width_m: float = 0.008       # narrower than this is not a stable pinch
    finger_thickness_m: float = 0.012
    finger_width_m: float = 0.020
    margin_m: float = 0.004          # extra clearance around each finger footprint


@dataclass
class PlanarGraspConfig:
    n_angles: int = 12               # closing-line directions over 180 degrees
    max_centers: int = 40            # grid of centres inside the safe region
    min_edge_term: float = 0.15      # candidate centres must be this far in from the silhouette
    w_antipodal: float = 0.35
    w_center: float = 0.15           # distance of the contact line from the silhouette
    w_flat: float = 0.15
    w_opening: float = 0.10
    w_com: float = 0.25              # closeness to the mask centroid (less torque on the object)
    normal_sigma_px: float = 2.0


@dataclass
class PlanarGrasp:
    u: float
    v: float
    angle_deg: float                 # direction of the closing line in the image (0 = +u, 90 = +v)
    width_px: float
    width_m: float | None
    score: float
    terms: dict
    collision_free: bool
    reject_reason: str | None = None
    position_camera_m: list[float] | None = None
    approach_camera: tuple[float, float, float] = (0.0, 0.0, 1.0)   # optical axis; not a robot-frame approach
    contacts_uv: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _outward_normals(mask: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    soft = ndimage.gaussian_filter(mask.astype(np.float32), sigma)
    gy, gx = np.gradient(soft)
    return -gx, -gy          # gradient of the mask points inward; negate for outward


def _walk(mask: np.ndarray, c: tuple[float, float], d: tuple[float, float], max_len: float) -> float:
    """Distance from c along d until the mask ends (first exit). 0 if c is outside."""
    h, w = mask.shape
    t = 0.0
    while t < max_len:
        u, v = int(round(c[0] + d[0] * t)), int(round(c[1] + d[1] * t))
        if not (0 <= u < w and 0 <= v < h) or not mask[v, u]:
            return t
        t += 0.5
    return max_len


def _footprint(contact: np.ndarray, outward: np.ndarray, thickness_px: float, width_px: float, margin_px: float,
               shape: tuple[int, int]) -> np.ndarray:
    """Rectangle that starts at the contact point and extends outward by finger thickness + margin."""
    perp = np.array([-outward[1], outward[0]])
    near = contact + outward * 1.0
    far = contact + outward * (thickness_px + margin_px)
    half = perp * (width_px / 2 + margin_px)
    poly = np.stack([near - half, near + half, far + half, far - half]).round().astype(np.int32)
    img = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(img, poly, 1)
    return img.astype(bool)


def _local_depth(depth_m: np.ndarray, p: np.ndarray, valid: np.ndarray, r: int = 2) -> float | None:
    h, w = depth_m.shape
    u, v = int(round(p[0])), int(round(p[1]))
    sl = (slice(max(v - r, 0), min(v + r + 1, h)), slice(max(u - r, 0), min(u + r + 1, w)))
    z = depth_m[sl][valid[sl]]
    return float(np.median(z)) if len(z) else None


def rank_planar_grasps(mask: np.ndarray, depth_m: np.ndarray, intr: Intrinsics | None,
                       others_mask: np.ndarray | None = None, gripper: GripperConfig | None = None,
                       cfg: PlanarGraspConfig | None = None, afford: AffordanceConfig | None = None,
                       geometry: GeometryConfig | None = None, top_k: int | None = 10) -> tuple[list[PlanarGrasp], list[PlanarGrasp], SafeRegion | None]:
    """Return (ranked feasible candidates, rejected candidates, safe region used to place centres)."""
    gripper, cfg = gripper or GripperConfig(), cfg or PlanarGraspConfig()
    afford, geometry = afford or AffordanceConfig(), geometry or GeometryConfig()
    m = mask.astype(bool)
    others = np.zeros_like(m) if others_mask is None else others_mask.astype(bool) & ~m
    score_map, comp = safety_map(m, depth_m, others, afford, geometry)
    region = safe_region(score_map, m, afford)
    if region is None:
        return [], [], None
    valid = valid_depth(depth_m, geometry)
    nx, ny = _outward_normals(m, cfg.normal_sigma_px)
    ys, xs = np.nonzero(region.mask & (comp["edge"] >= cfg.min_edge_term))
    if len(xs) == 0:
        return [], [], region
    step = max(1, int(math.ceil(math.sqrt(len(xs) / cfg.max_centers))))
    pick = [(int(x), int(y)) for x, y in zip(xs, ys) if x % step == 0 and y % step == 0] or [(int(xs[0]), int(ys[0]))]
    pick = pick[: cfg.max_centers]
    z_obj = float(np.median(depth_m[m & valid])) if (m & valid).any() else None
    my, mx = np.nonzero(m)
    centroid = np.array([mx.mean(), my.mean()])
    half_extent = 0.5 * max(mx.max() - mx.min(), my.max() - my.min()) + 1.0
    ranked, rejected = [], []
    for (cu, cv_) in pick:
        c = np.array([cu, cv_], np.float64)
        for k in range(cfg.n_angles):
            ang = 180.0 * k / cfg.n_angles
            d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
            max_len = float(intr.fx * gripper.max_opening_m / z_obj) if (intr and z_obj) else float(max(m.shape))
            t1, t2 = _walk(m, c, -d, max_len), _walk(m, c, d, max_len)
            p1, p2 = c - d * t1, c + d * t2
            width_px = t1 + t2
            terms = {}
            zc = _local_depth(depth_m, c, valid)
            z1, z2 = _local_depth(depth_m, p1, valid), _local_depth(depth_m, p2, valid)
            if intr is not None and z1 and z2:
                a = backproject(np.array([p1[0]]), np.array([p1[1]]), np.array([z1]), intr)[0]
                b = backproject(np.array([p2[0]]), np.array([p2[1]]), np.array([z2]), intr)[0]
                width_m = float(np.linalg.norm(a - b))
            elif intr is not None and z_obj:
                width_m = float(width_px * z_obj / intr.fx)
            else:
                width_m = None
            base = dict(u=cu, v=cv_, angle_deg=ang, width_px=float(width_px), width_m=width_m, contacts_uv=[list(p1), list(p2)])
            if width_m is None:
                rejected.append(PlanarGrasp(**base, score=0.0, terms=terms, collision_free=False, reject_reason="no_depth_for_width"))
                continue
            if width_m > gripper.max_opening_m:
                rejected.append(PlanarGrasp(**base, score=0.0, terms=terms, collision_free=False, reject_reason="wider_than_gripper"))
                continue
            if width_m < gripper.min_width_m:
                rejected.append(PlanarGrasp(**base, score=0.0, terms=terms, collision_free=False, reject_reason="too_narrow"))
                continue
            px_per_m = (intr.fx / (zc or z_obj)) if intr else 1.0
            th, fw, mg = (gripper.finger_thickness_m * px_per_m, gripper.finger_width_m * px_per_m, gripper.margin_m * px_per_m)
            collide = False
            for contact, outward in ((p1, -d), (p2, d)):
                fp = _footprint(contact, outward, th, fw, mg, m.shape)
                if (fp & others).any():
                    collide = True
                    break
            if collide:
                rejected.append(PlanarGrasp(**base, score=0.0, terms=terms, collision_free=False, reject_reason="finger_footprint_hits_other_object"))
                continue
            def n_at(p):
                u, v = int(np.clip(round(p[0]), 0, m.shape[1] - 1)), int(np.clip(round(p[1]), 0, m.shape[0] - 1))
                n = np.array([nx[v, u], ny[v, u]])
                nn = float(np.linalg.norm(n))
                return n / nn if nn > 1e-9 else n
            antipodal = 0.5 * (max(0.0, float(np.dot(n_at(p1), -d))) + max(0.0, float(np.dot(n_at(p2), d))))
            terms = {"antipodal": antipodal, "center": float(comp["edge"][cv_, cu]), "flat": float(comp["flat"][cv_, cu]),
                     "opening": float(1.0 - width_m / gripper.max_opening_m),
                     "com": float(max(0.0, 1.0 - np.linalg.norm(c - centroid) / max(half_extent, 1.0)))}
            score = (cfg.w_antipodal * terms["antipodal"] + cfg.w_center * terms["center"]
                     + cfg.w_flat * terms["flat"] + cfg.w_opening * terms["opening"] + cfg.w_com * terms["com"])
            pos = None
            if intr is not None and zc:
                pos = [float(x) for x in backproject(np.array([cu]), np.array([cv_]), np.array([zc]), intr)[0]]
            ranked.append(PlanarGrasp(**base, score=float(score), terms=terms, collision_free=True, position_camera_m=pos))
    ranked.sort(key=lambda g: g.score, reverse=True)
    return (ranked[:top_k] if top_k else ranked), rejected, region


def draw_grasps(rgb: np.ndarray, grasps: list[PlanarGrasp], max_draw: int = 5) -> np.ndarray:
    """Closing lines of the best candidates; the top one is green, the rest fade to yellow."""
    out = rgb.copy()
    for rank, g in enumerate(grasps[:max_draw]):
        t = rank / max(max_draw - 1, 1)
        color = (int(255 * t), 255, 0) if rank else (0, 230, 0)
        (u1, v1), (u2, v2) = g.contacts_uv
        cv2.line(out, (int(round(u1)), int(round(v1))), (int(round(u2)), int(round(v2))), color, 2 if rank else 3, cv2.LINE_AA)
        cv2.circle(out, (int(round(g.u)), int(round(g.v))), 3, (255, 0, 255), -1, cv2.LINE_AA)
    return out
