"""Task-conditioned grounding: one image, three different instructions, three different grounded outputs.

The three families, all generated deterministically from masks, RGB and depth:

``refer_color``   "Find the red object."                          -> the instance with that colour
``grasp_region``  "Where is the safest place to grasp the red object?" -> a pixel inside that object's
                  geometric safe-grasp region (`vlg.grasp.affordance`)
``access_first``  "Which object must be moved first to reach the red object?" -> the object that
                  lies on, or in front of, the target at their shared boundary

Rules, not opinions. Colour comes from pixel hue (`vlg.perception.color`), so an object is only
named when one hue dominates it and no other object shares or substantially contains that hue.
"Blocks" means: its mask touches the target's, and at the shared boundary it is nearer to the
camera than the target by a margin. OCID has no object names, so none are used.

These question families are generated and scored here. No model has been trained or evaluated on
them yet; see docs/task_grounding.md.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from vlg.data.scene import Scene
from vlg.geometry.camera import Intrinsics
from vlg.geometry.localize import GeometryConfig, valid_depth
from vlg.grasp.affordance import AffordanceConfig, safe_region, safety_map
from vlg.grounding.qa import ANSWER_KEY, FORMAT_HINT, QAItem, answer_to_text
from vlg.perception.color import COLOR_NAMES, name_color, pixel_color_names
from vlg.utils import stable_seed

REFER, GRASP, ACCESS = "refer_color", "grasp_region", "access_first"

_Q = {
    REFER: ["Find the {color} object.", "Select the {color} object.", "Which object is {color}?"],
    GRASP: ["Where is the safest place to grasp the {color} object?",
            "Point to the safest region to grasp the {color} object."],
    ACCESS: ["Which object must be moved first to reach the {color} object?",
             "To get to the {color} object, which object has to be moved out of the way first?"],
}


@dataclass
class TaskGroundingConfig:
    min_object_area: int = 400          # target and blocker must be at least this visible
    min_color_share: float = 0.55       # share of mask pixels that must carry the colour name
    other_color_share_max: float = 0.25 # no other object may be this "coloured" by the target's name
    block_ring_px: int = 3              # how far the target is dilated to find touching objects
    min_contact_px: int = 15            # shared-boundary pixels needed for a blocker
    min_perimeter_fraction: float = 0.15  # share of the target's surrounding ring the blocker must cover
    block_depth_margin_m: float = 0.012 # blocker must be this much nearer than the target at the boundary
    min_safe_region_px: int = 60
    families: tuple[str, ...] = (REFER, GRASP, ACCESS)
    questions_per_family: int = 1
    affordance: AffordanceConfig = field(default_factory=AffordanceConfig)


@dataclass
class ObjectView:
    cand: int
    instance_id: int
    mask: np.ndarray
    area: int
    color: str | None
    color_share: float


def describe_objects(rgb: np.ndarray, masks_by_cand: dict[int, np.ndarray], candidates: dict[int, int],
                     cfg: TaskGroundingConfig) -> dict[int, ObjectView]:
    views = {}
    for c, m in masks_by_cand.items():
        name, share = name_color(rgb, m, cfg.min_color_share)
        views[c] = ObjectView(c, candidates[c], m, int(m.sum()), name, share)
    return views


def unique_color(target: ObjectView, views: dict[int, ObjectView], rgb: np.ndarray, cfg: TaskGroundingConfig) -> bool:
    """The colour name identifies the target: nobody else carries it, and no unnamed object is partly that colour."""
    if target.color is None:
        return False
    idx = COLOR_NAMES.index(target.color)
    for c, o in views.items():
        if c == target.cand:
            continue
        if o.color == target.color:
            return False
        if o.color is None and o.area >= 20:
            names = pixel_color_names(rgb[o.mask])
            if float((names == idx).mean()) >= cfg.other_color_share_max:
                return False
    return True


def find_blockers(target: np.ndarray, others: dict[int, np.ndarray], depth_m: np.ndarray, cfg: TaskGroundingConfig,
                  geometry: GeometryConfig | None = None) -> dict[int, dict]:
    """Objects touching `target` that are nearer to the camera at the shared boundary.

    A blocker must cover at least `min_perimeter_fraction` of the ring around the target, so a tall
    neighbour that merely touches one point does not count. Returns {candidate: {"contact_px": n,
    "perimeter_fraction": f, "depth_gap_m": target boundary depth - blocker boundary depth}}.
    """
    geometry = geometry or GeometryConfig()
    valid = valid_depth(depth_m, geometry)
    k = 2 * cfg.block_ring_px + 1
    ring = cv2.dilate(target.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~target
    out = {}
    for c, m in others.items():
        zone_o = ring & m
        frac = float(zone_o.sum()) / max(int(ring.sum()), 1)
        if int(zone_o.sum()) < cfg.min_contact_px or frac < cfg.min_perimeter_fraction:
            continue
        near_o = cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~m
        zone_t = near_o & target
        zo, zt = depth_m[zone_o & valid], depth_m[zone_t & valid]
        if len(zo) < 5 or len(zt) < 5:
            continue
        gap = float(np.median(zt) - np.median(zo))
        if gap >= cfg.block_depth_margin_m:
            out[c] = {"contact_px": int(zone_o.sum()), "perimeter_fraction": frac, "depth_gap_m": gap}
    return out


def _prompt(task: str, question: str, support: str, image_kind: str) -> str:
    ctx = (f"This is a real photo of objects on a {support}. Each object is outlined and tagged with a number."
           if image_kind == "overlay" else f"This is a real photo of objects on a {support}.")
    return f"{ctx} {question} {FORMAT_HINT[ANSWER_KEY[task]]}"


class TaskGroundingGenerator:
    """Generates the three families for one frame. `skips` counts every reason a question was not emitted."""

    def __init__(self, cfg: TaskGroundingConfig, seed: int):
        self.cfg, self.seed = cfg, seed
        self.skips: Counter = Counter()

    def generate(self, scene: Scene, candidates: dict[int, int], masks_by_cand: dict[int, np.ndarray], rgb: np.ndarray,
                 depth_m: np.ndarray, support: str, intr: Intrinsics | None = None) -> list[tuple[QAItem, np.ndarray | None]]:
        """List of (question, gold safe-region mask or None). The region mask exists for ``grasp_region`` only."""
        cfg = self.cfg
        rng = np.random.default_rng(stable_seed(self.seed, scene.scene_id, "task_grounding"))
        views = describe_objects(rgb, masks_by_cand, candidates, cfg)
        if len(views) < 2:
            self.skips["frame:fewer_than_two_objects"] += 1
            return []
        pools: dict[str, list] = {f: [] for f in cfg.families}
        for c, o in sorted(views.items()):
            if o.area < cfg.min_object_area:
                self.skips["target:small"] += 1
                continue
            if not unique_color(o, views, rgb, cfg):
                self.skips["target:colour_not_unique"] += 1
                continue
            if REFER in pools:
                pools[REFER].append((o, None, {"color": o.color, "color_share": o.color_share}))
            if GRASP in pools:
                others = np.zeros_like(o.mask)
                for c2, o2 in views.items():
                    if c2 != c:
                        others |= o2.mask
                score, _ = safety_map(o.mask, depth_m, others, cfg.affordance)
                region = safe_region(score, o.mask, cfg.affordance)
                if region is None or region.area_px < cfg.min_safe_region_px:
                    self.skips["grasp_region:no_safe_region"] += 1
                else:
                    pools[GRASP].append((o, region, {"color": o.color, "peak_score": region.peak_score,
                                                     "region_area_px": region.area_px}))
            if ACCESS in pools:
                blockers = find_blockers(o.mask, {c2: o2.mask for c2, o2 in views.items() if c2 != c and o2.area >= cfg.min_object_area},
                                         depth_m, cfg)
                if len(blockers) == 1:
                    (bc, info), = blockers.items()
                    pools[ACCESS].append((o, bc, {"color": o.color, "blocker_candidate": bc, **info}))
                elif blockers:
                    self.skips["access_first:several_blockers"] += 1
                else:
                    self.skips["access_first:no_blocker"] += 1
        out: list[tuple[QAItem, np.ndarray | None]] = []
        for fam in cfg.families:
            pool = pools[fam]
            if not pool:
                continue
            order = rng.permutation(len(pool))[: cfg.questions_per_family]
            for i in order:
                o, extra, info = pool[int(i)]
                template = _Q[fam][int(rng.integers(len(_Q[fam])))]
                question = template.format(color=o.color)
                if fam == GRASP:
                    u, v = extra.best_point_uv
                    answer, kind, region = {"grasp_point": [int(u), int(v)]}, "rgb", extra.mask
                    target_instance = o.instance_id
                else:
                    answer_cand = o.cand if fam == REFER else int(extra)
                    answer, kind, region = {"selected_instance_id": answer_cand}, "overlay", None
                    target_instance = candidates[answer_cand]
                text = (f'{{"grasp_point": [{answer["grasp_point"][0]}, {answer["grasp_point"][1]}]}}'
                        if fam == GRASP else answer_to_text(answer))
                out.append((QAItem(
                    qa_id=f"{scene.scene_id}#{fam}:{o.color}", scene_id=scene.scene_id, task=fam, variant=o.color,
                    image_kind=kind, question=question, prompt=_prompt(fam, question, support, kind), answer=answer,
                    answer_text=text, candidates=dict(candidates), target_instance_id=target_instance,
                    provenance={"rule": fam, "variant": o.color, "referenced_instance": o.instance_id,
                                **info, "source": "dataset instance masks + RGB + depth map"}), region))
        return out


def score_grasp_point(pred_xy: tuple[float, float], region: np.ndarray) -> dict:
    """Correct when the pixel lies in the gold safe region. Also reports the distance to the region."""
    u, v = int(round(pred_xy[0])), int(round(pred_xy[1]))
    h, w = region.shape
    inside = 0 <= u < w and 0 <= v < h and bool(region[v, u])
    if inside:
        return {"correct": True, "distance_px": 0.0}
    ys, xs = np.nonzero(region)
    d = float(np.min(np.hypot(xs - pred_xy[0], ys - pred_xy[1]))) if len(xs) else math.inf
    return {"correct": False, "distance_px": d}
