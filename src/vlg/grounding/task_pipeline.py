"""One image, three instructions, three different grounded outputs.

    refer_color   -> the mask, box and 3D position of the named object
    grasp_region  -> a pixel inside the safest region of the named object, that region, and ranked planar grasps
    access_first  -> the mask, box and 3D position of the object that has to move first

The selector is any callable (image, prompt) -> JSON text. `VLMSelector` wraps the fine-tuned
model. `RuleSelector` applies the generation rules directly; it is the reference the questions
were built from, so it is shown to illustrate the pipeline and to bound what a model could score,
never as a model result. The VLM and the grasp ranker stay separate components: the model picks
an object or a point, and `vlg.grasp` computes the grasp candidates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from PIL import Image

from vlg.evaluation.uncertainty import decide, geometric_reliability
from vlg.geometry.camera import Intrinsics
from vlg.geometry.localize import GeometryConfig, localize_2d, localize_3d
from vlg.grasp.affordance import AffordanceConfig, draw_safety_map, safe_region, safety_map
from vlg.grasp.planar import draw_grasps, rank_planar_grasps
from vlg.grounding.parsing import parse_output
from vlg.grounding.qa import ANSWER_KEY
from vlg.grounding.tasks import (ACCESS, GRASP, REFER, TaskGroundingConfig, _Q, _prompt, describe_objects,
                                 find_blockers, unique_color)
from vlg.visualization.overlay import assign_candidate_ids, draw_candidates, draw_selection


def instruction_for(family: str, color: str) -> str:
    return _Q[family][0].format(color=color)


class RuleSelector:
    """Reference answer from the generation rules. Call `bind` with the frame before use."""

    def __init__(self, family: str, color: str, cfg: TaskGroundingConfig | None = None):
        self.family, self.color, self.cfg = family, color, cfg or TaskGroundingConfig()
        self.last_confidence = {"confidence": 1.0, "min_token_prob": 1.0, "n_value_tokens": 0}

    def bind(self, rgb: np.ndarray, depth_m: np.ndarray, masks_by_cand: dict[int, np.ndarray]) -> "RuleSelector":
        self._rgb, self._depth, self._masks = rgb, depth_m, masks_by_cand
        return self

    def __call__(self, image: Image.Image, prompt: str) -> str:
        views = describe_objects(self._rgb, self._masks, {c: c for c in self._masks}, self.cfg)
        match = [v for v in views.values() if v.color == self.color and unique_color(v, views, self._rgb, self.cfg)]
        if len(match) != 1:
            return "{}"
        t = match[0]
        if self.family == REFER:
            return json.dumps({"selected_instance_id": t.cand})
        if self.family == ACCESS:
            blockers = find_blockers(t.mask, {c: m for c, m in self._masks.items() if c != t.cand}, self._depth, self.cfg)
            return json.dumps({"selected_instance_id": next(iter(blockers))}) if len(blockers) == 1 else "{}"
        others = np.zeros_like(t.mask)
        for c, m in self._masks.items():
            if c != t.cand:
                others |= m
        region = safe_region(safety_map(t.mask, self._depth, others, self.cfg.affordance)[0], t.mask, self.cfg.affordance)
        return json.dumps({"grasp_point": list(region.best_point_uv)}) if region else "{}"


@dataclass
class TaskOutput:
    result: dict
    overlay: np.ndarray
    visualization: np.ndarray


class TaskGroundingPipeline:
    def __init__(self, selector, geometry: GeometryConfig | None = None, seed: int = 42,
                 mask_source: str = "oracle_ground_truth", cfg: TaskGroundingConfig | None = None,
                 min_model_confidence: float = 0.8, min_geometry_reliability: float = 0.3):
        self.selector, self.geometry, self.seed, self.mask_source = selector, geometry or GeometryConfig(), seed, mask_source
        self.cfg = cfg or TaskGroundingConfig()
        self.min_model_confidence, self.min_geometry_reliability = min_model_confidence, min_geometry_reliability

    def run(self, family: str, color: str, rgb: np.ndarray, depth_m: np.ndarray, intr: Intrinsics | None,
            instance_masks: dict[int, np.ndarray], scene_key: str, support: str = "table") -> TaskOutput:
        if family not in (REFER, GRASP, ACCESS):
            raise ValueError(f"unknown family {family!r}")
        cand = assign_candidate_ids(list(instance_masks), scene_key, self.seed)
        cmasks = {c: instance_masks[i] for c, i in cand.items()}
        overlay = draw_candidates(rgb, cmasks)
        instruction = instruction_for(family, color)
        kind = "rgb" if family == GRASP else "overlay"
        prompt = _prompt(family, instruction, support, kind)
        if hasattr(self.selector, "bind"):
            self.selector.bind(rgb, depth_m, cmasks)
        raw = self.selector(Image.fromarray(rgb if kind == "rgb" else overlay), prompt)
        conf = getattr(self.selector, "last_confidence", None)
        key = ANSWER_KEY[family]
        h, w = rgb.shape[:2]
        parsed = parse_output(raw, key, valid_ids=set(cand), image_size=(w, h))
        result = {"family": family, "instruction": instruction, "scene": scene_key, "mask_source": self.mask_source,
                  "raw_model_output": raw, "parse_status": parsed.status, "model_confidence": conf, "status": None,
                  "message": "", "coordinate_frame": "camera (OpenCV optical: x right, y down, z forward), metres",
                  "position_robot_m": None}
        if not parsed.ok:
            result.update(status="failure_invalid_model_output", message=parsed.message)
            vis = draw_selection(rgb, None, None, None, [f"{instruction}", f"FAILED: {parsed.status}: {raw[:60]}"], ok=False)
            return TaskOutput(result, overlay, vis)
        if family == GRASP:
            return self._grasp(result, parsed.value, rgb, depth_m, intr, cmasks, cand, color, overlay)
        c = int(parsed.value)
        mask = cmasks[c]
        loc2 = localize_2d(mask)
        loc3 = localize_3d(mask, depth_m, intr, self.geometry)
        rel = geometric_reliability(loc3.to_dict())
        result.update(selected_candidate=c, selected_instance_id=int(cand[c]), bbox_xyxy=loc2.bbox_xyxy,
                      centroid_2d=[round(x, 2) for x in loc2.centroid_2d], localization_3d={k: v for k, v in loc3.to_dict().items() if k != "extra"},
                      geometry_reliability=rel.score,
                      decision=decide(conf["confidence"] if conf else None, rel, self.min_model_confidence, self.min_geometry_reliability),
                      status="success" if loc3.status == "success" else f"success_2d_only:{loc3.status}")
        if loc3.status == "success":
            result["position_camera_m"] = [round(x, 4) for x in loc3.position_camera_m]
        lines = [instruction, f"-> candidate {c}   decision: {result['decision']['action']}"]
        if loc3.status == "success":
            x, y, z = loc3.position_camera_m
            lines.append(f"camera XYZ ({x:+.3f}, {y:+.3f}, {z:.3f}) m   geometry reliability {rel.score:.2f}")
        return TaskOutput(result, overlay, draw_selection(rgb, mask, loc2.bbox_xyxy, loc2.centroid_2d, lines, ok=True))

    def _grasp(self, result, point, rgb, depth_m, intr, cmasks, cand, color, overlay) -> TaskOutput:
        u, v = int(round(point[0])), int(round(point[1]))
        hit = next((c for c, m in cmasks.items() if m[v, u]), None)
        views = describe_objects(rgb, cmasks, cand, self.cfg)
        named = [c for c, o in views.items() if o.color == color and unique_color(o, views, rgb, self.cfg)]
        result.update(point_uv=[u, v], object_under_point=cand.get(hit) if hit else None,
                      point_on_named_object=bool(hit is not None and hit in named))
        if hit is None:
            result.update(status="failure_point_not_on_any_object", message="the predicted point is on the background")
            return TaskOutput(result, overlay, draw_selection(rgb, None, None, [u, v], [result["instruction"], "FAILED: point on background"], ok=False))
        mask = cmasks[hit]
        others = np.zeros_like(mask)
        for c, m in cmasks.items():
            if c != hit:
                others |= m
        score, _ = safety_map(mask, depth_m, others, self.cfg.affordance)
        region = safe_region(score, mask, self.cfg.affordance)
        ranked, rejected, _ = rank_planar_grasps(mask, depth_m, intr, others, top_k=3)
        result.update(point_inside_safe_region=bool(region is not None and region.mask[v, u]),
                      safe_region_area_px=region.area_px if region else 0,
                      planar_grasps=[g.to_dict() for g in ranked], n_rejected_grasps=len(rejected),
                      grasp_note="heuristic image-plane candidates ranked by geometry; not a 6-DoF or learned grasp",
                      status="success" if ranked else "no_feasible_planar_grasp")
        img = draw_safety_map(rgb, score, region)
        img = draw_grasps(img, ranked)
        lines = [result["instruction"], f"point ({u}, {v}) on object {cand[hit]}; inside safe region: {result['point_inside_safe_region']}",
                 f"{len(ranked)} feasible planar grasps, best score {ranked[0].score:.2f}" if ranked else "no feasible planar grasp"]
        return TaskOutput(result, overlay, draw_selection(img, None, None, [u, v], lines, ok=True))
