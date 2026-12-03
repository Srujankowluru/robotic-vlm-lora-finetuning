"""End-to-end grounding: RGB-D + instance masks + instruction -> selected instance, 2D box, 3D camera-frame position.

Division of labour: the masks come from a proposal source (initially OCID ground truth, i.e.
oracle proposals), the VLM only chooses a candidate number, and the geometry module computes
every coordinate. A VLM answer that is not a valid candidate is reported as a failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
from PIL import Image

from vlg.geometry.camera import Intrinsics
from vlg.geometry.localize import GeometryConfig, localize_2d, localize_3d
from vlg.evaluation.uncertainty import decide, geometric_reliability
from vlg.grounding.parsing import parse_output
from vlg.visualization.overlay import assign_candidate_ids, draw_candidates, draw_selection

ROBOT_FRAME_NOTE = "not available: no camera-to-robot extrinsic calibration is provided"


class Selector(Protocol):
    def __call__(self, image: Image.Image, prompt: str) -> str: ...


def selection_prompt(instruction: str, support: str) -> str:
    return (f"This is a real photo of objects on a {support}. Each object is outlined and tagged with a number. "
            f"{instruction.strip()} "
            'Respond with JSON only: {"selected_instance_id": <number>}')


class VLMSelector:
    """Wrap a loaded (optionally LoRA-adapted) VLM as a Selector."""

    def __init__(self, model, processor, max_new_tokens: int = 24):
        self.model, self.processor, self.max_new_tokens = model, processor, max_new_tokens

    last_confidence: dict | None = None

    def __call__(self, image: Image.Image, prompt: str) -> str:
        from vlg.evaluation.uncertainty import answer_confidence
        from vlg.models.vlm import EvalCollator, generate_with_scores

        enc, _ = EvalCollator(self.processor)([{"pil_images": image if isinstance(image, list) else [image],
                                                "prompt": prompt}])
        self.model.eval()
        gen = generate_with_scores(self.model, self.processor, enc, self.max_new_tokens)[0]
        self.last_confidence = answer_confidence(gen["tokens"], gen["logprobs"])
        return gen["text"]


@dataclass
class PipelineOutput:
    result: dict
    overlay: np.ndarray
    visualization: np.ndarray


class GroundingPipeline:
    def __init__(self, selector: Selector | Callable[[Image.Image, str], str], geometry: GeometryConfig | None = None,
                 seed: int = 42, mask_source: str = "oracle_ground_truth", min_model_confidence: float = 0.8,
                 min_geometry_reliability: float = 0.3):
        self.selector = selector
        self.min_model_confidence = min_model_confidence
        self.min_geometry_reliability = min_geometry_reliability
        self.geometry = geometry or GeometryConfig()
        self.seed = seed
        self.mask_source = mask_source

    def run(self, rgb: np.ndarray, depth_m: np.ndarray | None, intrinsics: Intrinsics | None, instruction: str,
            instance_masks: dict[int, np.ndarray], scene_key: str, support: str = "table") -> PipelineOutput:
        if not instance_masks:
            raise ValueError("no candidate instances")
        cand = assign_candidate_ids(list(instance_masks), scene_key, self.seed)
        cmasks = {c: instance_masks[i] for c, i in cand.items()}
        overlay = draw_candidates(rgb, cmasks)
        prompt = selection_prompt(instruction, support)
        raw = self.selector(Image.fromarray(overlay), prompt)
        conf = getattr(self.selector, "last_confidence", None)
        parsed = parse_output(raw, "selected_instance_id", valid_ids=set(cand))
        result = {"instruction": instruction, "scene": scene_key, "mask_source": self.mask_source,
                  "n_candidates": len(cand), "raw_model_output": raw, "parse_status": parsed.status,
                  "selected_candidate": None, "selected_instance_id": None, "bbox_xyxy": None, "centroid_2d": None,
                  "mask_area_px": None, "depth_median_m": None, "position_camera_m": None,
                  "coordinate_frame": "camera (OpenCV optical: x right, y down, z forward), metres",
                  "position_robot_m": None, "robot_frame": ROBOT_FRAME_NOTE, "status": None, "message": "",
                  "model_confidence": conf, "geometry_reliability": None, "decision": None}
        if not parsed.ok:
            result.update(status="failure_invalid_model_output", message=parsed.message)
            vis = draw_selection(rgb, None, None, None, [f"Instruction: {instruction}",
                                                          f"FAILED: {parsed.status}: {raw[:70]}"], ok=False)
            return PipelineOutput(result, overlay, vis)
        c = int(parsed.value)
        mask = cmasks[c]
        loc2 = localize_2d(mask)
        result.update(selected_candidate=c, selected_instance_id=int(cand[c]), bbox_xyxy=loc2.bbox_xyxy,
                      centroid_2d=[round(x, 2) for x in loc2.centroid_2d], mask_area_px=loc2.mask_area)
        if depth_m is None:
            loc3 = None
            result.update(status="success_2d_only", message="no depth map supplied")
        else:
            loc3 = localize_3d(mask, depth_m, intrinsics, self.geometry)
            result["localization_3d"] = {k: v for k, v in loc3.to_dict().items() if k != "extra"}
            rel = geometric_reliability(result["localization_3d"])
            result["geometry_reliability"] = {"score": rel.score, "valid_term": rel.valid_term,
                                              "spread_term": rel.spread_term, "size_term": rel.size_term,
                                              "reasons": rel.reasons}
            result["decision"] = decide(conf["confidence"] if conf else None, rel, self.min_model_confidence,
                                        self.min_geometry_reliability)
            if loc3.status == "success":
                result.update(status="success", depth_median_m=round(loc3.depth_median_m, 4),
                              position_camera_m=[round(x, 4) for x in loc3.position_camera_m])
            else:
                result.update(status=f"success_2d_only:{loc3.status}", message=loc3.message)
        lines = [f"Instruction: {instruction}", f"VLM: {raw[:60]}  -> candidate {c} (instance {cand[c]})",
                 f"bbox {loc2.bbox_xyxy}  centroid ({loc2.centroid_2d[0]:.1f}, {loc2.centroid_2d[1]:.1f}) px"]
        if result["position_camera_m"]:
            x, y, z = result["position_camera_m"]
            lines.append(f"depth {result['depth_median_m']:.3f} m   camera XYZ ({x:+.3f}, {y:+.3f}, {z:.3f}) m")
        else:
            lines.append(f"3D: unavailable ({result['status']})")
        vis = draw_selection(rgb, mask, loc2.bbox_xyxy, loc2.centroid_2d, lines, ok=True)
        return PipelineOutput(result, overlay, vis)
