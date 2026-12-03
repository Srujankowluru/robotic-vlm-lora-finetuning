import json

import numpy as np
import pytest

from conftest import synthetic_depth, synthetic_label
from vlg.data.scene import instance_masks
from vlg.evaluation.metrics import cluster_bootstrap_ci, score_prediction, summarize
from vlg.grounding.pipeline import GroundingPipeline
from vlg.visualization.overlay import assign_candidate_ids


def _inputs():
    rgb = np.full((48, 64, 3), 90, np.uint8)
    return rgb, synthetic_depth(), instance_masks(synthetic_label(), [0, 1])


def test_end_to_end_success(intr):
    rgb, depth, masks = _inputs()
    cand = assign_candidate_ids(list(masks), "frameA", 42)
    target = next(c for c, i in cand.items() if i == 3)
    seen = {}

    def selector(img, prompt):
        seen["prompt"], seen["size"] = prompt, img.size
        return json.dumps({"selected_instance_id": target})

    out = GroundingPipeline(selector).run(rgb, depth, intr, "Select the leftmost object.", masks, "frameA", "floor")
    r = out.result
    assert r["status"] == "success" and r["selected_instance_id"] == 3
    assert r["bbox_xyxy"] == [4, 10, 13, 19]
    assert r["depth_median_m"] == pytest.approx(0.8)
    x, y, z = r["position_camera_m"]
    assert z == pytest.approx(0.8) and x < 0             # left of the principal point
    assert r["position_robot_m"] is None and "calibration" in r["robot_frame"]
    assert r["mask_source"] == "oracle_ground_truth"
    assert "leftmost" in seen["prompt"] and seen["size"] == (64, 48)
    assert out.visualization.shape[1] == 64


def test_invalid_selection_is_a_failure(intr):
    rgb, depth, masks = _inputs()
    out = GroundingPipeline(lambda i, p: '{"selected_instance_id": 17}').run(rgb, depth, intr, "x", masks, "f")
    assert out.result["status"] == "failure_invalid_model_output"
    assert out.result["parse_status"] == "invalid_id"
    assert out.result["selected_instance_id"] is None and out.result["position_camera_m"] is None


def test_unparseable_output_is_a_failure(intr):
    rgb, depth, masks = _inputs()
    out = GroundingPipeline(lambda i, p: "the red one").run(rgb, depth, intr, "x", masks, "f")
    assert out.result["parse_status"] == "invalid_json" and out.result["bbox_xyxy"] is None


def test_no_intrinsics_gives_2d_only(intr):
    rgb, depth, masks = _inputs()
    out = GroundingPipeline(lambda i, p: '{"selected_instance_id": 1}').run(rgb, depth, None, "x", masks, "f")
    assert out.result["status"] == "success_2d_only:no_intrinsics"
    assert out.result["bbox_xyxy"] is not None and out.result["position_camera_m"] is None


def _row(task="extreme", gold=2, sg="g1"):
    key = {"extreme": "selected_instance_id", "relative_lr": "relation", "count": "count"}[task]
    return {"task": task, "variant": "v", "answer": {key: gold}, "candidates": {"1": 3, "2": 4, "3": 5},
            "scene_group": sg, "subset": "YCB10", "location": "table", "view": "top", "frame_index": 3,
            "n_objects": 3, "target_touching": False}


def test_score_and_summarize():
    rows = []
    for raw, sg in (('{"selected_instance_id": 2}', "g1"), ('{"selected_instance_id": 3}', "g2"),
                    ("nonsense", "g3"), ('{"selected_instance_id": 9}', "g4")):
        r = _row(sg=sg)
        rows.append({**r, **score_prediction(r, raw)})
    assert [r["correct"] for r in rows] == [True, False, False, False]
    assert rows[3]["parse_status"] == "invalid_id"
    s = summarize(rows, n_boot=200)
    assert s["accuracy"] == 0.25 and s["invalid_rate"] == 0.5
    assert s["chance_accuracy_excluding_count"] == pytest.approx(1 / 3)
    lo, hi = s["accuracy_ci95_scene_bootstrap"]
    assert 0 <= lo <= 0.25 <= hi <= 1


def test_bootstrap_resamples_groups_not_rows():
    rows = [{"scene_group": "a", "correct": True}] * 50 + [{"scene_group": "b", "correct": False}]
    lo, hi = cluster_bootstrap_ci(rows, n_boot=500)
    assert lo == 0.0 and hi == 1.0
