"""Offline tests for colour naming, task families, grasp ranking, predicted masks and uncertainty."""

import json

import numpy as np
import pytest

from vlg.data.scene import Scene, SceneObject
from vlg.evaluation import uncertainty as U
from vlg.geometry.camera import Intrinsics
from vlg.geometry.localize import GeometryConfig
from vlg.grasp.affordance import AffordanceConfig, safe_region, safety_map
from vlg.grasp.planar import rank_planar_grasps
from vlg.grounding.parsing import parse_output
from vlg.grounding.task_pipeline import RuleSelector, TaskGroundingPipeline
from vlg.grounding.tasks import (ACCESS, GRASP, REFER, TaskGroundingConfig, TaskGroundingGenerator, find_blockers,
                                 score_grasp_point)
from vlg.perception.color import name_color
from vlg.perception.matching import aggregate, match_instances, segmentation_summary
from vlg.perception.segmentation import DepthPlaneProposer, fit_plane_ransac

H, W = 120, 160


@pytest.fixture
def intr():
    return Intrinsics(fx=200.0, fy=200.0, cx=79.5, cy=59.5, width=W, height=H, source="test")


def rect(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def scene_rgb_depth():
    """Table at 1.0 m. A red box (left), a blue cup (right) and a green block lying half on the blue cup."""
    rgb = np.full((H, W, 3), 170, np.uint8)
    depth = np.full((H, W), 1.0, np.float32)
    red, blue, green = rect(40, 80, 15, 55), rect(40, 80, 100, 140), rect(55, 95, 120, 150)
    rgb[red], depth[red] = (200, 20, 20), 0.90
    rgb[blue], depth[blue] = (20, 30, 200), 0.92
    green_only = green & ~blue
    rgb[green_only], depth[green_only] = (20, 180, 40), 0.96
    return rgb, depth, {1: red, 2: blue, 3: green_only}


# ---------------------------------------------------------------------- colour

def test_color_names():
    rgb, _, masks = scene_rgb_depth()
    assert name_color(rgb, masks[1])[0] == "red"
    assert name_color(rgb, masks[2])[0] == "blue"
    assert name_color(rgb, masks[3])[0] == "green"


def test_mixed_object_has_no_colour():
    rgb = np.zeros((H, W, 3), np.uint8)
    m = rect(10, 60, 10, 110)
    rgb[10:60, 10:60] = (220, 20, 20)
    rgb[10:60, 60:110] = (20, 20, 220)
    assert name_color(rgb, m, min_share=0.6)[0] is None


# ---------------------------------------------------------------------- blockers and task generator

def test_find_blockers_requires_nearer_and_touching():
    rgb, depth, masks = scene_rgb_depth()
    cfg = TaskGroundingConfig()
    # green touches blue and is farther than blue at the boundary -> blue is nearer -> blue blocks green
    b = find_blockers(masks[3], {1: masks[1], 2: masks[2]}, depth, cfg)
    assert list(b) == [2] and b[2]["depth_gap_m"] > 0.012
    # blue is not blocked by green (green is farther than blue)
    assert find_blockers(masks[2], {1: masks[1], 3: masks[3]}, depth, cfg) == {}


def test_generator_emits_three_families():
    rgb, depth, masks = scene_rgb_depth()
    objs = [SceneObject(instance_id=i, bbox_xyxy=[0, 0, 1, 1], centroid_2d=[0, 0], mask_area=int(m.sum()), n_components=1,
                        touching=False, depth={}) for i, m in masks.items()]
    scene = Scene(scene_id="s", width=W, height=H, support_labels=[0], objects=objs)
    cand = {i: i for i in masks}
    gen = TaskGroundingGenerator(TaskGroundingConfig(min_object_area=300, min_safe_region_px=20), seed=0)
    out = {q.task: (q, region) for q, region in gen.generate(scene, cand, masks, rgb, depth, "table")}
    assert set(out) == {REFER, GRASP, ACCESS}
    q_ref = out[REFER][0]
    assert q_ref.answer["selected_instance_id"] == q_ref.target_instance_id
    q_acc, _ = out[ACCESS]
    assert q_acc.answer["selected_instance_id"] == 2 and "green" in q_acc.question
    q_gr, region = out[GRASP]
    u, v = q_gr.answer["grasp_point"]
    assert region[v, u] and masks[q_gr.provenance["referenced_instance"]][v, u]
    assert q_gr.answer_text == json.dumps(q_gr.answer)
    # the three families answer one image three different ways
    assert q_ref.question != q_acc.question != q_gr.question


def test_duplicate_colour_is_skipped():
    rgb, depth, masks = scene_rgb_depth()
    rgb[masks[2]] = (200, 20, 20)                 # blue cup turns red: "red" is no longer unique
    objs = [SceneObject(i, [0, 0, 1, 1], [0, 0], int(m.sum()), 1, False, {}) for i, m in masks.items()]
    scene = Scene("s", W, H, [0], objs)
    gen = TaskGroundingGenerator(TaskGroundingConfig(min_object_area=300, families=(REFER,)), seed=0)
    qs = gen.generate(scene, {i: i for i in masks}, masks, rgb, depth, "table")
    assert all(q.variant != "red" for q, _ in qs) and gen.skips["target:colour_not_unique"] >= 2


def test_grasp_point_parse_and_score():
    p = parse_output('{"grasp_point": [10.5, 20]}', "grasp_point", image_size=(W, H))
    assert p.ok and p.value == (10.5, 20.0)
    assert parse_output('{"grasp_point": [10]}', "grasp_point").status == "wrong_type"
    assert parse_output('{"grasp_point": [999, 5]}', "grasp_point", image_size=(W, H)).status == "invalid_value"
    region = rect(10, 20, 10, 20)
    assert score_grasp_point((15, 15), region)["correct"]
    miss = score_grasp_point((30, 15), region)
    assert not miss["correct"] and miss["distance_px"] == pytest.approx(11.0)


# ---------------------------------------------------------------------- affordance and grasp

def test_safety_map_prefers_the_flat_interior():
    depth = np.full((H, W), 1.0, np.float32)
    m = rect(30, 90, 40, 120)
    depth[m] = 0.8
    score, comp = safety_map(m, depth, None)
    region = safe_region(score, m)
    u, v = region.best_point_uv
    assert m[v, u] and abs(u - 79.5) < 12 and abs(v - 59.5) < 12      # near the centre, away from the silhouette
    assert score[~m].max() == 0.0
    assert comp["edge"][m].max() <= 1.0


def test_neighbour_lowers_the_clearance_term():
    depth = np.full((H, W), 1.0, np.float32)
    m = rect(30, 90, 40, 80)
    other = rect(30, 90, 84, 120)
    depth[m | other] = 0.8
    _, alone = safety_map(m, depth, None)
    _, crowded = safety_map(m, depth, other)
    assert crowded["clearance"][60, 75] < alone["clearance"][60, 75]


def test_grasp_closes_across_the_short_side(intr):
    depth = np.full((H, W), 0.6, np.float32)
    m = rect(50, 70, 40, 120)                  # 80 x 20 px bar at 0.6 m: 0.24 m x 0.06 m -> only the short side fits
    ranked, rejected, region = rank_planar_grasps(m, depth, intr, None)
    assert ranked, "a bar with a 6 cm side must have a feasible grasp"
    best = ranked[0]
    assert best.collision_free and best.width_m < 0.085
    assert abs(best.angle_deg - 90) <= 15                    # closing line runs along +v, across the 20 px side
    assert abs(best.u - 79.5) < 25
    assert any(g.reject_reason == "wider_than_gripper" for g in rejected)


def test_grasp_rejected_when_finger_would_hit_neighbour(intr):
    depth = np.full((H, W), 0.6, np.float32)
    m = rect(50, 70, 60, 100)
    near = rect(30, 49, 40, 120)                # a wall of another object right above the bar
    below = rect(71, 90, 40, 120)
    ranked, rejected, _ = rank_planar_grasps(m, depth, intr, near | below)
    assert all(abs(g.angle_deg - 90) > 15 for g in ranked) or not ranked
    assert any(g.reject_reason == "finger_footprint_hits_other_object" for g in rejected)


# ---------------------------------------------------------------------- predicted masks

def test_plane_fit_and_depth_plane_proposer(intr):
    vv, uu = np.mgrid[0:H, 0:W]
    depth = np.full((H, W), 1.0, np.float32)           # fronto-parallel table at 1 m
    boxes = [rect(30, 60, 20, 60), rect(70, 100, 100, 140)]
    for b in boxes:
        depth[b] = 0.93
    prop = DepthPlaneProposer()
    masks = prop.propose(np.zeros((H, W, 3), np.uint8), depth, intr)
    assert prop.last_plane is not None and abs(prop.last_plane.d - 1.0) < 0.02
    res = match_instances(masks, boxes, 0.5)
    assert len(res.pairs) == 2 and all(p[2] > 0.8 for p in res.pairs)


def test_sam_proposer_keeps_masks_above_the_plane(intr, monkeypatch):
    import sys
    import types

    depth = np.full((H, W), 1.0, np.float32)
    box = rect(30, 60, 20, 60)
    depth[box] = 0.93
    table_patch = rect(80, 110, 100, 140)
    calls = []

    class FakePipe:
        def __call__(self, image, points_per_batch, **kwargs):
            calls.append(points_per_batch)
            return {"masks": [box, table_patch]}

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=lambda *a, **k: FakePipe()))
    from vlg.perception.segmentation import Sam2Proposer, SamProposer, make_proposer

    masks = SamProposer(device="cpu", points_per_batch=16).propose(np.zeros((H, W, 3), np.uint8), depth, intr)
    assert calls == [16]
    assert len(masks) == 1 and (masks[0] == box).all()

    calls.clear()
    s2 = Sam2Proposer(device="cpu", points_per_batch=16)
    masks2 = s2.propose(np.zeros((H, W, 3), np.uint8), depth, intr)
    assert s2.name == "sam2" and make_proposer("sam2").name == "sam2"
    assert len(masks2) == 1 and (masks2[0] == box).all()
    cfg = s2.config_dict()
    assert cfg["checkpoint"] == "facebook/sam2.1-hiera-tiny" and cfg["proposer"] == "sam2"


def test_plane_ransac_orients_toward_camera():
    pts = np.stack([np.random.default_rng(0).uniform(-1, 1, 500), np.random.default_rng(1).uniform(-1, 1, 500),
                    np.full(500, 2.0)], 1)
    plane = fit_plane_ransac(pts)
    assert plane.d > 0 and plane.normal[2] < 0 and abs(plane.d - 2.0) < 1e-6


def test_matching_counts_merge_and_split():
    gold = [rect(10, 30, 10, 30), rect(10, 30, 32, 52)]
    merged = [rect(10, 30, 10, 52)]
    res = match_instances(merged, gold, 0.5)
    s = segmentation_summary(res)
    assert s["matched"] == 0 and s["merged_predictions"] == 1
    split = [rect(10, 30, 10, 20), rect(10, 30, 20, 30)]
    res2 = match_instances(split, [gold[0]], 0.5)
    assert segmentation_summary(res2)["split_gold_objects"] == 1
    agg = aggregate([segmentation_summary(match_instances(gold, gold, 0.5))])
    assert agg.recall == 1.0 and agg.precision == 1.0 and agg.mean_matched_iou == pytest.approx(1.0)


# ---------------------------------------------------------------------- uncertainty

def test_answer_confidence_uses_value_tokens_only():
    toks = ['{"', "selected", "_instance", '_id', '":', " ", "1", "2", "}"]
    lps = [-0.5, -0.4, -0.3, -0.2, -0.1, -0.05, np.log(0.9), np.log(0.8), -0.01]
    c = U.answer_confidence(toks, list(lps))
    assert c["n_value_tokens"] == 2 and c["confidence"] == pytest.approx(0.72) and c["min_token_prob"] == pytest.approx(0.8)
    assert U.answer_confidence(["hello"], [-1.0])["confidence"] is None
    with pytest.raises(ValueError):
        U.answer_confidence(["a"], [])


def test_calibration_metrics():
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3])
    ok = np.array([1, 1, 1, 0, 0, 0])
    assert U.auroc(conf, ok) == 1.0 and U.auroc(-conf, ok) == 0.0
    assert U.auroc(conf, np.ones(6)) is None
    assert U.selective_accuracy(conf, ok, 0.5) == 1.0
    assert U.coverage_at_accuracy(conf, ok, 1.0) == pytest.approx(0.5)
    perfect = U.expected_calibration_error(np.array([1.0, 1.0, 0.0, 0.0]), np.array([1, 1, 0, 0]))
    assert perfect == 0.0
    overconfident = U.expected_calibration_error(np.full(10, 0.95), np.array([1] * 5 + [0] * 5))
    assert overconfident == pytest.approx(0.45)
    assert U.area_under_risk_coverage(conf, ok) < U.area_under_risk_coverage(conf[::-1], ok)


def test_geometry_reliability_and_decision():
    good = {"status": "success", "valid_fraction": 1.0, "depth_iqr_m": 0.004, "n_mask_pixels": 2500}
    bad = {"status": "success", "valid_fraction": 0.2, "depth_iqr_m": 0.10, "n_mask_pixels": 60}
    failed = {"status": "insufficient_valid_depth"}
    assert U.geometric_reliability(good).score > 0.9
    assert U.geometric_reliability(bad).score < 0.1 and U.geometric_reliability(bad).reasons
    assert U.geometric_reliability(failed).score == 0.0
    assert U.decide(0.95, U.geometric_reliability(good))["action"] == "accept"
    d = U.decide(0.5, U.geometric_reliability(good))
    assert d["action"] == "abstain" and any("model_confidence" in f for f in d["failed"])
    assert U.decide(None, U.geometric_reliability(good))["action"] == "abstain"
    assert U.decide(0.99, U.geometric_reliability(bad))["action"] == "abstain"


# ---------------------------------------------------------------------- end to end with the rule reference

@pytest.mark.parametrize("family", [REFER, GRASP, ACCESS])
def test_task_pipeline_with_rule_selector(family, intr):
    rgb, depth, masks = scene_rgb_depth()
    color = {REFER: "red", GRASP: "red", ACCESS: "green"}[family]
    pipe = TaskGroundingPipeline(RuleSelector(family, color, TaskGroundingConfig(min_object_area=300)),
                                 cfg=TaskGroundingConfig(min_object_area=300))
    out = pipe.run(family, color, rgb, depth, intr, masks, "scene-x", "table")
    r = out.result
    assert r["status"] in ("success", "no_feasible_planar_grasp"), r
    if family == REFER:
        assert r["selected_instance_id"] == 1
    elif family == ACCESS:
        assert r["selected_instance_id"] == 2
    else:
        assert r["point_on_named_object"] and r["point_inside_safe_region"]
    assert r["position_robot_m"] is None
    assert out.visualization.shape[1] == W


def test_selector_garbage_is_a_failure_not_a_guess(intr):
    rgb, depth, masks = scene_rgb_depth()
    pipe = TaskGroundingPipeline(lambda img, prompt: "the red one")
    out = pipe.run(REFER, "red", rgb, depth, intr, masks, "scene-x")
    assert out.result["status"] == "failure_invalid_model_output"
