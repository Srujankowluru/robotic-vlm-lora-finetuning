import numpy as np
import pytest

from conftest import synthetic_depth, synthetic_label
from vlg.data.scene import instance_masks
from vlg.evaluation.metrics import paired_bootstrap
from vlg.geometry.corrupt import corrupt_depth
from vlg.geometry.localize import GeometryConfig
from vlg.grounding.geometry_route import Route, execute, gold_route, object_depths, parse_route, same_route
from vlg.visualization.depth import colorize_depth


def test_colorize_depth_fixed_range_and_invalid_black():
    d = np.array([[0.0, 0.5, 1.05, 1.6, 3.0, np.nan]], dtype=np.float32)
    rgb = colorize_depth(d, 0.5, 1.6)
    assert rgb.shape == (1, 6, 3) and rgb.dtype == np.uint8
    assert (rgb[0, 0] == 0).all() and (rgb[0, 5] == 0).all()
    assert (rgb[0, 3] == rgb[0, 4]).all()             # beyond far is clipped to the far colour
    assert not (rgb[0, 1] == rgb[0, 3]).all()
    with pytest.raises(ValueError):
        colorize_depth(d, 1.0, 0.5)


@pytest.mark.parametrize("raw,ok,op,objs", [
    ('{"op": "nearest"}', True, "nearest", ()),
    ('```json\n{"op": "closer_of", "objects": [3, 5]}\n```', True, "closer_of", (3, 5)),
    ('{"op": "closer_of", "objects": [3]}', False, "closer_of", ()),
    ('{"op": "closer_of", "objects": [true, 2]}', False, "closer_of", ()),
    ('{"op": "teleport"}', False, None, ()),
    ("nearest", False, None, ()),
])
def test_parse_route(raw, ok, op, objs):
    r = parse_route(raw)
    assert (r.status == "ok") is ok
    assert r.op == op
    if ok:
        assert r.objects == objs


def test_gold_route_and_matching():
    pair = {"task": "depth_pair", "variant": "pair", "provenance": {"refs": [4, 2]}}
    assert same_route(gold_route(pair), Route("ok", "closer_of", (2, 4)))
    assert gold_route({"task": "depth_extreme", "variant": "farthest"}).op == "farthest"
    assert gold_route({"task": "count", "variant": "count"}).op == "none"
    assert not same_route(Route("bad_op"), Route("bad_op"))


def test_execute_uses_masked_depth_and_survives_random_dropout(intr):
    label, depth = synthetic_label(), synthetic_depth()
    masks = instance_masks(label, [0, 1])
    cmasks = dict(enumerate(masks.values(), start=1))
    depths = object_depths(cmasks, depth, intr, GeometryConfig(min_valid_pixels=5))
    near = min(depths, key=depths.get)
    far = max(depths, key=depths.get)
    assert execute(Route("ok", "nearest"), depths, set(cmasks)) == (near, "ok")
    assert execute(Route("ok", "farthest"), depths, set(cmasks)) == (far, "ok")
    assert execute(Route("ok", "closer_of", (near, far)), depths, set(cmasks))[0] == near
    assert execute(Route("ok", "closer_of", (near, 99)), depths, set(cmasks)) == (None, "unknown_object")
    assert execute(Route("ok", "none"), depths, set(cmasks)) == (None, "not_routed")
    d = depth
    for c, m in cmasks.items():
        d = corrupt_depth(d, m, "invalid", 0.5, seed=c)
    d2 = object_depths(cmasks, d, intr, GeometryConfig(min_valid_pixels=5))
    assert min(d2, key=d2.get) == near


def test_paired_bootstrap_counts_and_identity():
    a = [{"qa_id": f"q{i}", "scene_group": f"s{i % 5}", "correct": i % 2 == 0} for i in range(40)]
    b = [dict(r, correct=True) for r in a]
    p = paired_bootstrap(a, b, n_boot=200)
    assert p["only_b_correct"] == 20 and p["only_a_correct"] == 0
    assert p["diff_b_minus_a"] == pytest.approx(0.5)
    assert p["diff_ci95"][0] > 0
    same = paired_bootstrap(a, a, n_boot=200)
    assert same["diff_b_minus_a"] == 0 and same["p_b_not_better"] == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap(a, b[:-1])
