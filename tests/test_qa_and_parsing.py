import json

import numpy as np
import pytest

from conftest import synthetic_depth, synthetic_label
from vlg.data.scene import build_scene
from vlg.grounding.parsing import extract_json, parse_output
from vlg.grounding.qa import ANSWER_KEY, QAConfig, QuestionGenerator
from vlg.visualization.overlay import assign_candidate_ids, draw_candidates, label_anchor


@pytest.fixture
def scene(intr):
    return build_scene("frameA", synthetic_label(), synthetic_depth(), intr, [0, 1])


def _all_tasks(scene, **kw):
    cfg = QAConfig(questions_per_frame=99, min_answer_area=50, min_count_area=50, **kw)
    gen = QuestionGenerator(cfg, seed=0)
    cand = {1: 5, 2: 3, 3: 4}
    return gen, {q.task: q for q in gen.generate(scene, cand, "floor")}, cand


def test_candidate_ids_are_permutation_and_deterministic():
    a = assign_candidate_ids([7, 3, 9, 4], "f1", seed=0)
    assert sorted(a) == [1, 2, 3, 4] and sorted(a.values()) == [3, 4, 7, 9]
    assert a == assign_candidate_ids([4, 9, 3, 7], "f1", seed=0)
    orders = {tuple(assign_candidate_ids(list(range(10)), f"f{i}", 0).values()) for i in range(20)}
    assert len(orders) > 1      # numbering is not tied to instance order


def test_label_anchor_inside_mask():
    m = np.zeros((20, 20), bool)
    m[2:8, 2:18] = True
    u, v = label_anchor(m)
    assert m[v, u]


def test_overlay_shape_and_change():
    rgb = np.full((48, 64, 3), 100, np.uint8)
    masks = {k: synthetic_label() == i for k, i in ((1, 3), (2, 4))}
    out = draw_candidates(rgb, masks)
    assert out.shape == rgb.shape and (out != rgb).any() and (rgb == 100).all()


def test_answers_follow_geometry(scene):
    _, qs, cand = _all_tasks(scene)
    inv = {v: k for k, v in cand.items()}
    assert qs["count"].answer == {"count": 3} and qs["count"].image_kind == "rgb"
    ex = qs["extreme"]
    expected = {"leftmost": 3, "rightmost": 5, "topmost": 4, "bottommost": 5}[ex.variant]
    assert ex.answer == {"selected_instance_id": inv[expected]}
    assert qs["depth_extreme"].answer["selected_instance_id"] == inv[3 if qs["depth_extreme"].variant == "nearest" else 5]
    for q in qs.values():
        assert json.loads(q.answer_text) == q.answer
        assert ANSWER_KEY[q.task] in q.prompt


def test_relation_answer(scene):
    gen = QuestionGenerator(QAConfig(questions_per_frame=99, min_answer_area=50, tasks=("relative_lr",)), 0)
    items = gen._relative(scene, {1: scene.object(3), 2: scene.object(5)}, {}, "floor", axis=0)
    by_pair = {tuple(i["refs"]): i["answer"]["relation"] for i in items}
    assert by_pair == {(1, 2): "left", (2, 1): "right"}


def test_ambiguous_questions_are_skipped(intr):
    lab = np.ones((48, 64), np.int32)
    lab[10:20, 10:20] = 3
    lab[30:40, 12:22] = 4            # centroids 2 px apart horizontally
    s = build_scene("amb", lab, np.full((48, 64), 1.0, np.float32), intr, [0, 1])
    gen = QuestionGenerator(QAConfig(questions_per_frame=99, min_answer_area=50,
                                     tasks=("relative_lr", "depth_pair", "extreme")), 0)
    qs = gen.generate(s, {1: 3, 2: 4}, "floor")
    assert not any(q.task in ("relative_lr", "depth_pair") for q in qs)
    assert {q.variant for q in qs if q.task == "extreme"} <= {"topmost", "bottommost"}
    assert gen.skips["relative_lr:ambiguous"] == 2 and gen.skips["depth_pair:ambiguous"] == 1


def test_generation_is_deterministic(scene):
    a = [q.to_dict() for q in QuestionGenerator(QAConfig(), 3).generate(scene, {1: 3, 2: 4, 3: 5}, "table")]
    b = [q.to_dict() for q in QuestionGenerator(QAConfig(), 3).generate(scene, {1: 3, 2: 4, 3: 5}, "table")]
    assert a == b and len(a) <= QAConfig().questions_per_frame


@pytest.mark.parametrize("raw,key,status,value", [
    ('{"selected_instance_id": 3}', "selected_instance_id", "ok", 3),
    ('```json\n{"selected_instance_id": "2"}\n```', "selected_instance_id", "ok", 2),
    ('The answer is {"selected_instance_id": 9}.', "selected_instance_id", "invalid_id", 9),
    ('object 3', "selected_instance_id", "invalid_json", None),
    ('{"id": 3}', "selected_instance_id", "missing_key", None),
    ('{"selected_instance_id": 2.5}', "selected_instance_id", "wrong_type", None),
    ('{"selected_instance_id": true}', "selected_instance_id", "wrong_type", None),
    ('{"count": 4}', "count", "ok", 4),
    ('{"count": -1}', "count", "invalid_value", -1),
    ('{"count": "four"}', "count", "wrong_type", None),
    ('{"relation": "Left"}', "relation", "ok", "left"),
    ('{"relation": "above"}', "relation", "invalid_value", "above"),
])
def test_parse_output(raw, key, status, value):
    p = parse_output(raw, key, valid_ids={1, 2, 3}, task="relative_lr")
    assert (p.status, p.value) == (status, value)


def test_extract_json_none_for_list():
    assert extract_json("[1, 2]") is None
