"""Offline tests for the Phase 4 analysis scripts (no model, no dataset)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def s4():
    return _load("summarize_phase4")


@pytest.fixture(scope="module")
def cov():
    return _load("analyze_predmask_coverage")


def row(qa_id, task, correct, scene, status="ok", answerable=True):
    return {"qa_id": qa_id, "task": task, "correct": correct, "scene_group": scene, "parse_status": status, "answerable": answerable}


def test_group_of_covers_every_task_once(s4):
    seen = [t for tasks in s4.GROUPS.values() for t in tasks]
    assert len(seen) == len(set(seen))
    assert s4.group_of("count") == "counting"
    assert s4.group_of("depth_pair") == "depth"
    assert s4.group_of("refer_color") is None


def test_boot_ci_brackets_the_mean_and_resamples_whole_scenes(s4):
    correct = np.array([1, 1, 1, 0, 0, 0, 1, 0], dtype=float)
    clusters = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    lo, hi = s4.boot_ci(correct, clusters)
    assert lo <= correct.mean() <= hi
    # all-correct data has no spread
    assert s4.boot_ci(np.ones(6), np.array(list("aabbcc"))) == [1.0, 1.0]


def test_summarise_counts_and_answerable_filter(s4):
    rows = [row("1", "count", True, "s1"), row("2", "count", False, "s2"),
            row("3", "extreme", True, "s1"), row("4", "depth_pair", False, "s2", status="bad")]
    full = s4.summarise(rows, False, set())
    assert full["all"]["n"] == 4 and full["all"]["accuracy"] == 0.5
    assert full["counting"]["n"] == 2 and full["target_selection"]["accuracy"] == 1.0
    assert full["invalid_id_rate"] == 0.25
    sub = s4.summarise(rows, True, {"1", "3"})
    assert sub["all"]["n"] == 2 and sub["all"]["accuracy"] == 1.0


def test_paired_difference_sign_and_pairing(s4):
    a = [row("1", "count", False, "s1"), row("2", "count", True, "s2"), row("3", "extreme", False, "s1")]
    b = [row("1", "count", True, "s1"), row("2", "count", True, "s2"), row("9", "extreme", True, "s3")]
    res = s4.paired(a, b, False)
    # question 3 is not in b and 9 is not in a: only 1 and 2 are paired
    assert res["all"]["n"] == 2
    assert res["all"]["diff_b_minus_a"] == pytest.approx(0.5)
    assert "target_selection" not in res
    # answerable_only drops questions the second run marked unanswerable
    b2 = [dict(b[0], answerable=False), b[1]]
    assert s4.paired(a, b2, True)["all"]["n"] == 1


def test_required_instances_rule(cov):
    cands = {"1": 11, "2": 12}
    count = {"task": "count", "candidates": cands, "provenance": {"refs": []}, "target_instance_id": None}
    assert cov.required_instances(count) == set()
    rel = {"task": "relative_lr", "candidates": cands, "provenance": {"refs": [1]}, "target_instance_id": 12}
    assert cov.required_instances(rel) == {11, 12}
    only_target = {"task": "extreme", "candidates": cands, "provenance": {}, "target_instance_id": 11}
    assert cov.required_instances(only_target) == {11}


def test_markdown_report_lists_every_reason(cov, tmp_path):
    reasons = cov.REASONS
    rep = {
        "split": "val",
        "objects": {"n_gold": 10, "matched": 6, "unmatched_by_reason": {r: (4 if r == "merged_with_other" else 0) for r in reasons}},
        "objects_by_size_area_px": {"small": {"n": 5, "missed": 3}},
        "questions": {"n": 8, "answerable": 5, "unanswerable": 3, "answerable_flag_disagreements_vs_written_file": 0,
                      "written_rows_found": 8, "unanswerable_primary_reason": {"merged_with_other": 3}},
        "questions_by_task": {"count": {"n": 2, "unanswerable": 0, "unanswerable_rate": 0.0}},
        "questions_by_subset": {"x": {"n": 2, "unanswerable": 1, "unanswerable_rate": 0.5}},
        "questions_by_clutter": {"x": {"n": 2, "unanswerable": 1, "unanswerable_rate": 0.5}},
        "questions_by_n_objects": {"3": {"n": 2, "unanswerable": 1, "unanswerable_rate": 0.5}},
        "objects_by_subset": {"x": {"n": 2, "missed": 1, "missed_rate": 0.5}},
        "objects_by_touching": {"touching": {"n": 2, "missed": 1, "missed_rate": 0.5}},
    }
    out = tmp_path / "r.md"
    cov.write_markdown(rep, out)
    text = out.read_text()
    assert "merged_with_other | 4 | 1.000" in text
    assert all(r in text for r in reasons)


@pytest.fixture(scope="module")
def sc():
    return _load("summarize_confidence")


def test_threshold_is_chosen_for_target_accuracy(sc):
    conf = np.array([0.99, 0.95, 0.9, 0.6, 0.5])
    ok = np.array([1, 1, 0, 1, 0], float)
    assert sc.threshold_for(conf, ok, 1.0) == 0.95
    assert sc.threshold_for(conf, ok, 0.75) == 0.6
    assert sc.threshold_for(np.array([0.9]), np.array([0.0]), 0.9) is None
    a = sc.apply_threshold(conf, ok, 0.95)
    assert a["coverage"] == 0.4 and a["accuracy_answered"] == 1.0


def test_missing_confidence_counts_as_zero_and_grasp_has_no_ece(sc):
    rows = [{"confidence": None, "correct": False, "scene_group": "a"},
            {"confidence": 0.8, "correct": True, "scene_group": "b"}]
    conf, ok, _ = sc.arrays(rows)
    assert conf.tolist() == [0.0, 0.8]
    assert sc.calib(rows * 60, "grasp_region")["ece"] is None
    assert sc.calib(rows * 60, "counting")["ece"] is not None
