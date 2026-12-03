import numpy as np
import pytest

from vlg.evaluation.masks import average_precision, mask_iou, match_masks


def _box(h, w, ys, xs) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[ys, xs] = True
    return m


def test_mask_iou_and_empty():
    a = _box(4, 4, slice(0, 2), slice(0, 2))
    b = _box(4, 4, slice(1, 3), slice(1, 3))
    assert mask_iou(a, b) == pytest.approx(1 / 7)
    assert mask_iou(a, np.zeros_like(a)) == 0.0


def test_match_is_one_to_one_and_respects_threshold():
    gt = [_box(6, 6, slice(0, 3), slice(0, 3)), _box(6, 6, slice(3, 6), slice(3, 6))]
    pred = [gt[0].copy(), _box(6, 6, slice(0, 1), slice(0, 1))]
    m = match_masks(pred, gt, iou_threshold=0.5)
    assert m["n_hit"] == 1 and m["matches"][0]["gt"] == 0
    assert m["recall"] == pytest.approx(0.5)
    assert m["unmatched_gt"] == [1]
    perfect = match_masks(gt, gt)
    assert perfect["n_hit"] == 2 and perfect["precision"] == 1 and perfect["recall"] == 1


def test_average_precision_ranks_by_score():
    gt = [_box(6, 6, slice(0, 3), slice(0, 3))]
    good = gt[0].copy()
    bad = _box(6, 6, slice(3, 6), slice(3, 6))
    high_first = average_precision([{"pred": [good, bad], "scores": [0.9, 0.1], "gt": gt}])
    low_first = average_precision([{"pred": [bad, good], "scores": [0.9, 0.1], "gt": gt}])
    assert high_first["ap"] == pytest.approx(1.0)
    assert low_first["ap"] < high_first["ap"]
    assert low_first["recall"] == pytest.approx(1.0)
    none = average_precision([{"pred": [], "scores": [], "gt": []}])
    assert none["ap"] is None


def test_average_precision_rejects_a_score_length_mismatch():
    with pytest.raises(ValueError):
        average_precision([{"pred": [np.zeros((2, 2), bool)], "scores": [], "gt": []}])
