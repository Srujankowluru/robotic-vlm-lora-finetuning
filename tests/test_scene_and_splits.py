import numpy as np
import pytest

from conftest import synthetic_depth, synthetic_label, write_fake_ocid
from vlg.data.ocid import discover_frames, load_frame, normalize_label
from vlg.data.scene import build_scene, instance_masks, scene_from_dict
from vlg.data.splits import assign_splits, check_no_leakage


def test_instance_masks_exclude_support():
    masks = instance_masks(synthetic_label(), support_labels=[0, 1])
    assert sorted(masks) == [3, 4, 5]
    assert masks[3].sum() == 100


def test_build_scene(intr):
    s = build_scene("s", synthetic_label(), synthetic_depth(), intr, support_labels=[0, 1])
    o3, o4, o5 = (s.object(i) for i in (3, 4, 5))
    assert o3.bbox_xyxy == [4, 10, 13, 19]
    assert o3.centroid_2d == pytest.approx([8.5, 14.5])
    assert not o3.touching and o4.touching and o5.touching
    assert o3.depth["status"] == "success" and o3.depth["depth_median_m"] == pytest.approx(0.8)
    assert scene_from_dict(s.to_dict()).object(4).mask_area == o4.mask_area


def test_build_scene_drops_small_instances(intr):
    s = build_scene("s", synthetic_label(), synthetic_depth(), intr, [0, 1], min_instance_area=110)
    assert [o.instance_id for o in s.objects] == [4, 5]
    assert s.dropped_instances[0]["instance_id"] == 3


def test_scene_without_intrinsics_has_no_3d():
    s = build_scene("s", synthetic_label(), synthetic_depth(), None, [0, 1])
    assert all(o.depth["status"] == "no_intrinsics" and o.depth["position_camera_m"] is None for o in s.objects)


def test_gt_position_from_cloud(intr):
    from vlg.geometry.camera import backproject

    vv, uu = np.mgrid[0:intr.height, 0:intr.width]
    xyz = backproject(uu.ravel(), vv.ravel(), synthetic_depth().ravel(), intr).reshape(intr.height, intr.width, 3)
    s = build_scene("s", synthetic_label(), synthetic_depth(), intr, [0, 1], gt_xyz=xyz, gt_label=synthetic_label())
    o = s.object(3)
    assert o.gt_n_points == 100
    assert np.allclose(o.gt_position_camera_m, o.depth["position_camera_m"], atol=1e-3)


def test_offset_label_sequence_is_normalized():
    lab = np.array([[0, 256], [257, 266]], np.int32)
    assert normalize_label(lab).tolist() == [[0, 1], [2, 11]]
    assert normalize_label(np.arange(5)).tolist() == list(range(5))


def test_discover_and_group_views(tmp_path):
    write_fake_ocid(tmp_path / "OCID-dataset", {
        "ARID20/table/bottom/seq01": 3, "ARID20/table/top/seq01": 3, "ARID10/floor/top/box/seq02": 2})
    frames = discover_frames(tmp_path)          # parent of the dataset root is accepted
    assert len(frames) == 8
    groups = {f.scene_group for f in frames}
    assert groups == {"ARID20/table/seq01", "ARID10/floor/box/seq02"}
    f = next(f for f in frames if f.category == "box")
    assert f.view == "top" and f.sequence == "seq02" and f.sequence_length == 2
    third = next(f for f in frames if f.view == "bottom" and f.frame_index == 2)
    fd = load_frame(tmp_path, third)
    assert fd.depth_m.dtype == np.float32 and fd.depth_m[0, 0] == pytest.approx(1.0)
    assert set(np.unique(fd.label)) == {0, 1, 3, 4}


def test_splits_are_grouped_and_deterministic():
    strata = {"ARID20/table": [f"g{i}" for i in range(10)], "YCB10/floor": [f"h{i}" for i in range(5)]}
    a = assign_splits(strata, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    b = assign_splits(strata, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    assert a == b and len(a) == 15
    for stratum, gs in strata.items():
        assert {a[g] for g in gs} == {"train", "val", "test"}


def test_leakage_check_detects_crossing():
    rows = [{"scene_group": "g1", "split": "train"}, {"scene_group": "g1", "split": "test"}]
    with pytest.raises(AssertionError):
        check_no_leakage(rows)
    check_no_leakage([{"scene_group": "g1", "split": "train"}, {"scene_group": "g2", "split": "test"}])
