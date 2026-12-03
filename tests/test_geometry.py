import numpy as np
import pytest

from vlg.geometry.camera import Intrinsics, backproject, fit_intrinsics_from_organized_cloud, project
from vlg.geometry.localize import GeometryConfig, localize_2d, localize_3d, localize_centroid_pixel


def test_backproject_formula(intr):
    p = backproject(np.array([41.5]), np.array([23.5]), np.array([2.0]), intr)[0]
    assert p == pytest.approx([(41.5 - 31.5) * 2.0 / 50.0, 0.0, 2.0])


def test_project_roundtrip(intr):
    rng = np.random.default_rng(0)
    u, v, z = rng.uniform(0, 63, 50), rng.uniform(0, 47, 50), rng.uniform(0.3, 4, 50)
    uv = project(backproject(u, v, z, intr), intr)
    assert np.allclose(uv[:, 0], u) and np.allclose(uv[:, 1], v)


def test_project_rejects_behind_camera(intr):
    with pytest.raises(ValueError):
        project(np.array([[0, 0, -1.0]]), intr)


def test_invalid_intrinsics():
    with pytest.raises(ValueError):
        Intrinsics(fx=-1, fy=1, cx=1, cy=1, width=4, height=4)
    with pytest.raises(ValueError):
        Intrinsics(fx=1, fy=1, cx=10, cy=1, width=4, height=4)


def test_fit_intrinsics_recovers_known_camera(intr):
    vv, uu = np.mgrid[0:intr.height, 0:intr.width]
    z = 1.0 + 0.01 * uu
    xyz = backproject(uu.ravel(), vv.ravel(), z.ravel(), intr).reshape(intr.height, intr.width, 3)
    xyz[0, :5] = np.nan
    fit = fit_intrinsics_from_organized_cloud(xyz, "test")
    assert fit.intrinsics.fx == pytest.approx(intr.fx) and fit.intrinsics.cy == pytest.approx(intr.cy)
    assert fit.rms_px_u < 1e-6


def test_localize_2d_bbox_centroid():
    m = np.zeros((10, 10), bool)
    m[2:5, 3:7] = True
    loc = localize_2d(m)
    assert loc.bbox_xyxy == [3, 2, 6, 4]
    assert loc.centroid_2d == pytest.approx([4.5, 3.0])
    assert loc.mask_area == 12


def test_localize_3d_plane_and_outliers(intr):
    depth = np.full((intr.height, intr.width), 1.0, np.float32)
    mask = np.zeros_like(depth, bool)
    mask[10:30, 20:40] = True
    depth[10:12, 20:40] = 0.4          # occluding edge (10% of mask)
    depth[12, 20:30] = 0.0             # invalid pixels
    res = localize_3d(mask, depth, intr)
    assert res.status == "success"
    assert res.depth_median_m == pytest.approx(1.0)
    assert res.n_inliers == res.n_valid_depth - 40
    inl = mask & (depth == 1.0)
    vs, us = np.nonzero(inl)
    assert res.position_camera_m[0] == pytest.approx(np.median((us - intr.cx) / intr.fx), abs=1e-6)
    assert res.position_camera_m[1] == pytest.approx(np.median((vs - intr.cy) / intr.fy), abs=1e-6)


def test_localize_3d_insufficient_depth(intr):
    depth = np.zeros((intr.height, intr.width), np.float32)
    mask = np.zeros_like(depth, bool)
    mask[5:10, 5:10] = True
    depth[5, 5:8] = 1.0
    res = localize_3d(mask, depth, intr)
    assert res.status == "insufficient_valid_depth" and res.position_camera_m is None


def test_localize_3d_out_of_range_depth_is_invalid(intr):
    depth = np.full((intr.height, intr.width), 9.0, np.float32)
    mask = np.ones_like(depth, bool)
    assert localize_3d(mask, depth, intr, GeometryConfig(depth_max_m=6.0)).status == "insufficient_valid_depth"


def test_localize_3d_no_intrinsics():
    mask = np.ones((4, 4), bool)
    res = localize_3d(mask, np.ones((4, 4), np.float32), None)
    assert res.status == "no_intrinsics" and res.position_camera_m is None


def test_localize_3d_rejects_resolution_mismatch(intr):
    with pytest.raises(ValueError):
        localize_3d(np.ones((10, 10), bool), np.ones((10, 10), np.float32), intr)


def test_centroid_pixel_baseline_fails_on_hole(intr):
    depth = np.full((intr.height, intr.width), 1.0, np.float32)
    mask = np.zeros_like(depth, bool)
    mask[10:21, 10:21] = True
    depth[15, 15] = 0
    assert localize_centroid_pixel(mask, depth, intr).status == "insufficient_valid_depth"
    assert localize_3d(mask, depth, intr).status == "success"
