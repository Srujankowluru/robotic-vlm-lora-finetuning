from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vlg.geometry.camera import Intrinsics

W, H = 64, 48


@pytest.fixture
def intr() -> Intrinsics:
    return Intrinsics(fx=50.0, fy=52.0, cx=31.5, cy=23.5, width=W, height=H, source="test")


def synthetic_label() -> np.ndarray:
    """Floor=1, three objects: 3 (left), 4 (right, touching 5), 5 (bottom-right)."""
    lab = np.ones((H, W), np.int32)
    lab[0:2, :] = 0
    lab[10:20, 4:14] = 3
    lab[8:18, 40:52] = 4
    lab[18:30, 44:58] = 5
    return lab


def synthetic_depth() -> np.ndarray:
    d = np.full((H, W), 1.5, np.float32)
    d[synthetic_label() == 3] = 0.8
    d[synthetic_label() == 4] = 1.0
    d[synthetic_label() == 5] = 1.2
    return d


def _write_pcd(path, depth_m, label, intr: Intrinsics) -> None:
    from vlg.geometry.camera import backproject

    vv, uu = np.mgrid[0:H, 0:W]
    xyz = backproject(uu.ravel(), vv.ravel(), depth_m.ravel(), intr).astype(np.float32)
    xyz[depth_m.ravel() == 0] = np.nan
    rec = np.zeros(H * W, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4"), ("label", "<u4")])
    rec["x"], rec["y"], rec["z"], rec["label"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], label.ravel()
    header = (f"VERSION 0.7\nFIELDS x y z rgb label\nSIZE 4 4 4 4 4\nTYPE F F F F U\nCOUNT 1 1 1 1 1\n"
              f"WIDTH {W}\nHEIGHT {H}\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {H * W}\nDATA binary\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + rec.tobytes())


def write_fake_ocid(root, sequences: dict[str, int], with_pcd: bool = False) -> None:
    """Create an OCID-like tree. `sequences` maps 'ARID20/table/bottom/seq01' -> number of frames.

    Frame k contains k objects (labels 3..), on a support plane with label 1.
    """
    intr = Intrinsics(fx=50.0, fy=52.0, cx=31.5, cy=23.5, width=W, height=H, source="fake")
    for rel, n in sequences.items():
        for k in range(n):
            stem = f"result_2018-01-01-00-00-{k:02d}"
            lab = np.zeros((H, W), np.uint16)
            lab[H // 2:, :] = 1
            depth = np.full((H, W), 1000, np.uint16)
            for obj in range(k):
                ys, xs = slice(4 + 5 * (obj % 3), 9 + 5 * (obj % 3)), slice(2 + 9 * obj, 8 + 9 * obj)
                lab[ys, xs] = 3 + obj
                depth[ys, xs] = 700 + 60 * obj
            for mod, arr, mode in (("rgb", np.full((H, W, 3), 120, np.uint8), "RGB"),
                                   ("depth", depth, None), ("label", lab, None)):
                d = root / rel / mod
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr, mode).save(d / f"{stem}.png") if mode else Image.fromarray(arr).save(d / f"{stem}.png")
            if with_pcd:
                _write_pcd(root / rel / "pcd" / f"{stem}.pcd", depth.astype(np.float32) / 1000, lab, intr)
