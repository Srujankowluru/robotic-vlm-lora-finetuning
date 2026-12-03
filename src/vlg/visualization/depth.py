"""Fixed colour coding of metric depth for use as a second VLM input image.

The range is fixed across frames, splits and datasets so that a colour always means the same
distance. Invalid depth (0 or non-finite) is black.
"""

from __future__ import annotations

import numpy as np

DEPTH_NOTE = ("The second image shows the same view as a depth map: blue is near the camera, "
              "red is far from it, black means no depth reading. Numbers mark the same objects in both images.")


def colorize_depth(depth_m: np.ndarray, near_m: float, far_m: float, cmap: str = "turbo") -> np.ndarray:
    from matplotlib import colormaps

    if not far_m > near_m > 0:
        raise ValueError(f"need far > near > 0, got near={near_m} far={far_m}")
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0)
    t = np.clip((np.where(valid, d, near_m) - near_m) / (far_m - near_m), 0.0, 1.0)
    rgb = (colormaps[cmap](t)[..., :3] * 255).astype(np.uint8)
    rgb[~valid] = 0
    return rgb
