"""Geometry-assisted depth reasoning (Phase 2, variant C).

The language model only rewrites the instruction as an operation over numbered objects; the
geometry module executes it from the depth map and the candidate masks:

    "Which object is closest to the camera?"        -> {"op": "nearest"}
    "Which is closer, object 3 or object 5?"        -> {"op": "closer_of", "objects": [3, 5]}
    "Is object 2 left of object 4?"                 -> {"op": "none"}   (left to the VLM)

Per-object depth is the robust masked median from `localize_3d`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vlg.geometry.camera import Intrinsics
from vlg.geometry.localize import GeometryConfig, localize_3d
from vlg.grounding.parsing import extract_json

OPS = ("nearest", "farthest", "closer_of", "none")

ROUTE_PROMPT = (
    "You convert instructions about numbered objects in a photo into JSON. Reply with JSON only.\n"
    'If the instruction asks for the object nearest to the camera: {"op": "nearest"}\n'
    'If it asks for the object farthest from the camera: {"op": "farthest"}\n'
    'If it asks which of two numbered objects is closer to the camera: {"op": "closer_of", "objects": [a, b]}\n'
    'Anything else (left/right, above/below, counting, image centre or corners, neighbours): {"op": "none"}\n'
    "Instruction: ")


@dataclass
class Route:
    status: str                  # ok | invalid_json | bad_op | bad_objects
    op: str | None = None
    objects: tuple[int, ...] = ()


def parse_route(raw: str) -> Route:
    obj = extract_json(raw)
    if not isinstance(obj, dict):
        return Route("invalid_json")
    op = obj.get("op")
    if op not in OPS:
        return Route("bad_op")
    if op != "closer_of":
        return Route("ok", op)
    objs = obj.get("objects")
    if (not isinstance(objs, list) or len(objs) != 2 or
            not all(isinstance(o, int) and not isinstance(o, bool) for o in objs)):
        return Route("bad_objects", op)
    return Route("ok", op, tuple(objs))


def gold_route(row: dict) -> Route:
    if row["task"] == "depth_extreme":
        return Route("ok", row["variant"])
    if row["task"] == "depth_pair":
        return Route("ok", "closer_of", tuple(row["provenance"]["refs"]))
    return Route("ok", "none")


def same_route(a: Route, b: Route) -> bool:
    return a.status == b.status == "ok" and a.op == b.op and sorted(a.objects) == sorted(b.objects)


def object_depths(cmasks: dict[int, np.ndarray], depth_m: np.ndarray, intr: Intrinsics,
                  geometry: GeometryConfig) -> dict[int, float]:
    out = {}
    for c, m in cmasks.items():
        loc = localize_3d(m, depth_m, intr, geometry)
        if loc.status == "success":
            out[c] = loc.depth_median_m
    return out


def execute(route: Route, depths: dict[int, float], candidates: set[int]) -> tuple[int | None, str]:
    """Return (candidate, status). Objects without a depth estimate cannot win and are reported."""
    if route.op in ("nearest", "farthest"):
        missing = candidates - set(depths)
        if not depths:
            return None, "no_depth"
        pick = min if route.op == "nearest" else max
        c = pick(depths, key=depths.get)
        return c, "ok" if not missing else f"ok_missing_depth:{len(missing)}"
    if route.op == "closer_of":
        if not set(route.objects) <= candidates:
            return None, "unknown_object"
        if not all(o in depths for o in route.objects):
            return None, "no_depth"
        return min(route.objects, key=depths.get), "ok"
    return None, "not_routed"
