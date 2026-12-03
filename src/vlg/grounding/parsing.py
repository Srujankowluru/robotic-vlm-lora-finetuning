"""Parse and validate VLM outputs. Invalid outputs are reported, never repaired into a guess."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass

_JSON_OBJ = re.compile(r"\{[^{}]*\}")
_RELATIONS = {"relative_lr": {"left", "right"}, "relative_ab": {"above", "below"}}


@dataclass
class ParsedOutput:
    status: str              # "ok" | "invalid_json" | "missing_key" | "wrong_type" | "invalid_id" | "invalid_value"
    value: int | str | tuple[float, float] | None
    raw: str
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict:
        return asdict(self)


def extract_json(text: str) -> dict | None:
    """First JSON object in the text (tolerates a ```json fence or surrounding words)."""
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    for m in _JSON_OBJ.finditer(text):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def parse_output(raw: str, key: str, valid_ids: set[int] | None = None, task: str | None = None,
                 max_count: int = 100, image_size: tuple[int, int] | None = None) -> ParsedOutput:
    obj = extract_json(raw)
    if obj is None:
        return ParsedOutput("invalid_json", None, raw, "no JSON object found")
    if key not in obj:
        return ParsedOutput("missing_key", None, raw, f"expected key {key!r}, got {sorted(obj)}")
    v = obj[key]
    if key == "grasp_point":
        ok = (isinstance(v, list) and len(v) == 2
              and all(isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) for c in v))
        if not ok:
            return ParsedOutput("wrong_type", None, raw, f"grasp_point must be [x, y] numbers, got {v!r}")
        point = (float(v[0]), float(v[1]))
        if image_size is not None and not (0 <= point[0] < image_size[0] and 0 <= point[1] < image_size[1]):
            return ParsedOutput("invalid_value", point, raw, f"grasp_point {point} outside the {image_size[0]}x{image_size[1]} image")
        return ParsedOutput("ok", point, raw)
    if key in ("selected_instance_id", "count"):
        if isinstance(v, bool) or not (isinstance(v, int) or (isinstance(v, str) and v.strip().isdigit())):
            return ParsedOutput("wrong_type", None, raw, f"{key} must be an integer, got {v!r}")
        v = int(v)
        if key == "selected_instance_id" and valid_ids is not None and v not in valid_ids:
            return ParsedOutput("invalid_id", v, raw, f"id {v} is not one of the candidates {sorted(valid_ids)}")
        if key == "count" and not 0 <= v <= max_count:
            return ParsedOutput("invalid_value", v, raw, f"count {v} out of range")
        return ParsedOutput("ok", v, raw)
    if key == "relation":
        if not isinstance(v, str):
            return ParsedOutput("wrong_type", None, raw, f"relation must be a string, got {v!r}")
        v = v.strip().lower()
        allowed = _RELATIONS.get(task or "", {"left", "right", "above", "below"})
        if v not in allowed:
            return ParsedOutput("invalid_value", v, raw, f"relation {v!r} not in {sorted(allowed)}")
        return ParsedOutput("ok", v, raw)
    raise ValueError(f"unknown answer key {key}")
