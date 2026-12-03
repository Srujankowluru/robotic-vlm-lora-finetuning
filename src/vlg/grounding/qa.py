"""Deterministic question generation from verified instance geometry.

Every question is answered by a geometric rule over ground-truth masks and depth. A question
is emitted only when its rule has a clear winner (a margin over the runner-up), otherwise it is
skipped and the skip is counted. No colour, category or object-name questions are generated,
because OCID label images carry instance ids only.

Image-space directions are those of the image as displayed: "left" = smaller u, "top" =
smaller v. Positions use the mask centroid (mean pixel), depths use the robust median depth.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

from vlg.data.scene import Scene, SceneObject
from vlg.utils import stable_seed

SELECTION_TASKS = ("extreme", "closest_center", "closest_corner", "neighbor", "depth_extreme", "depth_pair")
RELATION_TASKS = ("relative_lr", "relative_ab")
COUNT_TASKS = ("count",)
ALL_TASKS = COUNT_TASKS + ("extreme", "relative_lr", "relative_ab", "closest_center", "closest_corner",
                           "neighbor", "depth_extreme", "depth_pair")

ANSWER_KEY = {**{t: "selected_instance_id" for t in SELECTION_TASKS},
              **{t: "relation" for t in RELATION_TASKS}, "count": "count"}
# Task-conditioned instruction families (vlg.grounding.tasks). They are scored with the same
# machinery but are not part of ALL_TASKS, so the original question sets are unchanged.
TASK_GROUNDING_TASKS = ("refer_color", "grasp_region", "access_first")
ANSWER_KEY.update({"refer_color": "selected_instance_id", "access_first": "selected_instance_id",
                   "grasp_region": "grasp_point"})

FORMAT_HINT = {
    "selected_instance_id": 'Respond with JSON only: {"selected_instance_id": <number>}',
    "relation": 'Respond with JSON only: {"relation": "<%s>"}',
    "count": 'Respond with JSON only: {"count": <number>}',
    "grasp_point": 'Respond with JSON only: {"grasp_point": [<x>, <y>]} in pixel coordinates of the image '
                   '(x to the right, y downward)',
}


@dataclass
class QAConfig:
    questions_per_frame: int = 4
    tasks: tuple[str, ...] = ALL_TASKS
    min_answer_area: int = 300          # an answer/reference object must be at least this visible
    min_count_area: int = 300           # count questions need every instance at least this visible
    min_objects_selection: int = 2
    extreme_margin_px: float = 20.0
    relation_margin_px: float = 40.0
    closest_margin_px: float = 15.0
    neighbor_min_offset_px: float = 20.0
    neighbor_margin_px: float = 15.0
    depth_margin_m: float = 0.03
    depth_pair_margin_m: float = 0.05


@dataclass
class QAItem:
    qa_id: str
    scene_id: str
    task: str
    variant: str
    image_kind: str          # "overlay" (numbered candidates) or "rgb" (plain image)
    question: str
    prompt: str
    answer: dict             # e.g. {"selected_instance_id": 3}
    answer_text: str         # canonical JSON string used as the training target
    candidates: dict         # {candidate_id: dataset instance_id}
    target_instance_id: int | None
    provenance: dict

    def to_dict(self) -> dict:
        d = asdict(self)
        d["candidates"] = {str(k): v for k, v in self.candidates.items()}
        return d


def answer_to_text(answer: dict) -> str:
    (k, v), = answer.items()
    return '{"%s": %s}' % (k, f'"{v}"' if isinstance(v, str) else int(v))


def build_prompt(task: str, question: str, support: str, image_kind: str) -> str:
    key = ANSWER_KEY[task]
    hint = FORMAT_HINT[key]
    if key == "relation":
        hint = hint % ("left|right" if task == "relative_lr" else "above|below")
    if image_kind == "overlay":
        ctx = f"This is a real photo of objects on a {support}. Each object is outlined and tagged with a number."
    else:
        ctx = f"This is a real photo of objects on a {support}."
    return f"{ctx} {question} {hint}"


_T = {
    "count": ["How many objects are on the {support}?", "Count the objects placed on the {support}.",
              "How many separate objects can you see on the {support}?"],
    "extreme": ["Which object is the {word} in the image?", "Select the {word} object.",
                "Which numbered object is {word} in the picture?"],
    "relative_lr": ["Is object {a} to the left or to the right of object {b} in the image?",
                    "In the image, is object {a} left or right of object {b}?"],
    "relative_ab": ["Is object {a} above or below object {b} in the image?",
                    "In the image, is object {a} higher or lower than object {b}? Answer above or below."],
    "closest_center": ["Which object is closest to the center of the image?",
                       "Select the object nearest the image center."],
    "closest_corner": ["Which object is closest to the {corner} corner of the image?",
                       "Select the object nearest the {corner} corner of the picture."],
    "neighbor": ["Which object is the nearest neighbour to the {side} of object {ref}?",
                 "Select the object closest to object {ref} on its {side} side in the image."],
    "depth_extreme": ["Which object is {word} the camera?", "Select the object that is {word} the camera."],
    "depth_pair": ["Which is closer to the camera, object {a} or object {b}?",
                   "Of objects {a} and {b}, which one is nearer to the camera?"],
}

_EXTREME = {"leftmost": (0, min), "rightmost": (0, max), "topmost": (1, min), "bottommost": (1, max)}
_CORNERS = {"top-left": (0, 0), "top-right": (1, 0), "bottom-left": (0, 1), "bottom-right": (1, 1)}


def _margin_winner(values: dict[int, float], pick) -> tuple[int, float] | None:
    """Winner under `pick` (min or max) and its margin over the runner-up."""
    if len(values) < 2:
        return None
    order = sorted(values.items(), key=lambda kv: kv[1], reverse=pick is max)
    return order[0][0], abs(order[0][1] - order[1][1])


class QuestionGenerator:
    def __init__(self, cfg: QAConfig, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.skips: Counter = Counter()

    # ------------------------------------------------------------------ candidates per task
    def _count(self, s, objs, cand, support):
        cfg = self.cfg
        if not objs:
            self.skips["count:no_objects"] += 1
            return []
        if min(o.mask_area for o in objs.values()) < cfg.min_count_area:
            self.skips["count:small_instance"] += 1
            return []
        return [dict(variant="count", image_kind="rgb", answer={"count": len(objs)}, target=None,
                     fmt={}, values={})]

    def _extreme(self, s, objs, cand, support):
        out = []
        for word, (axis, pick) in _EXTREME.items():
            vals = {c: o.centroid_2d[axis] for c, o in objs.items()}
            w = _margin_winner(vals, pick)
            if w is None:
                continue
            if w[1] < self.cfg.extreme_margin_px or objs[w[0]].mask_area < self.cfg.min_answer_area:
                self.skips[f"extreme:{word}:ambiguous"] += 1
                continue
            out.append(dict(variant=word, answer={"selected_instance_id": w[0]}, target=w[0],
                            fmt={"word": word}, values={"margin_px": w[1]}))
        return out

    def _relative(self, s, objs, cand, support, axis):
        task = "relative_lr" if axis == 0 else "relative_ab"
        words = ("left", "right") if axis == 0 else ("above", "below")
        out = []
        ids = sorted(objs)
        for a in ids:
            for b in ids:
                if a == b:
                    continue
                oa, ob = objs[a], objs[b]
                if min(oa.mask_area, ob.mask_area) < self.cfg.min_answer_area:
                    continue
                d = oa.centroid_2d[axis] - ob.centroid_2d[axis]
                if abs(d) < self.cfg.relation_margin_px:
                    self.skips[f"{task}:ambiguous"] += 1
                    continue
                rel = words[0] if d < 0 else words[1]
                out.append(dict(variant=rel, answer={"relation": rel}, target=a, fmt={"a": a, "b": b},
                                values={"delta_px": d}, refs=[a, b]))
        return out

    def _closest_point(self, objs, point, task, variant, fmt):
        vals = {c: math.dist(o.centroid_2d, point) for c, o in objs.items()}
        w = _margin_winner(vals, min)
        if w is None:
            return []
        if w[1] < self.cfg.closest_margin_px or objs[w[0]].mask_area < self.cfg.min_answer_area:
            self.skips[f"{task}:ambiguous"] += 1
            return []
        return [dict(variant=variant, answer={"selected_instance_id": w[0]}, target=w[0], fmt=fmt,
                     values={"margin_px": w[1], "point": list(point)})]

    def _closest_center(self, s, objs, cand, support):
        return self._closest_point(objs, ((s.width - 1) / 2, (s.height - 1) / 2), "closest_center", "center", {})

    def _closest_corner(self, s, objs, cand, support):
        out = []
        for name, (cx, cy) in _CORNERS.items():
            pt = (cx * (s.width - 1), cy * (s.height - 1))
            out += self._closest_point(objs, pt, "closest_corner", name, {"corner": name})
        return out

    def _neighbor(self, s, objs, cand, support):
        out = []
        for ref, oref in objs.items():
            if oref.mask_area < self.cfg.min_answer_area:
                continue
            for side, sign in (("left", -1), ("right", 1)):
                vals = {c: math.dist(o.centroid_2d, oref.centroid_2d) for c, o in objs.items()
                        if c != ref and sign * (o.centroid_2d[0] - oref.centroid_2d[0]) >= self.cfg.neighbor_min_offset_px}
                if not vals:
                    continue
                order = sorted(vals.items(), key=lambda kv: kv[1])
                margin = order[1][1] - order[0][1] if len(order) > 1 else float("inf")
                if margin < self.cfg.neighbor_margin_px or objs[order[0][0]].mask_area < self.cfg.min_answer_area:
                    self.skips["neighbor:ambiguous"] += 1
                    continue
                # objects just inside the offset band would make the side itself ambiguous
                near_band = [c for c, o in objs.items() if c != ref and
                             0 <= sign * (o.centroid_2d[0] - oref.centroid_2d[0]) < self.cfg.neighbor_min_offset_px
                             and math.dist(o.centroid_2d, oref.centroid_2d) <= order[0][1] + self.cfg.neighbor_margin_px]
                if near_band:
                    self.skips["neighbor:side_ambiguous"] += 1
                    continue
                out.append(dict(variant=side, answer={"selected_instance_id": order[0][0]}, target=order[0][0],
                                fmt={"side": side, "ref": ref}, values={"margin_px": margin}, refs=[ref]))
        return out

    def _depths(self, objs):
        d = {c: o.depth.get("depth_median_m") for c, o in objs.items()}
        if any(v is None for v in d.values()):
            return None
        return d

    def _depth_extreme(self, s, objs, cand, support):
        d = self._depths(objs)
        if d is None:
            self.skips["depth_extreme:missing_depth"] += 1
            return []
        out = []
        for word, pick in (("closest to", min), ("farthest from", max)):
            w = _margin_winner(d, pick)
            if w is None:
                continue
            if w[1] < self.cfg.depth_margin_m or objs[w[0]].mask_area < self.cfg.min_answer_area:
                self.skips["depth_extreme:ambiguous"] += 1
                continue
            out.append(dict(variant="nearest" if pick is min else "farthest", answer={"selected_instance_id": w[0]},
                            target=w[0], fmt={"word": word}, values={"margin_m": w[1]}))
        return out

    def _depth_pair(self, s, objs, cand, support):
        d = self._depths(objs)
        if d is None:
            self.skips["depth_pair:missing_depth"] += 1
            return []
        out = []
        ids = sorted(objs)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if min(objs[a].mask_area, objs[b].mask_area) < self.cfg.min_answer_area:
                    continue
                if abs(d[a] - d[b]) < self.cfg.depth_pair_margin_m:
                    self.skips["depth_pair:ambiguous"] += 1
                    continue
                win = a if d[a] < d[b] else b
                out.append(dict(variant="pair", answer={"selected_instance_id": win}, target=win,
                                fmt={"a": a, "b": b}, values={"depth_a_m": d[a], "depth_b_m": d[b]}, refs=[a, b]))
        return out

    # ------------------------------------------------------------------ main entry
    def generate(self, scene: Scene, candidates: dict[int, int], support: str) -> list[QAItem]:
        """Questions for one frame. `candidates` maps candidate number -> dataset instance id."""
        cfg = self.cfg
        by_inst = {o.instance_id: o for o in scene.objects}
        objs: dict[int, SceneObject] = {c: by_inst[i] for c, i in candidates.items()}
        rng = np.random.default_rng(stable_seed(self.seed, scene.scene_id, "qa"))
        builders = {
            "count": self._count, "extreme": self._extreme,
            "relative_lr": lambda *a: self._relative(*a, axis=0), "relative_ab": lambda *a: self._relative(*a, axis=1),
            "closest_center": self._closest_center, "closest_corner": self._closest_corner,
            "neighbor": self._neighbor, "depth_extreme": self._depth_extreme, "depth_pair": self._depth_pair,
        }
        pools = {}
        for task in cfg.tasks:
            if task != "count" and len(objs) < cfg.min_objects_selection:
                continue
            items = builders[task](scene, objs, candidates, support)
            if items:
                pools[task] = items
        tasks = [t for t in cfg.tasks if t in pools]
        tasks = [tasks[i] for i in rng.permutation(len(tasks))][:cfg.questions_per_frame]
        out = []
        for task in sorted(tasks, key=cfg.tasks.index):
            pool = pools[task]
            if task in RELATION_TASKS:   # balance the two answers
                by_ans = {}
                for it in pool:
                    by_ans.setdefault(it["variant"], []).append(it)
                pool = by_ans[sorted(by_ans)[int(rng.integers(len(by_ans)))]]
            it = pool[int(rng.integers(len(pool)))]
            templates = _T[task]
            question = templates[int(rng.integers(len(templates)))].format(support=support, **it["fmt"])
            kind = it.get("image_kind", "overlay")
            out.append(QAItem(
                qa_id=f"{scene.scene_id}#{task}:{it['variant']}", scene_id=scene.scene_id, task=task,
                variant=it["variant"], image_kind=kind, question=question,
                prompt=build_prompt(task, question, support, kind), answer=it["answer"],
                answer_text=answer_to_text(it["answer"]), candidates=dict(candidates),
                target_instance_id=candidates[it["target"]] if it["target"] is not None else None,
                provenance={"rule": task, "variant": it["variant"], "refs": it.get("refs", []),
                            **{k: v for k, v in it["values"].items()},
                            "source": "dataset instance masks + depth map"}))
        return out
