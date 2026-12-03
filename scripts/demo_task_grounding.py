"""Three instructions about one image produce three different grounded outputs.

    python scripts/demo_task_grounding.py --split val --n 3                  # rule reference, CPU
    python scripts/demo_task_grounding.py --split val --mask-source depth_plane
    python scripts/demo_task_grounding.py --split val --adapter ~/vlg-runs/exp_b_r32/best   # GPU, model answers

Without --adapter the answers come from `RuleSelector`, the rules the questions were generated from.
That is a reference, not a model. With --adapter, the fine-tuned model answers; it has not been trained
on the grasp_region or access_first families, so expect those answers to be poor until it is.

Output: results/demo/task_grounding/<frame>/{refer,grasp,access}.png and summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from vlg.config import PROJECT_ROOT, load_config
from vlg.data.ocid import read_label_image
from vlg.data.scene import instance_masks
from vlg.geometry.camera import Intrinsics
from vlg.grounding.task_pipeline import RuleSelector, TaskGroundingPipeline
from vlg.grounding.tasks import ACCESS, GRASP, REFER, TaskGroundingConfig, describe_objects, find_blockers, unique_color
from vlg.paths import dataset_root, work_dir
from vlg.perception.segmentation import OracleProposer, make_proposer
from vlg.utils import read_jsonl, stable_seed, write_json


def pick_frames(scenes: list[dict], rgb_loader, n: int, seed: int) -> list[tuple[dict, str]]:
    """Frames where one colour names an object that is blocked by exactly one other object (so all three families apply)."""
    out = []
    order = np.random.default_rng(seed).permutation(len(scenes))
    cfg = TaskGroundingConfig()
    for i in order:
        s = scenes[int(i)]
        rgb, depth, label = rgb_loader(s)
        masks = instance_masks(label, s["support_labels"])
        if len(masks) < 3:
            continue
        cand = {k: k for k in masks}
        views = describe_objects(rgb, masks, cand, cfg)
        for c, o in views.items():
            if o.area >= cfg.min_object_area and unique_color(o, views, rgb, cfg):
                if len(find_blockers(o.mask, {k: m for k, m in masks.items() if k != c}, depth, cfg)) == 1:
                    out.append((s, o.color))
                    break
        if len(out) >= n:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "qwen3vl_4b_qlora.yaml"))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--mask-source", default="oracle", choices=["oracle", "depth_plane", "sam"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    root, work = dataset_root(cfg), work_dir(cfg, must_exist=True)
    scenes = read_jsonl(work / "scenes" / f"{args.split}.jsonl")

    def load(s):
        m = s["meta"]
        rgb = np.asarray(Image.open(root / m["rgb"]).convert("RGB"))
        depth = np.asarray(Image.open(root / m["depth"])).astype(np.float32) * cfg["data"]["depth_scale_m"]
        base = work if m.get("label_in_work_dir") else root
        return rgb, depth, read_label_image(base / m["label"], normalize=not m.get("label_in_work_dir"))

    if args.adapter:
        from vlg.grounding.pipeline import VLMSelector
        from vlg.models.vlm import load_adapter, load_model

        processor, model = load_model(cfg["model"])
        model = load_adapter(model, Path(args.adapter).expanduser())
        selector_for = lambda fam, color: VLMSelector(model, processor)          # noqa: E731
        source_note = f"fine-tuned model ({args.adapter})"
    else:
        selector_for = lambda fam, color: RuleSelector(fam, color)               # noqa: E731
        source_note = "rule reference (not a model)"
    proposer = OracleProposer([]) if args.mask_source == "oracle" else make_proposer(args.mask_source)
    out_root = PROJECT_ROOT / "results" / "demo" / "task_grounding"
    summary = []
    for s, color in pick_frames(scenes, load, args.n, stable_seed(cfg["seed"], "demo_task")):
        rgb, depth, label = load(s)
        intr = Intrinsics.from_dict(s["intrinsics"])
        if args.mask_source == "oracle":
            masks = instance_masks(label, s["support_labels"])
        else:
            masks = dict(enumerate(proposer.propose(rgb, depth, intr), start=1))
        frame_dir = out_root / s["scene_id"].replace("/", "__")
        frame_dir.mkdir(parents=True, exist_ok=True)
        tiles = []
        entry = {"scene": s["scene_id"], "color": color, "answers_from": source_note, "mask_source": args.mask_source, "outputs": {}}
        for fam, tag in ((REFER, "refer"), (GRASP, "grasp"), (ACCESS, "access")):
            pipe = TaskGroundingPipeline(selector_for(fam, color), mask_source=args.mask_source)
            out = pipe.run(fam, color, rgb, depth, intr, masks, s["scene_id"], s["meta"]["location"])
            Image.fromarray(out.visualization).save(frame_dir / f"{tag}.png")
            tiles.append(out.visualization)
            entry["outputs"][tag] = {k: out.result.get(k) for k in ("instruction", "raw_model_output", "status", "selected_instance_id",
                                                                    "position_camera_m", "point_uv", "point_inside_safe_region",
                                                                    "decision")}
        hh = min(t.shape[0] for t in tiles)
        Image.fromarray(np.concatenate([t[:hh] for t in tiles], axis=1)).save(frame_dir / "three_instructions.png")
        summary.append(entry)
        print(f"[demo] {s['scene_id']} ({color}): " + ", ".join(f"{t}={e['status']}" for t, e in entry["outputs"].items()))
    write_json(out_root / "summary.json", summary)


if __name__ == "__main__":
    main()
