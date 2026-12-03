"""Generate the task-conditioned question families: refer by colour, safest grasp region, object to move first.

    python scripts/generate_task_qa.py                    # all splits, OCID
    python scripts/generate_task_qa.py --splits val test

Writes <work>/qa/<split>_task.jsonl, gold grasp regions as PNGs under <work>/grasp_regions/, and
data/metadata/ocid_task_qa_stats.json. Existing candidate overlays are reused, so a task question
and an original question about the same frame show the same numbered image.

This only builds questions. No model has been trained or scored on them (docs/task_grounding.md).
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from vlg.config import PROJECT_ROOT, load_config, resolve_path
from vlg.data.ocid import read_label_image
from vlg.data.scene import scene_from_dict
from vlg.data.splits import SPLITS, check_no_leakage
from vlg.grounding.qa import TASK_GROUNDING_TASKS
from vlg.grounding.tasks import TaskGroundingConfig, TaskGroundingGenerator
from vlg.paths import dataset_root, work_dir
from vlg.utils import read_jsonl, write_json, write_jsonl
from vlg.visualization.overlay import assign_candidate_ids


def safe_name(frame_id: str) -> str:
    return frame_id.replace("/", "__")


def frame_job(d: dict, root: Path, work: Path, cfg: dict) -> tuple[list[dict], Counter]:
    scene = scene_from_dict(d)
    meta = d["meta"]
    label_base = work if meta.get("label_in_work_dir") else root
    label = read_label_image(label_base / meta["label"], normalize=not meta.get("label_in_work_dir"))
    rgb = np.asarray(Image.open(root / meta["rgb"]).convert("RGB"))
    depth = np.asarray(Image.open(root / meta["depth"])).astype(np.float32) * cfg["data"]["depth_scale_m"]
    cand = assign_candidate_ids([o.instance_id for o in scene.objects], scene.scene_id, cfg["seed"])
    masks = {c: label == i for c, i in cand.items()}
    gen = TaskGroundingGenerator(TaskGroundingConfig(), cfg["seed"])
    rows = []
    for q, region in gen.generate(scene, cand, masks, rgb, depth, support=meta["location"]):
        r = q.to_dict()
        r.update(split=meta["split"], scene_group=meta["scene_group"], sequence_id=meta["sequence_id"],
                 subset=meta["subset"], location=meta["location"], view=meta["view"], category=meta["category"],
                 frame_index=meta["frame_index"], n_objects=len(scene.objects),
                 image_overlay=f"overlays/{safe_name(scene.scene_id)}.png", image_rgb=meta["rgb"],
                 label_path=meta["label"], depth_path=meta["depth"], image_width=scene.width, image_height=scene.height,
                 target_touching=(scene.object(q.target_instance_id).touching if q.target_instance_id else None))
        if region is not None:
            rel = f"grasp_regions/{safe_name(scene.scene_id)}__{q.task}.png"
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((region * 255).astype(np.uint8)).save(work / rel)
            r["gold_region_png"] = rel
        rows.append(r)
    return rows, gen.skips


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ocid.yaml"))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root, work = dataset_root(cfg), work_dir(cfg, must_exist=True)
    stats: dict = {"per_split": {}, "skips": {}}
    all_rows = []
    for sp in args.splits:
        scenes = read_jsonl(work / "scenes" / f"{sp}.jsonl")
        rows, skips = [], Counter()
        with Pool(args.workers) as pool:
            for r, s in pool.imap(partial(frame_job, root=root, work=work, cfg=cfg), scenes, chunksize=4):
                rows += r
                skips += s
        write_jsonl(work / "qa" / f"{sp}_task.jsonl", rows)
        all_rows += rows
        stats["per_split"][sp] = {"frames": len(scenes), "questions": len(rows),
                                  "scene_groups": len({r["scene_group"] for r in rows}),
                                  "per_task": {t: sum(r["task"] == t for r in rows) for t in TASK_GROUNDING_TASKS},
                                  "colour_distribution": dict(sorted(Counter(r["variant"] for r in rows if r["task"] == "refer_color").items()))}
        stats["skips"][sp] = dict(sorted(skips.items()))
        print(f"[task_qa] {sp}: {len(rows)} questions from {len(scenes)} frames  {stats['per_split'][sp]['per_task']}")
    check_no_leakage(all_rows)
    stats["leakage_check"] = "passed: no scene group appears in more than one split"
    stats["note"] = "questions only; no model has been trained or evaluated on these families"
    write_json(resolve_path(cfg["data"]["metadata_dir"]) / "ocid_task_qa_stats.json", stats)


if __name__ == "__main__":
    main()
