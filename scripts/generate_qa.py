"""Render numbered candidate overlays and generate deterministic QA pairs for each split.

Inputs   $VLG_WORK/ocid/scenes/<split>.jsonl (from prepare_dataset.py)
Outputs  $VLG_WORK/<dataset>/overlays/<frame>.png, $VLG_WORK/<dataset>/qa/<split>.jsonl,
         data/metadata/<dataset>_qa_stats.json, results/figures/qa_examples_<dataset>/*.png

    python scripts/generate_qa.py                              # OCID
    python scripts/generate_qa.py --config configs/ycbv.yaml   # YCB-Video cross-dataset subset
"""

from __future__ import annotations

import argparse
import json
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
from vlg.grounding.qa import ALL_TASKS, QAConfig, QuestionGenerator
from vlg.paths import dataset_root, work_dir
from vlg.utils import read_jsonl, write_json, write_jsonl
from vlg.visualization.overlay import assign_candidate_ids, draw_candidates


def safe_name(frame_id: str) -> str:
    return frame_id.replace("/", "__")


def frame_job(d: dict, root: Path, work: Path, cfg: dict) -> tuple[list[dict], Counter]:
    scene = scene_from_dict(d)
    meta = d["meta"]
    label_base = work if meta.get("label_in_work_dir") else root
    label = read_label_image(label_base / meta["label"], normalize=not meta.get("label_in_work_dir"))
    rgb = np.asarray(Image.open(root / meta["rgb"]).convert("RGB"))
    cand = assign_candidate_ids([o.instance_id for o in scene.objects], scene.scene_id, cfg["seed"])
    masks = {c: label == i for c, i in cand.items()}
    ov = draw_candidates(rgb, masks, fill_alpha=cfg["overlay"]["fill_alpha"],
                         outline_px=cfg["overlay"]["outline_px"], tag_scale=cfg["overlay"]["tag_scale"])
    ov_rel = f"overlays/{safe_name(scene.scene_id)}.png"
    (work / ov_rel).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ov).save(work / ov_rel)
    gen = QuestionGenerator(QAConfig(**cfg["qa"]), cfg["seed"])
    items = gen.generate(scene, cand, support=meta["location"])
    rows = []
    for q in items:
        r = q.to_dict()
        r.update(split=meta["split"], scene_group=meta["scene_group"], sequence_id=meta["sequence_id"],
                 subset=meta["subset"], location=meta["location"], view=meta["view"], category=meta["category"],
                 frame_index=meta["frame_index"], n_objects=len(scene.objects),
                 image_overlay=ov_rel, image_rgb=meta["rgb"], label_path=meta["label"], depth_path=meta["depth"],
                 target_touching=(scene.object(q.target_instance_id).touching if q.target_instance_id else None))
        rows.append(r)
    return rows, gen.skips


def save_examples(rows: list[dict], work: Path, root: Path, out_dir: Path, n: int, seed: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for task in sorted(by_task):
        pool = by_task[task]
        for k, i in enumerate(rng.choice(len(pool), min(n, len(pool)), replace=False)):
            r = pool[i]
            img = Image.open(work / r["image_overlay"]) if r["image_kind"] == "overlay" else Image.open(root / r["image_rgb"])
            fig, ax = plt.subplots(figsize=(7, 5.6))
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(f"[{r['split']}] {r['scene_id']}\nQ: {r['question']}\nA: {r['answer_text']}", fontsize=7)
            fig.tight_layout()
            fig.savefig(out_dir / f"{task}_{k}.png", dpi=90)
            plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ocid.yaml"))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--examples-per-task", type=int, default=2)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    root = dataset_root(cfg)
    work = work_dir(cfg, must_exist=True)
    all_rows, stats = [], {"per_split": {}, "skips": {}}
    name = cfg["data"].get("dataset", "ocid")
    for sp in SPLITS:
        if not (work / "scenes" / f"{sp}.jsonl").exists():
            print(f"[qa] {sp}: no scenes file, skipped")
            continue
        scenes = read_jsonl(work / "scenes" / f"{sp}.jsonl")
        skips: Counter = Counter()
        rows: list[dict] = []
        with Pool(args.workers) as pool:
            for r, s in pool.imap(partial(frame_job, root=root, work=work, cfg=cfg), scenes, chunksize=4):
                rows += r
                skips += s
        write_jsonl(work / "qa" / f"{sp}.jsonl", rows)
        all_rows += rows
        sel = [r for r in rows if "selected_instance_id" in r["answer"]]
        stats["per_split"][sp] = {
            "frames": len(scenes), "questions": len(rows),
            "scene_groups": len({r["scene_group"] for r in rows}),
            "per_task": {t: sum(r["task"] == t for r in rows) for t in ALL_TASKS},
            "selected_id_distribution": dict(sorted(Counter(r["answer"]["selected_instance_id"] for r in sel).items())),
            "count_distribution": dict(sorted(Counter(r["answer"]["count"] for r in rows if r["task"] == "count").items())),
            "relation_distribution": dict(Counter(r["answer"]["relation"] for r in rows if "relation" in r["answer"])),
            "n_candidates_distribution": dict(sorted(Counter(len(r["candidates"]) for r in sel).items())),
        }
        stats["skips"][sp] = dict(sorted(skips.items()))
        print(f"[qa] {sp}: {stats['per_split'][sp]['questions']} questions from {len(scenes)} frames")
    check_no_leakage(all_rows)
    seen = {}
    for r in all_rows:
        if seen.setdefault(r["qa_id"], r["split"]) != r["split"]:
            raise AssertionError(f"qa_id {r['qa_id']} in two splits")
    stats["leakage_check"] = "passed: no scene group or qa_id appears in more than one split"
    stats["config"] = {"seed": cfg["seed"], "qa": cfg["qa"], "overlay": cfg["overlay"]}
    write_json(resolve_path(cfg["data"]["metadata_dir"]) / f"{name}_qa_stats.json", stats)
    save_examples(all_rows, work, root, PROJECT_ROOT / "results" / "figures" / f"qa_examples_{name}",
                  args.examples_per_task, cfg["seed"])
    print(json.dumps(stats["per_split"], indent=1)[:2000])


if __name__ == "__main__":
    main()
