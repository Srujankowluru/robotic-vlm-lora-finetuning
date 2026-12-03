"""Render the colour-coded depth images used by the depth-input variant (Phase 2, variant B).

For every frame that has questions, writes two images under the work directory:
    depth_overlays/<frame>.png   depth colour map with the same numbered outlines as the RGB overlay
    depth_plain/<frame>.png      depth colour map without outlines (paired with plain-RGB count questions)

Candidate numbers are recomputed with the same seeded assignment as generate_qa.py and checked
against the stored QA rows, so a number marks the same object in both images.

    python scripts/render_depth_images.py
    python scripts/render_depth_images.py --config configs/ycbv.yaml
"""

from __future__ import annotations

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from vlg.config import PROJECT_ROOT, load_config
from vlg.data.ocid import read_label_image
from vlg.data.splits import SPLITS
from vlg.paths import dataset_root, work_dir
from vlg.utils import read_jsonl
from vlg.visualization.depth import colorize_depth
from vlg.visualization.overlay import assign_candidate_ids, draw_candidates


def safe_name(frame_id: str) -> str:
    return frame_id.replace("/", "__")


def render(scene: dict, root: Path, work: Path, cfg: dict, qa_cand: dict[str, dict]) -> str:
    meta, dcfg, ocfg = scene["meta"], cfg["depth_image"], cfg["overlay"]
    cand = assign_candidate_ids([o["instance_id"] for o in scene["objects"]], scene["scene_id"], cfg["seed"])
    stored = qa_cand.get(scene["scene_id"])
    if stored is not None and {int(k): v for k, v in stored.items()} != cand:
        raise AssertionError(f"{scene['scene_id']}: candidate numbering differs from the QA file")
    label_base = work if meta.get("label_in_work_dir") else root
    label = read_label_image(label_base / meta["label"], normalize=not meta.get("label_in_work_dir"))
    depth = np.asarray(Image.open(root / meta["depth"])).astype(np.float32) * np.float32(meta["depth_scale_m"])
    dimg = colorize_depth(depth, dcfg["near_m"], dcfg["far_m"], dcfg["cmap"])
    name = f"{safe_name(scene['scene_id'])}.png"
    for sub in ("depth_overlays", "depth_plain"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    Image.fromarray(dimg).save(work / "depth_plain" / name)
    ov = draw_candidates(dimg, {c: label == i for c, i in cand.items()}, fill_alpha=0.0,
                         outline_px=ocfg["outline_px"], tag_scale=ocfg["tag_scale"],
                         outline_color=tuple(dcfg["outline_rgb"]))
    Image.fromarray(ov).save(work / "depth_overlays" / name)
    return name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ocid.yaml"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root, work = dataset_root(cfg), work_dir(cfg, must_exist=True)
    for sp in SPLITS:
        if not (work / "scenes" / f"{sp}.jsonl").exists():
            continue
        qa_cand = {}
        for q in read_jsonl(work / "qa" / f"{sp}.jsonl"):
            qa_cand.setdefault(q["scene_id"], q["candidates"])
        scenes = [s for s in read_jsonl(work / "scenes" / f"{sp}.jsonl") if s["scene_id"] in qa_cand]
        with Pool(args.workers) as pool:
            n = sum(1 for _ in pool.imap(partial(render, root=root, work=work, cfg=cfg, qa_cand=qa_cand),
                                         scenes, chunksize=4))
        print(f"[depth] {sp}: {n} frames -> {work / 'depth_overlays'}")


if __name__ == "__main__":
    main()
