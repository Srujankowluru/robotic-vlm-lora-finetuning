"""Build scene files for the YCB-Video BOP'19 test subset (cross-dataset evaluation only).

All 12 test videos go to the `test` split; no YCB-V frame is used for training or model
selection. Label images are written to $VLG_WORK/ycbv/labels (the dataset itself is untouched).

    python scripts/prepare_ycbv.py --config configs/ycbv.yaml
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool

import numpy as np
from PIL import Image

from vlg.config import PROJECT_ROOT, load_config, resolve_path
from vlg.data.scene import build_scene
from vlg.data.ycbv import YcbvFrame, discover_ycbv, load_ycbv_frame
from vlg.geometry.localize import GeometryConfig
from vlg.paths import dataset_root, work_dir
from vlg.utils import write_json, write_jsonl


def job(f: YcbvFrame, root, work, cfg) -> dict:
    rgb, depth, label, n_conflict = load_ycbv_frame(root, f)
    lab_rel = f"labels/{f.scene_id:06d}_{f.im_id:06d}.png"
    (work / lab_rel).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(label.astype(np.uint16)).save(work / lab_rel)
    meta = {"frame_id": f.frame_id, "subset": "YCBV", "location": "table", "view": "video",
            "category": "", "sequence": f"{f.scene_id:06d}", "frame_index": f.im_id, "sequence_length": None,
            "rgb": f.rgb, "depth": f.depth, "depth_scale_m": f.depth_scale_mm / 1000.0,
            "label": lab_rel, "label_in_work_dir": True, "pcd": None,
            "scene_group": f.scene_group, "sequence_id": f.scene_group, "split": "test"}
    scene = build_scene(f.frame_id, label, depth, f.intrinsics, cfg["data"]["support_labels"]["table"],
                        touch_px=cfg["data"]["touch_px"], geometry=GeometryConfig(**cfg["geometry"]), meta=meta)
    for o in scene.objects:
        k = o.instance_id - 1
        o.gt_position_camera_m = f.t_m[k]
        o.gt_n_points = -1
    d = scene.to_dict()
    d["gt_type"] = "object model origin from 6D pose (cam_t_m2c), not the visible surface"
    d["instance_obj_ids"] = {str(k + 1): f.obj_ids[k] for k in range(len(f.obj_ids))}
    d["instance_visib_fract"] = {str(k + 1): f.visib_fract[k] for k in range(len(f.obj_ids))}
    d["depth_stats"] = {"valid_fraction": float((depth > 0).mean())}
    d["mask_overlap_pixels_excluded"] = n_conflict
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ycbv.yaml"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root, work = dataset_root(cfg), work_dir(cfg)
    t0 = time.time()
    frames = discover_ycbv(root)
    with Pool(args.workers) as pool:
        scenes = list(pool.imap(partial(job, root=root, work=work, cfg=cfg), frames, chunksize=4))
    scenes = [s for s in scenes if s["objects"]]
    write_jsonl(work / "scenes" / "test.jsonl", scenes)
    intr = {f"scene_{f.scene_id:06d}": f.intrinsics.to_dict() for f in frames}
    stats = {"frames": len(scenes), "videos": len({s["meta"]["scene_group"] for s in scenes}),
             "mask_overlap_pixels_excluded": int(sum(s["mask_overlap_pixels_excluded"] for s in scenes)),
             "instances": sum(len(s["objects"]) for s in scenes),
             "objects_per_frame": dict(sorted(Counter(len(s["objects"]) for s in scenes).items())),
             "distinct_intrinsics": len({tuple(sorted(v.items())) for v in intr.values()}),
             "split": "all frames are cross-dataset test; split unit = video (BOP test scene id)"}
    write_json(resolve_path(cfg["data"]["metadata_dir"]) / "ycbv_subset_stats.json", stats)
    print(f"[ycbv] {stats} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
