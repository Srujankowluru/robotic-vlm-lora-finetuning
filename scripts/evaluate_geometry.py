"""Evaluate mask + depth 3D localisation against dataset ground truth (no VLM involved).

OCID: ground truth = mean of the object's labelled points in the organised point cloud (.pcd);
      estimate = depth PNG + pinhole intrinsics fitted on *train* frames, on held-out frames.
YCB-V: ground truth = object model origin from the 6D pose (inside the object, so a surface
      estimate is biased towards the camera by roughly the object's half-depth).

Methods compared on identical instances: robust (median of MAD-inlier back-projected mask
pixels), mean (mean of all valid back-projected mask pixels), centroid_pixel (depth at the
rounded 2D centroid). Robustness: the same comparison with injected invalid depth and with
injected foreground outliers (simulated occluding edge).

    python scripts/evaluate_geometry.py --split test
    python scripts/evaluate_geometry.py --config configs/ycbv.yaml --split test
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
from multiprocessing import Pool

import numpy as np
from PIL import Image

from vlg.config import PROJECT_ROOT, load_config
from vlg.data.ocid import read_label_image
from vlg.data.scene import scene_from_dict
from vlg.evaluation.metrics import error_stats_m
from vlg.geometry.camera import Intrinsics, backproject
from vlg.geometry.localize import GeometryConfig, localize_3d, localize_centroid_pixel, valid_depth
from vlg.paths import dataset_root, work_dir
from vlg.utils import read_jsonl, stable_seed, write_json

from vlg.geometry.corrupt import CORRUPTIONS, corrupt_depth

DEPTH_BINS = [(0.0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 10.0)]


def mean_estimate(mask, depth, intr, g: GeometryConfig):
    sel = mask & valid_depth(depth, g)
    if sel.sum() < g.min_valid_pixels:
        return None
    vs, us = np.nonzero(sel)
    return backproject(us, vs, depth[sel], intr).mean(axis=0)


def frame_job(d: dict, root, work, cfg) -> list[dict]:
    s = scene_from_dict(d)
    if s.intrinsics is None:
        return []
    intr = Intrinsics.from_dict(s.intrinsics)
    meta = d["meta"]
    g = GeometryConfig(**cfg["geometry"])
    label = read_label_image((work if meta.get("label_in_work_dir") else root) / meta["label"],
                             normalize=not meta.get("label_in_work_dir"))
    depth = np.asarray(Image.open(root / meta["depth"])).astype(np.float32) * np.float32(meta["depth_scale_m"])
    out = []
    for o in s.objects:
        if o.gt_position_camera_m is None:
            continue
        gt = np.array(o.gt_position_camera_m)
        mask = label == o.instance_id
        if not mask.any():
            continue
        rec = {"scene_group": meta["scene_group"], "view": meta["view"], "subset": meta["subset"],
               "instance_id": o.instance_id, "mask_area": o.mask_area, "touching": o.touching, "gt_z": float(gt[2])}
        for cname, spec in CORRUPTIONS.items():
            dd = depth if spec is None else corrupt_depth(depth, mask, spec[0], spec[1],
                                                    stable_seed(cfg["seed"], s.scene_id, o.instance_id, cname))
            r = localize_3d(mask, dd, intr, g)
            rec[f"{cname}:robust"] = float(np.linalg.norm(np.array(r.position_camera_m) - gt)) if r.status == "success" else None
            m = mean_estimate(mask, dd, intr, g)
            rec[f"{cname}:mean"] = float(np.linalg.norm(m - gt)) if m is not None else None
            c = localize_centroid_pixel(mask, dd, intr, g)
            rec[f"{cname}:centroid_pixel"] = float(np.linalg.norm(np.array(c.position_camera_m) - gt)) if c.status == "success" else None
            if cname == "clean" and r.status == "success":
                rec["robust_signed_dz"] = float(r.position_camera_m[2] - gt[2])
        out.append(rec)
    return out


def summarize(rows: list[dict]) -> dict:
    out = {"n_instances": len(rows), "n_scene_groups": len({r["scene_group"] for r in rows})}
    for cname in CORRUPTIONS:
        for meth in ("robust", "mean", "centroid_pixel"):
            vals = [r[f"{cname}:{meth}"] for r in rows]
            ok = np.array([v for v in vals if v is not None])
            out[f"{cname}:{meth}"] = {**error_stats_m(ok), "rejected_or_failed": sum(v is None for v in vals)}
    by_bin = {}
    for lo, hi in DEPTH_BINS:
        sub = [r["clean:robust"] for r in rows if lo <= r["gt_z"] < hi and r["clean:robust"] is not None]
        by_bin[f"{lo}-{hi} m"] = error_stats_m(np.array(sub))
    out["clean:robust_by_gt_depth"] = by_bin
    for key in ("touching", "view"):
        grp = defaultdict(list)
        for r in rows:
            if r["clean:robust"] is not None:
                grp[str(r[key])].append(r["clean:robust"])
        out[f"clean:robust_by_{key}"] = {k: error_stats_m(np.array(v)) for k, v in sorted(grp.items())}
    dz = np.array([r["robust_signed_dz"] for r in rows if r.get("robust_signed_dz") is not None])
    if len(dz):
        out["clean:robust_signed_dz_mm"] = {"mean": float(dz.mean() * 1000), "median": float(np.median(dz) * 1000)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ocid.yaml"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root, work = dataset_root(cfg), work_dir(cfg, must_exist=True)
    scenes = read_jsonl(work / "scenes" / f"{args.split}.jsonl")
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.imap(partial(frame_job, root=root, work=work, cfg=cfg), scenes, chunksize=4) for r in rs]
    name = cfg["data"]["dataset"]
    gt_def = ("mean of labelled organised-point-cloud points (OCID .pcd)" if name == "ocid"
              else "6D-pose translation cam_t_m2c (object model origin, inside the object)")
    report = {"dataset": name, "split": args.split, "ground_truth": gt_def,
              "intrinsics": "fitted on OCID train-split point clouds" if name == "ocid" else "dataset cam_K",
              "masks": "ground-truth instance masks", "geometry_config": cfg["geometry"], **summarize(rows)}
    write_json(args.out or PROJECT_ROOT / "results" / "reports" / f"geometry_{name}_{args.split}.json", report)
    c = report["clean:robust"]
    print(f"[geometry] {name}/{args.split}: n={c['n']} median={c.get('median_mm', float('nan')):.1f} mm "
          f"p90={c.get('p90_mm', float('nan')):.1f} mm rejected={c['rejected_or_failed']}")


if __name__ == "__main__":
    main()
