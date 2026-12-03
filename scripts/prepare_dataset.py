"""Build the OCID frame index, scene-grouped splits, fitted intrinsics and per-frame scene files.

Outputs
  data/metadata/ocid_splits.json        scene group -> split, with counts (version-controlled)
  data/metadata/ocid_intrinsics.json    per-view pinhole fit from train-split point clouds
  $VLG_WORK/ocid/scenes/<split>.jsonl   one scene representation per frame

    python scripts/prepare_dataset.py                       # all frames
    python scripts/prepare_dataset.py --max-groups-per-stratum 2   # small first subset
"""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from functools import partial
from multiprocessing import Pool

import numpy as np

from vlg.config import PROJECT_ROOT, load_config, resolve_path
from vlg.data.ocid import FrameRecord, discover_frames, load_frame
from vlg.data.pcd import read_pcd
from vlg.data.scene import build_scene
from vlg.data.splits import SPLITS, assign_splits, check_no_leakage
from vlg.geometry.camera import Intrinsics, fit_intrinsics_from_organized_cloud
from vlg.geometry.localize import GeometryConfig
from vlg.paths import dataset_root, work_dir
from vlg.utils import read_json, write_json, write_jsonl


def stratum(f: FrameRecord, keys: list[str]) -> str:
    return "/".join(getattr(f, k) for k in keys)


def pcd_xyz_label(path):
    pc = read_pcd(path)
    xyz = np.stack([pc.fields[k].astype(np.float64) for k in ("x", "y", "z")], -1)
    lab = pc.fields.get("label")
    return xyz, (lab.astype(np.int64) if lab is not None else None)


def fit_view_intrinsics(root, frames: list[FrameRecord], n_per_view: int, seed: int) -> dict:
    out = {}
    for view in sorted({f.view for f in frames}):
        cand = [f for f in frames if f.view == view and f.pcd]
        rng = np.random.default_rng(seed)
        pick = [cand[i] for i in rng.choice(len(cand), min(n_per_view, len(cand)), replace=False)]
        fits = []
        for f in pick:
            xyz, _ = pcd_xyz_label(root / f.pcd)
            fit = fit_intrinsics_from_organized_cloud(xyz, source=f"fit:{f.frame_id}")
            fits.append(fit)
        arr = np.array([[ft.intrinsics.fx, ft.intrinsics.fy, ft.intrinsics.cx, ft.intrinsics.cy] for ft in fits])
        med = np.median(arr, axis=0)
        w, h = fits[0].intrinsics.width, fits[0].intrinsics.height
        out[view] = {
            "fx": float(med[0]), "fy": float(med[1]), "cx": float(med[2]), "cy": float(med[3]),
            "width": w, "height": h,
            "source": f"least-squares pinhole fit to {len(fits)} train-split organised point clouds ({view} camera)",
            "n_frames": len(fits),
            "spread_max_minus_min": {k: float(arr[:, i].max() - arr[:, i].min()) for i, k in enumerate(("fx", "fy", "cx", "cy"))},
            "rms_px_u_max": float(max(ft.rms_px_u for ft in fits)),
            "rms_px_v_max": float(max(ft.rms_px_v for ft in fits)),
            "max_abs_residual_px": float(max(ft.max_px for ft in fits)),
            "frames": [f.frame_id for f in pick],
        }
    return out


def process_frame(f: FrameRecord, root, cfg: dict, intr_by_view: dict, split: str) -> dict:
    fd = load_frame(root, f, cfg["data"]["depth_scale_m"])
    support = cfg["data"]["support_labels"][f.location]
    intr = Intrinsics.from_dict(intr_by_view[f.view]) if f.view in intr_by_view else None
    # The cloud is organised and pixel-aligned with the PNG (z agrees to < 1 mm). Its own label
    # channel is shifted relative to the PNG, so the PNG mask indexes the cloud.
    gt_xyz = pcd_xyz_label(root / f.pcd)[0] if f.pcd else None
    scene = build_scene(f.frame_id, fd.label, fd.depth_m, intr, support,
                        min_instance_area=cfg["data"]["min_instance_area"], touch_px=cfg["data"]["touch_px"],
                        geometry=GeometryConfig(**cfg["geometry"]), gt_xyz=gt_xyz,
                        meta={**f.to_dict(), "split": split, "depth_scale_m": cfg["data"]["depth_scale_m"]})
    d = scene.to_dict()
    d["depth_stats"] = {"valid_fraction": float((fd.depth_m > 0).mean()),
                        "median_m": float(np.median(fd.depth_m[fd.depth_m > 0])) if (fd.depth_m > 0).any() else None}
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ocid.yaml"))
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--max-groups-per-stratum", type=int, default=None,
                    help="keep only the first N scene groups of each stratum per split (small subset)")
    ap.add_argument("--intrinsics-frames", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    root = dataset_root(cfg)
    work = work_dir(cfg)
    meta_dir = resolve_path(cfg["data"]["metadata_dir"])
    t0 = time.time()

    frames = discover_frames(root)
    unknown = {f.location for f in frames} - set(cfg["data"]["support_labels"])
    if unknown:
        raise SystemExit(f"no support_labels configured for locations {unknown}")

    # ------------------------------------------------------------ splits (all scene groups, fixed seed)
    split_path = meta_dir / "ocid_splits.json"
    strata = defaultdict(set)
    for f in frames:
        strata[stratum(f, cfg["splits"]["stratify_by"])].add(f.scene_group)
    assignment = assign_splits({k: sorted(v) for k, v in strata.items()}, cfg["splits"]["fractions"], cfg["seed"])
    if split_path.exists():
        prev = read_json(split_path)["assignment"]
        if prev != assignment:
            raise SystemExit(f"{split_path} differs from the recomputed split; delete it deliberately to regenerate")
    rows = [{"scene_group": f.scene_group, "split": assignment[f.scene_group]} for f in frames]
    check_no_leakage(rows)

    # ------------------------------------------------------------ frame selection
    keep_groups = set(assignment)
    if args.max_groups_per_stratum:
        keep_groups = set()
        for s, gs in strata.items():
            for sp in SPLITS:
                keep_groups |= set(sorted(g for g in gs if assignment[g] == sp)[:args.max_groups_per_stratum])
    selected = [f for f in frames if f.scene_group in keep_groups]

    # ------------------------------------------------------------ intrinsics from train split only
    train_frames = [f for f in frames if assignment[f.scene_group] == "train"]
    intr_by_view = fit_view_intrinsics(root, train_frames, args.intrinsics_frames, cfg["seed"])
    write_json(meta_dir / "ocid_intrinsics.json", intr_by_view)
    for v, d in intr_by_view.items():
        print(f"[prepare] intrinsics {v}: fx={d['fx']:.3f} fy={d['fy']:.3f} cx={d['cx']:.3f} cy={d['cy']:.3f} "
              f"rms<= {max(d['rms_px_u_max'], d['rms_px_v_max']):.4f}px spread={d['spread_max_minus_min']}")

    # ------------------------------------------------------------ scenes
    by_split = defaultdict(list)
    with Pool(args.workers) as pool:
        jobs = [(f, assignment[f.scene_group]) for f in selected]
        fn = partial(_job, root=root, cfg=cfg, intr_by_view=intr_by_view)
        for i, d in enumerate(pool.imap(fn, jobs, chunksize=4)):
            by_split[d["meta"]["split"]].append(d)
            if (i + 1) % 200 == 0:
                print(f"[prepare] {i + 1}/{len(jobs)} frames ({time.time() - t0:.0f}s)")
    stats = {}
    for sp in SPLITS:
        rows = sorted(by_split[sp], key=lambda d: d["scene_id"])
        n_obj = [len(d["objects"]) for d in rows]
        rows_nonempty = [d for d in rows if len(d["objects"]) >= cfg["data"]["min_objects_in_frame"]]
        write_jsonl(work / "scenes" / f"{sp}.jsonl", rows_nonempty)
        stats[sp] = {
            "scene_groups": len({d["meta"]["scene_group"] for d in rows}),
            "sequences": len({d["meta"]["sequence_id"] for d in rows}),
            "frames_total": len(rows), "frames_with_objects": len(rows_nonempty),
            "instances": int(sum(n_obj)),
            "frames_by_subset": dict(Counter(d["meta"]["subset"] for d in rows_nonempty)),
            "instances_3d_success": int(sum(o["depth"]["status"] == "success" for d in rows for o in d["objects"])),
        }
    write_json(split_path, {
        "seed": cfg["seed"], "fractions": cfg["splits"]["fractions"], "stratify_by": cfg["splits"]["stratify_by"],
        "unit": "scene_group = subset/location/[category]/sequence; both camera views share a group",
        "assignment": dict(sorted(assignment.items())),
        "counts_all_groups": dict(Counter(assignment.values())),
    })
    subset_tag = f"max{args.max_groups_per_stratum}" if args.max_groups_per_stratum else "full"
    write_json(meta_dir / f"ocid_split_stats_{subset_tag}.json", stats)
    for sp, s in stats.items():
        print(f"[prepare] {sp}: {s}")
    print(f"[prepare] done in {time.time() - t0:.0f}s; scenes -> {work / 'scenes'}")


def _job(item, root, cfg, intr_by_view):
    f, split = item
    return process_frame(f, root, cfg, intr_by_view, split)


if __name__ == "__main__":
    main()
