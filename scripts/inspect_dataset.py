"""Inspect the extracted OCID dataset: structure, file formats, label semantics, depth/point-cloud consistency.

Writes results/reports/ocid_inspection.json and sample figures to results/figures/ocid_inspection/.
Nothing here assumes the label convention; it reports what is on disk.

    python scripts/inspect_dataset.py --sample-sequences 6
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from vlg.config import PROJECT_ROOT, load_config
from vlg.data.ocid import discover_frames, load_frame
from vlg.data.pcd import read_pcd, unpack_rgb
from vlg.paths import dataset_root
from vlg.utils import write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ocid.yaml"))
    ap.add_argument("--sample-sequences", type=int, default=6)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "reports" / "ocid_inspection.json"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = dataset_root(cfg)
    frames = discover_frames(root)
    report: dict = {"root": "<OCID_ROOT>", "n_frames": len(frames)}
    report["frames_by"] = {k: dict(Counter(getattr(f, k) for f in frames))
                           for k in ("subset", "location", "view", "category")}
    seqs = defaultdict(list)
    for f in frames:
        seqs[f.sequence_id].append(f)
    groups = {f.scene_group for f in frames}
    report["n_sequences"] = len(seqs)
    report["n_scene_groups"] = len(groups)
    report["views_per_group"] = dict(Counter(len({f.view for f in frames if f.scene_group == g}) for g in groups))
    report["sequence_lengths"] = dict(Counter(len(v) for v in seqs.values()))
    report["frames_with_pcd"] = sum(f.pcd is not None for f in frames)
    report["example_paths"] = [frames[0].rgb, frames[0].depth, frames[0].label, frames[0].pcd]

    # ---------------------------------------------------------------- sample sequences in detail
    rng = np.random.default_rng(0)
    seq_ids = sorted(seqs)
    by_subset = defaultdict(list)
    for s in seq_ids:
        by_subset[s.split("/")[0]].append(s)
    picked = []
    for sub in sorted(by_subset):
        k = max(1, args.sample_sequences // len(by_subset))
        picked += [by_subset[sub][i] for i in rng.choice(len(by_subset[sub]), min(k, len(by_subset[sub])), replace=False)]
    details = []
    fig_dir = PROJECT_ROOT / "results" / "figures" / "ocid_inspection"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for sid in picked:
        fs = sorted(seqs[sid], key=lambda f: f.frame_index)
        seq_info = {"sequence_id": sid, "length": len(fs), "frames": []}
        for f in fs:
            img_raw = {m: Image.open(root / getattr(f, m)) for m in ("rgb", "depth", "label")}
            fd = load_frame(root, f, cfg["data"]["depth_scale_m"])
            vals, cnts = np.unique(fd.label, return_counts=True)
            info = {"frame_index": f.frame_index, "file": Path(f.rgb).name,
                    "modes": {m: [im.mode, list(im.size)] for m, im in img_raw.items()},
                    "depth_raw_dtype": str(np.asarray(img_raw["depth"]).dtype),
                    "depth_raw_range": [int(np.asarray(img_raw["depth"]).min()), int(np.asarray(img_raw["depth"]).max())],
                    "depth_zero_fraction": float((np.asarray(img_raw["depth"]) == 0).mean()),
                    "label_dtype": str(np.asarray(img_raw["label"]).dtype),
                    "label_values": {int(v): int(c) for v, c in zip(vals, cnts)}}
            seq_info["frames"].append(info)
        # point cloud of the last (most cluttered) frame
        last = fs[-1]
        if last.pcd:
            pc = read_pcd(root / last.pcd)
            fd = load_frame(root, last, cfg["data"]["depth_scale_m"])
            xyz = np.stack([pc.fields[k].astype(np.float64) for k in ("x", "y", "z")], -1)
            valid = np.isfinite(xyz).all(-1)
            pinfo = {"header": pc.header, "organized": pc.organized, "shape": [pc.height, pc.width],
                     "valid_fraction": float(valid.mean()),
                     "xyz_range": {k: [float(np.nanmin(xyz[..., i])), float(np.nanmax(xyz[..., i]))]
                                   for i, k in enumerate("xyz")}}
            both = valid & (fd.depth_m > 0)
            dz = xyz[..., 2][both] - fd.depth_m[both]
            pinfo["z_minus_depthpng_m"] = {"n": int(both.sum()), "median": float(np.median(dz)),
                                           "p95_abs": float(np.percentile(np.abs(dz), 95)),
                                           "max_abs": float(np.abs(dz).max())}
            pinfo["pcd_valid_but_depth_zero"] = int((valid & (fd.depth_m == 0)).sum())
            pinfo["depth_valid_but_pcd_nan"] = int((~valid & (fd.depth_m > 0)).sum())
            lab_field = next((k for k in ("label", "l") if k in pc.fields), None)
            if lab_field:
                pl = pc.fields[lab_field].astype(np.int64)
                pinfo["pcd_label_equals_png_fraction"] = float((pl == fd.label).mean())
                pinfo["pcd_label_values"] = {int(v): int(c) for v, c in zip(*np.unique(pl, return_counts=True))}
            rgb_field = next((k for k in ("rgb", "rgba") if k in pc.fields), None)
            if rgb_field:
                prgb = unpack_rgb(pc.fields[rgb_field])
                pinfo["pcd_rgb_mean_abs_diff_vs_png"] = float(np.abs(prgb.astype(int) - fd.rgb.astype(int)).mean())
            seq_info["pcd_last_frame"] = pinfo
            _save_panel(fd, fig_dir / f"{sid.replace('/', '_').replace('@', '_')}.png")
        details.append(seq_info)
    report["sample_sequences"] = details
    write_json(args.out, report)
    print(f"[inspect] {len(frames)} frames, {len(seqs)} sequences, {len(groups)} scene groups -> {args.out}")


def _save_panel(fd, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].imshow(fd.rgb)
    ax[0].set_title("rgb")
    d = np.where(fd.depth_m > 0, fd.depth_m, np.nan)
    im = ax[1].imshow(d, cmap="viridis")
    fig.colorbar(im, ax=ax[1], label="depth [m]")
    ax[1].set_title("depth (white = 0 / invalid)")
    ax[2].imshow(fd.label, cmap="tab20", interpolation="nearest")
    ax[2].set_title(f"label values: {sorted(np.unique(fd.label).tolist())}")
    for a in ax:
        a.axis("off")
    fig.suptitle(fd.record.frame_id, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
