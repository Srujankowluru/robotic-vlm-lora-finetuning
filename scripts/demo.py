"""End-to-end demo on held-out frames: real images, real model outputs, geometry, JSON and figures.

For each example the pipeline numbers the ground-truth instance masks (oracle proposals), asks
the VLM to pick one, then computes the 2D box/centroid and the 3D camera-frame position. The
generated ground-truth answer is shown next to the prediction; nothing is hand-picked.

    python scripts/demo.py --adapter ~/vlg-runs/qwen3vl4b_qlora/best --n 8
    python scripts/demo.py --adapter ~/vlg-runs/qwen3vl4b_qlora/best --frame <frame_id> \
        --instruction "Select the object closest to the camera."
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from vlg.config import PROJECT_ROOT, load_config
from vlg.data.ocid import read_label_image
from vlg.data.scene import instance_masks
from vlg.geometry.camera import Intrinsics
from vlg.geometry.localize import GeometryConfig
from vlg.grounding.pipeline import GroundingPipeline, VLMSelector
from vlg.grounding.qa import SELECTION_TASKS
from vlg.models.data import qa_rows, seeded_subset
from vlg.models.vlm import load_adapter, load_model
from vlg.paths import dataset_root, work_dir
from vlg.utils import read_jsonl, write_json


def load_inputs(cfg, root, work, scene: dict):
    meta = scene["meta"]
    rgb = np.asarray(Image.open(root / meta["rgb"]).convert("RGB"))
    label = read_label_image((work if meta.get("label_in_work_dir") else root) / meta["label"],
                             normalize=not meta.get("label_in_work_dir"))
    depth = np.asarray(Image.open(root / meta["depth"])).astype(np.float32) * np.float32(meta["depth_scale_m"])
    masks = {i: m for i, m in instance_masks(label, scene["support_labels"]).items()
             if i in {o["instance_id"] for o in scene["objects"]}}
    intr = Intrinsics.from_dict(scene["intrinsics"]) if scene.get("intrinsics") else None
    return rgb, depth, intr, masks


def panel(overlay: np.ndarray, vis: np.ndarray, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1]})
    ax[0].imshow(overlay)
    ax[0].set_title("VLM input: numbered oracle instance masks", fontsize=9)
    ax[1].imshow(vis)
    ax[1].set_title("selection + geometry", fontsize=9)
    for a in ax:
        a.axis("off")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "qwen3vl_4b_qlora.yaml"))
    ap.add_argument("--adapter", default=None, help="omit to demo the pretrained model")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--frame", default=None)
    ap.add_argument("--instruction", default=None)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "demo"))
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    root, work = dataset_root(cfg), work_dir(cfg, must_exist=True)
    scenes = {s["scene_id"]: s for s in read_jsonl(work / "scenes" / f"{args.split}.jsonl")}
    if args.frame:
        if not args.instruction:
            raise SystemExit("--frame needs --instruction")
        jobs = [{"scene_id": args.frame, "question": args.instruction, "gold_instance": None, "task": "free_form"}]
    else:
        rows = [r for r in qa_rows(cfg, args.split) if r["task"] in SELECTION_TASKS]
        jobs = [{"scene_id": r["scene_id"], "question": r["question"], "task": f"{r['task']}:{r['variant']}",
                 "gold_instance": r["target_instance_id"]} for r in seeded_subset(rows, args.n, cfg["seed"], "demo")]
    processor, model = load_model(cfg["model"])
    if args.adapter:
        model = load_adapter(model, Path(args.adapter).expanduser())
    pipe = GroundingPipeline(VLMSelector(model, processor, cfg["evaluation"]["max_new_tokens"]),
                             GeometryConfig(**cfg["geometry"]), seed=cfg["seed"])
    model_name = cfg["model"]["name"] + (" + LoRA adapter" if args.adapter else " (pretrained)")
    out_dir = Path(args.out) / cfg["data"]["dataset"]
    results = []
    for k, j in enumerate(jobs):
        s = scenes[j["scene_id"]]
        rgb, depth, intr, masks = load_inputs(cfg, root, work, s)
        o = pipe.run(rgb, depth, intr, j["question"], masks, s["scene_id"], support=s["meta"]["location"])
        r = {**o.result, "task": j["task"], "model": model_name, "split": args.split,
             "gold_instance_id": j["gold_instance"],
             "correct": (o.result["selected_instance_id"] == j["gold_instance"]) if j["gold_instance"] else None}
        sel = next((ob for ob in s["objects"] if ob["instance_id"] == r["selected_instance_id"]), None)
        if sel and sel.get("gt_position_camera_m") and r["position_camera_m"]:
            r["gt_position_camera_m"] = sel["gt_position_camera_m"]
            r["error_vs_gt_mm"] = round(1000 * float(np.linalg.norm(np.subtract(r["position_camera_m"], sel["gt_position_camera_m"]))), 1)
        results.append(r)
        verdict = {True: "CORRECT", False: "WRONG", None: "no ground truth"}[r["correct"]]
        panel(o.overlay, o.visualization, f"{s['scene_id']}  |  {model_name}  |  {j['task']}  |  vs ground truth: {verdict}",
              out_dir / f"demo_{k:02d}.png")
        print(f"[demo] {k}: {verdict} status={r['status']} sel={r['selected_instance_id']} gold={j['gold_instance']}")
    write_json(out_dir / "demo_results.json", results)
    print(f"[demo] -> {out_dir}")


if __name__ == "__main__":
    main()
