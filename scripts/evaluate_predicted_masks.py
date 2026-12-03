"""How much does dropping the oracle masks cost?  Segment without labels, match to ground truth, write predicted-mask questions.

    python scripts/evaluate_predicted_masks.py --split val                       # depth-plane proposer, CPU
    python scripts/evaluate_predicted_masks.py --split val --write-qa            # + <work>/qa/val_predmask.jsonl and overlays
    python scripts/evaluate_predicted_masks.py --split val --proposer sam        # needs transformers weights
    python scripts/evaluate_predicted_masks.py --split val --proposer sam2 --write-qa
        # -> qa/val_predmask_sam2.jsonl, overlays_predmask_sam2/ (depth-plane outputs untouched)

Measured without any VLM:
  * instance recall / precision / mean IoU against OCID's labels, overall and by clutter level
  * merged predictions (one mask covering two objects) and split objects
  * answerable questions: a question can only be answered correctly when every object it names has
    a predicted mask (IoU >= 0.5). That fraction is an upper bound on the accuracy a predicted-mask
    pipeline can reach, per task.
  * wall-clock propose time (GPU proposers)

--write-qa also renders the numbered overlays from the predicted masks. A predicted mask that matches
a ground-truth object keeps that object's candidate number, so every existing question text stays
valid; unmatched predictions get new numbers. Score a model on them with
    python scripts/evaluate.py --split val --qa-file val_predmask --adapter ...
    python scripts/evaluate.py --split val --qa-file val_predmask_sam2 --adapter ...
Validation selects; run --split test once, after the proposer is fixed.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from collections import defaultdict
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from vlg.config import PROJECT_ROOT, load_config
from vlg.data.ocid import read_label_image
from vlg.evaluation.metrics import clutter_level
from vlg.geometry.camera import Intrinsics
from vlg.paths import dataset_root, work_dir
from vlg.perception.matching import aggregate, match_instances, segmentation_summary
from vlg.perception.segmentation import make_proposer
from vlg.utils import read_jsonl, write_json, write_jsonl
from vlg.visualization.depth import colorize_depth
from vlg.visualization.overlay import draw_candidates

GPU_PROPOSERS = frozenset({"sam", "sam2"})


def safe_name(frame_id: str) -> str:
    return frame_id.replace("/", "__")


def required_instances(row: dict) -> set[int]:
    """Ground-truth instance ids a question needs a mask for."""
    cand = {int(k): v for k, v in row["candidates"].items()}
    if row["image_kind"] != "overlay":      # count and grasp_region use the plain image: masks do not enter
        return set()
    need = {cand[int(r)] for r in row["provenance"].get("refs", [])}
    if row["target_instance_id"] is not None:
        need.add(int(row["target_instance_id"]))
    return need


def frame_job(scene: dict, root: Path, work: Path, cfg: dict, proposer_name: str, qa_by_scene: dict, write: bool,
              iou: float, overlay_suffix: str = "") -> dict:
    meta = scene["meta"]
    # Do not use dict.setdefault(key, make_proposer(...)): the default is always evaluated.
    if proposer_name not in _PROPOSERS:
        _PROPOSERS[proposer_name] = make_proposer(proposer_name)
    proposer = _PROPOSERS[proposer_name]
    label_base = work if meta.get("label_in_work_dir") else root
    label = read_label_image(label_base / meta["label"], normalize=not meta.get("label_in_work_dir"))
    rgb = np.asarray(Image.open(root / meta["rgb"]).convert("RGB"))
    depth = np.asarray(Image.open(root / meta["depth"])).astype(np.float32) * cfg["data"]["depth_scale_m"]
    intr = Intrinsics.from_dict(scene["intrinsics"])
    gold_ids = [o["instance_id"] for o in scene["objects"]]
    gold = [label == i for i in gold_ids]
    t0 = time.perf_counter()
    pred = proposer.propose(rgb, depth, intr)
    propose_s = time.perf_counter() - t0
    res = match_instances(pred, gold, iou)
    summary = segmentation_summary(res)
    n_obj = len(gold_ids)
    summary.update(scene_id=scene["scene_id"], subset=meta["subset"],
                   clutter=clutter_level({"subset": meta["subset"], "n_objects": n_obj}),
                   propose_s=propose_s, n_pred=len(pred))
    rows = qa_by_scene.get(scene["scene_id"], [])
    matched_ids = {gold_ids[j] for j in res.matched_gold}
    task_stats = []
    for r in rows:
        ok = required_instances(r) <= matched_ids
        task_stats.append({"task": r["task"], "answerable": ok})
    out = {"summary": summary, "questions": task_stats, "new_rows": []}
    if write and rows:
        cand = {int(k): v for k, v in rows[0]["candidates"].items()}        # candidate number -> gold instance
        inv = {v: k for k, v in cand.items()}
        number, nxt = {}, max(cand) + 1
        pairs = res.pred_for_gold()
        for j, gid in enumerate(gold_ids):
            if j in pairs:
                number[pairs[j]] = inv[gid]
        for i in range(len(pred)):
            if i not in number:
                number[i] = nxt
                nxt += 1
        pmasks = {number[i]: pred[i] for i in range(len(pred))}
        pcand = {number[i]: (-1) for i in range(len(pred))}
        for j, gid in enumerate(gold_ids):
            if j in pairs:
                pcand[number[pairs[j]]] = gid
        name = f"{safe_name(scene['scene_id'])}.png"
        ocfg, dcfg = cfg["overlay"], cfg["depth_image"]
        osub, dsub = f"overlays_predmask{overlay_suffix}", f"depth_overlays_predmask{overlay_suffix}"
        for sub in (osub, dsub):
            (work / sub).mkdir(parents=True, exist_ok=True)
        Image.fromarray(draw_candidates(rgb, pmasks, fill_alpha=ocfg["fill_alpha"], outline_px=ocfg["outline_px"],
                                        tag_scale=ocfg["tag_scale"])).save(work / osub / name)
        dimg = colorize_depth(depth, dcfg["near_m"], dcfg["far_m"], dcfg["cmap"])
        Image.fromarray(draw_candidates(dimg, pmasks, fill_alpha=0.0, outline_px=ocfg["outline_px"], tag_scale=ocfg["tag_scale"],
                                        outline_color=tuple(dcfg["outline_rgb"]))).save(work / dsub / name)
        for r, st in zip(rows, task_stats):
            r2 = dict(r)
            r2["mask_source"] = f"predicted:{proposer_name}"
            r2["answerable"] = st["answerable"]
            if r["image_kind"] == "overlay":
                r2["candidates"] = {str(k): v for k, v in pcand.items()}
                r2["image_overlay"] = f"{osub}/{name}"
                r2["image_depth_overlay"] = f"{dsub}/{name}"
            out["new_rows"].append(r2)
    return out


_PROPOSERS: dict = {}


def _env_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        out.update(torch=torch.__version__, torch_cuda=getattr(torch.version, "cuda", None),
                   cuda_available=bool(torch.cuda.is_available()),
                   gpu_name=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
    except Exception as e:  # noqa: BLE001
        out["torch_error"] = str(e)
    try:
        import transformers
        out["transformers"] = transformers.__version__
    except Exception as e:  # noqa: BLE001
        out["transformers_error"] = str(e)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ocid.yaml"))
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--proposer", default="depth_plane", choices=["depth_plane", "sam", "sam2"])
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--write-qa", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--qa", default=None, help="QA file stem in <work>/qa, default: the split name "
                    "(e.g. val_task for the task-grounding families; overlays then go to overlays_predmask_task)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root, work = dataset_root(cfg), work_dir(cfg, must_exist=True)
    qa_stem = args.qa or args.split
    # stem_suffix follows --qa (e.g. val_task -> _task). Non-depth proposers also get _sam / _sam2
    # so overlays and QA never overwrite depth-plane outputs.
    stem_suffix = qa_stem[len(args.split):] if qa_stem.startswith(args.split) else f"_{qa_stem}"
    if args.proposer == "depth_plane":
        qa_suffix = stem_suffix
    else:
        qa_suffix = f"{stem_suffix}_{args.proposer}" if stem_suffix else f"_{args.proposer}"
    overlay_suffix = qa_suffix
    scenes = read_jsonl(work / "scenes" / f"{args.split}.jsonl")
    for s in scenes:
        s["meta"].setdefault("depth_scale_m", cfg["data"]["depth_scale_m"])
    qa_by_scene: dict[str, list] = defaultdict(list)
    for q in read_jsonl(work / "qa" / f"{qa_stem}.jsonl"):
        qa_by_scene[q["scene_id"]].append(q)
    scenes = [s for s in scenes if s["scene_id"] in qa_by_scene]
    if args.max_frames:
        scenes = scenes[: args.max_frames]
    job = partial(frame_job, root=root, work=work, cfg=cfg, proposer_name=args.proposer, qa_by_scene=qa_by_scene,
                  write=args.write_qa, iou=args.iou, overlay_suffix=overlay_suffix)
    t_run = time.perf_counter()
    if args.proposer in GPU_PROPOSERS:
        # Sequential: CUDA + fork is unsafe; also prints live progress.
        print(f"[masks] loading proposer={args.proposer} on GPU (single process)...", flush=True)
        results = []
        for i, scene in enumerate(scenes, 1):
            results.append(job(scene))
            if i % 10 == 0 or i == len(scenes):
                elapsed = time.perf_counter() - t_run
                mean_s = elapsed / i
                eta = mean_s * (len(scenes) - i)
                print(f"[masks:{args.proposer}] {i}/{len(scenes)} "
                      f"mean={mean_s:.2f}s/frame elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)
    else:
        workers = args.workers
        with Pool(workers) as pool:
            results = list(pool.imap(job, scenes, chunksize=4))
    wall_s = time.perf_counter() - t_run
    per_frame = [r["summary"] for r in results]
    by_clutter = defaultdict(list)
    for s in per_frame:
        by_clutter[s["clutter"]].append(s)
    questions = [q for r in results for q in r["questions"]]
    by_task = defaultdict(list)
    for q in questions:
        by_task[q["task"]].append(q["answerable"])
    propose_times = [float(s.get("propose_s", 0.0)) for s in per_frame]
    proposer_cfg = None
    prop = _PROPOSERS.get(args.proposer)
    if prop is not None and hasattr(prop, "config_dict"):
        proposer_cfg = prop.config_dict()
    elif args.proposer in GPU_PROPOSERS:
        # Ensure config is captured even if Pool path were used later.
        prop = make_proposer(args.proposer)
        proposer_cfg = prop.config_dict()
        _PROPOSERS[args.proposer] = prop
    seg = aggregate(per_frame).to_dict()
    missed = int(seg["gold_objects"] - seg["matched"])
    report = {
        "split": args.split, "qa_file": qa_stem, "proposer": args.proposer, "iou_threshold": args.iou,
        "frames": len(per_frame),
        "overlay_dir_suffix": overlay_suffix,
        "qa_predmask_stem": f"{qa_stem}_predmask{qa_suffix}",
        "segmentation": seg,
        "segmentation_by_clutter": {k: aggregate(v).to_dict() for k, v in sorted(by_clutter.items())},
        "answerable_questions": {"overall": float(np.mean([q["answerable"] for q in questions])) if questions else 0.0,
                                 "n": len(questions),
                                 "by_task": {t: {"n": len(v), "answerable": float(np.mean(v))} for t, v in sorted(by_task.items())}},
        "timing": {
            "wall_s": wall_s,
            "propose_s_total": float(sum(propose_times)),
            "propose_s_mean": float(np.mean(propose_times)) if propose_times else 0.0,
            "propose_s_median": float(np.median(propose_times)) if propose_times else 0.0,
            "frames_per_s": (len(per_frame) / wall_s) if wall_s > 0 else 0.0,
        },
        "missed_objects": missed,
        "merge_rate_among_preds": (seg["merged_predictions"] / seg["pred_objects"]) if seg["pred_objects"] else 0.0,
        "proposer_config": proposer_cfg,
        "environment": _env_versions(),
        "note": ("Masks come from the proposer, matched one-to-one to OCID labels by IoU. 'answerable' is an upper bound "
                 "on predicted-mask accuracy; it is not a model score. Validation-only comparisons must not be "
                 "generalized beyond this split."),
    }
    out = PROJECT_ROOT / "results" / "reports" / f"predicted_masks_{args.proposer}_{args.split}{stem_suffix}.json"
    write_json(out, report)
    print(f"[masks] {args.proposer} {args.split}: recall {seg['recall']:.3f} precision {seg['precision']:.3f} "
          f"mIoU {seg['mean_matched_iou']:.3f} merges={seg['merged_predictions']} missed={missed} "
          f"answerable {report['answerable_questions']['overall']:.3f} "
          f"mean_propose={report['timing']['propose_s_mean']:.2f}s wall={wall_s:.0f}s  -> {out}", flush=True)
    if args.write_qa:
        rows = [r for res in results for r in res["new_rows"]]
        qa_out = work / "qa" / f"{qa_stem}_predmask{qa_suffix}.jsonl"
        write_jsonl(qa_out, rows)
        print(f"[masks] wrote {len(rows)} predicted-mask questions to {qa_out}", flush=True)


if __name__ == "__main__":
    main()
