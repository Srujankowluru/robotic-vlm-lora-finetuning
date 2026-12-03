"""Why are predicted-mask questions unanswerable?  Diagnosis only; the proposer is not changed.

    python scripts/analyze_predmask_coverage.py --split val            # writes results/reports/predmask_coverage_<split>.{json,md}

Re-runs the depth-plane proposer used for `val_predmask` on every frame, matches its masks to the
OCID ground truth exactly as `evaluate_predicted_masks.py` does (one-to-one, IoU >= 0.5), and labels
every ground-truth object that is not matched with the first failure that applies:

  no_depth               most of the object has no valid depth (holes, reflective or dark surfaces)
  below_height_threshold the object's median height above the fitted support plane is under min_height_m
  assignment_conflict    a predicted mask reaches IoU >= 0.5 with this object, but it went to another object
  no_proposal_out_of_height_band  no predicted mask overlaps it (IoU < 0.1) and most of it lies outside the
                         proposer's height band [min_height_m, max_height_m]
  no_proposal_on_depth_edges      ... and most of it sits on depth discontinuities the proposer removes
  no_proposal_component_too_large  ... the object's connected component of the proposer's core is above
                         max_area_fraction of the image, so the proposer discards it
  no_proposal_component_too_small  ... the component is below min_area_px
  no_proposal_no_core    ... the object has no pixel in the proposer's core (height band, minus edges, opened)
  no_proposal_other      ... none of the above
  merged_with_other      the best overlapping predicted mask is more than 2x the object's area; the
                         merge is confirmed when that mask covers >= 2 ground-truth objects (>= 50% each)
  fragment               the best overlapping predicted mask is less than half the object's area
  boundary_mismatch      similar size, IoU between 0.1 and 0.5

Each question is then answerable only if all of its required objects are matched. Failures are
tabulated per question, per object and per arrangement (subset, clutter, touching, object count),
and the answerable flags are checked against the written `<split>_predmask.jsonl`.
Validation only; nothing here is tuned on the test split.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from functools import partial
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from vlg.config import PROJECT_ROOT, load_config
from vlg.data.ocid import read_label_image
from vlg.evaluation.metrics import clutter_level
from vlg.geometry.camera import Intrinsics, backproject
from vlg.geometry.localize import GeometryConfig, valid_depth
from vlg.paths import dataset_root, work_dir
from vlg.perception.matching import iou_matrix, match_instances
from vlg.perception.segmentation import make_proposer
from vlg.utils import read_jsonl, write_json

REASONS = ["no_depth", "below_height_threshold", "assignment_conflict", "no_proposal_out_of_height_band",
           "no_proposal_on_depth_edges", "no_proposal_component_too_large", "no_proposal_component_too_small",
           "no_proposal_no_core", "no_proposal_other", "merged_with_other", "fragment", "boundary_mismatch"]
_PROPOSER = None


def required_instances(row: dict) -> set[int]:
    """Same rule as evaluate_predicted_masks.required_instances."""
    cand = {int(k): v for k, v in row["candidates"].items()}
    if row["task"] == "count":
        return set()
    need = {cand[int(r)] for r in row["provenance"].get("refs", [])}
    if row["target_instance_id"] is not None:
        need.add(int(row["target_instance_id"]))
    return need


def frame_job(scene: dict, root: Path, work: Path, cfg: dict, qa_rows: list[dict], iou_thr: float) -> dict:
    global _PROPOSER
    cv2.setNumThreads(1)
    if _PROPOSER is None:
        _PROPOSER = make_proposer("depth_plane")
    meta = scene["meta"]
    label_base = work if meta.get("label_in_work_dir") else root
    label = read_label_image(label_base / meta["label"], normalize=not meta.get("label_in_work_dir"))
    rgb = np.asarray(Image.open(root / meta["rgb"]).convert("RGB"))
    depth = np.asarray(Image.open(root / meta["depth"])).astype(np.float32) * cfg["data"]["depth_scale_m"]
    intr = Intrinsics.from_dict(scene["intrinsics"])
    gold_ids = [o["instance_id"] for o in scene["objects"]]
    gold = [label == i for i in gold_ids]
    pred = _PROPOSER.propose(rgb, depth, intr)
    plane = _PROPOSER.last_plane
    cfgp = _PROPOSER.cfg

    # height above the fitted support plane for every valid pixel (same computation as the proposer)
    geo = GeometryConfig()
    valid = valid_depth(depth, geo)
    height = np.full(depth.shape, np.nan, np.float32)
    if plane is not None:
        vs, us = np.nonzero(valid)
        pts = backproject(us, vs, depth[vs, us].astype(np.float64), intr)
        height[vs, us] = plane.height(pts)
    band = (height >= cfgp.min_height_m) & (height <= cfgp.max_height_m)
    filled = depth.copy()
    filled[~valid] = float(np.median(depth[valid])) if valid.any() else 0.0
    edge = (ndimage.maximum_filter(filled, size=3) - ndimage.minimum_filter(filled, size=3)) > cfgp.edge_range_m
    # the proposer's core and its connected components (before growth), to see which ones it discards
    core = band & ~edge
    if cfgp.open_px:
        core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN,
                                np.ones((2 * cfgp.open_px + 1,) * 2, np.uint8)).astype(bool)
    core_lab, _ = ndimage.label(core)
    comp_area = np.bincount(core_lab.ravel())
    max_area = cfgp.max_area_fraction * depth.size

    res = match_instances(pred, gold, iou_thr)
    iou = res.iou
    matched = {gold_ids[j]: (i, v) for i, j, v in res.pairs}
    pred_taken = {i for i, _, _ in res.pairs}
    n_obj = len(gold_ids)
    clutter = clutter_level({"subset": meta["subset"], "n_objects": n_obj})
    objs = []
    reason_of = {}
    for j, gid in enumerate(gold_ids):
        g = gold[j]
        ga = int(g.sum())
        obj = next(o for o in scene["objects"] if o["instance_id"] == gid)
        vfrac = float(valid[g].mean()) if ga else 0.0
        hv = height[g & valid]
        med_h = float(np.nanmedian(hv)) if hv.size else float("nan")
        best_i = int(np.argmax(iou[:, j])) if iou.size and len(pred) else -1
        best_iou = float(iou[best_i, j]) if best_i >= 0 else 0.0
        best_area = int(pred[best_i].sum()) if best_i >= 0 else 0
        # the predicted mask that covers the most of this object (may differ from the IoU-best one)
        cover = [float(np.logical_and(p, g).sum()) / max(ga, 1) for p in pred]
        cov_i = int(np.argmax(cover)) if cover else -1
        max_cov = cover[cov_i] if cov_i >= 0 else 0.0
        cover_area = int(pred[cov_i].sum()) if cov_i >= 0 else 0
        band_frac = float(band[g].mean()) if ga else 0.0
        edge_frac = float(edge[g].mean()) if ga else 0.0
        # how many ground-truth objects the best predicted mask covers (>= 50% of each)
        covered = 0
        if best_i >= 0:
            for k in range(len(gold)):
                gk = int(gold[k].sum())
                if gk and np.logical_and(pred[best_i], gold[k]).sum() >= 0.5 * gk:
                    covered += 1
        if gid in matched:
            reason = "matched"
        elif vfrac < 0.5:
            reason = "no_depth"
        elif plane is not None and not (med_h >= cfgp.min_height_m):
            reason = "below_height_threshold"
        elif best_i >= 0 and best_iou >= iou_thr:
            reason = "assignment_conflict"
        elif max_cov >= 0.5 and cover_area > 2 * ga:
            # lies inside a predicted mask that is much bigger than it (IoU is low, but it is a merge)
            reason = "merged_with_other"
        elif best_iou < 0.1:
            if band_frac < 0.5:
                reason = "no_proposal_out_of_height_band"
            elif edge_frac > 0.5:
                reason = "no_proposal_on_depth_edges"
            else:
                labs = core_lab[g]
                labs = labs[labs > 0]
                if labs.size == 0:
                    reason = "no_proposal_no_core"
                else:
                    area = comp_area[np.bincount(labs).argmax()]
                    if area > max_area:
                        reason = "no_proposal_component_too_large"
                    elif area < cfgp.min_area_px:
                        reason = "no_proposal_component_too_small"
                    else:
                        reason = "no_proposal_other"
        elif best_area > 2 * ga:
            reason = "merged_with_other"
        elif best_area < 0.5 * ga:
            reason = "fragment"
        else:
            reason = "boundary_mismatch"
        reason_of[gid] = reason
        objs.append({"instance_id": int(gid), "area_px": ga, "touching": bool(obj.get("touching")),
                     "valid_fraction": vfrac, "median_height_m": med_h, "best_iou": best_iou,
                     "best_pred_area_px": best_area, "max_coverage": max_cov, "covering_pred_area_px": cover_area,
                     "band_fraction": band_frac, "edge_fraction": edge_frac,
                     "best_pred_covers_gold": covered, "reason": reason})

    rows = []
    matched_ids = set(matched)
    for r in qa_rows:
        need = required_instances(r)
        blocking = sorted(need - matched_ids)
        rows.append({"qa_id": r["qa_id"], "task": r["task"], "answerable": not blocking,
                     "blocking_reasons": [reason_of[b] for b in blocking], "n_required": len(need)})
    return {"scene_id": scene["scene_id"], "subset": meta["subset"], "category": meta["category"],
            "clutter": clutter, "n_objects": n_obj, "n_pred": len(pred), "plane_fit": plane is not None,
            "objects": objs, "questions": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "ocid.yaml"))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root, work = dataset_root(cfg), work_dir(cfg, must_exist=True)
    scenes = read_jsonl(work / "scenes" / f"{args.split}.jsonl")
    for s in scenes:
        s["meta"].setdefault("depth_scale_m", cfg["data"]["depth_scale_m"])
    qa_by_scene: dict[str, list] = defaultdict(list)
    for q in read_jsonl(work / "qa" / f"{args.split}.jsonl"):
        qa_by_scene[q["scene_id"]].append(q)
    scenes = [s for s in scenes if s["scene_id"] in qa_by_scene]
    job = partial(run_frame, root=root, work=work, cfg=cfg, iou_thr=args.iou)
    items = [(s, qa_by_scene[s["scene_id"]]) for s in scenes]
    with Pool(args.workers) as pool:
        frames = list(pool.imap(job, items, chunksize=4))

    # --- object level
    objs = [dict(o, scene_id=f["scene_id"], subset=f["subset"], clutter=f["clutter"], n_objects=f["n_objects"])
            for f in frames for o in f["objects"]]
    obj_reason = Counter(o["reason"] for o in objs)
    # --- question level, with the written predicted-mask rows for a consistency check
    qs = [dict(q, scene_id=f["scene_id"], subset=f["subset"], clutter=f["clutter"], n_objects=f["n_objects"],
               category=f["category"]) for f in frames for q in f["questions"]]
    written = {}
    pm_path = work / "qa" / f"{args.split}_predmask.jsonl"
    if pm_path.exists():
        for r in read_jsonl(pm_path):
            written[r["qa_id"]] = r
    mismatch = sum(1 for q in qs if q["qa_id"] in written and written[q["qa_id"]]["answerable"] != q["answerable"])
    unans = [q for q in qs if not q["answerable"]]
    primary = Counter()
    for q in unans:
        # the first blocking object's reason; a question can have several blocking objects
        primary[q["blocking_reasons"][0]] += 1
    all_reason_hits = Counter(r for q in unans for r in q["blocking_reasons"])

    def by(key_fn, rows):
        d = defaultdict(lambda: [0, 0])
        for q in rows:
            k = key_fn(q)
            d[k][0] += 1
            d[k][1] += (not q["answerable"])
        return {str(k): {"n": v[0], "unanswerable": v[1], "unanswerable_rate": v[1] / v[0]} for k, v in sorted(d.items())}

    def obj_by(key_fn):
        d = defaultdict(lambda: [0, 0])
        for o in objs:
            k = key_fn(o)
            d[k][0] += 1
            d[k][1] += (o["reason"] != "matched")
        return {str(k): {"n": v[0], "missed": v[1], "missed_rate": v[1] / v[0]} for k, v in sorted(d.items())}

    # gold objects that are missed, by size
    size_bins = [0, 500, 1500, 3000, 10**9]
    labels = ["<500", "500-1500", "1500-3000", ">3000"]
    obj_size = {}
    for lo, hi, lab in zip(size_bins[:-1], size_bins[1:], labels):
        sel = [o for o in objs if lo <= o["area_px"] < hi]
        obj_size[lab] = {"n": len(sel), "missed": sum(o["reason"] != "matched" for o in sel)}

    report = {
        "split": args.split, "iou_threshold": args.iou, "frames": len(frames),
        "frames_plane_fit": int(sum(f["plane_fit"] for f in frames)),
        "objects": {"n_gold": len(objs), "matched": obj_reason["matched"],
                    "unmatched_by_reason": {r: obj_reason.get(r, 0) for r in REASONS}},
        "objects_by_size_area_px": obj_size,
        "questions": {"n": len(qs), "answerable": len(qs) - len(unans), "unanswerable": len(unans),
                      "unanswerable_primary_reason": dict(primary),
                      "unanswerable_any_blocking_reason": dict(all_reason_hits),
                      "answerable_flag_disagreements_vs_written_file": mismatch,
                      "written_rows_found": len(written)},
        "questions_by_task": by(lambda q: q["task"], qs),
        "questions_by_subset": by(lambda q: q["subset"], qs),
        "questions_by_clutter": by(lambda q: q["clutter"], qs),
        "questions_by_n_objects": by(lambda q: q["n_objects"], qs),
        "objects_by_subset": obj_by(lambda o: o["subset"]),
        "objects_by_touching": obj_by(lambda o: o["touching"]),
        "merged_with_other_confirmed": {
            "covers_2_or_more_gold": sum(1 for o in objs if o["reason"] == "merged_with_other" and o["best_pred_covers_gold"] >= 2),
            "covers_exactly_1_gold": sum(1 for o in objs if o["reason"] == "merged_with_other" and o["best_pred_covers_gold"] < 2),
        },
        "objects_by_clutter": obj_by(lambda o: o["clutter"]),
        "note": ("Diagnosis of the depth-plane proposer used for val_predmask. Failures are attributed to the "
                 "first applicable reason per object; a question can have several blocking objects."),
    }
    out = PROJECT_ROOT / "results" / "reports" / f"predmask_coverage_{args.split}.json"
    write_json(out, report)
    write_markdown(report, out.with_suffix(".md"))
    print(f"wrote {out} and {out.with_suffix('.md').name}")
    print(f"gold objects {len(objs)}, matched {obj_reason['matched']}; questions unanswerable "
          f"{len(unans)}/{len(qs)}; answerable-flag disagreements {mismatch}")


def run_frame(item: tuple, root: Path, work: Path, cfg: dict, iou_thr: float) -> dict:
    scene, qa_rows = item
    return frame_job(scene, root, work, cfg, qa_rows, iou_thr)


def write_markdown(rep: dict, path: Path) -> None:
    L = [f"# Predicted-mask coverage, {rep['split']} split", "",
         "Depth-plane proposer, one-to-one IoU match at >= 0.5. Diagnosis only; no tuning.", ""]
    o = rep["objects"]
    L += ["## Ground-truth objects", "", f"- gold objects: {o['n_gold']}, matched: {o['matched']} "
          f"({o['matched'] / o['n_gold']:.3f})", "", "| reason | objects | share of unmatched |", "|---|---|---|"]
    unm = o["n_gold"] - o["matched"]
    for r in REASONS:
        c = o["unmatched_by_reason"][r]
        L.append(f"| {r} | {c} | {c / unm:.3f} |")
    L += ["", "By object size (area in px):", "", "| size | objects | missed |", "|---|---|---|"]
    for k, v in rep["objects_by_size_area_px"].items():
        L.append(f"| {k} | {v['n']} | {v['missed']} |")
    q = rep["questions"]
    L += ["", "## Questions", "", f"- total {q['n']}, answerable {q['answerable']}, unanswerable {q['unanswerable']}",
          f"- answerable-flag disagreements with the written file: {q['answerable_flag_disagreements_vs_written_file']} "
          f"(rows found {q['written_rows_found']})", "",
          "Unanswerable questions by first blocking reason:", "", "| reason | questions |", "|---|---|"]
    for r in REASONS:
        if r in q["unanswerable_primary_reason"]:
            L.append(f"| {r} | {q['unanswerable_primary_reason'][r]} |")
    for title, key in [("By task", "questions_by_task"), ("By subset", "questions_by_subset"),
                       ("By clutter", "questions_by_clutter"), ("By object count", "questions_by_n_objects"),
                       ("Objects by subset", "objects_by_subset"), ("Objects by touching", "objects_by_touching")]:
        L += ["", f"## {title}", ""]
        d = rep[key]
        is_obj = key.startswith("objects")
        if is_obj:
            L += ["| group | objects | missed | missed rate |", "|---|---|---|---|"]
            for k, v in d.items():
                L.append(f"| {k} | {v['n']} | {v['missed']} | {v['missed_rate']:.3f} |")
        else:
            L += ["| group | questions | unanswerable | unanswerable rate |", "|---|---|---|---|"]
            for k, v in d.items():
                L.append(f"| {k} | {v['n']} | {v['unanswerable']} | {v['unanswerable_rate']:.3f} |")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
