"""Evaluate variant C: the language model routes depth questions to geometry.

    python scripts/evaluate_geometry_route.py --split val --vlm-report qwen3vl4b_qlora_val

1. The pretrained model (text only, no image) rewrites every question as an operation
   (nearest / farthest / closer_of / none). Routing accuracy is scored against the question's
   task, including false routes of non-depth questions.
2. Routed questions are answered by the geometry module from the depth map and candidate
   masks, under clean depth and the seeded corruptions of scripts/evaluate_geometry.py.
3. Unrouted questions keep the image-model answer from --vlm-report (same split), so the
   combined system can be compared with that model on identical questions.

The depth questions were generated from the same masked median depths, so on clean depth the
geometric step agrees with the gold answer by construction. Treat clean-depth accuracy on
routed questions as an upper bound; routing accuracy, the corrupted-depth rows and latency are
the informative measurements.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image

from vlg.config import PROJECT_ROOT, load_config
from vlg.data.ocid import read_label_image
from vlg.evaluation.metrics import cluster_bootstrap_ci, paired_bootstrap
from vlg.geometry.camera import Intrinsics
from vlg.geometry.corrupt import CORRUPTIONS, corrupt_depth
from vlg.geometry.localize import GeometryConfig
from vlg.grounding.geometry_route import ROUTE_PROMPT, execute, gold_route, object_depths, parse_route, same_route
from vlg.models.data import qa_rows
from vlg.models.vlm import load_model, to_device
from vlg.paths import dataset_root, work_dir
from vlg.utils import read_jsonl, stable_seed, write_json, write_jsonl


@torch.no_grad()
def route_questions(model, processor, questions: list[str], batch_size: int, max_new_tokens: int) -> tuple[list[str], float]:
    tok = processor.tokenizer
    tok.padding_side = "left"
    model.config.use_cache = True
    out, t0 = [], time.time()
    for i in range(0, len(questions), batch_size):
        conv = [[{"role": "user", "content": [{"type": "text", "text": ROUTE_PROMPT + q}]}] for q in questions[i:i + batch_size]]
        enc = dict(processor.apply_chat_template(conv, tokenize=True, add_generation_prompt=True, return_dict=True,
                                                 return_tensors="pt", processor_kwargs={"padding": True}))
        enc = to_device(enc)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        out += [t.strip() for t in processor.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        print(f"[route] {len(out)}/{len(questions)} ({time.time() - t0:.0f}s)", flush=True)
    return out, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "qwen3vl_4b_qlora.yaml"))
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--vlm-report", required=True, help="report whose adapter answers keep the unrouted questions")
    ap.add_argument("--vlm-model", default="adapter")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root, work = dataset_root(cfg), work_dir(cfg, must_exist=True)
    rows = qa_rows(cfg, args.split)
    vlm = {r["qa_id"]: r for r in read_jsonl(PROJECT_ROOT / "results" / "reports" / args.vlm_report / "predictions.jsonl")
           if r["model"] == args.vlm_model}
    if set(vlm) != {r["qa_id"] for r in rows}:
        raise SystemExit(f"{args.vlm_report} does not score exactly the {args.split} questions")
    scenes = {s["scene_id"]: s for s in read_jsonl(work / "scenes" / f"{args.split}.jsonl")}

    processor, model = load_model(cfg["model"])
    torch.cuda.reset_peak_memory_stats()
    raws, route_s = route_questions(model, processor, [r["question"] for r in rows], args.batch_size, 32)
    peak = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    del model
    torch.cuda.empty_cache()

    geo = GeometryConfig(**cfg["geometry"])
    by_scene = defaultdict(list)
    for r, raw in zip(rows, raws):
        r = dict(r, route_raw=raw)
        r["route"], r["route_gold"] = parse_route(raw), gold_route(r)
        r["route_correct"] = same_route(r["route"], r["route_gold"])
        by_scene[r["scene_id"]].append(r)

    systems = {name: [] for name in CORRUPTIONS}
    geo_time, n_geo = 0.0, 0
    for sid, qs in by_scene.items():
        s = scenes[sid]
        meta = s["meta"]
        label_base = work if meta.get("label_in_work_dir") else root
        label = read_label_image(label_base / meta["label"], normalize=not meta.get("label_in_work_dir"))
        depth = np.asarray(Image.open(root / meta["depth"])).astype(np.float32) * np.float32(meta["depth_scale_m"])
        intr = Intrinsics.from_dict(s["intrinsics"])
        cand = {int(c): i for c, i in qs[0]["candidates"].items()}
        cmasks = {c: label == i for c, i in cand.items()}
        for name, spec in CORRUPTIONS.items():
            d = depth
            if spec is not None:
                for c, m in cmasks.items():
                    d = corrupt_depth(d, m, spec[0], spec[1], stable_seed(cfg["seed"], sid, c, name))
            depths = None
            for q in qs:
                v = vlm[q["qa_id"]]
                out = {"qa_id": q["qa_id"], "task": q["task"], "variant": q["variant"], "scene_group": q["scene_group"],
                       "route_op": q["route"].op, "route_status": q["route"].status,
                       "route_correct": q["route_correct"], "vlm_correct": bool(v["correct"])}
                if q["route"].status == "ok" and q["route"].op != "none":
                    if depths is None:
                        t0 = time.time()
                        depths = object_depths(cmasks, d, intr, geo)
                        geo_time += time.time() - t0
                        n_geo += 1
                    pick, status = execute(q["route"], depths, set(cand))
                    gold = q["answer"].get("selected_instance_id")
                    out.update(answered_by="geometry", geometry_status=status, pred_value=pick,
                               correct=bool(gold is not None and pick == gold))
                else:
                    out.update(answered_by="vlm", pred_value=v["pred_value"], correct=bool(v["correct"]))
                systems[name].append(out)

    def summary(rs):
        g = defaultdict(list)
        for r in rs:
            g[r["task"]].append(r["correct"])
        return {"n": len(rs), "accuracy": float(np.mean([r["correct"] for r in rs])),
                "ci95_scene_bootstrap": cluster_bootstrap_ci(rs),
                "answered_by": dict(Counter(r["answered_by"] for r in rs)),
                "by_task": {t: round(float(np.mean(v)), 4) for t, v in sorted(g.items())}}

    base_rows = [{"qa_id": r["qa_id"], "scene_group": r["scene_group"], "correct": r["vlm_correct"]}
                 for r in systems["clean"]]
    route_rows = systems["clean"]
    gold_ops = Counter(r["route_gold"].op for qs in by_scene.values() for r in qs)
    conf = Counter(f"{r['route_gold'].op}->{r['route'].op if r['route'].status == 'ok' else r['route'].status}"
                   for qs in by_scene.values() for r in qs)
    report = {
        "split": args.split, "variant": "C: language model routes depth questions to geometry",
        "router": {"model": cfg["model"]["name"] + " (pretrained, text only, no image)",
                   "accuracy": float(np.mean([r["route_correct"] for r in route_rows])),
                   "gold_op_counts": dict(gold_ops), "confusion_gold_to_pred": dict(sorted(conf.items())),
                   "seconds_total": round(route_s, 1), "ms_per_question": round(1000 * route_s / len(rows), 1),
                   "peak_vram_gb": peak},
        "geometry_ms_per_frame": round(1000 * geo_time / max(n_geo, 1), 2),
        "unrouted_answers_from": f"{args.vlm_report} ({args.vlm_model})",
        "circularity_note": "depth questions were generated from the same masked median depths; on clean depth "
                            "the geometric step reproduces the label rule, so routed clean accuracy is an upper bound",
        "image_model_only": summary([dict(r, correct=r["vlm_correct"], answered_by="vlm") for r in route_rows]),
        "systems": {name: summary(rs) for name, rs in systems.items()},
        "paired_vs_image_model": {name: paired_bootstrap(base_rows, rs) for name, rs in systems.items()},
    }
    tag = args.tag or f"variant_c_geometry_route_{args.split}"
    out_dir = PROJECT_ROOT / "results" / "reports" / tag
    write_json(out_dir / "metrics.json", report)
    write_jsonl(out_dir / "predictions.jsonl", [dict(r, corruption=n) for n, rs in systems.items() for r in rs])
    print(f"[route] router accuracy {report['router']['accuracy']:.4f}; "
          + "; ".join(f"{n}: {v['accuracy']:.4f}" for n, v in report["systems"].items()))
    print(f"[route] -> {out_dir}")


if __name__ == "__main__":
    main()
