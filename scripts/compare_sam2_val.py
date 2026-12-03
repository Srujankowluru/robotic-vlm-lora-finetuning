"""Compare SAM2 val masks + VLM vs depth-plane Phase 4 C (validation only).

    python scripts/compare_sam2_val.py

Writes results/reports/sam2_val_comparison.{json,md}. Does not claim generalization beyond val.
"""

from __future__ import annotations

import json
from pathlib import Path

from vlg.config import PROJECT_ROOT
from vlg.utils import write_json

REPORTS = PROJECT_ROOT / "results" / "reports"


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def seg_row(name: str, rep: dict | None) -> dict:
    if not rep:
        return {"proposer": name, "missing": True}
    seg = rep["segmentation"]
    ans = rep["answerable_questions"]
    timing = rep.get("timing", {})
    return {
        "proposer": name,
        "frames": rep.get("frames"),
        "recall": seg["recall"],
        "precision": seg["precision"],
        "mean_matched_iou": seg["mean_matched_iou"],
        "merged_predictions": seg["merged_predictions"],
        "missed_objects": rep.get("missed_objects", seg["gold_objects"] - seg["matched"]),
        "gold_objects": seg["gold_objects"],
        "pred_objects": seg["pred_objects"],
        "answerable": ans["overall"],
        "answerable_n": ans["n"],
        "propose_s_mean": timing.get("propose_s_mean"),
        "wall_s": timing.get("wall_s"),
        "checkpoint": (rep.get("proposer_config") or {}).get("checkpoint"),
    }


def vlm_row(tag: str) -> dict:
    m = load_json(REPORTS / tag / "metrics.json")
    if not m:
        return {"tag": tag, "missing": True}
    a = m["models"]["adapter"]
    return {
        "tag": tag,
        "n": m["n_questions"],
        "accuracy": a["accuracy"],
        "accuracy_ci95_scene_bootstrap": a.get("accuracy_ci95_scene_bootstrap"),
        "invalid_rate": a.get("invalid_rate"),
        "runtime_s": a.get("runtime_s"),
        "adapter": m.get("adapter"),
        "seed": m.get("seed"),
    }


def main() -> None:
    depth = load_json(REPORTS / "predicted_masks_depth_plane_val.json")
    sam2 = load_json(REPORTS / "predicted_masks_sam2_val.json")
    phase4c = vlm_row("phase4_C_rgb_predmask_val")
    sam2_vlm = vlm_row("phase4_C_rgb_predmask_sam2_val")

    data = {
        "scope": "OCID validation only (360 frames / 1354 questions). Not a test-set claim.",
        "segmentation": {
            "depth_plane": seg_row("depth_plane", depth),
            "sam2": seg_row("sam2", sam2),
        },
        "vlm_rgb_adapter": {
            "phase4_C_depth_plane": phase4c,
            "sam2_predmask": sam2_vlm,
        },
        "sam2_reproducibility": {
            "proposer_config": (sam2 or {}).get("proposer_config"),
            "environment": (sam2 or {}).get("environment"),
            "qa_file": "val_predmask_sam2",
            "vlm_tag": "phase4_C_rgb_predmask_sam2_val",
            "adapter": "~/vlg-runs/qwen3vl4b_qlora/best",
        },
    }
    write_json(REPORTS / "sam2_val_comparison.json", data)

    def fmt_seg(r: dict) -> str:
        if r.get("missing"):
            return f"| {r['proposer']} | — | — | — | — | — | — | — |"
        mean_s = r.get("propose_s_mean")
        mean_txt = f"{mean_s:.2f}" if mean_s is not None else "—"
        return (f"| {r['proposer']} | {r['recall']:.3f} | {r['precision']:.3f} | "
                f"{r['mean_matched_iou']:.3f} | {r['merged_predictions']} | {r['missed_objects']} | "
                f"{r['answerable']:.3f} | {mean_txt} |")

    def fmt_vlm(r: dict, label: str) -> str:
        if r.get("missing"):
            return f"| {label} | — | — | — |"
        ci = r.get("accuracy_ci95_scene_bootstrap") or [None, None]
        ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else "—"
        return f"| {label} | {r['accuracy']:.3f} | {ci_s} | {r['n']} |"

    md = [
        "# SAM2 vs depth-plane (validation only)",
        "",
        "Validation-set comparison of mask proposers and one RGB VLM eval (same V2 adapter as Phase 4 C).",
        "**Do not** treat these numbers as a general claim that SAM2 is better outside this val split.",
        "",
        "## Segmentation (360 val frames)",
        "",
        "| proposer | recall | precision | mIoU | merges | missed objs | answerable Qs | mean propose s |",
        "|---|---|---|---|---|---|---|---|",
        fmt_seg(data["segmentation"]["depth_plane"]),
        fmt_seg(data["segmentation"]["sam2"]),
        "",
        "## VLM RGB + predicted masks (V2 adapter `qwen3vl4b_qlora/best`)",
        "",
        "| condition | accuracy | scene-bootstrap 95% CI | n |",
        "|---|---|---|---|",
        fmt_vlm(phase4c, "Phase 4 C (depth-plane predmask)"),
        fmt_vlm(sam2_vlm, "SAM2 predmask (this run)"),
        "",
        "## Reproducibility",
        "",
        "```json",
        json.dumps(data["sam2_reproducibility"], indent=2),
        "```",
        "",
    ]
    (REPORTS / "sam2_val_comparison.md").write_text("\n".join(md) + "\n")
    print(f"wrote {REPORTS / 'sam2_val_comparison.md'}")


if __name__ == "__main__":
    main()
