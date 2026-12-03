"""Phase 4 summary: oracle vs predicted masks, RGB vs RGB+depth, on the validation split.

    python scripts/summarize_phase4.py

Reads the per-question predictions of the four validation runs (adapter rows only) and writes
results/reports/phase4_summary_val.json and .md. Accuracy is reported per task group, not pooled
as a single number. Identification (refer_color) is not in the nine-task question set, so it is
reported as not measured rather than as a score.

Scene-group bootstrap (resampling OCID sequences) gives 95% intervals; paired differences use
identical question ids in both runs.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

from vlg.config import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "results" / "reports"
RUNS = {
    "val": {
        "A_rgb_gtmask": ("qwen3vl4b_qlora_val", "V2 adapter, RGB + outlines, oracle masks (existing)"),
        "B2_rgbdepth_gtmask": ("phase4_B2_rgbdepth_gtmask_val", "depth adapter, RGB + depth, oracle masks"),
        "C_rgb_predmask": ("phase4_C_rgb_predmask_val", "V2 adapter, RGB + outlines, predicted masks"),
        "D_rgbdepth_predmask": ("phase4_D_rgbdepth_predmask_val", "depth adapter, RGB + depth, predicted masks"),
    },
    # test: run once, after the configurations were frozen on validation
    "test": {
        "A_rgb_gtmask": ("qwen3vl4b_qlora_test", "V2 adapter, RGB + outlines, oracle masks (scored 2026-11-20)"),
        "B2_rgbdepth_gtmask": ("exp_b_r32_ocid_test", "depth adapter, RGB + depth, oracle masks (scored 2026-11-30)"),
        "C_rgb_predmask": ("phase4_C_rgb_predmask_test", "V2 adapter, RGB + outlines, predicted masks"),
        "D_rgbdepth_predmask": ("phase4_D_rgbdepth_predmask_test", "depth adapter, RGB + depth, predicted masks"),
    },
}
GROUPS = {
    "counting": ["count"],
    "spatial_relations": ["relative_lr", "relative_ab"],
    "target_selection": ["closest_center", "closest_corner", "extreme", "neighbor"],
    "depth": ["depth_extreme", "depth_pair"],
}
N_BOOT = 2000
RNG = np.random.default_rng(0)


def load(tag: str) -> list[dict]:
    rows = [json.loads(line) for line in (REPORTS / tag / "predictions.jsonl").open()]
    return [r for r in rows if r.get("model", "adapter") == "adapter"]


def group_of(task: str) -> str | None:
    for g, tasks in GROUPS.items():
        if task in tasks:
            return g
    return None


def boot_ci(correct: np.ndarray, clusters: np.ndarray) -> list[float]:
    uniq = np.unique(clusters)
    idx = {c: np.where(clusters == c)[0] for c in uniq}
    stats = []
    for _ in range(N_BOOT):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in pick])
        stats.append(correct[sel].mean())
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def summarise(rows: list[dict], answerable_only: bool, answerable_ids: set[str]) -> dict:
    out = {}
    sel = [r for r in rows if (not answerable_only or r["qa_id"] in answerable_ids)]
    for name, subset in [("all", sel)] + [(g, [r for r in sel if group_of(r["task"]) == g]) for g in GROUPS]:
        if not subset:
            continue
        c = np.array([bool(r["correct"]) for r in subset], dtype=float)
        s = np.array([r["scene_group"] for r in subset])
        out[name] = {"n": len(subset), "accuracy": float(c.mean()), "ci95": boot_ci(c, s)}
    out["invalid_id_rate"] = float(np.mean([r["parse_status"] != "ok" for r in sel]))
    return out


def paired(a: list[dict], b: list[dict], answerable_only: bool) -> dict:
    ma = {r["qa_id"]: r for r in a}
    mb = {r["qa_id"]: r for r in b}
    ids = [k for k in ma if k in mb and (not answerable_only or mb[k].get("answerable", True))]
    res = {}
    for name in ["all", *GROUPS]:
        keep = [k for k in ids if name == "all" or group_of(mb[k]["task"]) == name]
        if not keep:
            continue
        d = np.array([float(bool(mb[k]["correct"])) - float(bool(ma[k]["correct"])) for k in keep])
        s = np.array([mb[k]["scene_group"] for k in keep])
        res[name] = {"n": len(keep), "diff_b_minus_a": float(d.mean()), "ci95": boot_ci(d, s)}
    return res


def main() -> None:
    split = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "val"
    runs = RUNS[split]
    data = {k: load(tag) for k, (tag, _) in runs.items()}
    # The predicted-mask runs carry the answerable flag; use the same question set for every run.
    answerable_ids = {r["qa_id"] for r in data["C_rgb_predmask"] if r.get("answerable", True)}
    report = {
        "split": split,
        "runs": {k: {"reports_dir": tag, "description": desc, "n": len(data[k])} for k, (tag, desc) in runs.items()},
        "not_measured": {"identification (refer_color)": "not in the nine-task question set"},
        "all_questions": {k: summarise(v, False, answerable_ids) for k, v in data.items()},
        "answerable_only": {k: summarise(v, True, answerable_ids) for k, v in data.items()},
        "paired_all_questions": {
            "effect of predicted masks, RGB (C - A)": paired(data["A_rgb_gtmask"], data["C_rgb_predmask"], False),
            "effect of predicted masks, RGB+depth (D - B2)": paired(data["B2_rgbdepth_gtmask"], data["D_rgbdepth_predmask"], False),
            "depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C)": paired(data["C_rgb_predmask"], data["D_rgbdepth_predmask"], False),
            "depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A)": paired(data["A_rgb_gtmask"], data["B2_rgbdepth_gtmask"], False),
        },
    }
    out_json = REPORTS / f"phase4_summary_{split}.json"
    out_json.write_text(json.dumps(report, indent=2))

    lines = [f"# Phase 4 {split} summary (oracle vs predicted masks)", "",
             f"{split} split. Identification is not measured (no `refer_color` questions in this set).", ""]
    for key in ["all_questions", "answerable_only"]:
        lines += [f"## {key.replace('_', ' ')}", "", "| run | group | n | accuracy | 95% CI |", "|---|---|---|---|---|"]
        for run, res in report[key].items():
            for g in ["all", *GROUPS]:
                if g in res:
                    r = res[g]
                    lines.append(f"| {run} | {g} | {r['n']} | {r['accuracy']:.3f} | [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] |")
            lines.append(f"| {run} | invalid_id rate | | {res['invalid_id_rate']:.3f} | |")
        lines.append("")
    lines += ["## paired differences (all questions, scene-group bootstrap)", "",
              "| comparison | group | n | diff | 95% CI |", "|---|---|---|---|---|"]
    for comp, res in report["paired_all_questions"].items():
        for g, r in res.items():
            lines.append(f"| {comp} | {g} | {r['n']} | {r['diff_b_minus_a']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] |")
    lines += ["", "Note: the two 'depth adapter minus V2 adapter' rows compare different adapters (LoRA rank 32 vs 16, a",
              "separate training run), so they mix the depth input with those differences. The clean depth ablation",
              "is `exp_a_rgb` vs `exp_b_depth` (Phase 2)."]
    (REPORTS / f"phase4_summary_{split}.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out_json} and phase4_summary_{split}.md")


if __name__ == "__main__":
    main()
