"""Confidence, calibration and selective prediction across runs of `scripts/evaluate.py --confidence`.

    python scripts/summarize_confidence.py

Confidence = the joint probability the model gave the tokens of its answer value (`answer_confidence`:
the digits of a candidate number or count, the relation word, the coordinates of a grasp point). An
output with no parsable value has no confidence; it is counted as confidence 0 (answered last) and is
always wrong.

For every run and question group the script reports accuracy, mean confidence, ECE (10 equal-width
bins), Brier score, AUROC of confidence for correctness (scene-group bootstrap CI), AURC and selective
accuracy. Thresholds that reach 90% / 95% answered accuracy are chosen on validation only and applied
unchanged to the test run. The threshold chosen on the oracle-mask validation run is also applied to the
predicted-mask runs, which is what a deployed system would do. Writes results/reports/confidence_summary.{json,md}
and results/figures/confidence_calibration.png.

ECE and Brier are not reported for `grasp_region`: many pixels are correct there, so the probability
of the emitted coordinates is not a probability of being correct. AUROC and risk-coverage remain valid.
"""

from __future__ import annotations

import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vlg.config import PROJECT_ROOT
from vlg.evaluation.uncertainty import (area_under_risk_coverage, auroc, brier_score, expected_calibration_error,
                                        risk_coverage, selective_accuracy)

REPORTS = PROJECT_ROOT / "results" / "reports"
FIGURES = PROJECT_ROOT / "results" / "figures"
# name: (val report, test report, model rows)
RUNS = {
    "V2 adapter, oracle masks": ("conf_v2_val", "conf_v2_test", "adapter"),
    "V2 adapter, predicted masks": ("conf_v2_val_predmask", "conf_v2_test_predmask", "adapter"),
    "V2 adapter, task families (zero-shot)": ("task_v2_val", "task_v2_test", "adapter"),
    "pretrained, task families (zero-shot)": ("task_v2_val", "task_v2_test", "base"),
}
GROUPS = {
    "counting": ["count"],
    "spatial_relations": ["relative_lr", "relative_ab"],
    "target_selection": ["closest_center", "closest_corner", "extreme", "neighbor"],
    "depth": ["depth_extreme", "depth_pair"],
    "identification": ["refer_color"],
    "grasp_region": ["grasp_region"],
    "access_first": ["access_first"],
}
NO_ECE = {"grasp_region"}
MIN_N_ECE = 100
TARGETS = (0.90, 0.95)
N_BOOT = 1000


def load(tag: str, model: str) -> list[dict] | None:
    p = REPORTS / tag / "predictions.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(line) for line in p.open()]
    return [r for r in rows if r.get("model", "adapter") == model]


def arrays(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    conf = np.array([r["confidence"] if r.get("confidence") is not None else 0.0 for r in rows], float)
    ok = np.array([bool(r["correct"]) for r in rows], float)
    groups = np.array([r["scene_group"] for r in rows])
    return conf, ok, groups


def auroc_ci(conf: np.ndarray, ok: np.ndarray, groups: np.ndarray, seed: int = 0) -> list[float] | None:
    uniq = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in uniq}
    rng, vals = np.random.default_rng(seed), []
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        a = auroc(conf[sel], ok[sel])
        if a is not None:
            vals.append(a)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > N_BOOT // 2 else None


def threshold_for(conf: np.ndarray, ok: np.ndarray, target: float) -> float | None:
    """Lowest confidence threshold whose answered subset (conf >= t) still reaches `target` accuracy."""
    best = None
    for t in np.unique(conf)[::-1]:
        sel = conf >= t
        if ok[sel].mean() >= target:
            best = float(t)
    return best


def apply_threshold(conf: np.ndarray, ok: np.ndarray, t: float | None) -> dict:
    if t is None:
        return {"threshold": None, "coverage": 0.0, "accuracy_answered": None, "n_answered": 0}
    sel = conf >= t
    return {"threshold": t, "coverage": float(sel.mean()), "n_answered": int(sel.sum()),
            "accuracy_answered": float(ok[sel].mean()) if sel.any() else None}


def bins(conf: np.ndarray, ok: np.ndarray, n_bins: int = 10) -> list[dict]:
    edges = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    return [{"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int((which == b).sum()),
             "mean_confidence": float(conf[which == b].mean()), "accuracy": float(ok[which == b].mean())}
            for b in range(n_bins) if (which == b).any()]


def calib(rows: list[dict], group: str) -> dict:
    conf, ok, g = arrays(rows)
    out = {"n": len(rows), "accuracy": float(ok.mean()), "mean_confidence": float(conf.mean()),
           "n_no_confidence": int(sum(r.get("confidence") is None for r in rows)),
           "auroc_confidence_predicts_correct": auroc(conf, ok), "auroc_ci95_scene_bootstrap": auroc_ci(conf, ok, g),
           "aurc": area_under_risk_coverage(conf, ok),
           "accuracy_at_coverage": {str(q): selective_accuracy(conf, ok, q) for q in (0.5, 0.75, 0.9)},
           "share_confidence_ge_0.99": float((conf >= 0.99).mean()),
           "accuracy_when_confidence_ge_0.99": float(ok[conf >= 0.99].mean()) if (conf >= 0.99).any() else None}
    if group in NO_ECE:
        out["ece"] = out["brier"] = None
        out["ece_note"] = "not valid: many correct pixels, token probability is not P(correct)"
    elif len(rows) < MIN_N_ECE:
        out["ece"] = out["brier"] = None
        out["ece_note"] = f"not reported: n < {MIN_N_ECE}"
    else:
        out["ece"], out["brier"] = expected_calibration_error(conf, ok), brier_score(conf, ok)
    return out


def by_group(rows: list[dict]) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for r in rows:
        for gname, tasks in GROUPS.items():
            if r["task"] in tasks:
                out[gname].append(r)
    return out


def summarise_run(val: list[dict], test: list[dict] | None) -> dict:
    res = {"val": {"all": calib(val, "all")}, "test": {"all": calib(test, "all")} if test else None}
    vg, tg = by_group(val), by_group(test) if test else {}
    for gname in GROUPS:
        if gname in vg:
            res["val"][gname] = calib(vg[gname], gname)
        if test and gname in tg:
            res["test"][gname] = calib(tg[gname], gname)
    vc, vo, _ = arrays(val)
    res["reliability_bins_val"] = bins(vc, vo)
    res["thresholds_chosen_on_val"] = {}
    for tgt in TARGETS:
        t = threshold_for(vc, vo, tgt)
        entry = {"val": apply_threshold(vc, vo, t)}
        if test:
            tc, to, _ = arrays(test)
            entry["test"] = apply_threshold(tc, to, t)
        res["thresholds_chosen_on_val"][str(tgt)] = entry
    if test:
        tc, to, _ = arrays(test)
        res["reliability_bins_test"] = bins(tc, to)
    if any("answerable" in r for r in val):
        res["answerability"] = {}
        for split, rows in (("val", val), ("test", test)):
            if not rows:
                continue
            c, o, _ = arrays(rows)
            ans = np.array([bool(r.get("answerable", True)) for r in rows], float)
            res["answerability"][split] = {
                "n_answerable": int(ans.sum()), "n_unanswerable": int((1 - ans).sum()),
                "mean_conf_answerable": float(c[ans == 1].mean()), "mean_conf_unanswerable": float(c[ans == 0].mean()),
                "acc_unanswerable": float(o[ans == 0].mean()),
                "share_unanswerable_conf_ge_0.99": float((c[ans == 0] >= 0.99).mean()),
                "auroc_confidence_predicts_answerable": auroc(c, ans)}
    return res


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def main() -> None:
    report, curves = {"confidence_definition": __doc__.split("\n\n")[2].replace("\n", " "), "runs": {}}, {}
    for name, (vtag, ttag, model) in RUNS.items():
        val, test = load(vtag, model), load(ttag, model)
        if not val:
            report["runs"][name] = {"status": f"not run: results/reports/{vtag} missing"}
            continue
        report["runs"][name] = {"val_report": vtag, "test_report": ttag if test else None, "model": model,
                                **summarise_run(val, test)}
        curves[name] = (arrays(val)[:2], arrays(test)[:2] if test else None)
    # deployment check: the oracle-mask validation threshold applied to the predicted-mask runs
    oracle = load(*RUNS["V2 adapter, oracle masks"][::2])
    pred_val, pred_test = load("conf_v2_val_predmask", "adapter"), load("conf_v2_test_predmask", "adapter")
    if oracle and pred_val:
        oc, oo, _ = arrays(oracle)
        report["oracle_threshold_on_predicted_masks"] = {}
        for tgt in TARGETS:
            t = threshold_for(oc, oo, tgt)
            e = {"threshold": t, "val_predmask": apply_threshold(*arrays(pred_val)[:2], t)}
            if pred_test:
                e["test_predmask"] = apply_threshold(*arrays(pred_test)[:2], t)
            report["oracle_threshold_on_predicted_masks"][str(tgt)] = e
    (REPORTS / "confidence_summary.json").write_text(json.dumps(report, indent=2))

    L = ["# Confidence, calibration and selective prediction", "",
         "Generated by `scripts/summarize_confidence.py`. " + report["confidence_definition"], ""]
    for name, r in report["runs"].items():
        L += [f"## {name}", ""]
        if "status" in r:
            L += [r["status"], ""]
            continue
        L += ["| split | group | n | accuracy | mean conf | ECE | Brier | AUROC [95% CI] | AURC | acc@50% | acc@75% | share conf>=0.99 | acc there |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for split in ("val", "test"):
            for g, c in (r[split] or {}).items():
                ci = c["auroc_ci95_scene_bootstrap"]
                a = f"{fmt(c['auroc_confidence_predicts_correct'])} [{fmt(ci[0]) if ci else '-'}, {fmt(ci[1]) if ci else '-'}]"
                L.append(f"| {split} | {g} | {c['n']} | {fmt(c['accuracy'])} | {fmt(c['mean_confidence'])} | {fmt(c['ece'])} | "
                         f"{fmt(c['brier'])} | {a} | {fmt(c['aurc'])} | {fmt(c['accuracy_at_coverage']['0.5'])} | "
                         f"{fmt(c['accuracy_at_coverage']['0.75'])} | {fmt(c['share_confidence_ge_0.99'])} | "
                         f"{fmt(c['accuracy_when_confidence_ge_0.99'])} |")
        L += ["", "Thresholds chosen on validation, applied unchanged to test:", "",
              "| target accuracy | threshold | val coverage | val accuracy | test coverage | test accuracy |", "|---|---|---|---|---|---|"]
        for tgt, e in r["thresholds_chosen_on_val"].items():
            v, t = e["val"], e.get("test", {})
            L.append(f"| {tgt} | {fmt(v['threshold'], 4)} | {fmt(v['coverage'])} | {fmt(v['accuracy_answered'])} | "
                     f"{fmt(t.get('coverage'))} | {fmt(t.get('accuracy_answered'))} |")
        if "answerability" in r:
            L += ["", "Does confidence notice a missing mask? (`answerable` = every named object has a predicted mask)", "",
                  "| split | answerable / unanswerable | mean conf answerable | mean conf unanswerable | acc unanswerable | unanswerable with conf>=0.99 | AUROC conf -> answerable |",
                  "|---|---|---|---|---|---|---|"]
            for split, a in r["answerability"].items():
                L.append(f"| {split} | {a['n_answerable']} / {a['n_unanswerable']} | {fmt(a['mean_conf_answerable'])} | "
                         f"{fmt(a['mean_conf_unanswerable'])} | {fmt(a['acc_unanswerable'])} | "
                         f"{fmt(a['share_unanswerable_conf_ge_0.99'])} | {fmt(a['auroc_confidence_predicts_answerable'])} |")
        L.append("")
    if "oracle_threshold_on_predicted_masks" in report:
        L += ["## Oracle-mask validation threshold applied to predicted masks", "",
              "| target accuracy | threshold | val predmask coverage | val predmask accuracy | test predmask coverage | test predmask accuracy |",
              "|---|---|---|---|---|---|"]
        for tgt, e in report["oracle_threshold_on_predicted_masks"].items():
            v, t = e["val_predmask"], e.get("test_predmask", {})
            L.append(f"| {tgt} | {fmt(e['threshold'], 4)} | {fmt(v['coverage'])} | {fmt(v['accuracy_answered'])} | "
                     f"{fmt(t.get('coverage'))} | {fmt(t.get('accuracy_answered'))} |")
        L.append("")
    (REPORTS / "confidence_summary.md").write_text("\n".join(L) + "\n")

    if curves:
        fig, ax = plt.subplots(2, len(curves), figsize=(4.2 * len(curves), 7.5), squeeze=False)
        for j, (name, (v, t)) in enumerate(curves.items()):
            for split, data, style in (("val", v, "o-"), ("test", t, "s--")):
                if data is None:
                    continue
                c, o = data
                b = bins(c, o)
                ax[0, j].plot([x["mean_confidence"] for x in b], [x["accuracy"] for x in b], style, label=split)
                cov, risk = risk_coverage(c, o)
                ax[1, j].plot(cov, 1 - risk, style[1:], label=split)
            ax[0, j].plot([0, 1], [0, 1], "k:", lw=0.8)
            ax[0, j].set(title=name, xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1.02))
            ax[1, j].set(xlabel="coverage (most confident first)", ylabel="accuracy of answered", ylim=(0, 1.02))
            ax[0, j].legend(), ax[1, j].legend()
        fig.tight_layout()
        FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES / "confidence_calibration.png", dpi=110)
    print(f"wrote {REPORTS / 'confidence_summary.md'}")


if __name__ == "__main__":
    main()
