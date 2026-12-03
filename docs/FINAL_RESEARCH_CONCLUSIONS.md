# Final research conclusions — RGB-D VLM grounding on OCID

**Status:** frozen 2026-12-03.  
**Repo:** `robotic-vlm-lora-finetuning`  
**Model:** Qwen3-VL-4B-Instruct, NF4 QLoRA (primary V2 adapter `~/vlg-runs/qwen3vl4b_qlora/best`, rank 16).  
**Data:** OCID val/test, 1354 questions each (nine-task set with numbered candidate overlays).

This document consolidates measured results only. Detail lives in `docs/plan_v3.md`, `docs/task_grounding.md`, `results/reports/phase4_summary_{val,test}.*`, `predmask_coverage_val.*`, `confidence_summary.*`, and `sam2_val_comparison.*`.

---

## Headline

1. **Depth as an extra VLM input is a small, non-decisive gain** on this fair RGB vs RGB-D pair (+0.004 val; CI includes zero).
2. **Upstream instance masks dominate downstream accuracy.** Switching from oracle to depth-plane predicted masks costs ~26 points on val (0.886 → 0.626).
3. **That loss is mostly segmentation merging of touching objects** (~94% of unmatched gold instances), not “missing” objects or VLM parse failures.
4. **SAM 2.1 (tiny) + the same plane filter** reduces merges sharply on val and lifts VLM accuracy (0.626 → 0.677). Val-only; not a test claim.
5. **Token confidence is well calibrated with oracle masks** and useful for selective prediction; **with predicted masks it is overconfident** and barely usable for high-accuracy abstention.

---

## 1. RGB versus RGB-D

**Design.** Phase 2 fair pair: `exp_a_rgb` vs `exp_b_depth` (same LoRA recipe; depth = colormap second view). Both use numbered overlays / candidate IDs. This is **not** “plain RGB without outlines.”

| Condition | Val accuracy | Scene-bootstrap 95% CI |
|---|---|---|
| RGB + overlays (`exp_a_rgb`) | 0.894 | [0.873, 0.915] |
| RGB + depth colormap (`exp_b_depth`) | 0.899 | [0.872, 0.924] |
| Δ (depth − RGB) | **+0.004** | **[−0.008, +0.019]** |

**Interpretation.** Depth does not hurt and may help slightly, but the paired interval includes zero. Differences under ~0.02 are not distinguishable with a single paired run on this split. Phase 3 rank/LR/seed sweeps showed rank-32 gains on the order of seed noise; do not over-claim hyperparameter wins.

**Phase 4 adapter rows are not a clean depth ablation.** Comparing V2 (r16, RGB) to the r32 depth adapter mixes rank, training run, and input. On **test** with oracle masks that comparison even reverses slightly (0.885 vs 0.880). Prefer Phase 2 for the depth-input claim.

**Sources:** `results/reports/compare/exp_a_rgb__vs__exp_b_depth.json`, `docs/plan_v3.md`.

---

## 2. Oracle versus predicted-mask performance

Predicted masks (unless noted) = **depth-plane proposer**, matched 1:1 to OCID instances at IoU ≥ 0.5. Adapters selected on validation; test was run once after freeze.

### Validation (all 1354 / answerable 887)

| Condition | All | Answerable subset |
|---|---|---|
| A — V2, RGB, **oracle** | **0.886** | 0.875 |
| B2 — r32 depth adapter, RGB+depth, oracle | 0.905 | 0.891 |
| C — V2, RGB, **depth-plane predmask** | **0.626** | 0.781 |
| D — r32 depth adapter, predmask | 0.640 | 0.802 |

Paired mask effect (C − A): **−0.261** [−0.331, −0.188]. Same story for D − B2 (−0.264).

Largest drops: **target selection** (0.934 → 0.515) and **depth** (0.785 → 0.509). **Counting** unchanged (no overlay dependence).

Of **353** correct answers lost A→C, **270** fall on the **467** unanswerable questions (acc there 0.908 → 0.330); **83** on answerable ones (0.875 → 0.781). Coverage, not VLM “forgetting,” explains most of the gap.

### Test (frozen once)

| Condition | All 1354 | Answerable 870 |
|---|---|---|
| A oracle | 0.885 | 0.864 |
| B2 oracle | 0.880 | 0.854 |
| C predmask | 0.608 | 0.746 |
| D predmask | 0.627 | 0.769 |

Mask effect ~−0.25 to −0.28. Same task pattern as val.

**Sources:** `results/reports/phase4_summary_{val,test}.{md,json}`.

---

## 3. Segmentation coverage and error propagation

Depth-plane on **360 val frames** (2780 gold objects):

| Metric | Value |
|---|---|
| Recall / precision / mean matched IoU | 0.607 / 0.649 / 0.879 |
| Answerable questions | 887 / 1354 (**65.5%**) |
| Merged predictions (seg report) | 525 |
| Unmatched objects labeled `merged_with_other` | **1023 / 1092 unmatched (93.7%)** |

Coverage diagnosis (`analyze_predmask_coverage.py`):

- No-proposal / no-depth / height-band failures: **0**. The proposer always produces *some* region; it **merges** touching instances.
- Touching objects missed **47%** of the time vs **0.4%** for non-touching.
- Unanswerable questions: first blocking reason merge **436 / 467**.
- Invalid candidate IDs under predmask appear on **unanswerable** questions only — a symptom of missing/wrong candidates, not a separate ID bug.
- Even among answerable non-counting questions, error rate rises with unmatched distractor masks in the frame (correlational with clutter).

**Consequence:** Retraining the VLM alone cannot close the oracle→predmask gap. The binding constraint is instance separation in clutter.

**Sources:** `results/reports/predmask_coverage_val.{md,json}`, `predicted_masks_depth_plane_val.json`.

---

## 4. SAM2 versus depth-plane (validation only)

**Setup.** `Sam2Proposer`: Transformers `mask-generation` with **`facebook/sam2.1-hiera-tiny`**, same support-plane filter as SAM/depth-plane. Isolated outputs (`val_predmask_sam2`, `overlays_predmask_sam2`). Same 360 frames, same V2 adapter, same `evaluate.py` scoring as Phase 4 C. Checkpoint/AMG knobs and package versions stored in the report.

| | Depth-plane | SAM2.1 tiny |
|---|---|---|
| Recall | 0.607 | **0.686** |
| Precision | 0.649 | **0.703** |
| Merges | 525 | **12** |
| Missed objects | 1092 | 873 |
| Answerable questions | 0.655 | **0.705** |
| Mean propose time | (CPU path) | ~2.9 s/frame (GPU) |
| VLM RGB acc (V2) | 0.626 [0.548, 0.698] | **0.677 [0.623, 0.743]** |

**Interpretation.** On this validation set, SAM2 strongly reduces the merge failure mode that dominated depth-plane coverage and yields a clear VLM lift (~+5 points) still well below oracle (0.886). **Do not** state that SAM2 is generally better: no test split, no other checkpoints, plane filter still required, laptop-timed AMG.

**Sources:** `results/reports/sam2_val_comparison.{md,json}`, `predicted_masks_sam2_val.json`, `phase4_C_rgb_predmask_sam2_val/`.

---

## 5. Confidence and calibration

**Definition.** Confidence = joint probability of the answer-value tokens (`answer_confidence` in `evaluate.py --confidence`). Summarised in `confidence_summary.md` (tags `conf_v2_val`, `conf_v2_val_predmask`). Val only for the executed path; test columns blank.

### Oracle masks (V2)

| | Value |
|---|---|
| Accuracy / mean conf | 0.886 / 0.887 |
| ECE / Brier | **0.016** / 0.066 |
| AUROC (conf → correct) | **0.921** [0.899, 0.935] |
| Selective: target 90% / 95% acc | thresh 0.36 → cov **98%**; thresh 0.65 → cov **87%** |

Spatial relations are nearly perfect and highly confident; counting and depth are harder and less separable.

### Depth-plane predicted masks (V2)

| | Value |
|---|---|
| Accuracy / mean conf | 0.626 / **0.839** |
| ECE | **0.213** (strong overconfidence) |
| AUROC | 0.759 [0.698, 0.800] |
| Selective @ 90% / 95% target | near-ceiling thresh → cov only **~8% / ~6%** |

Confidence only weakly tracks missing masks (mean conf answerable 0.864 vs unanswerable 0.790; AUROC conf→answerable **0.670**). High confidence still appears on many unanswerable items.

**Takeaway.** With oracle candidates, abstention is practical. With a broken proposer, the model often “sounds sure” while selecting wrong or invalid IDs — calibration does not replace better masks.

Optional not run: task-family zero-shot confidence (`task_v2_val`).

---

## 6. Overall research contributions

1. **End-to-end OCID grounding stack** for a 4B VLM under 8 GB: QLoRA training, numbered-overlay QA, strict scoring, scene-bootstrap CIs, RGB vs RGB-D controls.
2. **Fair measurement that depth input is marginal** once candidate overlays are fixed; larger Phase 4 “depth adapter” gaps are confounded with rank/training.
3. **Causal chain from instance segmentation → VLM failure:** oracle vs predicted masks, answerable subset analysis, and a failure taxonomy showing **merging**, not absence, as the dominant error.
4. **Proposer ablation path** (depth-plane → SAM2.1 tiny) showing merge rate and downstream accuracy move together, without retraining the VLM.
5. **Reliability layer:** token-level confidence, ECE/AUROC/AURC, and selective prediction — strong under oracle masks, degraded under predicted masks.
6. **Engineering reproducibility** under laptop constraints: frozen tags/reports, isolated predmask artifacts, explicit checkpoint and AMG configs for SAM2.

Central scientific claim: **for this overlay-conditioned VLM, segmentation quality is the binding constraint; depth fusion and LoRA tweaks are second-order.**

---

## 7. Limitations and future work

### Limitations

- **Overlays are part of the task.** “RGB” means RGB + numbered candidates. Plain RGB without outlines was not trained or evaluated (would be a different experiment).
- **Identification** (`refer_color` / open naming) is not in the nine-task scores.
- **SAM2 is validation-only.** No test eval, no larger SAM2 variants, no hyperparameter selection beyond defaults + plane filter.
- **Confidence test transfer** not measured (thresholds chosen on val; test conf runs not executed).
- **Single primary seed / adapter** for most VLM tables; Phase 3 already warns seed ≈ rank effects.
- **Hardware:** one laptop GPU (~8 GB); AMG ~3 s/frame — not a robotics-rate perception stack.
- **Domain:** OCID tabletop clutter; not outdoor, deformable, or multi-view temporal reasoning.
- Phase 4 B2/D vs A/C mix adapter identity with modality.

### Future work (priority order)

1. **Proposer:** split touching instances (SAM2 refinements, class-agnostic detectors, or learned instance heads); **select on val, then freeze and evaluate on test**.
2. **Close the loop:** RGB (± depth) VLM eval on test with the frozen SAM2 (or better) predmask set; optional confidence on that set.
3. **Train for robustness:** fine-tune or augment with predicted-mask overlays / distractors once the proposer is stable.
4. **Plain-RGB and identification** baselines if the research question expands beyond candidate-ID grounding.
5. **Deployability:** latency, streaming, and grasp execution — out of scope for the current metrics freeze.

---

## Artifact index

| Topic | Primary artifacts |
|---|---|
| RGB vs RGB-D | `results/reports/compare/exp_a_rgb__vs__exp_b_depth.json` |
| Oracle vs predmask | `results/reports/phase4_summary_{val,test}.*`, `phase4_*` |
| Coverage | `results/reports/predmask_coverage_val.*`, `predicted_masks_depth_plane_*.json` |
| SAM2 | `results/reports/sam2_val_comparison.*`, `predicted_masks_sam2_val.json`, `phase4_C_rgb_predmask_sam2_val/` |
| Confidence | `results/reports/conf_v2_val/`, `conf_v2_val_predmask/`, `confidence_summary.*` |
| Design narrative | `docs/plan_v3.md`, `docs/task_grounding.md`, `docs/FINAL_COMPLETION_AUDIT.md` |

---

*End of freeze document. Numbers above supersede older STATUS bullets where they disagree.*
