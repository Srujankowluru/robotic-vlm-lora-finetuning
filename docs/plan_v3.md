# Plan beyond V2

Target: language-guided RGB-D scene understanding and grasp affordance grounding. V2 (oracle
masks, Qwen3-VL-4B QLoRA, camera-frame 3D) is the baseline; each phase below is a measured
change against it. This is a target architecture, not a list of finished components.

| phase | question | selection data | status |
|---|---|---|---|
| 1 | Where does the V2 adapter fail? | val (test, YCB-V descriptive) | done, `docs/error_analysis.md` |
| 2 | Does depth input help depth questions? A = RGB, B = RGB + depth image, C = geometry route | val | C measured; A and B ready to train |
| 3 | Do LoRA rank, learning rate, weight decay, epochs or seeds change the result? | val | waits for Phase 2 |
| 4 | How much is lost with predicted instead of oracle masks? | val | done (val only), `results/reports/phase4_summary_val.md` |
| 5 | Grasp candidates on the selected object, ranked by a learned model (GraspNet subset) | GraspNet val | not started |
| 6 | One end-to-end demo with predicted masks, selection, 3D position and best grasp | — | not started |

## Rules

- Validation selects; the OCID test split and YCB-Video are run once per selected
  configuration. They were already scored once with the V2 adapter (2026-11-20); a new winner
  gets one more run and both results are reported with their dates.
- Paired comparisons on identical questions with scene-group resampling
  (`vlg.evaluation.metrics.paired_bootstrap`, `scripts/compare_runs.py`).
- Phase 2/3 runs select checkpoints by exact-match accuracy on all 1354 validation questions
  every 250 steps (`training.select_metric: val_accuracy`); the 200-question loss subset is kept
  only for the curve.
- Validation and test questions are never regenerated or reweighted. Training question mix
  may change, and if it does the run says so.
- No robot execution, robot-frame coordinates or physical grasp success is claimed.

## Phase 2 design

| variant | model input | depth questions answered by |
|---|---|---|
| A | RGB with numbered outlines (V2) | VLM |
| B | A + fixed-range depth colour map (0.5–1.6 m, turbo, white outlines, same numbers) | VLM |
| C | A, plus a text-only routing call | geometry: masked robust median depth per candidate |

C's depth answers come from the same masked median depths the questions were generated from,
so on clean depth they agree with the gold answer by construction. C is reported as an upper
bound for depth questions, with routing accuracy, latency and corrupted-depth results; it
becomes a real test with predicted masks in Phase 4.

## Phase 3 sequence (after Phase 2 picks the input)

1. LoRA rank 8 / 16 / 32 (alpha 16 / 32 / 64), learning rate 1e-4.
2. Learning rate 5e-5 / 1e-4 / 2e-4 at the best rank.
3. Weight decay 0 vs 0.01.
4. Up to 3 epochs with accuracy-based early stopping (patience 2 evaluations).
5. Second seed (`training.seed`) of the winner.

Differences under about 0.02 are not distinguishable with one run; report the paired interval.

## Phase 4 result (oracle vs predicted masks, validation only)

Run with `scripts/evaluate.py` (`--qa-file val_predmask` for predicted masks) and summarised by
`scripts/summarize_phase4.py` into `results/reports/phase4_summary_val.{md,json}`. Predicted masks
come from the depth-plane proposer (`evaluate_predicted_masks.py`, 360 frames, answerable 0.655).
Adapters were selected on this validation split, so the numbers are not held-out; see the test
results below.

| condition | run | all 1354 | answerable 887 (predicted masks) |
|---|---|---|---|
| A: RGB + outlines, oracle masks | `qwen3vl4b_qlora_val` (V2 adapter) | 0.886 | 0.875 (same 887 questions) |
| B2: RGB + depth, oracle masks | `phase4_B2_rgbdepth_gtmask_val` (r32 depth adapter) | 0.905 | 0.891 |
| C: RGB + outlines, predicted masks | `phase4_C_rgb_predmask_val` | 0.626 | 0.781 |
| D: RGB + depth, predicted masks | `phase4_D_rgbdepth_predmask_val` | 0.640 | 0.802 |

Per group, predicted masks, all questions (A -> C, B2 -> D):

- counting (201, no mask overlay): 0.716 / 0.697, unchanged by masks.
- spatial relations (296): 0.997 -> 0.889; 1.000 -> 0.882.
- target selection (592): 0.934 -> 0.515; 0.958 -> 0.549.
- depth (265): 0.785 -> 0.509; 0.838 -> 0.532.
- identification: not measured (no `refer_color` questions in the nine-task set).

Paired, scene-group bootstrap: the mask effect is -0.26 overall (CI [-0.33, -0.19]) and is
driven by target selection and depth questions. Depth input helps with predicted masks by +0.015
overall (CI [+0.004, +0.026]), mainly on target selection (+0.034) and depth (+0.023), and is
not distinguishable from zero for counting or spatial relations. This is a comparison of two
adapters (rank 32 + depth vs rank 16, RGB), not a pure depth-input effect. Invalid IDs under predicted
masks: 2.6% (C), 2.0% (D); they count as wrong. Of the 353 correct answers lost from A to C,
270 are on the 467 questions the predicted masks cannot answer (accuracy there falls from 0.908
to 0.330), and 83 are on the 887 answerable ones (0.875 to 0.781). The coverage limit of the
proposer therefore accounts for most of the loss.

Not run: condition A from the plan (plain RGB without outlines). No model was trained on that
input, so it is not reported as a score.

## Phase 4 coverage diagnosis (validation, `scripts/analyze_predmask_coverage.py`)

Why 467 of 1354 predicted-mask questions cannot be answered. The proposer is unchanged; every
ground-truth object is classified by its first failure (`results/reports/predmask_coverage_val.md`).
The re-run reproduces the existing numbers (1688 of 2780 objects matched, recall 0.607; 467
unanswerable; 0 disagreements with the written answerable flags).

| unmatched object reason | objects | share of unmatched |
|---|---|---|
| merged with another object (one mask spans >= 2 objects) | 1023 | 0.937 |
| boundary mismatch (similar size, IoU 0.1-0.5) | 56 | 0.051 |
| fragment (mask under half the object) | 13 | 0.012 |
| no depth, below height threshold, assignment conflict, no proposal | 0 | 0 |

The no-proposal reasons (outside the height band, on depth edges, component too large or too
small, no core) are all zero: the proposer does produce a region for every object. The failure is
merging. Of the 1023 merged objects, the covering mask spans two or more objects in 1014 cases.

- Questions blocked by merging: 436 of 467 (first blocking reason); boundary 19; fragment 12.
- Touching objects are missed 47% of the time (1090 of 2313); non-touching objects 0.4% (2 of 467).
- Unanswerable rate by arrangement: ARID20 stacked 51%, YCB10 with 7+ objects 63%, ARID20 free 3%.
- Invalid IDs: 35 (C) and 27 (D) answers, all on unanswerable questions, none on answerable ones.
  They are a symptom of missing candidates, not a separate ID bug.
- Among answerable non-counting questions, the error rate rises with the number of unmatched
  predicted masks in the frame: 9% with none, 16% with one, 17% with two, 27% with three or more.
  This is correlational; clutter may explain part of it.

Consequence: the predicted-mask gap is mostly a segmentation problem (one component for several
touching objects), not an object-missing problem. Retraining the VLM would not fix it. The next
step, if any, is in the proposer (splitting touching objects), and any change must be re-selected on
validation before it is used on test.

## Phase 4 test split (run once, after the configurations were frozen)

Frozen: V2 adapter (RGB + outlines) and r32 depth adapter, both selected on validation; the
depth-plane proposer; `scripts/evaluate.py` with the same settings. The test predicted-mask
question set was generated with `evaluate_predicted_masks.py --split test --write-qa` (answerable
643 of 1354, identical to the archived proposer report). Ground-truth test runs were scored
earlier (V2 on 2026-11-20, r32 depth on 2026-11-30); the two predicted-mask runs are new.
Results in `results/reports/phase4_summary_test.{md,json}`.

| condition | all 1354 | answerable 870 |
|---|---|---|
| A: RGB + outlines, oracle masks | 0.885 | 0.864 |
| B2: RGB + depth, oracle masks | 0.880 | 0.854 |
| C: RGB + outlines, predicted masks | 0.608 | 0.746 |
| D: RGB + depth, predicted masks | 0.627 | 0.769 |

Per group, oracle -> predicted (A -> C): target selection 0.923 -> 0.493, depth 0.794 -> 0.494,
spatial 0.997 -> 0.873, counting unchanged at 0.688.

Paired: the mask effect is -0.28 (RGB) and -0.25 (RGB + depth). The B2-vs-A and D-vs-C rows
compare two different adapters (rank 32 with depth input vs the rank-16 V2 adapter, separate
training runs), so they are not a clean depth-input effect. Read as adapter comparisons: on test
with oracle masks B2 - A = -0.004 (CI [-0.016, +0.008]), the validation gain of +0.018 did not
replicate; with predicted masks D - C = +0.019 (CI [+0.002, +0.034]), mainly target selection
(+0.038). The clean depth ablation is the Phase 2 pair `exp_a_rgb` vs `exp_b_depth` (+0.004 overall,
CI [-0.008, +0.019]), which Phase 4 does not replace. The validation adapters carry selection
optimism, consistent with the val-to-test drop for the depth adapter (0.905 -> 0.880, oracle masks).

Identification is not measured. Plain RGB without labels was not run: the adapters were trained
with numbered candidates, and the questions refer to those numbers, so a plain-image run would
measure the removed labels rather than the outline effect. No model has been scored on it.
