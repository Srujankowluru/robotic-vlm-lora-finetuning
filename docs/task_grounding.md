# Task-conditioned grounding, predicted masks, grasp ranking and uncertainty

This page covers the extensions added after the Phase 2/3 experiments. For each item it says what
was built, what was measured, and what has **not** been measured. Nothing here has a trained-model
score yet; the sections say where the number would come from.

## 1. One image, three instructions

![three instructions](../results/figures/task_grounding_three_instructions.png)

The same photo, three different instructions, three different grounded outputs. Left: "Find the green
object" returns that object's mask and 3D position. Middle: "Where is the safest place to grasp the green
object?" returns a point and its safe region. Right: "Which object must be moved first to reach the green
object?" returns the object that sits in front of it. In this frame the third answer is marked
**abstain**, because the keyboard's depth spread makes its 3D position unreliable.
The answers in this figure come from `RuleSelector` (the rules the questions were generated from), not
from a model.

| family | instruction | output | gold rule |
|---|---|---|---|
| `refer_color` | "Find the red object." | one candidate number | the instance whose dominant hue is red; no other object carries or substantially contains that hue |
| `grasp_region` | "Where is the safest place to grasp the red object?" | `{"grasp_point": [x, y]}` in pixels | a pixel inside that object's safe-grasp region (see 3) |
| `access_first` | "Which object must be moved first to reach the red object?" | one candidate number | the only object that touches the target over at least 15% of its surrounding ring and is at least 12 mm nearer to the camera at the shared boundary |

OCID has no object names, so a colour read from pixels is the only attribute used. A question is skipped
when the colour is not unique, the object is small (< 400 px), the safe region is too small, or there are
several blockers (each reason is counted in `data/metadata/ocid_task_qa_stats.json`).

| split | frames | refer_color | grasp_region | access_first |
|---|---|---|---|---|
| train | 1580 | 784 | 784 | 216 |
| val | 360 | 210 | 210 | 56 |
| test | 360 | 206 | 206 | 64 |

Code: `src/vlg/grounding/tasks.py` (generation and scoring), `task_pipeline.py` (pipeline and rule reference),
`scripts/generate_task_qa.py`, `scripts/demo_task_grounding.py`. Scoring a model on these questions:
`python scripts/evaluate.py --split val --qa-file val_task --adapter ...`. A `grasp_point` is correct when it
falls inside the gold region.

**Not done:** no model was trained on these families and none was scored on them. The existing adapters were
trained on the nine original tasks only, so they are expected to do poorly on `grasp_region` and
`access_first`. The honest next experiment is to train on `train_task`, select on `val_task`, and report
`test_task` once.

**Limits of the rules.** "Blocks" is geometry (adjacent and nearer at the boundary), not a statement about what
a gripper can reach. A colour name describes a dominant hue; a wooden block and a brown box are both "brown".
These are labels derived from the data by a stated rule, so a model that learns them has learned the rule.

## 2. Predicted masks instead of oracle masks

The pipeline so far used OCID's labelled instance masks. `vlg.perception.segmentation` produces masks from RGB-D
alone. The baseline, `DepthPlaneProposer`, fits the dominant plane by RANSAC, keeps what rises at least 8 mm
above it, splits at depth discontinuities and takes connected components. It is deterministic and CPU-only
(about 0.08 s per frame). A SAM backend (`SamProposer`) filters automatic masks by their height above that
plane; it needs downloaded weights and has not been run here.

Measured with `scripts/evaluate_predicted_masks.py`, IoU >= 0.5, one-to-one matching, no tuning on either split:

| split | frames | instance recall | precision | mean IoU of matches | frames with every object matched | questions still answerable |
|---|---|---|---|---|---|---|
| val | 360 | 0.607 | 0.649 | 0.879 | 0.297 | 0.655 |
| test | 360 | 0.624 | 0.631 | 0.879 | 0.319 | 0.643 |

When a mask is found it is a good one (mean IoU 0.88). The loss is in touching and stacked objects: recall is
0.95 on separated ARID20 objects and 0.47 on stacked ones, and 136 predictions in the stacked ARID20 val frames
cover more than one object. "Answerable" means every object a question names has a predicted mask, so it is an
**upper bound** on the accuracy of a predicted-mask pipeline (0.655 on val), not a model score. Counting questions
use the plain image and do not depend on masks.

`--write-qa` renders the numbered overlays from predicted masks, keeping each matched object's candidate number
so every question text stays valid, and writes `val_predmask.jsonl`. Scoring the fine-tuned model on it
(`scripts/evaluate.py --qa-file val_predmask`) was run in Phase 4 (see `docs/plan_v3.md`): 0.886 -> 0.626 on val
for the V2 adapter, and 0.885 -> 0.608 on test. The depth-image overlay is regenerated from the predicted masks as well, so no
oracle outline leaks into the second input.

## 3. Depth-aware reasoning: safety map and planar grasp ranking

`vlg.grasp.affordance.safety_map` scores every pixel of an object by three named terms: distance from the
silhouette, local depth flatness (no occluding edge or steep slope) and distance from other objects. The best
point is the deepest point of the connected high-score region, which is deterministic and central.
`vlg.grasp.planar.rank_planar_grasps` places closing lines in that region at 12 angles, measures the jaw width
from the depth, rejects candidates wider than the gripper or whose finger footprints land on another object,
and ranks the rest by antipodal contact normals, depth inside the object, flatness, spare opening and closeness
to the mask centroid.

This is a hand-built geometric ranker over image-plane grasps. It is **not** a 6-DoF grasp predictor, it is not
trained, the approach direction is the camera axis (a robot-frame grasp needs calibration that OCID does not
provide), and no physical grasp success is claimed. It stays separate from the VLM: the model chooses an object or a
point, and this module computes candidates on that object. A learned ranker (for example on a GraspNet subset)
would replace the scoring function and keep the candidate generator.

Checked by unit tests on synthetic shapes: a bar wider than the jaw is gripped across its short side; a neighbour
that would be hit by a finger removes that closing direction.

## 4. Uncertainty and abstention

Two separate signals, in `vlg.evaluation.uncertainty`:

* **Model confidence**: the probability the VLM gave the tokens of its answer value
  (`generate_with_scores`, `scripts/evaluate.py --confidence`). Calibration is reported by
  `scripts/evaluate_uncertainty.py` (ECE, Brier score, AUROC of confidence for correctness, risk-coverage).
  **Not run:** it needs a GPU pass with `--confidence`.
* **Geometric reliability** of the 3D position: valid-depth share, depth spread and mask size. Measured on
  CPU with `scripts/evaluate_geometry_reliability.py`. The two parameters were chosen on the train split and
  kept fixed on val and test. Reference: the mean of the object's own cloud points. "Bad" means more than 10 mm
  from that reference.

| split | objects | median error | share of estimates > 10 mm | AUROC (low reliability flags a bad estimate) | bad share, lowest vs highest reliability quartile |
|---|---|---|---|---|---|
| val | 2725 | 3.1 mm | 14.4% | 0.781 | 0.31 vs 0.00 |
| test | 2780 | 3.8 mm | 21.4% | 0.764 | 0.49 vs 0.08 |

`decide(model_confidence, geometry)` accepts an answer only when both clear a threshold and says which one failed;
missing evidence counts as failing. The pipeline records `model_confidence`, `geometry_reliability` and `decision`
in every result. The abstention thresholds are not chosen yet; they must be picked on validation predictions.

## What this adds up to

Built and measured without a model: the three question families, predicted-mask quality, geometry reliability.
Measured with a model in Phase 4: predicted-mask accuracy loss (`docs/plan_v3.md`).
Built, tested on synthetic inputs and not yet measured with a model: task-family accuracy, confidence calibration, grasp ranking against any external judgement.
