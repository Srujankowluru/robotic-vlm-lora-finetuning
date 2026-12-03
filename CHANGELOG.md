# Changelog

## V2.1 - unreleased

Added after the Phase 2/3 experiments (details and caveats in `docs/task_grounding.md`):

- Predicted-mask proposers (`vlg.perception`): depth-plane baseline, optional SAM, IoU matching. Measured without a model: val recall 0.607, 65.5% of questions answerable. The model has not been scored on predicted-mask questions.
- Task-conditioned question families (refer by colour, safest grasp region, object to move first): generated for all splits, not trained on.
- Safe-grasp map and planar grasp ranking (`vlg.grasp`): geometric heuristic, unit-tested, not learned.
- Uncertainty: answer-token confidence, calibration metrics, geometric reliability (AUROC 0.78 val, 0.76 test against the cloud reference), accept/abstain decision.
- `scripts/evaluate.py --confidence --qa-file`, `QADataset` per-row depth overlay.
- README rewritten to the measured Phase 2/3 results, including that depth input and rank 32 do not clear the seed spread.

## V2 — unreleased

Real RGB-D grounding on OCID. The VLM selects a numbered instance. Geometry computes the camera-frame position from the mask and the depth. Masks are the dataset labels.

Measured so far, all on the local 8 GB GPU: scene-grouped splits, intrinsics fitted from training clouds, question set, localisation check on the OCID test split, pretrained Qwen3-VL-4B on a 300-question validation subset (exact match 0.737). QLoRA training has been smoke-tested for 4 steps and has not been run. YCB-Video BOP'19 is prepared for a later cross-dataset evaluation.

## V1 — tag `v1` (`94b1ea4`, 2026-11-15)

Synthetic tabletop scenes drawn with Pillow. SmolVLM-500M LoRA and Qwen3-VL-4B 4-bit QLoRA. Exact match on the synthetic 300-question test set: SmolVLM 0.793 (2 epochs) and 0.827 (best of 6 epochs); Qwen3-VL-4B QLoRA 0.983. Not a camera-image result.
