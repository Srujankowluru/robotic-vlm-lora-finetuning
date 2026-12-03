# Changelog

## V2.1 — OCID research freeze (2026-12-03)

The OCID RGB-D grounding work has progressed beyond the earlier Phase 2/3 status notes. The measured results and caveats are consolidated in [`docs/FINAL_RESEARCH_CONCLUSIONS.md`](docs/FINAL_RESEARCH_CONCLUSIONS.md).

- **Predicted masks are evaluated end to end.** With the V2 adapter, validation accuracy is 0.626 using depth-plane predicted masks versus 0.886 with oracle masks; the frozen test results are 0.608 versus 0.885. The main failure mode is merged touching instances, not a claim that the VLM itself forgot the task.
- **SAM 2.1 tiny is validation-only.** On the validation comparison it raises answerable-question coverage from 0.655 to 0.705 and VLM accuracy from 0.626 to 0.677, while reducing the reported merges from 525 to 12. No SAM2 test result is claimed.
- **Confidence is evaluated on validation.** With oracle masks, ECE is 0.016 and AUROC is 0.921. With depth-plane predicted masks, ECE is 0.213 and AUROC is 0.759; confidence is overconfident when candidate masks are poor. Test confidence transfer was not measured.
- **RGB versus RGB-D remains a small, non-decisive comparison** (+0.004 validation accuracy; paired interval includes zero). Do not interpret the separate Phase 4 adapter comparison as a clean modality ablation.
- Task-conditioned question families (including colour reference, safest grasp region and object-to-move-first) were generated but not used to train the frozen nine-task model. The geometric safe-grasp map and planar grasp ranking remain heuristics, not learned grasp policies.
- The evaluation code includes answer-token confidence and per-row depth overlays. See the final research conclusions for the measured protocol and artifact index.

## V2 — real RGB-D grounding on OCID

The V2 work uses real OCID RGB-D frames with numbered candidate overlays. The VLM selects a candidate instance; geometry uses the selected mask and depth to estimate a camera-frame position. The current research freeze includes Qwen3-VL-4B-Instruct NF4 QLoRA evaluation, oracle and predicted-mask comparisons, validation-only SAM2 comparison, and validation confidence analysis.

**Scope:** this is tabletop visual grounding and camera-frame geometry, not robot control, base-frame calibration, or a real-time manipulation stack. See `docs/FINAL_RESEARCH_CONCLUSIONS.md` for the limitations.

## V1 — tag `v1` (`94b1ea4`, 2026-11-15)

Synthetic tabletop scenes drawn with Pillow. SmolVLM-500M LoRA and Qwen3-VL-4B 4-bit QLoRA. Exact match on the synthetic 300-question test set: SmolVLM 0.793 (2 epochs) and 0.827 (best of 6 epochs); Qwen3-VL-4B QLoRA 0.983.

**Important distinction:** these V1 scores are from a synthetic tabletop benchmark. They are not OCID camera-image results and must not be presented as the performance of the V2 real RGB-D grounding experiment.
