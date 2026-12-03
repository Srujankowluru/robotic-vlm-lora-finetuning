# Error analysis of the V2 adapter

Model: Qwen3-VL-4B NF4 + LoRA adapter `~/vlg-runs/qwen3vl4b_qlora/best` (step 700), oracle masks.
Validation (1354 questions, 14 scenes) is the selection set and the source of every conclusion
below. Test and YCB-Video are reported descriptively and were not used to choose anything.

Reproduce with `python scripts/analyze_errors.py --report qwen3vl4b_qlora_val` (and `_test`,
`_ycbv_test --config configs/ycbv.yaml`). Full numbers: `results/reports/error_analysis/`.
Seeded example grids (not hand-picked): `results/figures/error_analysis/qwen3vl4b_qlora_val/`.

## Summary

| finding | evidence (validation unless stated) |
|---|---|
| Depth answers follow an image-height shortcut, not depth | `depth_pair` 0.937 when the nearer object is also lowest in the image, 0.542 when it is not (chance 0.5). Test: 0.943 vs 0.389 |
| "Farthest" is much weaker than "nearest" | `depth_extreme` farthest 0.597 (n=77), nearest 0.811 (n=37) |
| Depth errors are near-ties | 82% of wrong depth answers pick an object within 10 cm of the gold one; `depth_extreme` with a 3–5 cm margin scores 0.561, with ≥ 20 cm 1.000 |
| Counting fails in clutter | 1.000 for 1–2 objects, 0.714 for 7–10, 0.227 for 11–15, 0.222 for ≥ 16. 68% of errors undercount; 94.5% are within ±1 |
| Counting is hurt by small and fragmented objects | smallest object < 1000 px: 0.580; ≥ 4000 px: 1.000. Frames with an occlusion-split mask: 0.613 vs 0.866 |
| 2D spatial tasks are close to solved | left/right 149/149, above/below 146/147, extreme 155/156 |
| Remaining 2D errors are near-ties too | every wrong `closest_center`/`closest_corner` answer is in the 15–30 px margin bin; wrong answers are the rule's runner-up in 30 of 38 cases |
| No formatting failures | 1354/1354 outputs parse; no invalid ids |

## Depth

The model sees RGB with numbered outlines and no depth. On a table or floor seen from above,
objects lower in the image are usually nearer, and the gold answer is the lowest object in 84%
of `depth_pair` questions. Splitting by that cue:

| task (adapter) | gold is lowest in image | gold is not lowest |
|---|---|---|
| depth_pair, validation | 0.937 (n=127) | 0.542 (n=24) |
| depth_pair, test | 0.943 | 0.389 |
| depth_pair, YCB-Video | 0.943 | 0.696 |

Fine-tuning improved depth questions (+0.093 depth_pair, +0.167 depth_extreme, paired scene
bootstrap 95% intervals [+0.037, +0.149] and [+0.037, +0.277]), mostly by leaning harder on the
same cue: the adapter picks the lowest object in 86% of pairs, the pretrained model in 78%.
The minority where the cue fails is where depth input is needed. The `n=24` cell is small;
the test split shows the same direction.

## Counting

Counting uses the plain RGB image (no numbered overlay). Gold is the number of OCID instance
masks, each at least 300 px.

- Accuracy drops with object count and with clutter: frames where most objects touch score
  0.619, frames with no touching objects 1.000.
- An object whose mask is split into several components (occlusion) is a likely source of
  disagreement between what is visible and the label count: 0.613 vs 0.866.
- The pretrained model undercounted heavily (mean signed error −0.94); the adapter is close to
  unbiased (−0.22) with 94.5% within ±1.

On YCB-Video the adapter overcounts (mean +1.47, 0.316 for 4–6 objects). YCB-Video annotates
only its 21 YCB objects, so other visible items are probably absent from the gold count. Treat
YCB-Video counting as a weak measurement, not a model failure; this has not been verified frame
by frame.

## What this changes

- Depth questions need depth input or explicit geometry. That is Phase 2 (`docs/plan_v3.md`).
- Counting in heavy clutter is a perception problem that numbered overlays or predicted masks
  may help with more than hyperparameters.
- Paired adapter vs base on validation: +0.151 overall, [+0.133, +0.172]; 231 questions fixed,
  27 broken.
