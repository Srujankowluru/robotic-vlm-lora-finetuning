# Methodology

## Division of work

The vision-language model does not predict coordinates. Three pieces are scored separately.

1. **Proposals.** For the numbers in this repository, every proposal is a ground-truth instance mask from the dataset. The overlay draws the outline and a number. The number is a seeded permutation, so it does not encode position or size.
2. **Selection.** The model sees the overlay, or the plain image for counting, and must answer with one JSON object. An answer that is not valid JSON, or an instance id that was not shown, is a failure. Nothing is substituted.
3. **Geometry.** For a pixel (u, v) with depth Z in metres,

   X = (u − cx) Z / fx, Y = (v − cy) Z / fy.

   Z is the median depth of the mask pixels that survive a range check and a median/MAD outlier cut. The centroid pixel is also computed, as a baseline, and is not the reported position. The frame is the camera frame: x right, y down, z forward. Robot-frame positions are not computed.

## Questions

Questions are generated only from the masks and the depth, with fixed margins (20 px for left/right extremes, 40 px for a left/right relation, 15 px for nearest-to-a-point, 3 cm for a depth extreme, 5 cm for a depth pair). A question with no margin is skipped and counted. Counting is asked only when every instance is at least 300 pixels. No colour or category question is asked.

Four questions are kept per frame, chosen deterministically from the tasks that had a clear answer. The same generator and the same margins are used for YCB-Video.

## Splits

OCID is split by scene group, which is one physical arrangement and includes both cameras. Groups are shuffled inside each subset and location (floor or table). Seed 42, fractions 0.70 / 0.15 / 0.15. Validation picks the checkpoint. The test split is not used for that.

YCB-Video uses the 12 BOP'19 test videos as a test split only.

## Model

Qwen3-VL-4B-Instruct in NF4, 4-bit, double quantised, bf16 compute. LoRA rank 16, alpha 32, dropout 0.05, on the language-model attention and MLP projections. The vision tower stays frozen and is not cast to fp32. Loss is cross-entropy on the answer tokens. The batch is 1, with 8 gradient-accumulation steps. The best checkpoint is the lowest validation loss, with early stopping after 4 evaluations without improvement.

The pretrained comparison is the same loaded weights with the adapter disabled, so the quantisation matches.

## What a number is allowed to mean

A localisation error against the OCID cloud is an agreement between the depth PNG and the cloud, under a chosen statistic. It is not an error against a motion-capture marker. A YCB-Video error against `cam_t_m2c` compares a visible surface with a point inside the object. A VLM accuracy is exact match of the parsed JSON on questions built from oracle masks.
