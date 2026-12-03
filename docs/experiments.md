# Experiments

Every number below was computed in this workspace. Files are under `results/reports/` and `data/metadata/`. The machine is an NVIDIA RTX PRO 2000 Blackwell, 8 GB, PyTorch 2.11.0+cu128, seed 42.

## OCID localisation (test, 2780 instances)

`geometry_ocid_test.json`. Reference: mean XYZ of the mask's points in the organised cloud.

| estimate | median | p90 | rejected |
|---|---|---|---|
| all valid pixels, clean depth | 0.42 mm | 0.49 mm | 0 |
| robust inliers, clean depth | 3.8 mm | 15.7 mm | 0 |
| centroid pixel, clean depth | 10.6 mm | 31.0 mm | 5 of 2780 |
| robust, 30% of mask depth removed | 4.0 mm | 15.8 mm | 0 |
| centroid pixel, 30% removed | 10.7 mm | 32.0 mm | 792 |
| robust, 15% of pixels moved nearer | 3.9 mm | 16.7 mm | 0 |
| mean of pixels, 15% moved nearer | 54.0 mm | 56.1 mm | 0 |

The 0.42 mm row is the depth PNG agreeing with the cloud. The robust row is a different statistic, not a worse calibration. Validation (`geometry_ocid_val.json`) is consistent: robust median 3.1 mm, 2725 instances.

## Pretrained Qwen3-VL-4B (full validation)

`qwen3vl4b_pretrained_val/`. 1354 questions, 14 scenes, 321 s, peak 3.17 GB. Exact match 0.736, scene-bootstrap 95% interval 0.712–0.760, invalid rate 0. Per-task and clutter figures are in the README. A 300-question subset of the same split scored 0.737 (`qwen3vl4b_pretrained_val_n300/`).

No test-set model score has been computed. No fine-tuned score has been computed. The 4-step smoke test reached validation loss 0.088 from 0.094 in 12 s at 3.99 GB peak and was not evaluated for accuracy.

## YCB-Video geometry (test, 4102 of 4125 instances)

`geometry_ycbv_test.json`. Median distance to the model origin 37.1 mm, p90 57.9 mm, 23 rejected. Median signed depth error −32 mm: the visible surface is closer to the camera than the model centre. Cross-dataset question accuracy has not been run.


## Phase 2 and 3 runs (OCID validation, 1354 questions, 14 scene groups)

`results/runs/*/training_log.json`, paired comparisons in `results/reports/compare/`. Qwen3-VL-4B NF4, oracle masks, seed 42 unless noted. Checkpoint chosen by validation accuracy.

| run | input | rank / alpha | change | best val | step |
|---|---|---|---|---|---|
| exp_a_rgb | RGB | 16 / 32 | baseline | 0.894 | 744 |
| exp_b_depth | RGB + depth colour map | 16 / 32 | | 0.899 | 744 |
| exp_b_r8 | RGB + depth | 8 / 16 | | 0.903 | 500 |
| exp_b_r32 | RGB + depth | 32 / 64 | selected | 0.911 | 744 |
| exp_b_r32_lr5e5 | RGB + depth | 32 / 64 | lr 5e-5 | 0.906 | 744 |
| exp_b_r32_lr2e4 | RGB + depth | 32 / 64 | lr 2e-4 | 0.885 | 744 |
| exp_b_r32_wd0 | RGB + depth | 32 / 64 | weight decay 0 | 0.906 | 744 |
| exp_b_r32_seed43 | RGB + depth | 32 / 64 | seed 43 | 0.897 | 744 |
| exp_b_r32_ep3 | RGB + depth | 32 / 64 | 3 epochs | 0.919 | 2232 |

Paired differences (b - a, scene-group bootstrap 95% interval): RGB -> RGB+depth +0.004 (-0.008, +0.019); rank 16 -> 32 +0.013 (+0.004, +0.022); rank 32 lr 1e-4 -> 2e-4 -0.027 (-0.043, -0.013); rank 32 seed 42 -> 43 -0.015 (-0.036, +0.003).

Held-out scores of the selected run (`exp_b_r32`), each computed once: OCID test 0.714 -> 0.880, YCB-Video test 0.752 -> 0.845 (pretrained -> adapter). The 3-epoch run scored higher on validation and was not scored on test.

## Extensions (docs/task_grounding.md)

Predicted masks, depth-plane baseline, IoU >= 0.5 (`results/reports/predicted_masks_depth_plane_{val,test}.json`):

| split | recall | precision | mean IoU | frames fully matched | answerable questions |
|---|---|---|---|---|---|
| val | 0.607 | 0.649 | 0.879 | 0.297 | 0.655 |
| test | 0.624 | 0.631 | 0.879 | 0.319 | 0.643 |

Geometry reliability against the cloud reference, parameters fixed on train (`results/reports/geometry_reliability.json`): AUROC 0.781 on val and 0.764 on test for flagging a position more than 10 mm from the reference.
