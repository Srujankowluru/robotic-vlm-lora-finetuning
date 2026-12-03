# Phase 4 test summary (oracle vs predicted masks)

test split. Identification is not measured (no `refer_color` questions in this set).

## all questions

| run | group | n | accuracy | 95% CI |
|---|---|---|---|---|
| A_rgb_gtmask | all | 1354 | 0.885 | [0.862, 0.906] |
| A_rgb_gtmask | counting | 186 | 0.688 | [0.622, 0.761] |
| A_rgb_gtmask | spatial_relations | 314 | 0.997 | [0.991, 1.000] |
| A_rgb_gtmask | target_selection | 611 | 0.923 | [0.880, 0.958] |
| A_rgb_gtmask | depth | 243 | 0.794 | [0.696, 0.869] |
| A_rgb_gtmask | invalid_id rate | | 0.000 | |
| B2_rgbdepth_gtmask | all | 1354 | 0.880 | [0.855, 0.905] |
| B2_rgbdepth_gtmask | counting | 186 | 0.661 | [0.608, 0.725] |
| B2_rgbdepth_gtmask | spatial_relations | 314 | 1.000 | [1.000, 1.000] |
| B2_rgbdepth_gtmask | target_selection | 611 | 0.910 | [0.857, 0.955] |
| B2_rgbdepth_gtmask | depth | 243 | 0.819 | [0.729, 0.880] |
| B2_rgbdepth_gtmask | invalid_id rate | | 0.000 | |
| C_rgb_predmask | all | 1354 | 0.608 | [0.557, 0.661] |
| C_rgb_predmask | counting | 186 | 0.688 | [0.622, 0.755] |
| C_rgb_predmask | spatial_relations | 314 | 0.873 | [0.826, 0.911] |
| C_rgb_predmask | target_selection | 611 | 0.493 | [0.419, 0.566] |
| C_rgb_predmask | depth | 243 | 0.494 | [0.394, 0.587] |
| C_rgb_predmask | invalid_id rate | | 0.030 | |
| D_rgbdepth_predmask | all | 1354 | 0.627 | [0.587, 0.669] |
| D_rgbdepth_predmask | counting | 186 | 0.661 | [0.605, 0.725] |
| D_rgbdepth_predmask | spatial_relations | 314 | 0.889 | [0.848, 0.925] |
| D_rgbdepth_predmask | target_selection | 611 | 0.530 | [0.466, 0.594] |
| D_rgbdepth_predmask | depth | 243 | 0.506 | [0.403, 0.591] |
| D_rgbdepth_predmask | invalid_id rate | | 0.029 | |

## answerable only

| run | group | n | accuracy | 95% CI |
|---|---|---|---|---|
| A_rgb_gtmask | all | 870 | 0.864 | [0.840, 0.887] |
| A_rgb_gtmask | counting | 186 | 0.688 | [0.622, 0.757] |
| A_rgb_gtmask | spatial_relations | 134 | 1.000 | [1.000, 1.000] |
| A_rgb_gtmask | target_selection | 391 | 0.936 | [0.899, 0.971] |
| A_rgb_gtmask | depth | 159 | 0.780 | [0.644, 0.863] |
| A_rgb_gtmask | invalid_id rate | | 0.000 | |
| B2_rgbdepth_gtmask | all | 870 | 0.854 | [0.829, 0.880] |
| B2_rgbdepth_gtmask | counting | 186 | 0.661 | [0.609, 0.723] |
| B2_rgbdepth_gtmask | spatial_relations | 134 | 1.000 | [1.000, 1.000] |
| B2_rgbdepth_gtmask | target_selection | 391 | 0.928 | [0.883, 0.973] |
| B2_rgbdepth_gtmask | depth | 159 | 0.774 | [0.651, 0.855] |
| B2_rgbdepth_gtmask | invalid_id rate | | 0.000 | |
| C_rgb_predmask | all | 870 | 0.746 | [0.707, 0.786] |
| C_rgb_predmask | counting | 186 | 0.688 | [0.622, 0.756] |
| C_rgb_predmask | spatial_relations | 134 | 1.000 | [1.000, 1.000] |
| C_rgb_predmask | target_selection | 391 | 0.739 | [0.677, 0.811] |
| C_rgb_predmask | depth | 159 | 0.616 | [0.543, 0.678] |
| C_rgb_predmask | invalid_id rate | | 0.000 | |
| D_rgbdepth_predmask | all | 870 | 0.769 | [0.744, 0.801] |
| D_rgbdepth_predmask | counting | 186 | 0.661 | [0.608, 0.724] |
| D_rgbdepth_predmask | spatial_relations | 134 | 1.000 | [1.000, 1.000] |
| D_rgbdepth_predmask | target_selection | 391 | 0.795 | [0.751, 0.853] |
| D_rgbdepth_predmask | depth | 159 | 0.635 | [0.571, 0.696] |
| D_rgbdepth_predmask | invalid_id rate | | 0.000 | |

## paired differences (all questions, scene-group bootstrap)

| comparison | group | n | diff | 95% CI |
|---|---|---|---|---|
| effect of predicted masks, RGB (C - A) | all | 1354 | -0.277 | [-0.327, -0.230] |
| effect of predicted masks, RGB (C - A) | counting | 186 | +0.000 | [+0.000, +0.000] |
| effect of predicted masks, RGB (C - A) | spatial_relations | 314 | -0.124 | [-0.170, -0.086] |
| effect of predicted masks, RGB (C - A) | target_selection | 611 | -0.430 | [-0.511, -0.357] |
| effect of predicted masks, RGB (C - A) | depth | 243 | -0.300 | [-0.387, -0.227] |
| effect of predicted masks, RGB+depth (D - B2) | all | 1354 | -0.253 | [-0.302, -0.210] |
| effect of predicted masks, RGB+depth (D - B2) | counting | 186 | +0.000 | [+0.000, +0.000] |
| effect of predicted masks, RGB+depth (D - B2) | spatial_relations | 314 | -0.111 | [-0.154, -0.073] |
| effect of predicted masks, RGB+depth (D - B2) | target_selection | 611 | -0.380 | [-0.458, -0.316] |
| effect of predicted masks, RGB+depth (D - B2) | depth | 243 | -0.313 | [-0.410, -0.237] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C) | all | 1354 | +0.019 | [+0.002, +0.034] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C) | counting | 186 | -0.027 | [-0.056, +0.006] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C) | spatial_relations | 314 | +0.016 | [-0.005, +0.044] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C) | target_selection | 611 | +0.038 | [+0.017, +0.059] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C) | depth | 243 | +0.012 | [-0.010, +0.037] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A) | all | 1354 | -0.004 | [-0.016, +0.008] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A) | counting | 186 | -0.027 | [-0.056, +0.006] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A) | spatial_relations | 314 | +0.003 | [+0.000, +0.009] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A) | target_selection | 611 | -0.013 | [-0.027, +0.004] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A) | depth | 243 | +0.025 | [-0.018, +0.079] |

Note: the two 'depth adapter minus V2 adapter' rows compare different adapters (LoRA rank 32 vs 16, a
separate training run), so they mix the depth input with those differences. The clean depth ablation
is `exp_a_rgb` vs `exp_b_depth` (Phase 2).
