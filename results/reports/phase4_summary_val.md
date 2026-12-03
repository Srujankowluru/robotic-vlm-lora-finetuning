# Phase 4 val summary (oracle vs predicted masks)

val split. Identification is not measured (no `refer_color` questions in this set).

## all questions

| run | group | n | accuracy | 95% CI |
|---|---|---|---|---|
| A_rgb_gtmask | all | 1354 | 0.886 | [0.866, 0.906] |
| A_rgb_gtmask | counting | 201 | 0.716 | [0.608, 0.825] |
| A_rgb_gtmask | spatial_relations | 296 | 0.997 | [0.990, 1.000] |
| A_rgb_gtmask | target_selection | 592 | 0.934 | [0.906, 0.962] |
| A_rgb_gtmask | depth | 265 | 0.785 | [0.730, 0.824] |
| A_rgb_gtmask | invalid_id rate | | 0.000 | |
| B2_rgbdepth_gtmask | all | 1354 | 0.905 | [0.881, 0.929] |
| B2_rgbdepth_gtmask | counting | 201 | 0.697 | [0.592, 0.809] |
| B2_rgbdepth_gtmask | spatial_relations | 296 | 1.000 | [1.000, 1.000] |
| B2_rgbdepth_gtmask | target_selection | 592 | 0.958 | [0.941, 0.979] |
| B2_rgbdepth_gtmask | depth | 265 | 0.838 | [0.793, 0.882] |
| B2_rgbdepth_gtmask | invalid_id rate | | 0.000 | |
| C_rgb_predmask | all | 1354 | 0.626 | [0.551, 0.702] |
| C_rgb_predmask | counting | 201 | 0.716 | [0.615, 0.820] |
| C_rgb_predmask | spatial_relations | 296 | 0.889 | [0.831, 0.941] |
| C_rgb_predmask | target_selection | 592 | 0.515 | [0.403, 0.614] |
| C_rgb_predmask | depth | 265 | 0.509 | [0.435, 0.594] |
| C_rgb_predmask | invalid_id rate | | 0.026 | |
| D_rgbdepth_predmask | all | 1354 | 0.640 | [0.563, 0.714] |
| D_rgbdepth_predmask | counting | 201 | 0.697 | [0.590, 0.818] |
| D_rgbdepth_predmask | spatial_relations | 296 | 0.882 | [0.818, 0.936] |
| D_rgbdepth_predmask | target_selection | 592 | 0.549 | [0.431, 0.658] |
| D_rgbdepth_predmask | depth | 265 | 0.532 | [0.449, 0.618] |
| D_rgbdepth_predmask | invalid_id rate | | 0.020 | |

## answerable only

| run | group | n | accuracy | 95% CI |
|---|---|---|---|---|
| A_rgb_gtmask | all | 887 | 0.875 | [0.835, 0.910] |
| A_rgb_gtmask | counting | 201 | 0.716 | [0.615, 0.819] |
| A_rgb_gtmask | spatial_relations | 153 | 0.993 | [0.979, 1.000] |
| A_rgb_gtmask | target_selection | 387 | 0.943 | [0.904, 0.982] |
| A_rgb_gtmask | depth | 146 | 0.788 | [0.684, 0.865] |
| A_rgb_gtmask | invalid_id rate | | 0.000 | |
| B2_rgbdepth_gtmask | all | 887 | 0.891 | [0.847, 0.927] |
| B2_rgbdepth_gtmask | counting | 201 | 0.697 | [0.588, 0.814] |
| B2_rgbdepth_gtmask | spatial_relations | 153 | 1.000 | [1.000, 1.000] |
| B2_rgbdepth_gtmask | target_selection | 387 | 0.969 | [0.945, 0.994] |
| B2_rgbdepth_gtmask | depth | 146 | 0.836 | [0.748, 0.913] |
| B2_rgbdepth_gtmask | invalid_id rate | | 0.000 | |
| C_rgb_predmask | all | 887 | 0.781 | [0.703, 0.841] |
| C_rgb_predmask | counting | 201 | 0.716 | [0.614, 0.822] |
| C_rgb_predmask | spatial_relations | 153 | 1.000 | [1.000, 1.000] |
| C_rgb_predmask | target_selection | 387 | 0.773 | [0.680, 0.840] |
| C_rgb_predmask | depth | 146 | 0.664 | [0.535, 0.786] |
| C_rgb_predmask | invalid_id rate | | 0.000 | |
| D_rgbdepth_predmask | all | 887 | 0.802 | [0.725, 0.862] |
| D_rgbdepth_predmask | counting | 201 | 0.697 | [0.588, 0.807] |
| D_rgbdepth_predmask | spatial_relations | 153 | 1.000 | [1.000, 1.000] |
| D_rgbdepth_predmask | target_selection | 387 | 0.814 | [0.726, 0.879] |
| D_rgbdepth_predmask | depth | 146 | 0.705 | [0.581, 0.829] |
| D_rgbdepth_predmask | invalid_id rate | | 0.000 | |

## paired differences (all questions, scene-group bootstrap)

| comparison | group | n | diff | 95% CI |
|---|---|---|---|---|
| effect of predicted masks, RGB (C - A) | all | 1354 | -0.261 | [-0.331, -0.188] |
| effect of predicted masks, RGB (C - A) | counting | 201 | +0.000 | [+0.000, +0.000] |
| effect of predicted masks, RGB (C - A) | spatial_relations | 296 | -0.108 | [-0.162, -0.060] |
| effect of predicted masks, RGB (C - A) | target_selection | 592 | -0.419 | [-0.541, -0.296] |
| effect of predicted masks, RGB (C - A) | depth | 265 | -0.275 | [-0.353, -0.174] |
| effect of predicted masks, RGB+depth (D - B2) | all | 1354 | -0.264 | [-0.341, -0.192] |
| effect of predicted masks, RGB+depth (D - B2) | counting | 201 | +0.000 | [+0.000, +0.000] |
| effect of predicted masks, RGB+depth (D - B2) | spatial_relations | 296 | -0.118 | [-0.181, -0.065] |
| effect of predicted masks, RGB+depth (D - B2) | target_selection | 592 | -0.409 | [-0.530, -0.292] |
| effect of predicted masks, RGB+depth (D - B2) | depth | 265 | -0.306 | [-0.388, -0.206] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C) | all | 1354 | +0.015 | [+0.004, +0.026] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C) | counting | 201 | -0.020 | [-0.063, +0.027] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C) | spatial_relations | 296 | -0.007 | [-0.040, +0.022] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C) | target_selection | 592 | +0.034 | [+0.021, +0.049] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), predicted masks (D - C) | depth | 265 | +0.023 | [+0.000, +0.054] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A) | all | 1354 | +0.018 | [+0.005, +0.033] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A) | counting | 201 | -0.020 | [-0.063, +0.026] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A) | spatial_relations | 296 | +0.003 | [+0.000, +0.010] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A) | target_selection | 592 | +0.024 | [+0.002, +0.044] |
| depth adapter (r32, RGB+depth) minus V2 adapter (r16, RGB), oracle masks (B2 - A) | depth | 265 | +0.053 | [+0.008, +0.116] |

Note: the two 'depth adapter minus V2 adapter' rows compare different adapters (LoRA rank 32 vs 16, a
separate training run), so they mix the depth input with those differences. The clean depth ablation
is `exp_a_rgb` vs `exp_b_depth` (Phase 2).
