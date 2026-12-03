# SAM2 vs depth-plane (validation only)

Validation-set comparison of mask proposers and one RGB VLM eval (same V2 adapter as Phase 4 C).
**Do not** treat these numbers as a general claim that SAM2 is better outside this val split.

## Segmentation (360 val frames)

| proposer | recall | precision | mIoU | merges | missed objs | answerable Qs | mean propose s |
|---|---|---|---|---|---|---|---|
| depth_plane | 0.607 | 0.649 | 0.879 | 525 | 1092 | 0.655 | — |
| sam2 | 0.686 | 0.703 | 0.879 | 12 | 873 | 0.705 | 2.91 |

## VLM RGB + predicted masks (V2 adapter `qwen3vl4b_qlora/best`)

| condition | accuracy | scene-bootstrap 95% CI | n |
|---|---|---|---|
| Phase 4 C (depth-plane predmask) | 0.626 | [0.548, 0.698] | 1354 |
| SAM2 predmask (this run) | 0.677 | [0.623, 0.743] | 1354 |

## Reproducibility

```json
{
  "proposer_config": {
    "proposer": "sam2",
    "checkpoint": "facebook/sam2.1-hiera-tiny",
    "device": 0,
    "points_per_batch": 64,
    "pred_iou_thresh": 0.88,
    "stability_score_thresh": 0.95,
    "crops_n_layers": 0,
    "seed": 0,
    "min_height_m": 0.008,
    "min_above_fraction": 0.6,
    "plane": {
      "min_height_m": 0.008,
      "max_height_m": 0.4,
      "plane_tol_m": 0.015,
      "min_area_px": 150,
      "max_area_fraction": 0.25,
      "seed": 0
    }
  },
  "environment": {
    "python": "3.12.3",
    "platform": "Linux-6.17.0-1033-oem-x86_64-with-glibc2.39",
    "torch": "2.11.0+cu128",
    "torch_cuda": "12.8",
    "cuda_available": true,
    "gpu_name": "NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU",
    "transformers": "5.23.0"
  },
  "qa_file": "val_predmask_sam2",
  "vlm_tag": "phase4_C_rgb_predmask_sam2_val",
  "adapter": "~/vlg-runs/qwen3vl4b_qlora/best"
}
```

