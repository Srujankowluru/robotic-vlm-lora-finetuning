# Data

Raw datasets are never stored in this repository. Point the code at them with environment variables:

| variable | content | default |
|---|---|---|
| `OCID_ROOT` | extracted OCID (`.../OCID-dataset`, containing `ARID20/ ARID10/ YCB10/`) | none, must be set |
| `YCBV_ROOT` | extracted YCB-Video BOP folder (`.../ycbv`, containing `test/` and `test_targets_bop19.json`) | none, must be set |
| `VLG_WORK` | processed scenes, overlays and QA files | `~/vlg-work` |
| `VLG_RUNS` | LoRA adapters and checkpoints | `~/vlg-runs` |

`data/metadata/` is version-controlled and small: split assignments, fitted intrinsics, split and QA
statistics. It is regenerated deterministically by `scripts/prepare_dataset.py` and `scripts/generate_qa.py`
(seed 42); `prepare_dataset.py` refuses to overwrite a committed split that differs from the recomputed one.

Download instructions, file formats and citations are in [`docs/dataset.md`](../docs/dataset.md).
