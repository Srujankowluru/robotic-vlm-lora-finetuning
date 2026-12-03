# RGB-D vision-language grounding (OCID)

Cluttered tabletop scenes → numbered instance overlays → Qwen3-VL-4B (NF4 QLoRA) → JSON answer (instance id / count / relation). A separate geometry step turns the chosen mask + depth into a camera-frame 3D point. **No robot control** in this repo.

<p align="center">
  <img src="assets/demo_00.png" width="32%" alt="Demo overlay 0">
  <img src="assets/demo_01.png" width="32%" alt="Demo overlay 1">
  <img src="assets/demo_02.png" width="32%" alt="Demo overlay 2">
</p>

<p align="center"><i>Numbered overlays on OCID frames (model picks an id; geometry uses the mask + depth).</i></p>

## What we measured

Full freeze write-up: [`docs/FINAL_RESEARCH_CONCLUSIONS.md`](docs/FINAL_RESEARCH_CONCLUSIONS.md).

### 1. RGB vs RGB-D (fair pair, oracle masks)

| Run | Val acc | Δ |
|---|---|---|
| `exp_a_rgb` | 0.894 | |
| `exp_b_depth` | 0.899 | **+0.004** [−0.008, +0.019] |

Depth as a second view is a small, non-decisive gain once candidates are labeled in the image.

### 2. Oracle vs predicted masks (Phase 4)

![Phase 4 val accuracy](assets/phase4_val_accuracy.png)

| Condition | Val (1354) | Test (1354) |
|---|---|---|
| Oracle RGB (V2) | **0.886** | 0.885 |
| Depth-plane predmask | **0.626** | 0.608 |
| SAM2.1-tiny predmask (val only) | **0.677** | — |
| RGB-D + predmask (r32 adapter) | 0.640 | 0.627 |

Most of the oracle→predmask drop is on questions the masks cannot answer (merging), not on VLM “forgetting.”

### 3. Why predicted masks fail

Depth-plane proposer on val: recall 0.607, **~94% of unmatched objects are merges** of touching instances. Touching objects missed ~47% vs ~0.4% when separated. See `results/reports/predmask_coverage_val.md`.

### 4. SAM2 vs depth-plane (validation only)

![SAM2 vs depth-plane](assets/sam2_vs_depthplane.png)

| | Depth-plane | SAM2.1 tiny |
|---|---|---|
| Recall | 0.607 | **0.686** |
| Merges | 525 | **12** |
| Answerable questions | 0.655 | **0.705** |
| VLM RGB acc | 0.626 | **0.677** |

Val-only comparison — don’t generalize beyond this split. Report: `results/reports/sam2_val_comparison.md`.

### 5. Confidence / calibration

![Calibration ECE](assets/confidence_ece.png)

| Setting | Acc | ECE | AUROC |
|---|---|---|---|
| Oracle masks | 0.886 | **0.016** | 0.921 |
| Depth-plane predmask | 0.626 | **0.213** | 0.759 |

With oracle candidates, selective prediction is practical (e.g. ~87% coverage at 95% target accuracy). With bad masks the model stays overconfident. `results/reports/confidence_summary.md`.

<p align="center">
  <img src="assets/qa_count.png" width="45%" alt="Count question example">
  <img src="assets/qa_depth_pair.png" width="45%" alt="Depth-pair question example">
</p>

## Pipeline

```text
RGB + depth
    → instance masks (oracle | depth-plane | SAM2)
    → numbered overlay + question
    → Qwen3-VL-4B NF4 + LoRA  →  JSON answer (+ optional token confidence)
    → mask of chosen id + robust depth  →  camera-frame XYZ
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
unset PYTHONPATH
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install --no-deps -e .

export OCID_ROOT=~/datasets/ocid/OCID-dataset   # ARID20 / ARID10 / YCB10
# processed files → ~/vlg-work ; adapters → ~/vlg-runs  (outside git)
```

Dataset notes: [`docs/dataset.md`](docs/dataset.md).

```bash
pytest -q
python scripts/evaluate.py --split val --adapter ~/vlg-runs/qwen3vl4b_qlora/best --models adapter
python scripts/demo.py --split val --n 8
```

## Layout

```text
configs/   scripts/   src/vlg/
data/metadata/     small split / intrinsics files only
results/reports/   metrics + markdown summaries (not giant prediction dumps)
results/figures/   QA examples
assets/            README charts + demos
docs/              methodology + FINAL_RESEARCH_CONCLUSIONS.md
```

Adapters, OCID images, and work overlays stay outside the repo on purpose.

## Limits

- Headline language scores historically used **oracle** masks; predmask / SAM2 are called out above.  
- “RGB” means RGB **with numbered overlays**, not plain unlabeled RGB.  
- SAM2 numbers are **validation-only**.  
- No robot, no base-frame calibration, one laptop GPU (~8 GB).  
- Task-family questions exist; models were not trained on them for the freeze.

## License

MIT for this code. OCID is CC BY 4.0 — cite the dataset if you use it.
