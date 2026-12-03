#!/usr/bin/env bash
# Live progress for confidence evals. Run in a free terminal:
#   cd ~/Desktop/neura/robotic-vlm-lora-finetuning && bash scripts/watch_confidence.sh
cd "$(dirname "$0")/.."
watch -n 3 -c '
printf "VLM confidence / calibration\n"
printf "============================\n\n"
printf "=== latest progress ===\n"
grep -E "^\[eval:|^\[20|START |DONE |CONF_|summariz|Error|Traceback|OCID_ROOT" outputs/logs/confidence_chain.log 2>/dev/null | tail -n 14
printf "\n=== reports ===\n"
for t in conf_v2_val conf_v2_val_predmask; do
  f=results/reports/$t/metrics.json
  if [ -f "$f" ]; then
    python3 -c "import json;d=json.load(open(\"$f\")); m=d[\"models\"][\"adapter\"]; print(f\"$t  acc={m[\"accuracy\"]:.3f}  n={d[\"n_questions\"]}  peak_vram={d.get(\"peak_vram_gb\")}GB\")"
  else
    echo "$t  ... running / queued"
  fi
done
printf "\n=== GPU ===\n"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo n/a
printf "\n=== process ===\n"
pgrep -af "scripts/evaluate.py|summarize_confidence" | grep -v pgrep | sed "s|.*/python ||;s|  *| |g" | cut -c1-100 || echo "(idle)"
'
