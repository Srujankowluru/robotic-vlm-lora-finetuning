#!/usr/bin/env bash
# Live SAM2 chain progress. In a free terminal:
#   cd ~/Desktop/neura/robotic-vlm-lora-finetuning && bash scripts/watch_sam2.sh
cd "$(dirname "$0")/.."
watch -n 5 -c '
printf "SAM2 val pipeline\n=================\n\n"
printf "=== latest progress ===\n"
grep -E "^\[masks|^\[eval:|^\[20|START |DONE |SAM2_|wrote |Error|Traceback" outputs/logs/sam2_chain.log 2>/dev/null | tail -n 16
printf "\n=== artifacts ===\n"
for f in results/reports/predicted_masks_sam2_val.json results/reports/phase4_C_rgb_predmask_sam2_val/metrics.json results/reports/sam2_val_comparison.md; do
  if [ -f "$f" ]; then echo "ok  $f"; else echo "... $f"; fi
done
printf "\n=== GPU ===\n"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo n/a
printf "\n=== process ===\n"
pgrep -af "evaluate_predicted_masks|evaluate.py|compare_sam2|sam2_chain" | grep -v pgrep | sed "s|.*/python ||;s|  *| |g" | cut -c1-110 || echo "(idle)"
'
