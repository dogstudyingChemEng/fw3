#!/usr/bin/env bash
set -u
cd /home/kanghouyu/work/first_work_v3
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
if [ ! -f artifacts/final_scfc_lora_experiments/stage4_compatibility/seed13/compatibility_signal_comparison.json ]; then
  echo "=== START stage4 $(date) ==="
  python scripts/run_stage4.py > logs/stage4.log 2>&1
  echo "=== DONE stage4 rc=$? $(date) ==="
fi
if [ ! -f artifacts/final_scfc_lora_experiments/stage5_residual_ablation/seed13/residual_ablation.json ]; then
  echo "=== START stage5 $(date) ==="
  python scripts/run_stage5.py > logs/stage5.log 2>&1
  echo "=== DONE stage5 rc=$? $(date) ==="
fi
if [ ! -f artifacts/final_scfc_lora_experiments/stage6_dictionary_consolidation/seed13/dictionary_consolidation.json ]; then
  echo "=== START stage6 $(date) ==="
  python scripts/run_stage6.py > logs/stage6.log 2>&1
  echo "=== DONE stage6 rc=$? $(date) ==="
fi
