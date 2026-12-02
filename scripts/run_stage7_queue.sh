#!/usr/bin/env bash
set -u
cd /home/kanghouyu/work/first_work_v3
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
for order in A B; do
  for method in independent sequential_stream d002_stream d003_stream kmerge_stream share_stream scfc_coefficient_only scfc_fixed_rank scfc_adaptive; do
    dir="artifacts/final_scfc_lora_experiments/stage7_scene_flow/$method/order$order/seed13"
    if [ -f "$dir/evaluation.json" ]; then echo "skip $method order$order"; continue; fi
    echo "=== START $method order$order $(date) ==="
    python scripts/run_stage7.py --method "$method" --order "$order" --seed 13 --artifact-dir "$dir" --run-id "stage7_${method}_order${order}_seed13" --batch-size 8 --eval-batch-size 32 > "logs/stage7_${method}_order${order}.log" 2>&1
    echo "=== DONE $method order$order rc=$? $(date) ==="
  done
done
