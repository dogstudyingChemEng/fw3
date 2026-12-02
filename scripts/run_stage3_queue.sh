#!/usr/bin/env bash
set -u
cd /home/kanghouyu/work/first_work_v3
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=artifacts/final_scfc_lora_experiments/stage3_static/seed13
mkdir -p logs "$ROOT"
for method in sequential_static d002_static d003_static kmerge_static share_static; do
  dir="$ROOT/$method"
  if [ -f "$dir/evaluation.json" ]; then echo "skip $method"; continue; fi
  echo "=== START $method $(date) ==="
  python scripts/run_stage3.py --method "$method" --seed 13 --artifact-dir "$dir" --run-id "stage3_${method}_seed13" --batch-size 8 --eval-batch-size 32 > "logs/stage3_${method}.log" 2>&1
  echo "=== DONE $method rc=$? $(date) ==="
done
