#!/usr/bin/env bash
set -u
cd /home/kanghouyu/work/first_work_v3
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
echo "=== START stage8 $(date) ==="
python scripts/run_stage8.py > logs/stage8.log 2>&1; echo "stage8 rc=$?"
echo "=== START stage9 $(date) ==="
python scripts/run_stage9.py > logs/stage9.log 2>&1; echo "stage9 rc=$?"
echo "=== START stage10 $(date) ==="
python scripts/run_stage10.py > logs/stage10.log 2>&1; echo "stage10 rc=$?"
echo "=== START stage11 $(date) ==="
python scripts/run_stage11.py > logs/stage11.log 2>&1; echo "stage11 rc=$?"
