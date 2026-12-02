#!/usr/bin/env bash
set -u
cd /home/kanghouyu/work/first_work_v3
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
ROOT=artifacts/final_scfc_lora_experiments/stage2_independent
AUD=artifacts/audits/stage2
for scene in conll2003 scierc wnut17 fewnerd; do
  for seed in 13 42 123; do
    rid="stage2_independent_seed${seed}_${scene}"
    dir="${ROOT}/seed${seed}/${scene}"
    echo "=== START ${rid} $(date) ==="
    python scripts/run_independent_official.py \
      --scene-id "${scene}" --seed "${seed}" \
      --artifact-dir "${dir}" --run-id "${rid}" \
      --local-files-only --audit-dir "${AUD}/${rid}" \
      > "logs/${rid}.console.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "=== FAILED ${rid} rc=${rc} $(date) ==="
      continue
    fi
    python scripts/audit_span_run.py --artifact-dir "${dir}" --output-dir "${AUD}/${rid}" \
      > "logs/${rid}.audit.log" 2>&1
    arc=$?
    echo "=== DONE ${rid} audit_rc=${arc} $(date) ==="
  done
done
echo "=== STAGE2 QUEUE FINISHED $(date) ==="
