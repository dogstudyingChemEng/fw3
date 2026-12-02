#!/usr/bin/env bash
set -u
cd /home/kanghouyu/work/first_work_v3
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
LOGDIR=artifacts/scfc_select_v2/logs
mkdir -p "$LOGDIR"
run_reuse () {
  scene=$1; seed=$2
  rid=v2_p2_indep_${scene}_s${seed}
  dir=artifacts/scfc_select_v2/runs/phase2/independent/${scene}/seed${seed}
  old=artifacts/final_scfc_lora_experiments/stage2_independent/seed${seed}/${scene}/best_adapter
  echo "START $rid $(date)" >> "$LOGDIR/phase2_queue.log"
  python scripts/v2/run_phase2_independent.py --scene-id "$scene" --seed "$seed" \
    --artifact-dir "$dir" --run-id "$rid" --audit-dir artifacts/scfc_select_v2/audits/phase2/$rid \
    --reuse-adapter "$old" --local-files-only >> "$LOGDIR/$rid.log" 2>&1
  echo "END $rid $? $(date)" >> "$LOGDIR/phase2_queue.log"
}
run_train () {
  scene=$1; seed=$2
  rid=v2_p2_indep_${scene}_s${seed}
  dir=artifacts/scfc_select_v2/runs/phase2/independent/${scene}/seed${seed}
  echo "START $rid $(date)" >> "$LOGDIR/phase2_queue.log"
  python scripts/v2/run_phase2_independent.py --scene-id "$scene" --seed "$seed" \
    --artifact-dir "$dir" --run-id "$rid" --audit-dir artifacts/scfc_select_v2/audits/phase2/$rid \
    --local-files-only >> "$LOGDIR/$rid.log" 2>&1
  echo "END $rid $? $(date)" >> "$LOGDIR/phase2_queue.log"
}
for scene in scierc wnut17; do for seed in 13 42 123; do run_reuse "$scene" "$seed"; done; done
for seed in 13 42 123; do run_train conll2003 "$seed"; done
for seed in 13 42 123; do run_train fewnerd "$seed"; done
echo "PHASE2 QUEUE FINISHED $(date)" >> "$LOGDIR/phase2_queue.log"
