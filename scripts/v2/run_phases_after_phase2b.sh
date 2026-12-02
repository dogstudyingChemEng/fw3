#!/usr/bin/env bash
set -u
cd /home/kanghouyu/work/first_work_v3/scripts/v2
export PYTHONPATH=/home/kanghouyu/work/first_work_v3/scripts/v2:/home/kanghouyu/work/first_work_v3
LOG=/home/kanghouyu/work/first_work_v3/artifacts/scfc_select_v2/logs/phase_chain.log
python wait_phase2.py >> "$LOG" 2>&1 || { echo "phase2 wait failed $(date)" >> "$LOG"; exit 1; }
echo "phase2 complete $(date)" >> "$LOG"
for phase in phase3_pool phase4_pool phase5_pool phase6_pool phase7_pool phase8_pool; do
  python "$phase.py" >> "$LOG" 2>&1
  echo "$phase exited $(date)" >> "$LOG"
done
echo "phase chain done $(date)" >> "$LOG"
