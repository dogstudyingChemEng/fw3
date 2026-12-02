#!/usr/bin/env bash
set -u
cd /home/kanghouyu/work/first_work_v3/scripts/v2
export PYTHONPATH=/home/kanghouyu/work/first_work_v3/scripts/v2:/home/kanghouyu/work/first_work_v3
LOG=/home/kanghouyu/work/first_work_v3/artifacts/scfc_select_v2/logs/phase_chain.log
while pgrep -f '[p]hase2_scheduler.py' >/dev/null; do sleep 120; done
echo "phase2 scheduler exited $(date)" >> "$LOG"
python phase3_pool.py >> "$LOG" 2>&1
echo "phase3 pool exited $(date)" >> "$LOG"
python phase4_pool.py >> "$LOG" 2>&1
echo "phase4 pool exited $(date)" >> "$LOG"
python phase5_pool.py >> "$LOG" 2>&1
echo "phase5 pool exited $(date)" >> "$LOG"
python phase6_pool.py >> "$LOG" 2>&1
echo "phase6 pool exited $(date)" >> "$LOG"
python phase7_pool.py >> "$LOG" 2>&1
echo "phase7 pool exited $(date)" >> "$LOG"
python phase8_pool.py >> "$LOG" 2>&1
echo "phase8 pool exited $(date)" >> "$LOG"
