#!/usr/bin/env bash
set -u
cd /home/kanghouyu/work/first_work_v3
ART=artifacts/scfc_select_v2
LOG=$ART/logs/analysis_launcher.log
while true; do
  ev=$(PYTHONPATH=scripts/v2:. python scripts/v2/status.py | awk '/phase2 evaluations/{print $3}')
  au=$(PYTHONPATH=scripts/v2:. python scripts/v2/status.py | awk '/phase2 valid audits/{print $4}')
  if [ "${ev:-0}" = "12" ] && [ "${au:-0}" = "12" ]; then break; fi
  sleep 120
done
echo "phase2 complete; waiting for phase3 training start $(date)" >> "$LOG"
while ! pgrep -f '[r]un_phase3_shared.py' >/dev/null; do sleep 30; done
echo "phase3 training started; launching analysis pools $(date)" >> "$LOG"
cd /home/kanghouyu/work/first_work_v3/scripts/v2
export PYTHONPATH=/home/kanghouyu/work/first_work_v3/scripts/v2:/home/kanghouyu/work/first_work_v3
for p in phase4_pool phase5_pool phase6_pool phase7_pool phase8_pool; do
  if ! pgrep -f "[p]$p.py" >/dev/null; then
    nohup python $p.py >> /home/kanghouyu/work/first_work_v3/artifacts/scfc_select_v2/logs/pipelined_${p}.log 2>&1 &
    echo "$p started $(date)" >> "$LOG"
  fi
done
