#!/usr/bin/env bash
set -u
cd /home/kanghouyu/work/first_work_v3
ART=artifacts/scfc_select_v2
while true; do
  if [ -f "$ART/final/final_tables.json" ]; then
    echo "FINAL_TABLES_READY $(date)"; exit 0
  fi
  if ! pgrep -f '[r]un_phases_after_phase2.sh' >/dev/null; then
    echo "PHASE_CHAIN_DIED $(date)"; exit 3
  fi
  for f in "$ART"/logs/phase{3,4,5,6,7,8}_status.json; do
    if [ -f "$f" ] && grep -Eq '"failures": \[[^]]' "$f"; then
      echo "PHASE_FAILURE $f $(date)"; cat "$f"; exit 2
    fi
  done
  sleep 300
done
