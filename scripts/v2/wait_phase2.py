#!/usr/bin/env python3
import json, subprocess, time
from pathlib import Path
ART=Path('/home/kanghouyu/work/first_work_v3/artifacts/scfc_select_v2')
P2=ART/'runs/phase2/independent'; AUD=ART/'audits/phase2'
def valid(scene,seed):
    rid=f'v2_p2_indep_{scene}_s{seed}'
    ev=P2/scene/f'seed{seed}'/'evaluation.json'; au=AUD/rid/'audit.json'
    if not ev.exists() or not au.exists(): return False
    try:
        return json.loads(ev.read_text()).get('status')=='complete_dev_only_no_test' and json.loads(au.read_text()).get('status')=='valid'
    except Exception: return False
while True:
    missing=[(s,k) for s in ('conll2003','scierc','wnut17','fewnerd') for k in (13,42,123) if not valid(s,k)]
    if not missing:
        print('PHASE2_ALL_VALID'); raise SystemExit(0)
    if subprocess.run(['pgrep','-f','[p]hase2_scheduler3.py'],capture_output=True).returncode!=0:
        print('PHASE2_SCHEDULER_GONE missing=',missing); raise SystemExit(1)
    time.sleep(120)
