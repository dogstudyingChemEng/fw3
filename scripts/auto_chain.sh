#!/usr/bin/env bash
# Autonomous sequential pipeline: wait for Stage 2, verify, then Stages 3-11.
# Stops at the first failed verification; never deletes or overwrites run dirs.
set -u
cd /home/kanghouyu/work/first_work_v3
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STATUS=logs/auto_chain_status.txt
mkdir -p logs
mark() { echo "$(date) | $*" | tee -a "$STATUS"; }
mark "AUTO_CHAIN_START waiting_for_stage2"

while ! grep -q "STAGE2 QUEUE FINISHED" logs/stage2_queue.log; do sleep 300; done
mark "STAGE2_SENTINEL"

python - <<'PY' || { mark "STAGE2_VERIFY_FAILED"; exit 2; }
import json, pathlib, sys
scenes=["conll2003","scierc","wnut17","fewnerd"]
missing=[]
for seed in (13,42,123):
    for scene in scenes:
        run=pathlib.Path(f"artifacts/final_scfc_lora_experiments/stage2_independent/seed{seed}/{scene}")
        ev=run/"evaluation.json"
        if not ev.exists(): missing.append(str(ev)); continue
        d=json.loads(ev.read_text())
        if d.get("status") not in ("complete","complete_with_train_skips"): missing.append(str(ev)+":status")
        audit=pathlib.Path(f"artifacts/audits/stage2/stage2_independent_seed{seed}_{scene}/audit.json")
        if not audit.exists() or not json.loads(audit.read_text()).get("matches"):
            missing.append(str(audit))
if missing:
    print("MISSING:", missing); sys.exit(1)
print("stage2 verified")
PY
mark "STAGE3_START"
bash scripts/run_stage3_queue.sh >> logs/auto_chain_stage3.log 2>&1
python - <<'PY' || { mark "STAGE3_VERIFY_FAILED"; exit 3; }
import json, pathlib, sys
methods=["sequential_static","d002_static","d003_static","kmerge_static","share_static"]
missing=[]
for method in methods:
    p=pathlib.Path(f"artifacts/final_scfc_lora_experiments/stage3_static/seed13/{method}/evaluation.json")
    if not p.exists(): missing.append(str(p)); continue
    if json.loads(p.read_text()).get("status")!="complete": missing.append(str(p)+":status")
if missing: print("MISSING:",missing); sys.exit(1)
print("stage3 verified")
PY
mark "STAGE4_START"
python scripts/run_stage4.py >> logs/auto_chain_stage4.log 2>&1 || true
python - <<'PY' || { mark "STAGE4_VERIFY_FAILED"; exit 4; }
import json,pathlib,sys
p=pathlib.Path("artifacts/final_scfc_lora_experiments/stage4_compatibility/seed13/compatibility_signal_comparison.json")
if not p.exists(): sys.exit(1)
d=json.loads(p.read_text())
if len(d.get("pairs") or [])!=6: print("pair count",len(d.get("pairs") or [])); sys.exit(1)
print("stage4 verified")
PY
mark "STAGE5_START"
python scripts/run_stage5.py >> logs/auto_chain_stage5.log 2>&1 || true
python - <<'PY' || { mark "STAGE5_VERIFY_FAILED"; exit 5; }
import json,pathlib,sys
p=pathlib.Path("artifacts/final_scfc_lora_experiments/stage5_residual_ablation/seed13/residual_ablation.json")
if not p.exists() or json.loads(p.read_text()).get("status")!="complete": sys.exit(1)
print("stage5 verified")
PY
mark "STAGE6_START"
python scripts/run_stage6.py >> logs/auto_chain_stage6.log 2>&1 || true
python - <<'PY' || { mark "STAGE6_VERIFY_FAILED"; exit 6; }
import json,pathlib,sys
p=pathlib.Path("artifacts/final_scfc_lora_experiments/stage6_dictionary_consolidation/seed13/dictionary_consolidation.json")
if not p.exists() or json.loads(p.read_text()).get("status")!="complete": sys.exit(1)
print("stage6 verified")
PY
mark "STAGE7_START"
bash scripts/run_stage7_queue.sh >> logs/auto_chain_stage7.log 2>&1
python - <<'PY' || { mark "STAGE7_VERIFY_FAILED"; exit 7; }
import json,pathlib,sys
methods=["independent","sequential_stream","d002_stream","d003_stream","kmerge_stream","share_stream","scfc_coefficient_only","scfc_fixed_rank","scfc_adaptive"]
missing=[]
for order in ("A","B"):
    for method in methods:
        p=pathlib.Path(f"artifacts/final_scfc_lora_experiments/stage7_scene_flow/{method}/order{order}/seed13/evaluation.json")
        if not p.exists(): missing.append(str(p)); continue
        if json.loads(p.read_text()).get("status")!="complete": missing.append(str(p)+":status")
if missing: print("MISSING:",missing); sys.exit(1)
print("stage7 verified")
PY
mark "STAGE8_START"
python scripts/run_stage8.py >> logs/auto_chain_stage8.log 2>&1 || true
python - <<'PY' || { mark "STAGE8_VERIFY_FAILED"; exit 8; }
import json,pathlib,sys
p=pathlib.Path("artifacts/final_scfc_lora_experiments/multiseed_table.json")
if not p.exists() or json.loads(p.read_text()).get("status")!="complete": sys.exit(1)
print("stage8 verified")
PY
mark "STAGE9_START"
python scripts/run_stage9.py >> logs/auto_chain_stage9.log 2>&1 || true
python - <<'PY' || { mark "STAGE9_VERIFY_FAILED"; exit 9; }
import json,pathlib,sys
p=pathlib.Path("artifacts/final_scfc_lora_experiments/stage9_routing_ablation/seed13/routing_ablation.json")
if not p.exists() or json.loads(p.read_text()).get("status")!="complete": sys.exit(1)
print("stage9 verified")
PY
mark "STAGE10_START"
python scripts/run_stage10.py >> logs/auto_chain_stage10.log 2>&1 || true
python - <<'PY' || { mark "STAGE10_VERIFY_FAILED"; exit 10; }
import json,pathlib,sys
p=pathlib.Path("artifacts/final_scfc_lora_experiments/stage10_history_sensitivity/seed13/history_sensitivity.json")
if not p.exists() or json.loads(p.read_text()).get("status")!="complete": sys.exit(1)
print("stage10 verified")
PY
mark "STAGE11_START"
python scripts/run_stage11.py >> logs/auto_chain_stage11.log 2>&1 || true
python - <<'PY' || { mark "STAGE11_VERIFY_FAILED"; exit 11; }
import json,pathlib,sys
p=pathlib.Path("artifacts/final_scfc_lora_experiments/final_summary.json")
if not p.exists() or json.loads(p.read_text()).get("status")!="complete": sys.exit(1)
print("stage11 verified")
PY
mark "AUTO_CHAIN_COMPLETE"
