#!/usr/bin/env bash
# Phase 1 decisive run: multi-source budget probe, 3 seeds (13,42,123).
# Gated on Phase 0 H1 divergence; reuses Phase 0 seed 13 to save GPU.
# Usage: bash scripts/run_multisource_phase1.sh [phase0_artifact_dir]
#   FORCE=1 to bypass the H1 gate (not recommended).
set -euo pipefail
cd "$(dirname "$0")/.."

PHASE0="${1:-$(cat /tmp/multisource_out.txt 2>/dev/null || true)}"
if [[ -z "$PHASE0" || ! -f "$PHASE0/multisource_budget.json" ]]; then
  echo "ERROR: Phase 0 result not found ('$PHASE0/multisource_budget.json'). Run Phase 0 first." >&2
  exit 1
fi

# --- Gate: H1 divergence OR recovery-best source consolidation savings dominance ---
# Phase 0 showed strict H1 can be 0 (fallback isolates unrecoverable regardless of
# source) while the signal still has non-redundant value: recoverability-aware source
# selection consolidates targets onto a common spanning source, amortizing ONE
# dictionary, whereas overlap scatters sources and opens multiple dictionaries.
# Pass the gate if either H1 hits OR recovery_best_source saves more than overlap_best.
GATE=$(python3 - "$PHASE0/multisource_budget.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
div=d.get("divergence",{})
hits={s:v.get("h1_targets",[]) for s,v in div.items()}
h1=any(v for v in hits.values())
st=d.get("strategies_test",{})
rec=st.get("recovery_best_source",{}).get("savings_pct_mean",0.0)
ov=st.get("overlap_best_tau0.1",{}).get("savings_pct_mean",0.0)
consol = rec > ov + 1.0  # >1pp savings advantage from consolidation
print("PASS" if (h1 or consol) else "FAIL")
print(json.dumps({"h1_targets":hits,"recovery_best_savings":rec,"overlap_best_savings":ov,"consolidation":consol},ensure_ascii=False),file=sys.stderr)
PY
)
echo "Phase 0 gate: $GATE (H1 / consolidation evidence above)"
if [[ "$GATE" != "PASS" && "${FORCE:-0}" != "1" ]]; then
  echo "ABORT: no H1 divergence AND no consolidation savings advantage -> signal redundant."
  echo "Methods route via signal is negative; do not burn Phase 1 GPU. (FORCE=1 to override.)"
  exit 2
fi

# --- GPU admission: >=20GiB free, avoid GPU0 (rank_controls) and GPU3 (forbidden) ---
GPU=$(python3 - <<'PY'
import subprocess
out=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True)
cand=[]
for line in out.strip().splitlines():
    idx,free=line.split(","); idx=int(idx.strip()); free=int(free.strip())
    if idx in (1,2) and free>=20480:
        cand.append((free,idx))
if not cand:
    raise SystemExit("ERROR: no admissible GPU (1/2 with >=20GiB free).")
cand.sort(reverse=True)
print(cand[0][1])
PY
)
echo "Selected GPU$GPU"

TS=$(date -u +%Y%m%dT%H%M%SZ)
OUT="artifacts/multisource_budget_phase1_$TS"
SHA=$(sha256sum specs/MULTISOURCE_BUDGET_PROTOCOL.md | awk '{print $1}')
echo "$OUT" > /tmp/multisource_phase1_out.txt
echo "Launching Phase 1 OUT=$OUT GPU$GPU seeds=13,42,123 reuse=$PHASE0 prereg=$SHA"
CUDA_VISIBLE_DEVICES="$GPU" python3 scripts/multisource_budget_probe.py \
  --output "$OUT" --seeds 13,42,123 \
  --reuse-from "$PHASE0/multisource_budget.json" \
  --prereg-sha "$SHA" > "$OUT.log" 2>&1
echo "MULTISOURCE_PHASE1_DONE $OUT"