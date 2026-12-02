#!/usr/bin/env python3
"""Phase 8: audit saved runs and write final tables."""
from __future__ import annotations
import json
from scfc_select_v2.finalize import run_phase8_audit

if __name__ == "__main__":
    result = run_phase8_audit()
    print(json.dumps({"audited_runs": len(result["audits"]),
                      "final_tables": "artifacts/scfc_select_v2/final/final_tables.json"}, indent=2))
