#!/usr/bin/env python3
"""Compact v2 progress report."""
from __future__ import annotations

import json
from pathlib import Path

ART = Path("/home/kanghouyu/work/first_work_v3/artifacts/scfc_select_v2")


def count(pattern: str) -> int:
    return len(list(ART.glob(pattern)))


def main() -> None:
    print("phase2 evaluations:", count("runs/phase2/independent/*/seed*/evaluation.json"), "/12")
    print("phase2 valid audits:", sum(
        1 for p in ART.glob("audits/phase2/*/audit.json")
        if json.loads(p.read_text()).get("status") == "valid"
    ), "/12")
    print("phase3 baselines:", count("runs/phase3/*/seed13/orderA/baseline.json"), "/6")
    print("phase4 scene diagnostics:", count("runs/phase4/residual_diagnostics/seed13/orderA/*/residual_diagnostics.json"), "/4")
    print("phase5 stream states:", count("runs/phase5/*/seed13/order*/stream_state.json"), "/10")
    print("phase6 stream states:", count("runs/phase6/select/seed*/orderA/stream_state.json"), "/2")
    print("phase7 artifacts:", count("runs/phase7/**/routing.json") + count("runs/phase7/history/*/seed13/orderA/stream_state.json"), "/4")
    print("phase8 test evals:", count("runs/phase8/test/**/test_evaluation.json"), "/64")
    print("final tables:", (ART / "final/final_tables.json").exists())


if __name__ == "__main__":
    main()
