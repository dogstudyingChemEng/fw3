#!/usr/bin/env python3
"""Phase 7 pool: history sensitivity and routing after parameter freeze."""

from __future__ import annotations

import time
from pathlib import Path

from gpu_pool import Job, run_pool

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ART = ROOT / "artifacts/scfc_select_v2"
PHASE6 = ART / "runs/phase6/select"
BASE = ART / "runs/phase7"
LOG = ART / "logs/phase7_pool.log"


def phase5_done() -> bool:
    base = ART / "runs/phase5"
    methods = ["select", "single_global_dict", "no_compat_gate", "no_sparse_residual", "no_isolation"]
    return all((base / method / "seed13" / f"order{order}" / "stream_state.json").exists()
               for method in methods for order in ("A", "B"))


def main() -> None:
    while not phase5_done():
        time.sleep(300)
    jobs = []
    for mode in ("full", "finite256", "none"):
        out = BASE / "history" / mode / "seed13" / "orderA"
        run_id = f"v2_p7_history_{mode}_A_s13"
        jobs.append(Job("history", run_id,
                        ["python", "scripts/v2/run_select.py", "--method", f"history_{mode}",
                         "--order", "A", "--seed", "13",
                         "--artifact-dir", str(out), "--run-id", run_id],
                        8000, (0, 1, 2),
                        lambda out=out: (out / "stream_state.json").exists(), out))
    routing_out = BASE / "routing" / "seed13" / "orderA"
    jobs.append(Job("routing", "v2_p7_routing_A_s13",
                    ["python", "scripts/v2/run_phase7_routing.py",
                     "--state-dir", str(ART / "runs/phase5/select/seed13/orderA/state_final"),
                     "--artifact-dir", str(routing_out), "--run-id", "v2_p7_routing_A_s13"],
                    8000, (0, 1, 2),
                    lambda: (routing_out / "routing.json").exists(), routing_out))
    failures = run_pool(jobs, LOG)
    (ART / "logs/phase7_status.json").write_text('{"failures": %r}\n' % failures)


if __name__ == "__main__":
    main()
