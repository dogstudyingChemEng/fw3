#!/usr/bin/env python3
"""Phase 5 pool: SCFC-Select and four ablations, Orders A/B, seed 13."""

from __future__ import annotations

import time
from pathlib import Path

from gpu_pool import Job, run_pool

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ART = ROOT / "artifacts/scfc_select_v2"
BASE = ART / "runs/phase5"
PHASE4 = ART / "runs/phase4/residual_diagnostics/seed13/orderA/residual_diagnostics.json"
LOG = ART / "logs/phase5_pool.log"
METHODS = ["select", "single_global_dict", "no_compat_gate", "no_sparse_residual", "no_isolation"]


def main() -> None:
    while not PHASE4.exists():
        time.sleep(300)
    jobs = []
    for method in METHODS:
        for order in ("A", "B"):
            out = BASE / method / "seed13" / f"order{order}"
            run_id = f"v2_p5_{method}_{order}_s13"
            jobs.append(Job(method, run_id,
                            ["python", "scripts/v2/run_select.py", "--method", method,
                             "--order", order, "--seed", "13",
                             "--artifact-dir", str(out), "--run-id", run_id],
                            8000, (0, 1, 2),
                            lambda out=out: (out / "stream_state.json").exists(), out))
    failures = run_pool(jobs, LOG)
    (ART / "logs/phase5_status.json").write_text('{"failures": %r}\n' % failures)


if __name__ == "__main__":
    main()
