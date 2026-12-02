#!/usr/bin/env python3
"""Phase 6 pool: SCFC-Select Order A for seeds 42/123."""

from __future__ import annotations

import time
from pathlib import Path

from gpu_pool import Job, run_pool

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ART = ROOT / "artifacts/scfc_select_v2"
PHASE5 = ART / "runs/phase5"
BASE = ART / "runs/phase6/select"
LOG = ART / "logs/phase6_pool.log"


def phase5_done() -> bool:
    methods = ["select", "single_global_dict", "no_compat_gate", "no_sparse_residual", "no_isolation"]
    return all(
        (PHASE5 / method / "seed13" / f"order{order}" / "stream_state.json").exists()
        for method in methods for order in ("A", "B")
    )


def main() -> None:
    while not phase5_done():
        time.sleep(300)
    jobs = []
    for seed in (42, 123):
        out = BASE / f"seed{seed}" / "orderA"
        run_id = f"v2_p6_select_A_s{seed}"
        jobs.append(Job("select", run_id,
                        ["python", "scripts/v2/run_select.py", "--method", "select",
                         "--order", "A", "--seed", str(seed),
                         "--artifact-dir", str(out), "--run-id", run_id],
                        8000, (0, 1, 2),
                        lambda out=out: (out / "stream_state.json").exists(), out))
    failures = run_pool(jobs, LOG)
    (ART / "logs/phase6_status.json").write_text('{"failures": %r}\n' % failures)


if __name__ == "__main__":
    main()
