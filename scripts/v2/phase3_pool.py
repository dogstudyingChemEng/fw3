#!/usr/bin/env python3
"""Phase 3 pool: waits for Phase 2, then runs necessary controls on GPUs 0/1/2."""

from __future__ import annotations

import json
import time
from pathlib import Path

from gpu_pool import Job, run_pool

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ART = ROOT / "artifacts/scfc_select_v2"
PHASE2 = ART / "runs/phase2/independent"
AUDITS = ART / "audits/phase2"
LOG = ART / "logs/phase3_pool.log"


def phase2_done() -> bool:
    for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
        for seed in (13, 42, 123):
            run_id = f"v2_p2_indep_{scene}_s{seed}"
            evaluation = PHASE2 / scene / f"seed{seed}" / "evaluation.json"
            audit = AUDITS / run_id / "audit.json"
            if not evaluation.exists() or not audit.exists():
                return False
            try:
                if json.loads(evaluation.read_text()).get("status") != "complete_dev_only_no_test":
                    return False
                if json.loads(audit.read_text()).get("status") != "valid":
                    return False
            except Exception:
                return False
    return True


def main() -> None:
    while not phase2_done():
        time.sleep(300)
    base = ART / "runs/phase3"
    jobs = [
        Job("sequential_shared", "v2_p3_sequential_shared_A_s13",
            ["python", "scripts/v2/run_phase3_shared.py", "--method", "sequential_shared",
             "--seed", "13", "--order", "A",
             "--artifact-dir", str(base / "sequential_shared/seed13/orderA"),
             "--run-id", "v2_p3_sequential_shared_A_s13", "--micro-batch", "2"],
            14000, (0, 1, 2),
            lambda: (base / "sequential_shared/seed13/orderA/baseline.json").exists(),
            base / "sequential_shared/seed13/orderA", training=False),
        Job("d002", "v2_p3_d002_A_s13",
            ["python", "scripts/v2/run_phase3_shared.py", "--method", "d002",
             "--seed", "13", "--order", "A",
             "--artifact-dir", str(base / "d002/seed13/orderA"),
             "--run-id", "v2_p3_d002_A_s13", "--micro-batch", "2"],
            14000, (0, 1, 2),
            lambda: (base / "d002/seed13/orderA/baseline.json").exists(),
            base / "d002/seed13/orderA", training=False),
        Job("kmerge", "v2_p3_kmerge_A_s13",
            ["python", "scripts/v2/run_phase3_kmerge.py", "--seed", "13", "--order", "A",
             "--artifact-dir", str(base / "kmerge/seed13/orderA"),
             "--run-id", "v2_p3_kmerge_A_s13"],
            8000, (0, 1, 2),
            lambda: (base / "kmerge/seed13/orderA/baseline.json").exists(),
            base / "kmerge/seed13/orderA"),
    ]
    for variant in ("coefficient", "fixed", "adaptive"):
        jobs.append(Job(variant, f"v2_p3_v1_{variant}_A_s13",
                        ["python", "scripts/v2/run_phase3_v1.py", "--variant", variant,
                         "--seed", "13", "--order", "A",
                         "--artifact-dir", str(base / f"v1_{variant}/seed13/orderA"),
                         "--run-id", f"v2_p3_v1_{variant}_A_s13"],
                        8000, (0, 1, 2),
                        lambda variant=variant: (base / f"v1_{variant}/seed13/orderA/baseline.json").exists(),
                        base / f"v1_{variant}/seed13/orderA"))
    failures = run_pool(jobs, LOG)
    (ART / "logs/phase3_status.json").write_text(json.dumps({"failures": failures}, indent=2))


if __name__ == "__main__":
    main()
