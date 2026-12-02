#!/usr/bin/env python3
"""Phase 4 pool: wait for Phase 3, then run residual diagnostics on one GPU."""

from __future__ import annotations

import time
from pathlib import Path

from gpu_pool import Job, run_pool

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ART = ROOT / "artifacts/scfc_select_v2"
PHASE3 = ART / "runs/phase3"
OUT = PHASE3.parent / "phase4/residual_diagnostics/seed13/orderA"
LOG = ART / "logs/phase4_pool.log"


def phase2_done() -> bool:
    import json
    root = ART / "runs/phase2/independent"
    audits = ART / "audits/phase2"
    for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
        for seed in (13, 42, 123):
            rid = f"v2_p2_indep_{scene}_s{seed}"
            ev = root / scene / f"seed{seed}" / "evaluation.json"
            au = audits / rid / "audit.json"
            if not ev.exists() or not au.exists():
                return False
            try:
                if json.loads(ev.read_text()).get("status") != "complete_dev_only_no_test":
                    return False
                if json.loads(au.read_text()).get("status") != "valid":
                    return False
            except Exception:
                return False
    return True


def main() -> None:
    while not phase2_done():
        time.sleep(300)
    jobs = []
    for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
        scene_out = OUT / scene
        rid = f"v2_p4_residual_diagnostics_A_s13__{scene}"
        jobs.append(Job("residual_diagnostics", rid,
                        ["python", "scripts/v2/run_phase4_diagnostics.py", "--seed", "13", "--order", "A",
                         "--scenes", scene, "--artifact-dir", str(scene_out), "--run-id", rid],
                        8000, (0, 1, 2),
                        lambda scene_out=scene_out: (scene_out / "residual_diagnostics.json").exists(),
                        scene_out))
    failures = run_pool(jobs, LOG)
    if not failures:
        import json
        combined = {"run_id": "v2_p4_residual_diagnostics_A_s13", "phase": 4, "seed": 13,
                    "order": "A", "status": "complete_dev_only", "scenes": {},
                    "notes": ["per-scene diagnostics ran as parallel sub-runs; combined here"]}
        for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
            payload = json.loads((OUT / scene / "diagnostics_" + scene + ".json").read_text())
            combined["scenes"][scene] = payload
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "residual_diagnostics.json").write_text(json.dumps(combined, indent=2))
    (ART / "logs/phase4_status.json").write_text('{"failures": %r}\n' % failures)


if __name__ == "__main__":
    main()
