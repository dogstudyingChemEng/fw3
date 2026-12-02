#!/usr/bin/env python3
"""Phase 8 pool: freeze marker, post-freeze test evaluation, then audit/tables."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from gpu_pool import Job, run_pool

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ART = ROOT / "artifacts/scfc_select_v2"
BASE = ART / "runs/phase8/test"
LOG = ART / "logs/phase8_pool.log"


def phase3_done() -> bool:
    base = ART / "runs/phase3"
    paths = [
        base / "sequential_shared/seed13/orderA/baseline.json",
        base / "d002/seed13/orderA/baseline.json",
        base / "kmerge/seed13/orderA/baseline.json",
        base / "v1_coefficient/seed13/orderA/baseline.json",
        base / "v1_fixed/seed13/orderA/baseline.json",
        base / "v1_adaptive/seed13/orderA/baseline.json",
    ]
    return all(path.exists() for path in paths)


def phase6_done() -> bool:
    return all((ART / f"runs/phase6/select/seed{seed}/orderA/stream_state.json").exists() for seed in (42, 123))


def phase7_done() -> bool:
    history_ok = all(
        (ART / f"runs/phase7/history/{mode}/seed13/orderA/stream_state.json").exists()
        for mode in ("full", "finite256", "none")
    )
    routing_ok = (ART / "runs/phase7/routing/seed13/orderA/routing.json").exists()
    return history_ok and routing_ok and phase3_done() and phase6_done()


def write_freeze_marker() -> None:
    specs = ["algorithm_spec.json", "data_spec.json", "run_matrix.json", "test_run_plan.json",
             "test_informed_limitations.md"]
    files = {name: hashlib.sha256((ART / "specs" / name).read_bytes()).hexdigest() for name in specs}
    state_dirs = {
        "select_seed13": str(ART / "runs/phase5/select/seed13/orderA/state_final"),
        "select_seed42": str(ART / "runs/phase6/select/seed42/orderA/state_final"),
        "select_seed123": str(ART / "runs/phase6/select/seed123/orderA/state_final"),
    }
    marker = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "spec_files_sha256": files,
        "module_registry_sha256": hashlib.sha256((ART / "registry/module_registry.json").read_bytes()).hexdigest(),
        "run_registry_sha256": hashlib.sha256((ART / "registry/run_registry.jsonl").read_bytes()).hexdigest(),
        "state_dirs": state_dirs,
        "routing_summary": str(ART / "runs/phase7/routing/seed13/orderA/routing.json"),
        "history_summary": str(ART / "runs/phase7/history"),
        "policy": "algorithm, modules, parameter states, routing and history policies are frozen; subsequent test evaluation is not used for selection",
    }
    (ART / "specs/final_freeze.json").write_text(json.dumps(marker, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def add_jobs() -> list[Job]:
    jobs: list[Job] = []

    def add(method: str, scene: str, seed: int, source: Path, base_run_id: str):
        out = BASE / method / f"seed{seed}" / scene
        run_id = base_run_id if method == "independent" else f"{base_run_id}__{scene}"
        jobs.append(Job(method, run_id,
                        ["python", "scripts/v2/run_test_eval.py", "--scene", scene,
                         "--adapter-dir", str(source), "--output-dir", str(out),
                         "--run-id", run_id, "--source-run-id", base_run_id],
                        6000, (0, 1, 2),
                        lambda out=out: (out / "test_evaluation.json").exists(), out))

    for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
        for seed in (13, 42, 123):
            add("independent", scene, seed,
                ART / f"runs/phase2/independent/{scene}/seed{seed}/best_adapter",
                f"v2_test_indep_{scene}_s{seed}")
    for seed in (13, 42, 123):
        root = ART / ("runs/phase5/select/seed13/orderA" if seed == 13 else f"runs/phase6/select/seed{seed}/orderA")
        for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
            add("select", scene, seed, root / "deployment" / scene, f"v2_test_select_A_s{seed}")
    for method in ("single_global_dict", "no_compat_gate", "no_sparse_residual", "no_isolation"):
        root = ART / f"runs/phase5/{method}/seed13/orderA"
        for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
            add(method, scene, 13, root / "deployment" / scene, f"v2_test_{method}_A_s13")
    # K-Merge: map scene to expert adapter.
    kmerge_root = ART / "runs/phase3/kmerge/seed13/orderA"
    kmerge = json.loads((kmerge_root / "baseline.json").read_text())
    for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
        expert = int(kmerge["scenes"][scene]["expert"])
        add("kmerge", scene, 13, kmerge_root / "deployment" / f"expert{expert}", "v2_test_kmerge_A_s13")
    for variant in ("coefficient", "fixed", "adaptive"):
        root = ART / f"runs/phase3/v1_{variant}/seed13/orderA"
        baseline = json.loads((root / "baseline.json").read_text())
        for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
            add(f"v1_{variant}", scene, 13,
                Path(baseline["deployment_per_scene_adapters"][scene]), f"v2_test_v1_{variant}_A_s13")
    for method in ("sequential_shared", "d002"):
        root = ART / f"runs/phase3/{method}/seed13/orderA"
        baseline = json.loads((root / "baseline.json").read_text())
        for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
            add(method, scene, 13,
                Path(baseline["deployment_per_scene_adapters"][scene]), f"v2_test_{method}_A_s13")
    return jobs


def main() -> None:
    while not phase7_done():
        time.sleep(300)
    write_freeze_marker()
    jobs = add_jobs()
    failures = run_pool(jobs, LOG)
    (ART / "logs/phase8_status.json").write_text('{"failures": %r}\n' % failures)
    if not failures:
        subprocess = __import__("subprocess")
        subprocess.run(["python", "scripts/v2/run_phase8_audit.py"], cwd=ROOT,
                       env={**__import__("os").environ, "PYTHONPATH": "."})


if __name__ == "__main__":
    main()
