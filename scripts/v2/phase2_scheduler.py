#!/usr/bin/env python3
"""Phase-2 scheduler: up to one job per GPU on GPUs 0/1/2; GPU3 forbidden.

Fewnerd jobs are pinned to GPU1/GPU2 because GPU0 is shared with another user and
has less free memory.  One job per GPU, no same-GPU multi-tasking.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ART = ROOT / "artifacts/scfc_select_v2"
LOGS = ART / "logs"
PHASE2 = ART / "runs/phase2/independent"
AUDITS = ART / "audits/phase2"
LOGS.mkdir(parents=True, exist_ok=True)
ALLOWED_GPUS = [0, 1, 2]


def gpu_free() -> dict[int, int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout
    values = {}
    for line in out.splitlines():
        try:
            index, free = [int(item.strip()) for item in line.split(",")[:2]]
        except ValueError:
            continue
        if index in ALLOWED_GPUS:
            values[index] = free
    return values


def completed(scene: str, seed: int) -> bool:
    run_id = f"v2_p2_indep_{scene}_s{seed}"
    evaluation = PHASE2 / scene / f"seed{seed}" / "evaluation.json"
    audit = AUDITS / run_id / "audit.json"
    if not evaluation.exists() or not audit.exists():
        return False
    try:
        ev = json.loads(evaluation.read_text())
        au = json.loads(audit.read_text())
        return ev.get("status") == "complete_dev_only_no_test" and au.get("status") == "valid"
    except Exception:
        return False


def jobs() -> list[dict]:
    specs = []
    # Longest jobs first, so the two fewnerd slots start immediately.
    for seed in (13, 42, 123):
        specs.append({"scene": "fewnerd", "seed": seed, "reuse": None, "min_free": 30000,
                      "allowed": [1, 2]})
    for seed in (13, 42, 123):
        specs.append({"scene": "conll2003", "seed": seed, "reuse": None, "min_free": 14000,
                      "allowed": [0, 1, 2]})
    for scene in ("scierc", "wnut17"):
        for seed in (13, 42, 123):
            specs.append({"scene": scene, "seed": seed,
                          "reuse": f"artifacts/final_scfc_lora_experiments/stage2_independent/seed{seed}/{scene}/best_adapter",
                          "min_free": 7000, "allowed": [0, 1, 2]})
    return specs


def main() -> None:
    pending = [job for job in jobs() if not completed(job["scene"], job["seed"])]
    running: dict[int, tuple[subprocess.Popen, dict]] = {}
    failed = []
    log = (LOGS / "phase2_scheduler.log").open("a", encoding="utf-8")

    def write(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} | {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    write(f"scheduler start pending={len(pending)}")
    while pending or running:
        free = gpu_free()
        for gpu in ALLOWED_GPUS:
            if gpu in running:
                continue
            if free.get(gpu, 0) <= 0:
                continue
            for index, job in enumerate(pending):
                if gpu not in job["allowed"]:
                    continue
                if free[gpu] < job["min_free"]:
                    continue
                scene, seed = job["scene"], job["seed"]
                run_id = f"v2_p2_indep_{scene}_s{seed}"
                out = PHASE2 / scene / f"seed{seed}"
                if out.exists() and any(out.iterdir()):
                    write(f"ERROR non-empty output dir for {run_id}; refusing to overwrite")
                    failed.append(run_id)
                    pending.pop(index)
                    break
                cmd = [
                    "python", "scripts/v2/run_phase2_independent.py",
                    "--scene-id", scene, "--seed", str(seed),
                    "--artifact-dir", str(out), "--run-id", run_id,
                    "--audit-dir", str(AUDITS / run_id), "--local-files-only",
                ]
                if job["reuse"]:
                    cmd += ["--reuse-adapter", job["reuse"]]
                env = os.environ.copy()
                env.update({
                    "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": ".",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                    "TOKENIZERS_PARALLELISM": "false",
                })
                handle = (LOGS / f"{run_id}.log").open("a", encoding="utf-8")
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                running[gpu] = (proc, job, handle)
                write(f"launch {run_id} gpu={gpu} pid={proc.pid} free={free[gpu]}MB")
                pending.pop(index)
                break
        time.sleep(20)
        for gpu in list(running):
            proc, job, handle = running[gpu]
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            run_id = f"v2_p2_indep_{job['scene']}_s{job['seed']}"
            ok = code == 0 and completed(job["scene"], job["seed"])
            write(f"finish {run_id} gpu={gpu} code={code} valid={ok}")
            if not ok:
                failed.append(run_id)
            del running[gpu]
    write(f"scheduler done failed={failed}")
    log.close()


if __name__ == "__main__":
    main()
