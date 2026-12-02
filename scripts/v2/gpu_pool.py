#!/usr/bin/env python3
"""Small one-job-per-GPU pool for v2 phase runs (GPUs 0/1/2 only)."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ALLOWED_GPUS = [0, 1, 2]
LAUNCH_REGISTRY = Path("/home/kanghouyu/work/first_work_v3/artifacts/scfc_select_v2/logs/gpu_launches")
LOCK_PATH = Path("/home/kanghouyu/work/first_work_v3/artifacts/scfc_select_v2/logs/gpu_pool.lock")


@dataclass
class Job:
    name: str
    run_id: str
    cmd: list[str]
    min_free_mb: int
    allowed_gpus: tuple[int, ...]
    done: Callable[[], bool]
    output_dir: Path
    training: bool = False


def claimed_gpus() -> set[int]:
    """GPUs claimed by any of our run/analysis processes (env, registry, or nvidia-smi)."""
    claimed = set()
    if LAUNCH_REGISTRY.exists():
        for path in LAUNCH_REGISTRY.glob("*.json"):
            try:
                payload = json.loads(path.read_text())
                pid = int(payload["pid"])
                os.kill(pid, 0)
            except Exception:
                continue
            gpu = int(payload["gpu"])
            if gpu in ALLOWED_GPUS:
                claimed.add(gpu)
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            cmdline = (pid_dir / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except Exception:
            continue
        if not any(token in cmdline for token in (
            "run_phase2_independent.py", "run_select.py", "run_phase3_", "run_phase4_",
            "run_phase7_routing.py", "run_test_eval.py",
        )):
            continue
        try:
            environ = (pid_dir / "environ").read_bytes().split(b"\0")
        except Exception:
            continue
        for item in environ:
            if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                value = item.split(b"=", 1)[1].decode()
                for part in value.split(","):
                    part = part.strip()
                    if part.isdigit() and int(part) in ALLOWED_GPUS:
                        claimed.add(int(part))
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True,
        ).stdout
        our = set()
        ps = subprocess.run(["ps", "-u", "kanghouyu", "-o", "pid="], capture_output=True, text=True).stdout
        our = {int(line.strip()) for line in ps.splitlines() if line.strip().isdigit()}
        # nvidia-smi PID->GPU mapping
        index_uuid = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True
        ).stdout
        uuid_index = {}
        for line in index_uuid.splitlines():
            try:
                idx, uuid = [x.strip() for x in line.split(",")[:2]]
                uuid_index[uuid] = int(idx)
            except ValueError:
                continue
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
            capture_output=True, text=True,
        ).stdout
        for line in apps.splitlines():
            try:
                uuid, pid = [x.strip() for x in line.split(",")[:2]]
                pid = int(pid)
            except ValueError:
                continue
            gpu = uuid_index.get(uuid)
            if gpu in ALLOWED_GPUS and pid in our:
                claimed.add(gpu)
    except Exception:
        pass
    return claimed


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


def run_pool(jobs: list[Job], log_path: Path, *, poll_seconds: int = 20) -> list[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("a", encoding="utf-8")
    pending = [job for job in jobs if not job.done()]
    running: dict[int, tuple[subprocess.Popen, Job, object]] = {}
    failures: list[str] = []

    def write(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} | {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    write(f"pool start pending={[job.run_id for job in pending]}")
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LAUNCH_REGISTRY.mkdir(parents=True, exist_ok=True)
    while pending or running:
        lock_handle = LOCK_PATH.open("a+")
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            free = gpu_free()
            claimed = claimed_gpus()
            training_running = any(job.training for _, job, _ in running.values())
            for gpu in ALLOWED_GPUS:
                if gpu in running or gpu in claimed:
                    continue
                if free.get(gpu, 0) <= 0:
                    continue
                for index, job in enumerate(pending):
                    if gpu not in job.allowed_gpus:
                        continue
                    if job.training and training_running:
                        continue
                    if free[gpu] < job.min_free_mb:
                        continue
                    if job.output_dir.exists() and any(job.output_dir.iterdir()):
                        write(f"ERROR non-empty output dir for {job.run_id}; refusing overwrite")
                        failures.append(job.run_id)
                        pending.pop(index)
                        break
                    env = os.environ.copy()
                    env.update({
                        "CUDA_VISIBLE_DEVICES": str(gpu),
                        "PYTHONPATH": ".",
                        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                        "TOKENIZERS_PARALLELISM": "false",
                    })
                    handle = (log_path.parent / f"{job.run_id}.log").open("a", encoding="utf-8")
                    proc = subprocess.Popen(job.cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                    (LAUNCH_REGISTRY / f"{proc.pid}.json").write_text(json.dumps({"pid": proc.pid, "gpu": gpu, "run_id": job.run_id}))
                    running[gpu] = (proc, job, handle)
                    write(f"launch {job.run_id} gpu={gpu} pid={proc.pid} free={free[gpu]}MB training={job.training}")
                    pending.pop(index)
                    if job.training:
                        training_running = True
                    break
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            lock_handle.close()
        time.sleep(poll_seconds)
        for gpu in list(running):
            proc, job, handle = running[gpu]
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            ok = code == 0 and job.done()
            write(f"finish {job.run_id} gpu={gpu} code={code} valid={ok}")
            if not ok:
                failures.append(job.run_id)
            del running[gpu]
    write(f"pool done failures={failures}")
    log.close()
    return failures
