#!/usr/bin/env python3
"""Safe Phase-2 remainder scheduler: never launches on a GPU that already has our job.

Uses nvidia-smi compute-app PIDs to detect our own running jobs, independent of free
memory (fewnerd normal batches use only ~8 GB, so free memory alone is not enough).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/kanghouyu/work/first_work_v3")
ART = ROOT / "artifacts/scfc_select_v2"
PHASE2 = ART / "runs/phase2/independent"
AUDITS = ART / "audits/phase2"
LOGS = ART / "logs"
LOG = LOGS / "phase2_scheduler3.log"
ALLOWED = [0, 1, 2]


def write(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} | {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def valid(scene: str, seed: int) -> bool:
    rid = f"v2_p2_indep_{scene}_s{seed}"
    ev = PHASE2 / scene / f"seed{seed}" / "evaluation.json"
    au = AUDITS / rid / "audit.json"
    if not ev.exists() or not au.exists():
        return False
    try:
        return (json.loads(ev.read_text()).get("status") == "complete_dev_only_no_test"
                and json.loads(au.read_text()).get("status") == "valid")
    except Exception:
        return False


def our_pids() -> set[int]:
    out = subprocess.run(["ps", "-u", "kanghouyu", "-o", "pid="], capture_output=True, text=True).stdout
    return {int(line.strip()) for line in out.splitlines() if line.strip().isdigit()}


def claimed_gpus() -> set[int]:
    """GPUs claimed by any of our run_phase2 processes, including startup (env-based)."""
    claimed = set()
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        pid = int(pid_dir.name)
        try:
            cmdline = (pid_dir / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except Exception:
            continue
        if "run_phase2_independent.py" not in cmdline:
            continue
        try:
            environ = (pid_dir / "environ").read_bytes().split(b"\0")
        except Exception:
            continue
        for item in environ:
            if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                value = item.split(b"=", 1)[1].decode()
                for part in value.split(","):
                    if part.strip().isdigit() and int(part.strip()) in ALLOWED:
                        claimed.add(int(part.strip()))
    return claimed


def gpu_indices() -> tuple[dict[str, int], dict[str, int]]:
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
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], capture_output=True, text=True
    ).stdout
    our = our_pids()
    occupied: dict[int, set[int]] = {gpu: set() for gpu in ALLOWED}
    for line in apps.splitlines():
        try:
            uuid, pid = [x.strip() for x in line.split(",")[:2]]
            pid = int(pid)
        except ValueError:
            continue
        gpu = uuid_index.get(uuid)
        if gpu in ALLOWED and pid in our:
            occupied[gpu].add(pid)
    return {gpu: len(pids) for gpu, pids in occupied.items()}, {gpu: min(pids) if pids else 0 for gpu, pids in occupied.items()}


def gpu_free() -> dict[int, int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout
    values = {}
    for line in out.splitlines():
        try:
            index, free = [int(x.strip()) for x in line.split(",")[:2]]
        except ValueError:
            continue
        if index in ALLOWED:
            values[index] = free
    return values


def launch(scene: str, seed: int, gpu: int, *, chunk: int | None = None):
    rid = f"v2_p2_indep_{scene}_s{seed}"
    out = PHASE2 / scene / f"seed{seed}"
    if out.exists() and any(out.iterdir()):
        write(f"ERROR non-empty dir {rid}")
        return None
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": ".",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
    })
    if chunk is not None:
        env["V2_LOSS_CHUNK"] = str(chunk)
    handle = (LOGS / f"{rid}.log").open("a", encoding="utf-8")
    proc = subprocess.Popen(
        ["python", "scripts/v2/run_phase2_independent.py", "--scene-id", scene,
         "--seed", str(seed), "--artifact-dir", str(out), "--run-id", rid,
         "--audit-dir", str(AUDITS / rid), "--local-files-only"],
        cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
    )
    write(f"launch {rid} gpu={gpu} pid={proc.pid} chunk={chunk} free={gpu_free().get(gpu)}")
    return proc, handle


def job_running(scene: str, seed: int) -> bool:
    rid = f"v2_p2_indep_{scene}_s{seed}"
    return subprocess.run(["pgrep", "-f", f"--run-id {rid}"], capture_output=True).returncode == 0


def main() -> None:
    pending = []
    for scene, seed in (("wnut17", 123), ("conll2003", 42), ("conll2003", 123), ("fewnerd", 123)):
        if not valid(scene, seed) and not job_running(scene, seed):
            pending.append((scene, seed))
    running: dict[int, tuple[subprocess.Popen, object, str, int]] = {}
    failed: list[str] = []
    while pending or running:
        counts, _ = gpu_indices()
        claimed = claimed_gpus()
        free = gpu_free()
        for gpu in ALLOWED:
            if gpu in running or counts.get(gpu, 0) > 0 or gpu in claimed:
                continue
            for index, (scene, seed) in enumerate(pending):
                if job_running(scene, seed):
                    pending.pop(index)
                    break
                if scene == "fewnerd":
                    if free.get(gpu, 0) < 30000:
                        continue
                    chunk = None
                else:
                    if free.get(gpu, 0) < (14000 if scene == "conll2003" else 7000):
                        continue
                    chunk = None
                launched = launch(scene, seed, gpu, chunk=chunk)
                if launched is None:
                    pending.pop(index)
                    failed.append(f"{scene}_s{seed}")
                    break
                proc, handle = launched
                running[gpu] = (proc, handle, scene, seed)
                pending.pop(index)
                break
        time.sleep(30)
        for gpu in list(running):
            proc, handle, scene, seed = running[gpu]
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            ok = code == 0 and valid(scene, seed)
            write(f"finish {scene} seed{seed} gpu={gpu} code={code} valid={ok}")
            if not ok:
                failed.append(f"{scene}_s{seed}")
            del running[gpu]
    write(f"safe scheduler done failed={failed}")


if __name__ == "__main__":
    main()
