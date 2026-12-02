#!/usr/bin/env python3
"""Recovery queue using at least 20 GiB free memory on physical GPU0/1/2.

No shell command execution, process signalling, automatic retries, or success
inference from output existence. A small worker persists the actual exit code
so queue restarts can still verify completed work.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ALLOWED_GPUS = (0, 1, 2)
MIN_FREE_MIB = 20 * 1024
TERMINAL = {"completed", "failed", "needs_inspection", "blocked_dependency"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def process_identity(pid: int) -> dict[str, Any] | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat.rsplit(")", 1)[1].split()
        argv = [os.fsdecode(x) for x in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if x]
        return {"pid": pid, "start_ticks": int(fields[19]), "argv": argv,
                "zombie": fields[0] == "Z"}
    except (FileNotFoundError, ProcessLookupError):
        return None


def gpu_inventory() -> dict[int, dict[str, Any]]:
    result = subprocess.run(["nvidia-smi", "--id=0,1,2", "--query-gpu=index,uuid,memory.used,memory.free",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True,
                            timeout=15, check=True)
    inventory = {}
    for line in result.stdout.splitlines():
        index, uuid, used, free = (field.strip() for field in line.split(","))
        index = int(index)
        if index not in ALLOWED_GPUS or not uuid.startswith("GPU-"):
            raise ValueError("unexpected GPU identity from restricted inventory")
        inventory[index] = {"uuid": uuid, "memory_used_mib": int(used), "memory_free_mib": int(free)}
    if set(inventory) != set(ALLOWED_GPUS):
        raise ValueError("restricted GPU inventory must contain physical 0,1,2")
    return inventory


def worker(payload_path: Path, expected_sha: str) -> int:
    """Execute exactly one argv and write its completion receipt, even on failure."""
    if digest(payload_path) != expected_sha:
        raise ValueError("worker payload checksum mismatch")
    payload = json.loads(payload_path.read_text())
    identity = process_identity(os.getpid())
    receipt = Path(payload["receipt_path"])
    if receipt.exists():
        raise FileExistsError("worker refuses an existing exit receipt")
    env = dict(os.environ)
    env.update(payload["env"])
    env["CUDA_VISIBLE_DEVICES"] = payload["gpu_uuid"] or ""
    if payload["physical_gpu"] is not None and payload["physical_gpu"] not in ALLOWED_GPUS:
        raise ValueError("forbidden physical GPU")
    code = 127
    error = None
    child_identity = None
    try:
        child = subprocess.Popen(payload["argv"], cwd=payload["cwd"], env=env, shell=False)
        child_identity = process_identity(child.pid)
        code = child.wait()
    except Exception as exc:
        error = repr(exc)
    atomic_json(receipt, {"payload_sha256": expected_sha, "worker_pid": os.getpid(),
                         "worker_start_ticks": identity["start_ticks"], "argv": payload["argv"],
                         "child_identity": child_identity, "exit_code": code, "error": error,
                         "finished_utc": now()})
    return 0 if code == 0 else 1


class ControlQueue:
    def __init__(self, manifest: str | Path, state: str | Path, log_dir: str | Path):
        self.manifest_path = Path(manifest).resolve()
        self.state_path = Path(state).resolve()
        self.log_dir = Path(log_dir).resolve()
        self.manifest_sha = digest(self.manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text())
        self.cwd = Path(self.manifest.get("cwd", Path.cwd())).resolve()
        if not self.cwd.is_dir():
            raise ValueError("queue cwd does not exist")
        self.jobs = self._validate_jobs(self.manifest["jobs"])
        self.children: dict[str, subprocess.Popen] = {}
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            if self.state.get("manifest_sha256") != self.manifest_sha:
                raise ValueError("state belongs to a different manifest; refuse mutation")
            if self.state.get("log_dir") != str(self.log_dir):
                raise ValueError("resume must use the original log directory")
            if set(self.state["jobs"]) != set(self.jobs):
                raise ValueError("state job set mismatch")
        else:
            self.state = {"format_version": "controls-queue-v1", "manifest_path": str(self.manifest_path),
                          "manifest_sha256": self.manifest_sha, "log_dir": str(self.log_dir),
                          "created_utc": now(), "jobs": {key: {"status": "pending"} for key in self.jobs}}

    def _validate_jobs(self, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        jobs = {}
        for item in rows:
            job = dict(item)
            key = job["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in jobs:
                raise ValueError("invalid or duplicate job id")
            if not isinstance(job["argv"], list) or not job["argv"] or any(
                    not isinstance(arg, str) or "\0" in arg for arg in job["argv"]):
                raise ValueError("argv must be a nonempty list of strings")
            preferred = job.get("preferred_gpu")
            if preferred is not None and (type(preferred) is not int or preferred not in ALLOWED_GPUS):
                raise ValueError("preferred_gpu must be physical 0,1,2")
            if type(job.get("gpu", True)) is not bool:
                raise ValueError("gpu must be boolean")
            output = (self.cwd / job["output_dir"]).resolve()
            expected = (output / job["expected_output"]).resolve()
            if output not in expected.parents:
                raise ValueError("expected_output must be inside output_dir")
            if not isinstance(job.get("status_field", "status"), str):
                raise ValueError("status_field must be a dotted field name")
            job.update({"output_dir": str(output), "expected_output": str(expected),
                        "status_field": job.get("status_field", "status"),
                        "status_value": job.get("status_value", "complete"),
                        "depends_on": list(job.get("depends_on", []))})
            jobs[key] = job
        for key, job in jobs.items():
            if any(dep not in jobs or dep == key for dep in job["depends_on"]):
                raise ValueError("unknown or self dependency")
            for other_key, other in jobs.items():
                if other_key == key:
                    continue
                a, b = Path(job["output_dir"]), Path(other["output_dir"])
                if a == b or a in b.parents:
                    raise ValueError("job output directories must not overlap")
        visited, active = set(), set()

        def visit(key):
            if key in active:
                raise ValueError("cyclic dependencies")
            if key in visited:
                return
            active.add(key)
            for dep in jobs[key]["depends_on"]:
                visit(dep)
            active.remove(key)
            visited.add(key)
        for key in jobs:
            visit(key)
        return jobs

    @contextlib.contextmanager
    def lock(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.state_path.with_suffix(self.state_path.suffix + ".lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("another queue owns this state") from exc
            yield

    def save(self):
        if digest(self.manifest_path) != self.manifest_sha:
            raise RuntimeError("manifest changed while queue was running")
        self.state["updated_utc"] = now()
        atomic_json(self.state_path, self.state)

    def _finish(self, key: str, record: dict[str, Any]):
        receipt_path = Path(record["receipt_path"])
        if not receipt_path.is_file():
            record.update(status="needs_inspection", reason="worker exited without a verified exit receipt")
            return
        try:
            receipt = json.loads(receipt_path.read_text())
            if (receipt["payload_sha256"] != record["payload_sha256"]
                    or receipt["worker_pid"] != record["pid"]
                    or receipt["worker_start_ticks"] != record["start_ticks"]
                    or receipt["argv"] != self.jobs[key]["argv"]):
                raise ValueError("exit receipt process/argv identity mismatch")
            record["exit_code"] = receipt["exit_code"]
            record["receipt_sha256"] = digest(receipt_path)
            if type(receipt["exit_code"]) is not int or receipt["exit_code"] != 0:
                record.update(status="failed", reason="job process returned nonzero", finished_utc=now())
                return
            expected = Path(self.jobs[key]["expected_output"])
            data = json.loads(expected.read_text())
            for part in self.jobs[key]["status_field"].split("."):
                data = data[part]
            if data != self.jobs[key]["status_value"]:
                raise ValueError(f"unexpected completion status: {data!r}")
            record.update(status="completed", finished_utc=now(), expected_output_sha256=digest(expected))
        except Exception as exc:
            record.update(status="needs_inspection", reason=repr(exc), finished_utc=now())

    def _poll(self):
        for key, record in self.state["jobs"].items():
            if record["status"] != "running":
                continue
            child = self.children.get(key)
            if child is not None:
                if child.poll() is None:
                    continue
                self._finish(key, record)
                continue
            try:
                identity = process_identity(record["pid"])
            except (OSError, ValueError) as exc:
                record.update(status="needs_inspection", reason=f"cannot validate live process: {exc}")
                continue
            if identity is None or identity["zombie"]:
                self._finish(key, record)
            elif identity["start_ticks"] != record["start_ticks"] or identity["argv"] != record["worker_argv"]:
                record.update(status="needs_inspection", reason="live PID identity mismatch; process untouched")

    def _launch(self, key: str, physical_gpu: int | None, uuid: str | None):
        job, record = self.jobs[key], self.state["jobs"][key]
        output = Path(job["output_dir"])
        log = self.log_dir / f"{key}.log"
        payload_path = self.log_dir / f"{key}.payload.json"
        receipt = self.log_dir / f"{key}.exit.json"
        if output.exists() or any(p.exists() for p in (log, payload_path, receipt)):
            record.update(status="needs_inspection", reason="existing output or job log; refusing overwrite")
            return
        env = dict(self.manifest.get("env", {}))
        env.update(job.get("env", {}))
        env = {str(k): str(v) for k, v in env.items()}
        env["CUDA_VISIBLE_DEVICES"] = uuid or ""
        payload = {"argv": job["argv"], "cwd": str(self.cwd), "env": env,
                   "physical_gpu": physical_gpu, "gpu_uuid": uuid, "receipt_path": str(receipt)}
        with payload_path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        payload_sha = digest(payload_path)
        argv = [sys.executable, str(Path(__file__).resolve()), "--worker", str(payload_path), "--payload-sha", payload_sha]
        # Persist intent before starting; a crash in this window is never retried.
        record.update(status="launching", physical_gpu=physical_gpu, gpu_uuid=uuid, log_path=str(log),
                      payload_path=str(payload_path), payload_sha256=payload_sha, receipt_path=str(receipt),
                      worker_argv=argv, argv=job["argv"], launched_utc=now())
        self.save()
        try:
            with log.open("xb") as handle:
                child = subprocess.Popen(argv, cwd=self.cwd, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                                         stdout=handle, stderr=subprocess.STDOUT, shell=False, start_new_session=True)
            identity = process_identity(child.pid)
            if identity is None:
                raise RuntimeError("worker process identity unavailable after launch")
            self.children[key] = child
            record.update(status="running", pid=child.pid, start_ticks=identity["start_ticks"])
        except Exception as exc:
            record.update(status="needs_inspection", reason=f"launch failed: {exc!r}")
        self.save()

    def tick(self) -> bool:
        for record in self.state["jobs"].values():
            if record["status"] == "launching":
                record.update(status="needs_inspection", reason="queue interrupted during launch; no automatic retry")
        self._poll()
        changed = True
        while changed:
            changed = False
            for key, record in self.state["jobs"].items():
                if record["status"] != "pending":
                    continue
                bad = [dep for dep in self.jobs[key]["depends_on"]
                       if self.state["jobs"][dep]["status"] in TERMINAL - {"completed"}]
                if bad:
                    record.update(status="blocked_dependency", failed_dependencies=bad)
                    changed = True
        ready = [key for key, record in self.state["jobs"].items() if record["status"] == "pending"
                 and all(self.state["jobs"][dep]["status"] == "completed" for dep in self.jobs[key]["depends_on"])]
        inventory = {}
        if any(self.jobs[key].get("gpu", True) for key in ready):
            try:
                inventory = gpu_inventory()
                self.state.pop("resource_error", None)
            except Exception as exc:
                self.state["resource_error"] = repr(exc)
        occupied = {r.get("physical_gpu") for r in self.state["jobs"].values() if r["status"] == "running"}
        cpu_running = sum(r["status"] == "running" and r.get("physical_gpu") is None for r in self.state["jobs"].values())
        for key in ready:
            job = self.jobs[key]
            if not job.get("gpu", True):
                if cpu_running >= int(self.manifest.get("max_cpu_jobs", 1)):
                    continue
                self._launch(key, None, None)
                cpu_running += self.state["jobs"][key]["status"] == "running"
                continue
            options = list(ALLOWED_GPUS)
            if job.get("preferred_gpu") is not None:
                preferred = job["preferred_gpu"]
                options = [preferred] + [gpu for gpu in options if gpu != preferred]
            available = [gpu for gpu in options if gpu not in occupied and gpu in inventory
                         and inventory[gpu]["memory_free_mib"] >= MIN_FREE_MIB]
            if available:
                gpu = available[0]
                self._launch(key, gpu, inventory[gpu]["uuid"])
                if self.state["jobs"][key]["status"] == "running":
                    occupied.add(gpu)
        self.state["status"] = ("complete" if all(r["status"] == "completed" for r in self.state["jobs"].values())
                                else "finished_with_failures" if all(r["status"] in TERMINAL for r in self.state["jobs"].values())
                                else "running")
        self.save()
        return all(r["status"] in TERMINAL for r in self.state["jobs"].values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest")
    parser.add_argument("--state")
    parser.add_argument("--log-dir")
    parser.add_argument("--poll-seconds", type=float, default=10)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--payload-sha", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(Path(args.worker), args.payload_sha)
    if not args.manifest or not args.state or not args.log_dir:
        parser.error("--manifest, --state and --log-dir are required")
    if not 5 <= args.poll_seconds <= 15:
        parser.error("poll-seconds must be between 5 and 15")
    queue = ControlQueue(args.manifest, args.state, args.log_dir)
    with queue.lock():
        while True:
            terminal = queue.tick()
            print(json.dumps({"updated_utc": queue.state["updated_utc"], "status": queue.state["status"],
                              "jobs": {key: value["status"] for key, value in queue.state["jobs"].items()}}), flush=True)
            if terminal or args.once:
                return 0 if queue.state["status"] in ("complete", "running") else 1
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
