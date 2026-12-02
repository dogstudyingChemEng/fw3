#!/usr/bin/env python3
"""Launch prepared JVP jobs as their predecessors naturally exit; never signal jobs.

The queue exits after all jobs have been launched, not after they finish.
An explicit schedule separates job names from GPUs and can serialize jobs on one GPU.
An interrupted or failed launch requires inspection; it is never retried silently.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
JOB_NAMES = {0: "orderA_storage", 1: "orderB_storage", 2: "orderA_accuracy", 3: "orderB_accuracy"}
LOCK_PATH = ROOT / "artifacts/v3_real/.campaign_queue.lock"
MIB_PER_GIB = 1024
ALLOWED_GPUS = {0, 1, 2}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def option_values(command: list[str], option: str) -> list[str]:
    values = []
    for index, token in enumerate(command):
        if token == option:
            if index + 1 >= len(command) or command[index + 1].startswith("--"):
                raise ValueError(f"missing value for {option}")
            values.append(command[index + 1])
        elif token.startswith(option + "="):
            values.append(token.split("=", 1)[1])
    return values


def one_option(command: list[str], option: str) -> str:
    values = option_values(command, option)
    if len(values) != 1:
        raise ValueError(f"prepared command must contain exactly one {option}")
    return values[0]


def build_single_gpu_command(command: list[str], gpu: int, fraction: float) -> list[str]:
    """Replace every GPU/memory override, including --option=value spellings."""
    if gpu not in JOB_NAMES or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("invalid GPU or memory fraction")
    result = []
    index = 0
    while index < len(command):
        token = command[index]
        if token in ("--gpus", "--memory-fractions"):
            if index + 1 >= len(command) or command[index + 1].startswith("--"):
                raise ValueError(f"missing value for {token}")
            index += 2
            continue
        if token.startswith(("--gpus=", "--memory-fractions=")):
            index += 1
            continue
        result.append(token)
        index += 1
    return result + ["--gpus", str(gpu), "--memory-fractions", f"{gpu}={fraction!r}"]


def build_scheduled_command(command: list[str], name: str, gpu: int, fraction: float) -> list[str]:
    if name not in JOB_NAMES.values() or gpu not in ALLOWED_GPUS:
        raise ValueError("scheduled jobs may only use physical GPUs 0,1,2; GPU3 is disabled")
    result = build_single_gpu_command(command, gpu, fraction)
    clean = []
    index = 0
    while index < len(result):
        if result[index] == "--jobs":
            if index + 1 >= len(result):
                raise ValueError("missing value for --jobs")
            index += 2
        elif result[index].startswith("--jobs="):
            index += 1
        else:
            clean.append(result[index])
            index += 1
    return clean + ["--jobs", name]


def schedule_slots(row: dict) -> list[dict]:
    if "slots" in row:
        if "gpu" in row or "after" in row:
            raise ValueError("a scheduled job must use either slots or fixed gpu/after, not both")
        slots = row["slots"]
        if not isinstance(slots, list) or not slots or any(not isinstance(slot, dict) for slot in slots):
            raise ValueError("slots must be a nonempty list of GPU/dependency objects")
        return slots
    return [{"gpu": row.get("gpu"), "after": row.get("after", [])}]


def prepared_schedule(ready: dict) -> list[dict] | None:
    schedule = ready.get("schedule")
    if schedule is None:
        return None  # Historical four-GPU configurations remain readable.
    if not isinstance(schedule, list) or len(schedule) != len(JOB_NAMES):
        raise ValueError("schedule must cover the four order/policy jobs exactly once")
    seen = set()
    previous_on_gpu = {}
    for row in schedule:
        if not isinstance(row, dict) or row.get("name") not in JOB_NAMES.values() or row["name"] in seen:
            raise ValueError("schedule has an unknown or duplicate job")
        slot_gpus = set()
        for slot in schedule_slots(row):
            gpu = slot.get("gpu")
            if type(gpu) is not int or gpu not in ALLOWED_GPUS:
                raise ValueError("schedule may use only GPU0,1,2; GPU3 is disabled")
            if gpu in slot_gpus:
                raise ValueError("a job's alternative slots must name distinct GPUs")
            slot_gpus.add(gpu)
            after = slot.get("after", [])
            if not isinstance(after, list) or any(not isinstance(x, str) for x in after) or not set(after) <= seen:
                raise ValueError("schedule dependencies must name preceding jobs")
            if gpu in previous_on_gpu and previous_on_gpu[gpu] not in after:
                raise ValueError("jobs sharing a GPU must explicitly depend on the preceding job")
        seen.add(row["name"])
        for gpu in slot_gpus:
            previous_on_gpu[gpu] = row["name"]
    return schedule


def select_memory_fraction(total_mib: float, free_mib: float, desired: float) -> float | None:
    """Keep max(2 GiB, 10% total) free and require a usable 14 GiB budget."""
    if not all(math.isfinite(x) for x in (total_mib, free_mib, desired)):
        raise ValueError("memory values must be finite")
    if total_mib <= 0 or not 0 <= free_mib <= total_mib or not 0 < desired <= 1:
        raise ValueError("invalid GPU memory values")
    available = min(total_mib * desired, free_mib - max(2 * MIB_PER_GIB, .1 * total_mib))
    if available < 14 * MIB_PER_GIB:
        return None
    return min(desired, available / total_mib)


def read_process_identity(pid: int, proc_root: Path = Path("/proc")) -> dict | None:
    """Read a stable Linux process identity without sending even a probe signal."""
    directory = proc_root / str(pid)
    try:
        before = (directory / "stat").read_text().rsplit(")", 1)[1].split()
        command = [part.decode(errors="replace") for part in (directory / "cmdline").read_bytes().split(b"\0") if part]
        after = (directory / "stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # stat's tail begins at field 3 (state), so field 22 is index 19.
    if before[19] != after[19]:
        return None
    return {"pid": pid, "state": after[0], "start_ticks": int(after[19]), "command": command}


def original_process_state(pid: int, artifact_dir: Path, start_ticks: int | None = None,
                           proc_root: Path = Path("/proc")) -> dict:
    try:
        identity = read_process_identity(pid, proc_root)
    except (OSError, ValueError, IndexError) as error:
        # Lack of read access is not evidence that the original process exited.
        return {"alive": True, "reason": "identity_unreadable", "error": str(error)}
    if identity is None:
        return {"alive": False, "reason": "missing"}
    if identity["state"] in {"Z", "X", "x"}:
        return {"alive": False, "reason": "zombie_or_dead", "start_ticks": identity["start_ticks"]}
    if start_ticks is not None and identity["start_ticks"] != start_ticks:
        return {"alive": False, "reason": "pid_reused", "start_ticks": identity["start_ticks"]}
    command = identity["command"]
    try:
        matches = (str(ROOT / "scripts/v3/run_select.py") in command and
                   one_option(command, "--artifact-dir") == str(artifact_dir))
    except ValueError:
        matches = False
    return {"alive": matches, "reason": "original_running" if matches else "pid_command_mismatch",
            "start_ticks": identity["start_ticks"]}


def validate_sources(ready: dict, command: list[str]) -> None:
    if one_option(command, "--signature-backend") != "jvp":
        raise ValueError("queue requires the JVP signature backend")
    source_hash = hashlib.sha256((ROOT / "scfc_select_v3/jvp_signatures.py").read_bytes()).hexdigest()
    if source_hash != ready.get("jvp_source_sha256"):
        raise ValueError("JVP source hash differs from launch_ready.json")
    validation = json.loads(Path(one_option(command, "--signature-validation")).read_text())
    if validation.get("status") != "passed":
        raise ValueError("JVP numerical validation has not passed")
    if validation.get("source_sha256", {}).get("jvp_signatures.py") != source_hash:
        raise ValueError("JVP source hash differs from numerical validation")
    checks = validation.get("checks", {})
    if not checks or not all(row.get("passed") is True for row in checks.values()):
        raise ValueError("JVP numerical checks have not all passed")


def read_prepared(ready_path: Path) -> tuple[dict, str, Path, dict[int, float], Path]:
    raw = ready_path.read_bytes()
    ready = json.loads(raw)
    command = ready["command"]
    if not isinstance(command, list) or len(command) < 2 or not all(isinstance(x, str) for x in command):
        raise ValueError("prepared command must be an argument list")
    if Path(command[1]).resolve() != ROOT / "scripts/v3/launch_campaign.py":
        raise ValueError("prepared command must invoke this workspace's launch_campaign.py")
    campaign = Path(one_option(command, "--root")).resolve()
    if campaign != ready_path.parent:
        raise ValueError("prepared --root must be the launch_ready.json directory")
    old_root = Path(one_option(command, "--reuse-routing-from")).resolve()
    if old_root == campaign:
        raise ValueError("old and new campaigns must differ")
    old_pids = ready["old_processes_continue"]
    if set(old_pids) != set(JOB_NAMES.values()) or any(type(pid) is not int or pid <= 0 for pid in old_pids.values()):
        raise ValueError("expected one valid original PID for each of the four jobs")
    fractions = {}
    for pair in one_option(command, "--memory-fractions").split(","):
        gpu_text, fraction_text = pair.split("=", 1)
        gpu, fraction = int(gpu_text), float(fraction_text)
        if gpu in fractions or gpu not in JOB_NAMES or not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("invalid prepared GPU memory fractions")
        fractions[gpu] = fraction
    schedule = prepared_schedule(ready)
    expected_gpus = {slot["gpu"] for row in schedule for slot in schedule_slots(row)} if schedule else set(JOB_NAMES)
    if set(fractions) != expected_gpus:
        raise ValueError("prepared memory fractions must cover exactly the scheduled GPUs")
    validate_sources(ready, command)
    return ready, hashlib.sha256(raw).hexdigest(), campaign, fractions, old_root


def query_gpu_memory(gpu: int) -> tuple[float, float]:
    result = subprocess.run(["nvidia-smi", "--id", str(gpu), "--query-gpu=memory.total,memory.free",
                             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    rows = result.stdout.strip().splitlines()
    if len(rows) != 1:
        raise ValueError(f"unexpected memory response for GPU {gpu}: {result.stdout!r}")
    total, free = rows[0].split(",")
    return float(total), float(free)


def write_status(path: Path, status: dict) -> None:
    status["updated_utc"] = utc_now()
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as handle:
        json.dump(status, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_launch_record(campaign: Path, gpu: int, name: str | None = None) -> dict | None:
    explicit_name = name is not None
    name = name or JOB_NAMES[gpu]
    record_path = campaign / "launch_records" / (f"{name}.json" if explicit_name else f"gpu{gpu}.json")
    if not record_path.exists():
        return None
    record = json.loads(record_path.read_text())
    if (record.get("gpu") != gpu or record.get("name") != name or
            record.get("output") != str(campaign / name) or
            record.get("signature_backend") != "jvp" or type(record.get("pid")) is not int or record["pid"] <= 0):
        raise ValueError(f"existing launch record does not match this JVP job: {record_path}")
    return record


def load_scheduled_record(campaign: Path, row: dict) -> dict | None:
    path = campaign / "launch_records" / f"{row['name']}.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if type(saved.get("gpu")) is not int or saved["gpu"] not in {slot["gpu"] for slot in schedule_slots(row)}:
        raise ValueError(f"recorded GPU is outside the allowed slots for {row['name']}")
    return load_launch_record(campaign, saved["gpu"], row["name"])


def dependency_complete(campaign: Path, name: str, jobs: dict) -> bool:
    predecessor = jobs[name]
    if predecessor["state"] != "launched":
        return False
    record = predecessor["launch_record"]
    observed = original_process_state(record["pid"], Path(record["output"]), record.get("start_ticks"))
    predecessor["completion_observation"] = observed
    if observed["alive"]:
        return False
    if observed.get("reason") not in {"missing", "zombie_or_dead", "pid_reused"}:
        raise RuntimeError(f"predecessor {name} has an ambiguous process identity; refusing dependent launch")
    summary_path = campaign / name / "run_summary.json"
    if not summary_path.is_file():
        raise RuntimeError(f"predecessor {name} exited without a completed run summary; inspect before continuing")
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "complete":
        raise RuntimeError(f"predecessor {name} did not complete successfully; refusing dependent launch")
    if summary.get("order") != record["order"] or summary.get("policy") != record["policy"]:
        raise RuntimeError(f"predecessor {name} summary does not match its launch record")
    return True


def memory_observation(gpu: int, desired: dict[int, float]) -> dict:
    total, free = query_gpu_memory(gpu)
    return {"total_mib": total, "free_mib": free, "headroom_mib": max(2048, .1 * total),
            "desired_fraction": desired[gpu], "selected_fraction": select_memory_fraction(total, free, desired[gpu]),
            "minimum_budget_mib": 14336}


def available_slot(campaign: Path, row: dict, jobs: dict, desired: dict[int, float], job: dict) -> tuple[int, float] | None:
    """Pick the first successfully released slot with enough memory in this poll.

    Slot order breaks ties within one poll. Failed or ambiguous predecessors are
    recorded as blocked slots; they never count as successful GPU releases.
    """
    observations = []
    job["slot_observations"] = observations
    for slot in schedule_slots(row):
        gpu = slot["gpu"]
        observation = {"gpu": gpu, "after": slot.get("after", [])}
        observations.append(observation)
        try:
            complete = all(dependency_complete(campaign, dep, jobs) for dep in slot.get("after", []))
        except (RuntimeError, ValueError, OSError, KeyError) as error:
            if "slots" not in row:
                raise
            observation.update(state="blocked_dependency", error=f"{type(error).__name__}: {error}")
            continue
        if not complete:
            observation["state"] = "waiting_predecessor_completion"
            continue
        memory = memory_observation(gpu, desired)
        observation.update(state="waiting_memory", memory=memory)
        fraction = memory["selected_fraction"]
        if fraction is not None:
            observation["state"] = "available"
            job.update(gpu=gpu, memory=memory, selected_slot={"gpu": gpu, "after": slot.get("after", [])})
            return gpu, fraction
    if all(item["state"] == "blocked_dependency" for item in observations):
        raise RuntimeError(f"all slots for {row['name']} have failed or ambiguous predecessors; inspect before continuing")
    job["state"] = ("waiting_memory" if any(item["state"] == "waiting_memory" for item in observations)
                    else "waiting_predecessor_completion")
    return None


def run_queue(ready_path: Path, poll_seconds: float) -> None:
    ready, ready_hash, campaign, desired, old_root = read_prepared(ready_path)
    schedule = prepared_schedule(ready)
    # A new schedule has its own status, preserving the previous queue's audit.
    status_path = campaign / (f"{ready_path.stem}_status.json" if schedule else "queue_status.json")
    rows = schedule or [{"gpu": gpu, "name": name} for gpu, name in JOB_NAMES.items()]
    key_for = (lambda row: row["name"]) if schedule else (lambda row: str(row["gpu"]))
    status = json.loads(status_path.read_text()) if status_path.exists() else {
        "ready": str(ready_path), "ready_sha256": ready_hash, "created_utc": utc_now(), "jobs": {},
        "completion_meaning": "all four jobs launched; experiment completion is tracked separately",
        "old_job_policy": "observe natural exit only; no signals or changes to existing jobs",
    }
    if status.get("ready_sha256") != ready_hash:
        raise ValueError("prepared configuration changed since this queue was created")
    if status.get("status") == "failed":
        raise RuntimeError("previous queue attempt failed; inspect queue_status.json before any manual recovery")
    status.update(status="waiting", queue_pid=os.getpid(), poll_seconds=poll_seconds)
    try:
        for row in rows:
            gpu, name = row.get("gpu"), row["name"]
            job = status["jobs"].setdefault(key_for(row), {"gpu": gpu, "name": name,
                "old_pid": ready["old_processes_continue"][name], "old_artifact_dir": str(old_root / name),
                "state": "waiting_original_exit"})
            record = load_scheduled_record(campaign, row) if schedule else load_launch_record(campaign, gpu)
            if record is not None:
                job.update(state="launched", gpu=record["gpu"], launch_record=record)
            elif job["state"] in {"launching", "launched", "failed"}:
                raise RuntimeError(f"GPU {gpu} has an interrupted launch without a record; refusing to retry")
            elif (campaign / name).exists() or (campaign / f"{name}.log").exists():
                raise FileExistsError(f"existing output/log without launch record for {name}; refusing to overwrite")
        write_status(status_path, status)
        while True:
            for row in rows:
                gpu, name = row.get("gpu"), row["name"]
                job = status["jobs"][key_for(row)]
                if job["state"] == "launched":
                    continue
                if not job.get("original_gone"):
                    observed = original_process_state(job["old_pid"], Path(job["old_artifact_dir"]), job.get("old_start_ticks"))
                    job["original_observation"] = observed
                    if observed["alive"]:
                        if observed["reason"] == "original_running":
                            job.setdefault("old_start_ticks", observed["start_ticks"])
                        job["state"] = "waiting_original_exit"
                        continue
                    job.update(original_gone=True, original_gone_utc=utc_now())
                if schedule:
                    selected = available_slot(campaign, row, status["jobs"], desired, job)
                    if selected is None:
                        continue
                    gpu, fraction = selected
                else:
                    memory = memory_observation(gpu, desired)
                    job.update(state="waiting_memory", memory=memory)
                    fraction = memory["selected_fraction"]
                    if fraction is None:
                        continue
                # Recheck the source immediately before each delayed launch.
                if hashlib.sha256(ready_path.read_bytes()).hexdigest() != ready_hash:
                    raise ValueError("prepared configuration changed while queue was waiting")
                validate_sources(ready, ready["command"])
                command = (build_scheduled_command(ready["command"], name, gpu, fraction) if schedule
                           else build_single_gpu_command(ready["command"], gpu, fraction))
                job.update(state="launching", launch_command=command, launch_attempt_utc=utc_now())
                write_status(status_path, status)
                result = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                        capture_output=True, text=True)
                job["launcher_output"] = {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
                if result.returncode:
                    job["state"] = "failed"
                    raise RuntimeError(f"GPU {gpu} launcher failed ({result.returncode}): {result.stderr[-4000:]}")
                record = load_launch_record(campaign, gpu, name if schedule else None)
                if record is None:
                    job["state"] = "failed"
                    raise RuntimeError(f"GPU {gpu} launcher exited without a launch record; refusing to retry")
                job.update(state="launched", launch_record=record, launched_utc=utc_now())
                write_status(status_path, status)
                print(json.dumps({"event": "launched", "gpu": gpu, "name": name, "pid": record["pid"]}), flush=True)
            if all(job["state"] == "launched" for job in status["jobs"].values()):
                status.update(status="all_jobs_launched", completed_utc=utc_now())
                write_status(status_path, status)
                print("Queue complete: all four jobs launched; experiments may still be running.", flush=True)
                return
            write_status(status_path, status)
            time.sleep(poll_seconds)
    except Exception as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}", failed_utc=utc_now())
        write_status(status_path, status)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", required=True, type=Path)
    parser.add_argument("--poll-seconds", type=float, default=30)
    args = parser.parse_args()
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive and finite")
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another campaign queue is already active in this workspace")
        run_queue(args.ready.resolve(), args.poll_seconds)


if __name__ == "__main__":
    main()
