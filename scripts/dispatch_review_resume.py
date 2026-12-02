"""R203B: adopt non-DARE workers and retry only zero-step memory admission failures."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scfc_lora.review_supplement.common import configuration, now, read  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json, file_hash  # noqa: E402
from scripts.dispatch_review_supplement import build_jobs  # noqa: E402
from scripts.run_supplement_job import available_memory  # noqa: E402


def live(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state not in {"Z", "X"}
    except (FileNotFoundError, ProcessLookupError):
        return False


def marker_complete(job):
    path = Path(job["marker"])
    return path.is_file() and read(path).get("status") == "complete"


def verify_amendment(campaign, cfg):
    amendment = read(campaign / "execution_amendments/R203B.json")
    if amendment.get("id") != "R203B" or amendment.get("retry_attempt") != 2:
        raise ValueError("Missing R203B retry authorization")
    if amendment["new_file_sha256"].get(str(Path(__file__).resolve())) != file_hash(Path(__file__)):
        raise ValueError("Resume dispatcher hash differs from amendment")
    for field, filename in (("original_protocol_sha256", "protocol.json"), ("original_m0_sha256", "m0_frozen.json")):
        if amendment[field] != file_hash(campaign / filename):
            raise ValueError(f"R203B identity differs: {filename}")
    expected = {"rank_train_peak_mib": 12032, "worker_margin_mib": cfg["worker_margin_mib"],
                "reserve_gpu3_for_eval": True}
    if amendment["resource_override"] != expected or cfg["worker_margin_mib"] != 1024:
        raise ValueError("Unapproved resource override")
    return amendment


def eligible_memory_failure(directory):
    path = directory / "train_memory.json"
    if not path.is_file() or (directory / "deploy.pt").exists() or (directory / "train_fp32.pt").exists():
        return False
    record = read(path)
    return (record.get("status") == "failed" and record.get("completed_steps") == 0
            and record.get("error_type") == "TimeoutError"
            and "CUDA memory admission timed out" in record.get("error", ""))


def archive_zero_step_failure(campaign, job, receipt_path):
    """Journal directory renames; preserve completed scene models and original receipts."""
    if job["stage"] != "rank-train" or read(receipt_path).get("status") != "failed":
        raise ValueError("Only failed rank-train attempt1 is eligible")
    argv = job["argv"]
    dataset, seed, rank = (argv[argv.index(flag) + 1] for flag in ("--dataset", "--seed", "--rank"))
    base = campaign / "rank_sweep" / dataset / f"seed_{seed}"
    destination = campaign / "failed_attempts" / (job["name"] + "_attempt1")
    journal_path = destination / "archive_receipt.json"
    identity = {"protocol_sha256": file_hash(campaign / "protocol.json"),
                "failed_receipt_sha256": file_hash(receipt_path), "job": job["name"]}
    if journal_path.exists():
        journal = read(journal_path)
        if journal["identity"] != identity:
            raise ValueError("Archive journal identity differs")
    else:
        incomplete = [p for p in sorted(base.glob(f"*/i{rank}")) if not (p / "deploy.pt").exists()]
        if not incomplete or not all(eligible_memory_failure(p) for p in incomplete):
            raise ValueError("Failure is not exclusively recorded zero-step memory admission")
        journal = {"identity": identity, "status": "archiving", "created_at_utc": now(), "units": [
            {"source": str(p), "destination": str(destination / p.parent.name / p.name),
             "train_memory_sha256": file_hash(p / "train_memory.json")} for p in incomplete]}
        atomic_json(journal_path, journal)
    for unit in journal["units"]:
        source, target = Path(unit["source"]), Path(unit["destination"])
        if source.exists() and not target.exists():
            if not eligible_memory_failure(source) or file_hash(source / "train_memory.json") != unit["train_memory_sha256"]:
                raise ValueError("Failure unit changed before archival")
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
        elif source.exists() or not target.exists():
            raise ValueError("Ambiguous partial archive; manual inspection required")
        if file_hash(target / "train_memory.json") != unit["train_memory_sha256"]:
            raise ValueError("Archived failure evidence changed")
    journal.update(status="complete", completed_at_utc=now())
    atomic_json(journal_path, journal)
    return str(journal_path)


def inspect_job(campaign, job, prior):
    """Adopt live wrappers or children before considering completion or retries."""
    if job["stage"]:
        for attempt in (2, 1):
            path = campaign / "jobs" / f"{job['name']}_attempt{attempt}" / "receipt.json"
            if not path.exists():
                continue
            receipt = read(path)
            if any(live(receipt.get(key)) for key in ("wrapper_pid", "child_pid")):
                return {"status": "running", "adopted": True, "attempt": attempt, "receipt": str(path),
                        "gpu": receipt.get("gpu"), "wrapper_pid": receipt.get("wrapper_pid"),
                        "child_pid": receipt.get("child_pid")}
            if receipt.get("status") == "completed" and marker_complete(job):
                return {"status": "completed", "attempt": attempt, "receipt": str(path)}
            if attempt == 1 and receipt.get("status") == "failed" and job["stage"] == "rank-train":
                try:
                    journal = archive_zero_step_failure(campaign, job, path)
                    return {"status": "pending", "attempt": 2, "archive_receipt": journal}
                except ValueError as error:
                    return {"status": "failed", "receipt": str(path), "reason": str(error)}
            return {"status": "failed", "receipt": str(path), "reason": "Prior attempt requires manual inspection"}
    elif prior.get("status") == "running" and live(prior.get("pid")):
        return dict(prior, adopted=True)
    if marker_complete(job):
        return {"status": "completed", "prior_marker": job["marker"]}
    if prior.get("status") in {"running", "failed"}:
        return {"status": "failed", "reason": "Prior process exited without complete marker"}
    return {"status": "pending", "attempt": 1}


def select_gpu(campaign, job, cfg, reserve_gpu3):
    order = [1, 2, 0, 3] if job["stage"] == "rank-train" else [3, 0, 2, 1]
    for gpu in order:
        if gpu not in cfg["allowed_gpus"] or (reserve_gpu3 and job["stage"] == "rank-train" and gpu == 3):
            continue
        _, free = available_memory(campaign, gpu)
        if free >= job["peak_mib"] + cfg["worker_margin_mib"]:
            return gpu
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("max-workers must be positive")
    campaign = args.campaign.resolve()
    cfg = configuration(campaign)
    amendment = verify_amendment(campaign, cfg)
    jobs = [j for j in build_jobs(campaign, cfg) if not j["name"].startswith("dare_")]
    if len(jobs) != 45:
        raise ValueError("Non-DARE job inventory differs from registered 45")
    for job in jobs:
        if job["stage"] == "rank-train":
            job["peak_mib"] = 12032
    directory = campaign / "dispatch/resume"
    directory.mkdir(parents=True, exist_ok=True)
    prior_path = directory / "state.json"
    prior = read(prior_path)["jobs"] if prior_path.exists() else read(campaign / "dispatch/state.json")["jobs"]
    with (campaign / "dispatch/dispatcher.lock").open("a") as legacy_lock, (directory / "lock").open("a") as lock:
        fcntl.flock(legacy_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(directory / "registered_jobs.json", {"amendment": amendment, "jobs": jobs})
        states = {j["name"]: inspect_job(campaign, j, prior.get(j["name"], {})) for j in jobs}
        processes = {}
        while True:
            for name, (process, log) in list(processes.items()):
                if process.poll() is not None:
                    log.close()
                    del processes[name]
            for job in jobs:
                name = job["name"]
                if states[name]["status"] == "running" and name not in processes:
                    states[name] = inspect_job(campaign, job, states[name])
            waiting_eval = any(j["stage"] in {"rank-test", "gap-test"}
                               and states[j["name"]]["status"] in {"pending", "running"} for j in jobs)
            dare_state = campaign / "dispatch/dare_recovery/state.json"
            if dare_state.exists():
                waiting_eval |= any(v["status"] in {"pending", "running"} and ("dev_" in k or "test_" in k)
                                    for k, v in read(dare_state)["jobs"].items())
            for job in jobs:
                name = job["name"]
                if states[name]["status"] != "pending":
                    continue
                if any(states[d]["status"] in {"failed", "blocked_dependency"} for d in job["dependencies"]):
                    states[name] = {"status": "blocked_dependency", "dependencies": job["dependencies"]}
                    continue
                if not all(states[d]["status"] == "completed" for d in job["dependencies"]):
                    continue
                if sum(s["status"] == "running" for s in states.values()) >= args.max_workers:
                    break
                gpu = select_gpu(campaign, job, cfg, waiting_eval) if job["stage"] else None
                if job["stage"] and gpu is None:
                    continue
                attempt = states[name].get("attempt", 1)
                command = job["argv"]
                receipt_path = campaign / "jobs" / f"{name}_attempt{attempt}" / "receipt.json"
                if job["stage"]:
                    if receipt_path.exists():
                        states[name] = inspect_job(campaign, job, states[name])
                        continue
                    command = [sys.executable, "scripts/run_supplement_job.py", "--campaign", str(campaign),
                               "--name", f"{name}_attempt{attempt}", "--gpu", str(gpu),
                               "--peak-mib", str(job["peak_mib"]), "--margin-mib", str(cfg["worker_margin_mib"]), "--"] + command
                log = (directory / f"{name}_attempt{attempt}.log").open("a")
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4"))
                processes[name] = (process, log)
                states[name] = {"status": "running", "pid": process.pid, "gpu": gpu,
                                "attempt": attempt, "started_at_utc": now()}
                if job["stage"]:
                    deadline = time.monotonic() + 10
                    while not receipt_path.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(.1)
            atomic_json(directory / "state.json", {"updated_at_utc": now(), "pid": os.getpid(),
                        "reserve_gpu3_for_eval": waiting_eval, "jobs": states})
            if not processes and not any(v["status"] in {"pending", "running"} for v in states.values()):
                break
            time.sleep(5)
        failures = [name for name, row in states.items() if row["status"] != "completed"]
        atomic_json(directory / "completion.json", {"status": "failed" if failures else "complete",
                    "failed_jobs": failures, "finished_at_utc": now()})
        return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
