"""R203C unified scheduler: adopt 55 jobs and cap only new evaluation workers."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scfc_lora.review_supplement.common import configuration, now, read  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json, file_hash  # noqa: E402
from scripts.dispatch_review_resume import archive_zero_step_failure, live  # noqa: E402
from scripts.dispatch_review_supplement import build_jobs  # noqa: E402
from scripts.run_supplement_job import available_memory  # noqa: E402


EVAL_STAGES = {"rank-test", "dare-dev", "dare-test", "gap-test"}
PEAK_MIB = 12032
ROOT = Path(__file__).resolve().parents[1]


def verify_amendment(campaign, cfg):
    amendment = read(campaign / "execution_amendments/R203C.json")
    if amendment.get("id") != "R203C":
        raise ValueError("R203C amendment required")
    required = {str(Path(__file__).resolve()), str(ROOT / "scripts/run_review_capped_worker.py")}
    hashes = amendment["new_file_sha256"]
    if not required.issubset(hashes):
        raise ValueError("R203C must bind dispatcher and capped worker")
    for filename, expected in hashes.items():
        if file_hash(Path(filename)) != expected:
            raise ValueError(f"R203C code changed: {filename}")
    # The archive helper is inherited from the separately hash-bound R203B script.
    previous = read(campaign / "execution_amendments/R203B.json")
    helper = ROOT / "scripts/dispatch_review_resume.py"
    if previous["new_file_sha256"].get(str(helper)) != file_hash(helper):
        raise ValueError("R203B helper changed")
    for field, filename in (("original_protocol_sha256", "protocol.json"), ("original_m0_sha256", "m0_frozen.json")):
        if amendment[field] != file_hash(campaign / filename):
            raise ValueError(f"R203C identity differs: {filename}")
    expected = {"allocator_cap_mib": PEAK_MIB, "eval_peak_mib": PEAK_MIB, "rank_train_peak_mib": PEAK_MIB,
                "worker_margin_mib": 1024, "reserve_gpu3_for_eval": True}
    if amendment["resource_override"] != expected or cfg["worker_margin_mib"] != 1024:
        raise ValueError("Unapproved resource override")
    witness_path = campaign / "preflight_memory_cap/summary.json"
    if amendment["engineering_witness_sha256"] != file_hash(witness_path):
        raise ValueError("Engineering witness changed")
    witness = read(witness_path)
    if witness.get("status") != "complete" or witness.get("passed") is not True or witness["cap_bytes"] != PEAK_MIB * 1024**2:
        raise ValueError("Engineering witness did not pass at the approved cap")
    for dataset, count in (("crossner", 350), ("fewnerd", 500)):
        row = witness["records"][dataset]
        if (row["metrics"]["samples"] != count
                or not {"raw_generation", "generated_token_ids"}.issubset(row["differences"])
                or any(value != 0 for value in row["differences"].values())):
            raise ValueError("Engineering token-equivalence evidence incomplete")
    return amendment


def marker_complete(campaign, job, cfg):
    path = Path(job["marker"])
    if not path.is_file():
        return False
    record = read(path)
    if job["name"] == "dare_freeze":
        expected = set(map(str, cfg["crossner_seeds"]))
        return (len(expected) == 3 and record.get("protocol_sha256") == file_hash(campaign / "protocol.json")
                and set(record.get("seeds", {})) == expected
                and all(set(row) == {"8", "16", "18"} for row in record["seeds"].values()))
    return record.get("status") == "complete"


def inspect_job(campaign, job, prior, cfg):
    if job["stage"]:
        for attempt in (2, 1):
            path = campaign / "jobs" / f"{job['name']}_attempt{attempt}" / "receipt.json"
            if not path.exists():
                continue
            receipt = read(path)
            if any(live(receipt.get(key)) for key in ("wrapper_pid", "child_pid")):
                capped = any(Path(arg).name == "run_review_capped_worker.py" for arg in receipt.get("argv", []))
                return {"status": "running", "adopted": True, "attempt": attempt, "receipt": str(path),
                        "gpu": receipt.get("gpu"), "wrapper_pid": receipt.get("wrapper_pid"),
                        "child_pid": receipt.get("child_pid"), "admission_peak_mib": receipt.get("peak_mib"),
                        "allocator_cap_mib": PEAK_MIB if capped else None,
                        "launcher": "capped" if capped else "inherited_original"}
            if receipt.get("status") == "completed" and marker_complete(campaign, job, cfg):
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
    if marker_complete(campaign, job, cfg):
        return {"status": "completed", "prior_marker": job["marker"]}
    if job["stage"] == "dare-build":
        return {"status": "failed", "reason": "DARE build must already exist; R203C never reconstructs it"}
    if prior.get("status") in {"running", "failed"}:
        return {"status": "failed", "reason": "Prior process exited without complete marker"}
    return {"status": "pending", "attempt": 1}


def select_gpu(campaign, job, cfg, reserve_gpu3):
    order = [2, 0, 1, 3] if job["stage"] == "rank-train" else [1, 3, 2, 0]
    for gpu in order:
        if gpu not in cfg["allowed_gpus"] or (reserve_gpu3 and job["stage"] == "rank-train" and gpu == 3):
            continue
        _, free = available_memory(campaign, gpu)
        if free >= job["peak_mib"] + cfg["worker_margin_mib"]:
            return gpu
    return None


def worker_command(job):
    command = job["argv"]
    if job["stage"] in EVAL_STAGES:
        if command[1:4] != ["-u", "-m", "scfc_lora.review_supplement.worker"]:
            raise ValueError("Unexpected frozen worker command")
        return [command[0], "-u", str(ROOT / "scripts/run_review_capped_worker.py"), *command[4:]]
    if job["stage"] == "dare-build":
        raise ValueError("DARE reconstruction is excluded from R203C")
    return command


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
    jobs = build_jobs(campaign, cfg)
    if len(jobs) != 55:
        raise ValueError("Registered job inventory differs from 55")
    for job in jobs:
        if job["stage"] == "rank-train" or job["stage"] in EVAL_STAGES:
            job["peak_mib"] = PEAK_MIB
    directory = campaign / "dispatch/capped"
    directory.mkdir(parents=True, exist_ok=True)
    prior = {}
    for relative in ("dispatch/state.json", "dispatch/resume/state.json", "dispatch/dare_recovery/state.json", "dispatch/capped/state.json"):
        path = campaign / relative
        if path.exists():
            prior.update(read(path)["jobs"])
    with ExitStack() as stack:
        for relative in ("dispatch/dispatcher.lock", "dispatch/resume/lock", "dispatch/dare_recovery/lock", "dispatch/capped/lock"):
            path = campaign / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(directory / "registered_jobs.json", {"amendment": amendment, "jobs": jobs})
        states = {j["name"]: inspect_job(campaign, j, prior.get(j["name"], {}), cfg) for j in jobs}
        processes = {}
        while True:
            for name, (process, log) in list(processes.items()):
                if process.poll() is not None:
                    log.close()
                    del processes[name]
            for job in jobs:
                name = job["name"]
                if states[name]["status"] == "running" and name not in processes:
                    states[name] = inspect_job(campaign, job, states[name], cfg)
            waiting_eval = any(j["stage"] in EVAL_STAGES and states[j["name"]]["status"] in {"pending", "running"}
                               for j in jobs)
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
                command = worker_command(job)
                receipt_path = campaign / "jobs" / f"{name}_attempt{attempt}" / "receipt.json"
                if job["stage"]:
                    if receipt_path.exists():
                        states[name] = inspect_job(campaign, job, states[name], cfg)
                        continue
                    command = [sys.executable, "scripts/run_supplement_job.py", "--campaign", str(campaign),
                               "--name", f"{name}_attempt{attempt}", "--gpu", str(gpu),
                               "--peak-mib", str(job["peak_mib"]), "--margin-mib", str(cfg["worker_margin_mib"]), "--"] + command
                log = (directory / f"{name}_attempt{attempt}.log").open("a")
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4"))
                processes[name] = (process, log)
                states[name] = {"status": "running", "pid": process.pid, "gpu": gpu,
                                "attempt": attempt, "allocator_cap_mib": PEAK_MIB if job["stage"] in EVAL_STAGES else None,
                                "started_at_utc": now()}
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
