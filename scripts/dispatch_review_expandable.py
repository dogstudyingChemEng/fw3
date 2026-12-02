"""R203G: adopt all 55 jobs; expandable allocation for new Few-NERD inference."""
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
from scfc_lora.supplement.runtime import atomic_json  # noqa: E402
from scripts import dispatch_review_stable as stable  # noqa: E402
from scripts.dispatch_review_capped import EVAL_STAGES, marker_complete  # noqa: E402
from scripts.dispatch_review_resume import live  # noqa: E402
from scripts.run_review_expandable_worker import (  # noqa: E402
    EXTERNAL_JOBS, RESOURCE_OVERRIDE, ROOT, verify_registration,
)
from scripts.run_supplement_job import available_memory  # noqa: E402


EXTERNAL_OWNER = {job: owner for owner, jobs in EXTERNAL_JOBS.items() for job in jobs}
LOCKS = ("dispatch/dispatcher.lock", "dispatch/resume/lock", "dispatch/dare_recovery/lock",
         "dispatch/capped/lock", "dispatch/stable/lock", "dispatch/expandable/lock")


def verify_amendment(campaign, cfg):
    stable.verify_amendment(campaign, cfg)
    amendment = verify_registration(campaign)
    if cfg["worker_margin_mib"] != RESOURCE_OVERRIDE["worker_margin_mib"]:
        raise ValueError("Frozen worker memory margin differs")
    return amendment


def configure_jobs(campaign, cfg):
    jobs = stable.configure_jobs(campaign, cfg)
    for job in jobs:
        if job["stage"] in EVAL_STAGES:
            job["peak_mib"] = 12032
    if not set(EXTERNAL_OWNER).issubset({job["name"] for job in jobs}):
        raise ValueError("External retry jobs missing from registered inventory")
    return jobs


def adopted_receipt(path, receipt, attempt):
    launchers = {Path(arg).name for arg in receipt.get("argv", [])}
    expandable = "run_review_expandable_worker.py" in launchers
    capped = expandable or "run_review_capped_worker.py" in launchers
    return {
        "status": "running", "adopted": True, "attempt": attempt, "receipt": str(path),
        "gpu": receipt.get("gpu"), "wrapper_pid": receipt.get("wrapper_pid"),
        "child_pid": receipt.get("child_pid"), "admission_peak_mib": receipt.get("peak_mib"),
        "allocator_cap_mib": 12032 if capped else None,
        "launcher": "inherited_expandable" if expandable else
                    "inherited_capped" if capped else "inherited_original",
        "wrapper_status": receipt.get("status"),
    }


def inspect_job(campaign, job, prior, cfg, amendment):
    owner = EXTERNAL_OWNER.get(job["name"])
    if owner:
        for attempt in (2, 1):
            path = campaign / "jobs" / f"{job['name']}_attempt{attempt}/receipt.json"
            if not path.exists():
                continue
            receipt = read(path)
            if any(live(receipt.get(key)) for key in ("wrapper_pid", "child_pid")):
                return dict(adopted_receipt(path, receipt, attempt), external_owner=owner)
            if receipt.get("status") == "completed" and marker_complete(campaign, job, cfg):
                return {"status": "completed", "attempt": attempt, "receipt": str(path), "external_owner": owner}
            if attempt == 2:
                return {"status": "failed", "attempt": 2, "receipt": str(path), "external_owner": owner,
                        "reason": "External attempt2 exited without completed receipt and marker; no retry"}
            return {"status": "waiting_external", "receipt": str(path), "external_owner": owner}
        if marker_complete(campaign, job, cfg):
            return {"status": "completed", "prior_marker": job["marker"], "external_owner": owner}
        return {"status": "waiting_external", "external_owner": owner}
    # Preserve E's narrowly authorized gap retry and all existing live execution paths.
    previous = read(campaign / "execution_amendments/R203E.json")
    state = stable.inspect_job(campaign, job, prior, cfg, previous)
    if state["status"] == "running" and "receipt" in state:
        path = Path(state["receipt"])
        state = adopted_receipt(path, read(path), state["attempt"])
    return state


def live_waiter_gpus(campaign):
    """Existing wrappers get admission priority over newly submitted work."""
    blocked = set()
    for path in (campaign / "jobs").glob("*/receipt.json"):
        receipt = read(path)
        if receipt.get("status") == "waiting_for_memory" and live(receipt.get("wrapper_pid")):
            blocked.add(receipt["gpu"])
    return blocked


def select_gpu(campaign, job, cfg, reserve_gpu3):
    few = stable.dataset(job) == "fewnerd"
    if job["stage"] in EVAL_STAGES:
        order = [1, 2, 3, 0]
    elif job["stage"] == "rank-train":
        order = [2, 0, 3] if few else [2, 0, 1, 3]
    else:
        raise ValueError("No new GPU placement for this stage")
    waiters = live_waiter_gpus(campaign)
    for gpu in order:
        if (gpu not in cfg["allowed_gpus"] or gpu in waiters
                or (reserve_gpu3 and job["stage"] == "rank-train" and gpu == 3)):
            continue
        _, free = available_memory(campaign, gpu)
        if free >= job["peak_mib"] + cfg["worker_margin_mib"]:
            return gpu
    return None


def worker_command(job):
    if job["stage"] in EVAL_STAGES and stable.dataset(job) == "fewnerd":
        if job["stage"] not in {"rank-test", "gap-test"}:
            raise ValueError("Unregistered Few-NERD inference stage")
        command = job["argv"]
        if command[1:4] != ["-u", "-m", "scfc_lora.review_supplement.worker"]:
            raise ValueError("Unexpected frozen worker command")
        return [command[0], "-u", str(ROOT / "scripts/run_review_expandable_worker.py"), *command[4:]]
    return stable.worker_command(job)


def refresh_states(campaign, jobs, states, processes, cfg, amendment):
    for job in jobs:
        name = job["name"]
        if name not in processes and (name in EXTERNAL_OWNER or states[name]["status"] in {"running", "waiting_external"}):
            states[name] = inspect_job(campaign, job, states[name], cfg, amendment)
    # External completions must unblock dependents without restarting the dispatcher.
    for job in jobs:
        name = job["name"]
        if states[name]["status"] == "blocked_dependency" and not any(
                states[d]["status"] in {"failed", "blocked_dependency"} for d in job["dependencies"]):
            states[name] = inspect_job(campaign, job, {}, cfg, amendment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("max-workers must be positive")
    campaign = args.campaign.resolve()
    cfg = configuration(campaign)
    amendment = verify_amendment(campaign, cfg)
    jobs = configure_jobs(campaign, cfg)
    prior = {}
    for part in ("", "resume/", "dare_recovery/", "capped/", "stable/", "expandable/"):
        path = campaign / f"dispatch/{part}state.json"
        if path.exists():
            prior.update(read(path)["jobs"])
    if args.dry_run:
        states = {j["name"]: inspect_job(campaign, j, prior.get(j["name"], {}), cfg, amendment) for j in jobs}
        print({"jobs": len(jobs), "external_jobs": EXTERNAL_OWNER, "states": states,
               "live_waiter_gpus": sorted(live_waiter_gpus(campaign))})
        return 0
    directory = campaign / "dispatch/expandable"
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for relative in LOCKS:
            path = campaign / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        atomic_json(directory / "registered_jobs.json", {"amendment": amendment, "jobs": jobs})
        states = {j["name"]: inspect_job(campaign, j, prior.get(j["name"], {}), cfg, amendment) for j in jobs}
        processes = {}
        while True:
            for name, (process, log) in list(processes.items()):
                if process.poll() is not None:
                    log.close()
                    del processes[name]
            refresh_states(campaign, jobs, states, processes, cfg, amendment)
            waiting_eval = any(j["stage"] in EVAL_STAGES and states[j["name"]]["status"] in
                               {"pending", "running", "waiting_external", "blocked_dependency"} for j in jobs)
            for job in jobs:
                name = job["name"]
                if states[name]["status"] != "pending":
                    continue
                if name in EXTERNAL_OWNER:
                    raise RuntimeError("External retry ownership must never enter launch queue")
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
                receipt_path = campaign / "jobs" / f"{name}_attempt{attempt}/receipt.json"
                if job["stage"]:
                    if receipt_path.exists():
                        states[name] = inspect_job(campaign, job, states[name], cfg, amendment)
                        continue
                    command = [sys.executable, "scripts/run_supplement_job.py", "--campaign", str(campaign),
                               "--name", f"{name}_attempt{attempt}", "--gpu", str(gpu),
                               "--peak-mib", str(job["peak_mib"]), "--margin-mib", str(cfg["worker_margin_mib"]), "--"] + command
                log = (directory / f"{name}_attempt{attempt}.log").open("a")
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4"))
                processes[name] = (process, log)
                states[name] = {"status": "running", "pid": process.pid, "gpu": gpu, "attempt": attempt,
                                "allocator_cap_mib": 12032 if job["stage"] in EVAL_STAGES else None,
                                "expandable": job["stage"] in EVAL_STAGES and stable.dataset(job) == "fewnerd",
                                "started_at_utc": now()}
                if job["stage"]:
                    deadline = time.monotonic() + 10
                    while not receipt_path.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(.1)
            atomic_json(directory / "state.json", {"updated_at_utc": now(), "pid": os.getpid(),
                        "reserve_gpu3_for_eval": waiting_eval, "external_owners": EXTERNAL_OWNER, "jobs": states})
            if not processes and not any(v["status"] in {"pending", "running", "waiting_external"} for v in states.values()):
                break
            time.sleep(5)
        failures = [name for name, row in states.items() if row["status"] != "completed"]
        atomic_json(directory / "completion.json", {"status": "failed" if failures else "complete",
                    "failed_jobs": failures, "external_owners": EXTERNAL_OWNER, "finished_at_utc": now()})
        return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
