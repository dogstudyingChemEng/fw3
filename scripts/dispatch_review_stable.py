"""R203E: dataset-specific memory admission, preserving every live worker."""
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
from scripts.dispatch_review_capped import (  # noqa: E402
    EVAL_STAGES, marker_complete, verify_amendment as verify_c,
    worker_command as capped_command,
)
from scripts.dispatch_review_resume import live  # noqa: E402
from scripts.dispatch_review_supplement import build_jobs  # noqa: E402
from scripts.run_supplement_job import available_memory  # noqa: E402


EXTERNAL_TRAIN = {f"fewnerd_i2_s{seed}_train" for seed in (42, 123, 2026)}
RETRY_GAP = "gap_fewnerd_s123"
RESOURCE_OVERRIDE = {"crossner_eval_cap_mib": 12032, "crossner_eval_peak_mib": 12032,
                     "fewnerd_eval_cap_mib": None, "fewnerd_eval_peak_mib": 15360,
                     "crossner_train_peak_mib": 12032, "fewnerd_train_peak_mib": 12544,
                     "worker_margin_mib": 1024, "reserve_gpu3_for_eval": True}


def dataset(job):
    argv = job["argv"]
    return argv[argv.index("--dataset") + 1] if "--dataset" in argv else "crossner"


def verify_amendment(campaign, cfg):
    previous = verify_c(campaign, cfg)
    amendment = read(campaign / "execution_amendments/R203E.json")
    if amendment.get("id") != "R203E" or amendment["resource_override"] != RESOURCE_OVERRIDE:
        raise ValueError("Unapproved R203E resource policy")
    if amendment["new_file_sha256"].get(str(Path(__file__).resolve())) != file_hash(Path(__file__)):
        raise ValueError("R203E dispatcher hash mismatch")
    for filename, expected in amendment["new_file_sha256"].items():
        if file_hash(Path(filename)) != expected:
            raise ValueError(f"R203E file changed: {filename}")
    for field, filename in (("original_protocol_sha256", "protocol.json"), ("original_m0_sha256", "m0_frozen.json")):
        if amendment[field] != file_hash(campaign / filename):
            raise ValueError(f"R203E identity differs: {filename}")
    if amendment["engineering_witness_sha256"] != previous["engineering_witness_sha256"]:
        raise ValueError("R203E/C engineering witness mismatch")
    allowed = amendment["retry_authorizations"]
    if set(allowed) != {RETRY_GAP}:
        raise ValueError("R203E may authorize only the registered gap retry")
    validate_gap_archive(campaign, allowed[RETRY_GAP])
    return amendment


def validate_gap_archive(campaign, authorization):
    receipt = campaign / "jobs" / f"{RETRY_GAP}_attempt1/receipt.json"
    archive = Path(authorization["archive_receipt_path"]).resolve()
    archive.relative_to(campaign.resolve())
    if (authorization["attempt"] != 2 or read(receipt).get("status") != "failed"
            or file_hash(receipt) != authorization["failed_receipt_sha256"]
            or file_hash(archive) != authorization["archive_receipt_sha256"]):
        raise ValueError("Gap retry/archive evidence differs from amendment")
    # Whole-unit archival must remove the interrupted prediction directory.
    interrupted = campaign / "postreview_predictions/fewnerd/seed_123/H1/r4/test"
    retry_receipt = campaign / "jobs" / f"{RETRY_GAP}_attempt2/receipt.json"
    if not retry_receipt.exists() and interrupted.exists():
        raise ValueError("Interrupted gap unit still exists; never concatenate old/new execution paths")


def configure_jobs(campaign, cfg):
    jobs = build_jobs(campaign, cfg)
    if len(jobs) != 55:
        raise ValueError("Expected exactly 55 registered jobs")
    for job in jobs:
        if job["stage"] == "rank-train":
            job["peak_mib"] = 12544 if dataset(job) == "fewnerd" else 12032
        elif job["stage"] in EVAL_STAGES:
            job["peak_mib"] = 15360 if dataset(job) == "fewnerd" else 12032
    return jobs


def inspect_job(campaign, job, prior, cfg, amendment):
    if job["stage"]:
        for attempt in (2, 1):
            path = campaign / "jobs" / f"{job['name']}_attempt{attempt}/receipt.json"
            if not path.exists():
                continue
            receipt = read(path)
            if any(live(receipt.get(key)) for key in ("wrapper_pid", "child_pid")):
                capped = any(Path(arg).name == "run_review_capped_worker.py" for arg in receipt.get("argv", []))
                return {"status": "running", "adopted": True, "attempt": attempt, "receipt": str(path),
                        "gpu": receipt.get("gpu"), "wrapper_pid": receipt.get("wrapper_pid"),
                        "child_pid": receipt.get("child_pid"), "admission_peak_mib": receipt.get("peak_mib"),
                        "allocator_cap_mib": 12032 if capped else None,
                        "launcher": "inherited_capped" if capped else "inherited_original"}
            if receipt.get("status") == "completed" and marker_complete(campaign, job, cfg):
                return {"status": "completed", "attempt": attempt, "receipt": str(path)}
            if attempt == 1 and job["name"] in EXTERNAL_TRAIN:
                return {"status": "waiting_external", "receipt": str(path), "owner": "R203D"}
            if attempt == 1 and job["name"] == RETRY_GAP and receipt.get("status") == "failed":
                validate_gap_archive(campaign, amendment["retry_authorizations"][RETRY_GAP])
                return {"status": "pending", "attempt": 2, "authorization": "R203E whole-unit archival"}
            return {"status": "failed", "receipt": str(path), "reason": "No automatic retry authorized"}
    elif prior.get("status") == "running" and live(prior.get("pid")):
        return dict(prior, adopted=True)
    if marker_complete(campaign, job, cfg):
        return {"status": "completed", "prior_marker": job["marker"]}
    if job["name"] in EXTERNAL_TRAIN:
        return {"status": "waiting_external", "owner": "R203D"}
    if job["stage"] == "dare-build":
        return {"status": "failed", "reason": "DARE construction must already exist"}
    if prior.get("status") in {"running", "failed"}:
        return {"status": "failed", "reason": "Prior process exited without complete marker"}
    return {"status": "pending", "attempt": 1}


def select_gpu(campaign, job, cfg, reserve_gpu3):
    few = dataset(job) == "fewnerd"
    if job["stage"] in EVAL_STAGES:
        order = [3] if few else [1, 2, 3, 0]
    elif job["stage"] == "rank-train":
        order = [2, 0, 3] if few else [2, 0, 1, 3]
    else:
        raise ValueError("No new GPU placement for this stage")
    for gpu in order:
        if gpu not in cfg["allowed_gpus"] or (reserve_gpu3 and job["stage"] == "rank-train" and gpu == 3):
            continue
        _, free = available_memory(campaign, gpu)
        if free >= job["peak_mib"] + cfg["worker_margin_mib"]:
            return gpu
    return None


def worker_command(job):
    if job["stage"] == "dare-build":
        raise ValueError("DARE reconstruction is excluded")
    if job["stage"] in EVAL_STAGES and dataset(job) == "crossner":
        return capped_command(job)
    return job["argv"]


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
    jobs = configure_jobs(campaign, cfg)
    directory = campaign / "dispatch/stable"
    directory.mkdir(parents=True, exist_ok=True)
    prior = {}
    for part in ("", "resume/", "dare_recovery/", "capped/", "stable/"):
        path = campaign / f"dispatch/{part}state.json"
        if path.exists():
            prior.update(read(path)["jobs"])
    with ExitStack() as stack:
        for relative in ("dispatch/dispatcher.lock", "dispatch/resume/lock", "dispatch/dare_recovery/lock",
                         "dispatch/capped/lock", "dispatch/stable/lock"):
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
            for job in jobs:
                name = job["name"]
                if states[name]["status"] in {"running", "waiting_external"} and name not in processes:
                    states[name] = inspect_job(campaign, job, states[name], cfg, amendment)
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
                                "allocator_cap_mib": 12032 if job["stage"] in EVAL_STAGES and dataset(job) == "crossner" else None,
                                "started_at_utc": now()}
                if job["stage"]:
                    deadline = time.monotonic() + 10
                    while not receipt_path.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(.1)
            atomic_json(directory / "state.json", {"updated_at_utc": now(), "pid": os.getpid(),
                        "reserve_gpu3_for_eval": waiting_eval, "jobs": states})
            if not processes and not any(v["status"] in {"pending", "running", "waiting_external"} for v in states.values()):
                break
            time.sleep(5)
        failures = [name for name, row in states.items() if row["status"] != "completed"]
        atomic_json(directory / "completion.json", {"status": "failed" if failures else "complete",
                    "failed_jobs": failures, "finished_at_utc": now()})
        return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
