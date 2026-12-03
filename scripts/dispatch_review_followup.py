"""Memory-admitted parallel queue for the isolated December 3 follow-up."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scfc_lora.review_followup.common import configuration, now, read  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json, file_hash  # noqa: E402
from scripts.run_supplement_job import available_memory  # noqa: E402


def jobs(campaign, cfg):
    result = []
    for seed in cfg["crossner_seeds"]:
        for stage in ("dense-build", "dense-dev"):
            name = f"{stage.replace('-', '_')}_s{seed}"
            result.append({"name": name, "stage": stage, "seed": seed,
                           "depends": [] if stage == "dense-build" else [f"dense_build_s{seed}"],
                           "marker": str(campaign / "dense_diagnostics" / f"seed_{seed}"
                                         / ("build_complete.json" if stage == "dense-build" else "dev_complete.json"))})
        for rank in cfg["alpha_control_ranks"]:
            for stage in ("alpha-train", "alpha-test"):
                name = f"{stage.replace('-', '_')}_s{seed}_r{rank}"
                result.append({"name": name, "stage": stage, "seed": seed, "rank": rank,
                               "depends": [] if stage == "alpha-train" else [f"alpha_train_s{seed}_r{rank}"],
                               "marker": str(campaign / "alpha_control" / f"seed_{seed}"
                                             / f"i{rank}_{'train' if stage == 'alpha-train' else 'test'}_complete.json")})
    # Complete ready evaluations promptly; never leave GPU3 reserved but empty.
    priority = {"dense-dev": 0, "alpha-test": 1, "dense-build": 2, "alpha-train": 3}
    return sorted(result, key=lambda row: (priority[row["stage"]], row["seed"], row.get("rank", 0)))


def live(pid, campaign):
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
        return str(campaign).encode() in command and b"followup" in command
    except (OSError, TypeError):
        return False


def inspect(job, campaign, protocol_hash):
    marker = Path(job["marker"])
    if marker.exists():
        record = read(marker)
        if record.get("status") != "complete" or record["identity"]["protocol_sha256"] != protocol_hash:
            raise ValueError(f"Incompatible completion: {marker}")
        return {"status": "complete"}
    receipts = sorted((campaign / "jobs").glob(f"{job['name']}_attempt*/receipt.json"))
    if not receipts:
        return {"status": "pending"}
    path = receipts[-1]
    receipt = read(path)
    if any(live(receipt.get(key), campaign) for key in ("wrapper_pid", "child_pid")):
        return {"status": "running", "gpu": receipt["gpu"], "receipt": str(path)}
    return {"status": "failed", "receipt": str(path), "exit_code": receipt.get("exit_code"),
            "reason": "Worker exited without completion; inspect before any explicit retry"}


def select_gpu(campaign, cfg, peak):
    available = []
    for gpu in cfg["allowed_gpus"]:
        _, unreserved = available_memory(campaign, gpu)
        if unreserved >= peak + cfg["worker_margin_mib"]:
            available.append((unreserved, gpu))
    return min(available)[1] if available else None


def launch(campaign, cfg, job, gpu):
    stage, seed = job["stage"], job["seed"]
    peak = cfg["resource_caps_mib"][stage]
    name = job["name"] + "_attempt1"
    command = [sys.executable, "-u", "-m", "scfc_lora.review_followup.worker",
               "--campaign", str(campaign), "--stage", stage, "--seed", str(seed),
               "--allocator-cap-mib", str(peak)]
    if "rank" in job:
        command += ["--rank", str(job["rank"])]
    wrapper = [sys.executable, str(ROOT / "scripts/run_supplement_job.py"),
               "--campaign", str(campaign), "--name", name, "--gpu", str(gpu),
               "--peak-mib", str(peak), "--margin-mib", str(cfg["worker_margin_mib"]), "--", *command]
    directory = campaign / "dispatch_logs"
    directory.mkdir(exist_ok=True)
    with (directory / f"{name}.log").open("x") as log:
        process = subprocess.Popen(wrapper, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                                        "OPENBLAS_NUM_THREADS": "4", "HF_HUB_OFFLINE": "1",
                                        "TRANSFORMERS_OFFLINE": "1"}, start_new_session=True)
    # The wrapper owns GPU admission under a per-GPU flock and peak reservations.
    receipt = campaign / "jobs" / name / "receipt.json"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not receipt.exists() and process.poll() is None:
        time.sleep(0.1)
    if not receipt.exists():
        raise RuntimeError(f"Launch did not create an admission receipt: {name}")
    print(f"LAUNCHED {name} GPU{gpu} peak={peak} MiB pid={process.pid}", flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    cfg = configuration(campaign)
    plan = jobs(campaign, cfg)
    if args.dry_run:
        import json
        print(json.dumps(plan, indent=2))
        return
    with (campaign / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digest = file_hash(campaign / "protocol.json")
        while True:
            states = {job["name"]: inspect(job, campaign, digest) for job in plan}
            for job in plan:
                if states[job["name"]]["status"] != "pending":
                    continue
                if any(states[dep]["status"] != "complete" for dep in job["depends"]):
                    continue
                # One build at a time; it fits the smaller free-memory remainder.
                if job["stage"] == "dense-build" and any(
                    states[j["name"]]["status"] == "running" for j in plan if j["stage"] == "dense-build"):
                    continue
                gpu = select_gpu(campaign, cfg, cfg["resource_caps_mib"][job["stage"]])
                if gpu is not None:
                    launch(campaign, cfg, job, gpu)
                    states[job["name"]] = {"status": "running", "gpu": gpu}
            counts = {key: sum(v["status"] == key for v in states.values())
                      for key in ("pending", "running", "complete", "failed")}
            atomic_json(campaign / "execution_state.json", {"updated_at": now(), "pid": os.getpid(),
                        "protocol_sha256": digest, "counts": counts, "jobs": states})
            if counts["complete"] == len(plan):
                print("ALL_FOLLOWUP_JOBS_COMPLETE", flush=True)
                return
            if counts["failed"] and not counts["running"] and not any(
                states[j["name"]]["status"] == "pending"
                and all(states[d]["status"] == "complete" for d in j["depends"]) for j in plan):
                raise RuntimeError("Remaining tasks require failed-job inspection")
            time.sleep(10)


if __name__ == "__main__":
    main()
