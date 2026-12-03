"""R301 resource-only recovery: 16 GiB alpha training, unchanged numerics."""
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
from scripts.dispatch_review_followup import inspect, jobs, select_gpu  # noqa: E402

PILOT = "alpha_train_s42_r2"
PEAK = 16384


def launch(campaign, cfg, job, gpu, attempt):
    stage = job["stage"]
    peak = PEAK if stage == "alpha-train" else cfg["resource_caps_mib"][stage]
    name = f"{job['name']}_attempt{attempt}"
    argv = [sys.executable, "-u", "-m", "scfc_lora.review_followup.worker", "--campaign", str(campaign),
            "--stage", stage, "--seed", str(job["seed"]), "--allocator-cap-mib", str(peak)]
    if "rank" in job:
        argv += ["--rank", str(job["rank"])]
    wrapper = [sys.executable, str(ROOT / "scripts/run_supplement_job.py"),
               "--campaign", str(campaign), "--name", name, "--gpu", str(gpu),
               "--peak-mib", str(peak), "--margin-mib", "1024", "--", *argv]
    with (campaign / "dispatch_logs" / f"{name}.log").open("x") as log:
        process = subprocess.Popen(wrapper, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                                        "OPENBLAS_NUM_THREADS": "4", "HF_HUB_OFFLINE": "1",
                                        "TRANSFORMERS_OFFLINE": "1"}, start_new_session=True)
    receipt = campaign / "jobs" / name / "receipt.json"
    until = time.monotonic() + 10
    while not receipt.exists() and process.poll() is None and time.monotonic() < until:
        time.sleep(.1)
    if not receipt.exists():
        raise RuntimeError(f"Missing recovery launch receipt: {name}")
    print(f"R301_LAUNCHED {name} GPU{gpu} peak={peak} MiB pid={process.pid}", flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    cfg = configuration(campaign)
    amendment = read(campaign / "resource_amendments/R301.json")
    if (amendment["script_sha256"] != file_hash(Path(__file__))
            or amendment["protocol_sha256"] != file_hash(campaign / "protocol.json")
            or amendment["m0_sha256"] != file_hash(campaign / "m0_frozen.json")
            or amendment["alpha_train_cap_mib"] != PEAK):
        raise ValueError("Resource amendment identity differs")
    for row in amendment["archived_models"]:
        for filename, digest in row["file_sha256"].items():
            if file_hash(Path(row["archive"]) / filename) != digest:
                raise ValueError("Archived failure changed")
    plan = jobs(campaign, cfg)
    plan.sort(key=lambda row: (row["name"] != PILOT, row["stage"] != "dense-dev",
                              row["stage"] != "alpha-test", row["seed"], row.get("rank", 0)))
    with (campaign / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            states = {job["name"]: inspect(job, campaign, amendment["protocol_sha256"]) for job in plan}
            for job in plan:
                name = job["name"]
                first_retry = (name in amendment["retry_jobs"]
                               and not (campaign / "jobs" / f"{name}_attempt2" / "receipt.json").exists())
                if states[name]["status"] == "failed" and first_retry:
                    states[name] = {"status": "pending", "retry": True}
            for job in plan:
                name = job["name"]
                if states[name]["status"] != "pending":
                    continue
                if any(states[dep]["status"] != "complete" for dep in job["depends"]):
                    continue
                # Prove the higher cap on one complete five-domain group before scaling out.
                if job["stage"] == "alpha-train" and name != PILOT and states[PILOT]["status"] != "complete":
                    continue
                peak = PEAK if job["stage"] == "alpha-train" else cfg["resource_caps_mib"][job["stage"]]
                gpu = select_gpu(campaign, cfg, peak)
                if gpu is not None:
                    launch(campaign, cfg, job, gpu, 2 if states[name].get("retry") else 1)
                    states[name] = {"status": "running", "gpu": gpu}
            counts = {key: sum(v["status"] == key for v in states.values())
                      for key in ("pending", "running", "complete", "failed")}
            atomic_json(campaign / "execution_state.json", {"updated_at": now(), "pid": os.getpid(),
                        "resource_amendment": "R301", "counts": counts, "jobs": states})
            if counts["complete"] == len(plan):
                print("ALL_FOLLOWUP_JOBS_COMPLETE", flush=True)
                return
            if counts["failed"] and not counts["running"]:
                raise RuntimeError("Recovery still has failed jobs; inspect before further changes")
            time.sleep(10)


if __name__ == "__main__":
    main()
