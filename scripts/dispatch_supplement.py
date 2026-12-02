"""Persist and dispatch the frozen supplemental DAG; never retry failed jobs.

Run with --scope all (default) or crossner. --once reconciles and dispatches one
wave. GPU workers always use run_supplement_job.py; --cpu-job is its CPU-only
receipt equivalent for campaign decisions and reporting, not a public shortcut.
Pending GPU admission includes a startup-context prefilter; it is neither an
atomic memory reservation nor a process peak limit and does not change workers.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
WRAPPER = ROOT / "scripts/run_supplement_job.py"
PEAKS = {0: 16604, 1: 16604, 2: 16604, 3: 19524}
TERMINAL = {"succeeded", "skipped"}


class NeedsAttention(RuntimeError):
    """An ambiguous or failed attempt must be inspected, never auto-retried."""


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def build_plan(campaign: Path, python: str, scope="all") -> dict:
    campaign = Path(campaign).resolve()
    if scope not in {"all", "crossner"}:
        raise ValueError("scope must be all or crossner")
    config = read(campaign / "protocol.json")
    jobs = []
    version = config["plan_version"]
    context = {"protocol_sha256": digest(campaign / "protocol.json"),
               "m0_freeze_sha256": digest(campaign / "m0_frozen.json")}
    prefix = [str(Path(python).resolve()), "-u", "-m"]

    def add(identifier, module, args, deps, marker, identity, *, gpu=False,
            conditions=(), dataset=None, seed=None, stage=None):
        jobs.append({"id": identifier, "name": identifier + "_attempt1",
                     "argv": prefix + [module, "--campaign", str(campaign)] + args,
                     "deps": list(deps), "gpu": gpu, "marker": marker,
                     "identity": identity, "conditions": list(conditions),
                     "dataset": dataset, "seed": seed, "stage": stage})

    def worker(dataset, seed, kind, stage, deps=(), conditions=()):
        marker = {"seed-dev": "core_dev_complete.json", "i3-dev": "i3_dev_complete.json",
                  "i3-train": "i3_train_complete.json", "seed-test": "test_complete.json"}[stage]
        add(f"{dataset}_{kind}_seed{seed}", "scfc_lora.supplement.run",
            ["--stage", stage, "--dataset", dataset, "--seed", str(seed)], deps,
            f"{dataset}/seed_{seed}/{marker}", {"dataset": dataset, "seed": seed},
            gpu=True, conditions=conditions, dataset=dataset, seed=seed, stage=stage)

    def cpu(identifier, stage, dataset, deps, marker, identity, conditions=()):
        add(identifier, "scfc_lora.supplement.campaign", ["--stage", stage, "--dataset", dataset],
            deps, marker, identity, conditions=conditions, dataset=dataset, stage=stage)

    cross = list(config["crossner_seeds"])
    few = list(config["fewnerd_seeds"])
    if cross != [13, 42, 123] or len(set(few)) != len(few) or not few:
        raise ValueError("Unexpected frozen seed registration")
    for seed in cross:
        core = f"crossner_core_seed{seed}"
        worker("crossner", seed, "core", "seed-dev")
        worker("crossner", seed, "i3", "i3-dev")
        add(f"crossner_merge_seed{seed}", "scfc_lora.supplement.merge_worker",
            ["--seed", str(seed), "--stage", "all"], [core],
            f"crossner/seed_{seed}/merge_dev_complete.json",
            {"seed": seed, "protocol_sha256": context["protocol_sha256"]},
            gpu=True, dataset="crossner", seed=seed, stage="merge-all")
    cpu("i3_branch", "i3-branch", "crossner", ["crossner_core_seed13", "crossner_i3_seed13"],
        "i3_branch.json", {"seed": 13, "plan_version": version, "frozen_before_test": True})
    cross_ready = [job["id"] for job in jobs]
    cpu("crossner_freeze", "freeze", "crossner", cross_ready, "crossner/test_freeze.json",
        {"dataset": "crossner", "plan_version": version})
    for seed in cross:
        worker("crossner", seed, "test", "seed-test", ["crossner_freeze"])
    cpu("crossner_summarize", "summarize", "crossner",
        [f"crossner_test_seed{seed}" for seed in cross], "crossner/summary.json",
        {"dataset": "crossner", "plan_version": version, "status": "complete"})
    report_deps = ["crossner_summarize"]
    if scope == "all":
        gate = [{"path": "m3_go.json", "key": "run_b4", "equals": True}]
        i3_gate = gate + [{"path": "i3_branch.json", "key": "enabled", "equals": True}]
        for seed in few:
            worker("fewnerd", seed, "core", "seed-dev", ["crossner_summarize"], gate)
            worker("fewnerd", seed, "i3", "i3-train", ["crossner_summarize", "i3_branch"], i3_gate)
        cpu("fewnerd_freeze", "freeze", "fewnerd",
            [f"fewnerd_{kind}_seed{seed}" for seed in few for kind in ("core", "i3")],
            "fewnerd/test_freeze.json", {"dataset": "fewnerd", "plan_version": version}, gate)
        for seed in few:
            worker("fewnerd", seed, "test", "seed-test", ["fewnerd_freeze"], gate)
        cpu("fewnerd_summarize", "summarize", "fewnerd",
            [f"fewnerd_test_seed{seed}" for seed in few], "fewnerd/summary.json",
            {"dataset": "fewnerd", "plan_version": version, "status": "complete"}, gate)
        report_deps.append("fewnerd_summarize")
    cpu("report", "report", "crossner", report_deps, "summary.json", {})
    plan = {"schema_version": 1, "campaign": str(campaign), "cwd": str(ROOT), "scope": scope,
            "context": context, "plan_version": version, "jobs": jobs,
            "resource_policy": {"peak_mib": {str(k): v for k, v in PEAKS.items()}, "margin_mib": 1024,
                                "startup_context_headroom_mib": 512,
                                "scope": "Observed source workloads only; longer scenes may need higher peaks."}}
    override_path = campaign / "dispatch/resource_overrides.json"
    if override_path.exists():
        # This changes the proposed plan, never an existing plan/state/receipt.
        # A failed attempt still requires explicit inspection and manual recovery.
        raw = override_path.read_bytes()
        overrides = json.loads(raw)
        if not isinstance(overrides, dict) or set(overrides) - {"margin_mib", "attempt_numbers", "job_peak_mib", "reason"}:
            raise ValueError("Resource overrides only allow margin_mib, attempt_numbers, job_peak_mib and reason")
        reason = overrides.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Resource overrides require a nonempty reason")
        if not {"margin_mib", "attempt_numbers", "job_peak_mib"}.intersection(overrides):
            raise ValueError("Resource overrides must specify a resource or attempt change")
        margin = overrides.get("margin_mib", 1024)
        if type(margin) is not int or not 0 <= margin <= 16384:
            raise ValueError("margin_mib must be an integer between 0 and 16384")
        attempts = overrides.get("attempt_numbers", {})
        if not isinstance(attempts, dict) or set(attempts) - {job["id"] for job in jobs}:
            raise ValueError("attempt_numbers must map existing job IDs to positive integers")
        if any(type(number) is not int or number < 1 for number in attempts.values()):
            raise ValueError("Attempt numbers must be positive integers")
        job_peaks = overrides.get("job_peak_mib", {})
        if not isinstance(job_peaks, dict) or set(job_peaks) - {job["id"] for job in jobs}:
            raise ValueError("job_peak_mib must map existing job IDs to positive integers")
        if any(type(peak) is not int or peak <= 0 for peak in job_peaks.values()):
            raise ValueError("Job peaks must be positive integers")
        plan["resource_policy"]["margin_mib"] = margin
        if "job_peak_mib" in overrides:
            plan["resource_policy"]["job_peak_mib"] = job_peaks
        for job in jobs:
            if job["id"] in attempts:
                job["name"] = f"{job['id']}_attempt{attempts[job['id']]}"
        plan["resource_overrides"] = {"path": str(override_path),
                                      "sha256": hashlib.sha256(raw).hexdigest(), "content": overrides}
    return plan


def process_identity(pid):
    try:
        proc = Path("/proc") / str(int(pid))
        stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] in {"Z", "X"}:
            return None
        argv = [x.decode() for x in (proc / "cmdline").read_bytes().split(b"\0") if x]
        if not argv:
            return None
        return {"argv": argv, "cwd": str((proc / "cwd").resolve(strict=True)),
                "start_ticks": int(stat[19])}
    except (OSError, ValueError):
        return None


def canonical_argv(argv, cwd):
    values = list(argv)
    if not values:
        return values
    if "--" in values:
        boundary = values.index("--")
        return canonical_argv(values[:boundary], cwd) + ["--"] + canonical_argv(values[boundary + 1:], cwd)
    values[0] = str(Path(values[0]).resolve())
    if len(values) > 1 and values[1] == "-u":
        del values[1]
    for index, item in enumerate(values):
        if index and (values[index - 1] == "--campaign" or item.endswith(".py")):
            path = Path(item)
            values[index] = str((Path(cwd) / path).resolve() if not path.is_absolute() else path.resolve())
    if len(values) > 1 and values[1] == str(WRAPPER):
        allowed = {"--campaign", "--name", "--gpu", "--peak-mib", "--margin-mib"}
        options = {}
        rest = values[2:]
        if len(rest) % 2:
            raise NeedsAttention("Malformed worker wrapper command")
        for key, value in zip(rest[::2], rest[1::2]):
            if key not in allowed or key in options:
                raise NeedsAttention("Unexpected/duplicate worker wrapper option")
            options[key] = value
        if not {"--campaign", "--name", "--gpu"}.issubset(options):
            raise NeedsAttention("Worker wrapper omits required identity options")
        options.setdefault("--peak-mib", "15360")
        options.setdefault("--margin-mib", "1024")
        values = values[:2] + [item for key in sorted(options) for item in (key, options[key])]
    return values


def validate_live(pid, argv, cwd, expected_start_ticks=None):
    actual = process_identity(pid)
    if actual is None:
        raise NeedsAttention(f"PID {pid} is absent or a zombie")
    if Path(actual["cwd"]).resolve() != Path(cwd).resolve():
        raise NeedsAttention(f"PID {pid} has an unexpected working directory")
    if canonical_argv(actual["argv"], actual["cwd"]) != canonical_argv(argv, cwd):
        raise NeedsAttention(f"PID {pid} command does not match its job receipt")
    if expected_start_ticks is not None and actual["start_ticks"] != expected_start_ticks:
        raise NeedsAttention(f"PID {pid} was reused")
    return actual


def outstanding_reservations(records, usage, gpu, peaks):
    return sum(max(0, row.get("peak_mib", peaks[gpu]) - usage.get(row.get("child_pid"), 0))
               for row in records if row.get("status") in {"running", "waiting_for_memory", "launching"}
               and row.get("gpu") == gpu)


def choose_gpu(snapshot, records, peaks, margin_mib):
    admitted = []
    for gpu, info in snapshot.items():
        if gpu not in peaks:
            continue
        unreserved = info["free_mib"] - outstanding_reservations(records, info["usage"], gpu, peaks)
        if unreserved >= peaks[gpu] + margin_mib:
            admitted.append((unreserved - peaks[gpu] - margin_mib, gpu))
    return max(admitted)[1] if admitted else None


def gpu_snapshot():
    result = {}
    for gpu in PEAKS:
        command = ["nvidia-smi", f"--id={gpu}"]
        free = subprocess.run(command + ["--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              check=True, capture_output=True, text=True, timeout=15)
        apps = subprocess.run(command + ["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              check=True, capture_output=True, text=True, timeout=15)
        usage = {}
        for line in apps.stdout.splitlines():
            fields = [x.strip() for x in line.split(",")]
            if len(fields) == 2:
                if not all(x.isdigit() for x in fields):
                    raise NeedsAttention("Cannot account for GPU process memory")
                usage[int(fields[0])] = int(fields[1])
        result[gpu] = {"free_mib": int(free.stdout.strip()), "usage": usage}
    return result


def dotted(value, name):
    for part in name.split("."):
        value = value[part]
    return value


class Dispatcher:
    def __init__(self, campaign, plan, poll_seconds=5):
        self.campaign = Path(campaign).resolve()
        self.plan = plan
        self.directory = self.campaign / "dispatch"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.poll_seconds = min(60, max(0.05, poll_seconds))
        self.peaks = {int(k): v for k, v in plan["resource_policy"]["peak_mib"].items()}
        self.job_peaks = plan["resource_policy"].get("job_peak_mib", {})
        self.margin = plan["resource_policy"]["margin_mib"]
        # Legacy plans retain their registered policy; build_plan adds the new
        # prefilter only through the existing explicit plan-rebuild check.
        self.startup_context_headroom_mib = plan["resource_policy"].get("startup_context_headroom_mib", 0)
        self.jobs = {job["id"]: job for job in plan["jobs"]}
        self.processes = {}
        plan_path = self.directory / "plan.json"
        if plan_path.exists() and read(plan_path) != plan:
            raise NeedsAttention("Persisted dispatch plan differs; inspect before changing it")
        if not plan_path.exists():
            write(plan_path, plan)
        state_path = self.directory / "state.json"
        self.state = read(state_path) if state_path.exists() else {
            "status": "running", "created_utc": now(), "plan_sha256": digest(plan_path),
            "jobs": {key: {"status": "pending"} for key in self.jobs}}
        if self.state.get("plan_sha256") != digest(plan_path) or set(self.state["jobs"]) != set(self.jobs):
            raise NeedsAttention("Dispatch state identity differs from the plan")
        self.save()

    def save(self):
        self.state["updated_utc"] = now()
        write(self.directory / "state.json", self.state)

    def event(self, event, **details):
        with (self.directory / "events.jsonl").open("a") as stream:
            stream.write(json.dumps({"utc": now(), "event": event, **details}) + "\n")

    def validate_context(self):
        override_path = self.campaign / "dispatch/resource_overrides.json"
        registered = self.plan.get("resource_overrides")
        if registered is None:
            if override_path.exists():
                raise NeedsAttention("Resource override was added after this dispatch plan")
        elif (registered["path"] != str(override_path) or not override_path.is_file()
              or digest(override_path) != registered["sha256"]):
            raise NeedsAttention("Resource override differs from the reviewed dispatch plan")
        for key, filename in (("protocol_sha256", "protocol.json"), ("m0_freeze_sha256", "m0_frozen.json")):
            if digest(self.campaign / filename) != self.plan["context"][key]:
                raise NeedsAttention(f"Frozen identity changed: {filename}")
        freeze = read(self.campaign / "m0_frozen.json")
        if freeze.get("ready_for_formal_runs") is not True or not freeze.get("frozen_files"):
            raise NeedsAttention("M0 is not fully frozen")
        if freeze["protocol_sha256"] != self.plan["context"]["protocol_sha256"]:
            raise NeedsAttention("M0 protocol identity mismatch")
        for name, expected in freeze["frozen_files"].items():
            path = Path(name)
            path = path if path.is_absolute() else ROOT / path
            if not path.is_file() or digest(path) != expected:
                raise NeedsAttention(f"Frozen dependency changed: {name}")

    def conditions(self, job):
        matches, hashes = True, {}
        for condition in job.get("conditions", []):
            path = self.campaign / condition["path"]
            value = dotted(read(path), condition["key"])
            if type(value) is not bool:
                raise NeedsAttention(f"Non-boolean gate: {condition['path']}")
            matches = matches and value is condition["equals"]
            hashes[condition["path"]] = digest(path)
        return matches, hashes

    def marker(self, job):
        path = self.campaign / job["marker"]
        if not path.is_file():
            raise NeedsAttention(f"Exit zero without completion marker: {job['id']}")
        data = read(path)
        for key, expected in job["identity"].items():
            if dotted(data, key) != expected:
                raise NeedsAttention(f"Completion identity mismatch: {job['id']} / {key}")
        dataset, stage = job.get("dataset"), job.get("stage")
        config = read(self.campaign / "protocol.json")
        if stage == "seed-dev" and data.get("source_gate", {}).get("passed") is not True:
            raise NeedsAttention("Source gate failed in core completion marker")
        if stage == "seed-test" and data.get("freeze_sha256") != digest(self.campaign / dataset / "test_freeze.json"):
            raise NeedsAttention("Test completion references another decision freeze")
        if stage in {"freeze", "summarize"}:
            if list(map(str, data["expected_seeds"])) != list(map(str, config[f"{dataset}_seeds"])):
                raise NeedsAttention("Completion marker omits registered seeds")
        if stage == "freeze":
            if data["protocol"] != config or data["manifest_sha256"] != digest(self.campaign / "m0_data" / f"{dataset}_manifest.json"):
                raise NeedsAttention("Decision freeze has a different protocol/data identity")
        if stage == "summarize" and dataset == "crossner":
            gate = read(self.campaign / "m3_go.json")
            if type(gate.get("run_b4")) is not bool or set(map(str, gate["expected_seeds"])) != set(map(str, config["crossner_seeds"])):
                raise NeedsAttention("Missing or incomplete M3 decision")
        if stage == "report" and data.get("datasets", {}).get("crossner", {}).get("status") != "complete":
            raise NeedsAttention("Campaign report lacks completed CrossNER results")
        return digest(path)

    def wrapper_argv(self, job, receipt):
        python = self.plan["jobs"][0]["argv"][0]
        if job["gpu"]:
            return [python, "-u", str(WRAPPER), "--campaign", str(self.campaign),
                    "--name", job["name"], "--gpu", str(receipt["gpu"]),
                    "--peak-mib", str(receipt["peak_mib"]), "--margin-mib", str(receipt["margin_mib"]),
                    "--"] + job["argv"]
        return [python, "-u", str(SCRIPT), "--campaign", str(self.campaign), "--cpu-job", job["id"]]

    def _receipt_identity(self, job, receipt, row):
        if canonical_argv(receipt["argv"], receipt["cwd"]) != canonical_argv(job["argv"], self.plan["cwd"]):
            raise NeedsAttention(f"Unexpected receipt argv for {job['id']}")
        if Path(receipt["cwd"]).resolve() != Path(self.plan["cwd"]).resolve():
            raise NeedsAttention(f"Unexpected receipt cwd for {job['id']}")
        if job["gpu"]:
            gpu = receipt.get("gpu")
            if gpu not in self.peaks or row.get("gpu", gpu) != gpu:
                raise NeedsAttention(f"GPU binding changed for {job['id']}")
            cached = self.cached_gpu(job)
            if cached is not None and cached != gpu:
                raise NeedsAttention(f"Receipt GPU differs from cached evaluation: {job['id']}")
            row["gpu"] = gpu

    def reconcile(self):
        if self.state["status"] == "needs_attention":
            raise NeedsAttention(self.state.get("error", "Prior dispatch failure needs inspection"))
        for identifier, job in self.jobs.items():
            row = self.state["jobs"][identifier]
            if row["status"] == "skipped":
                match, hashes = self.conditions(job)
                if match or hashes != row["condition_hashes"]:
                    raise NeedsAttention(f"Skipped gate changed: {identifier}")
                continue
            receipt_path = self.campaign / "jobs" / job["name"] / "receipt.json"
            process = self.processes.get(identifier)
            if process is not None:
                process.poll()  # Reap our own wrapper without trusting its exit as child success.
            if not receipt_path.exists():
                if row["status"] == "pending":
                    if (self.campaign / job["marker"]).exists():
                        raise NeedsAttention(f"Unreceipted completion marker: {identifier}")
                    continue
                if row["status"] == "launching":
                    validate_live(row["wrapper_pid"], row["wrapper_argv"], self.plan["cwd"], row.get("wrapper_start_ticks"))
                    continue
                raise NeedsAttention(f"Attempt has no receipt: {identifier}")
            receipt = read(receipt_path)
            self._receipt_identity(job, receipt, row)
            if row.get("condition_hashes") is None and job.get("conditions"):
                match, hashes = self.conditions(job)
                if not match:
                    raise NeedsAttention(f"Existing attempt violates predeclared gate: {identifier}")
                row["condition_hashes"] = hashes
            if row.get("condition_hashes") is not None:
                match, hashes = self.conditions(job)
                if not match or hashes != row["condition_hashes"]:
                    raise NeedsAttention(f"Running/completed job gate changed: {identifier}")
            if receipt.get("status") not in {"completed", "failed"} and receipt.get("child_pid") and process_identity(receipt["child_pid"]) is None:
                # The wrapper may be between wait() and its atomic terminal write.
                for _ in range(10):
                    time.sleep(0.1)
                    receipt = read(receipt_path)
                    if receipt.get("status") in {"completed", "failed"}:
                        break
            if receipt.get("status") == "completed" and receipt.get("exit_code") == 0:
                marker_hash = self.marker(job)
                if row.get("marker_sha256", marker_hash) != marker_hash:
                    raise NeedsAttention(f"Completed output changed: {identifier}")
                if row.get("receipt_sha256", digest(receipt_path)) != digest(receipt_path):
                    raise NeedsAttention(f"Terminal receipt changed: {identifier}")
                if row["status"] != "succeeded":
                    self.event("job_succeeded", job=identifier)
                row.update(status="succeeded", marker_sha256=marker_hash, receipt_sha256=digest(receipt_path))
                continue
            if receipt.get("status") in {"completed", "failed"} or receipt.get("exit_code") is not None:
                raise NeedsAttention(f"Failed attempt {identifier}: {receipt.get('exit_code')} {receipt.get('error', '')}")
            if row["status"] == "succeeded":
                raise NeedsAttention(f"Terminal receipt reverted for {identifier}")
            try:
                wrapper = validate_live(receipt["wrapper_pid"], self.wrapper_argv(job, receipt),
                                        receipt["cwd"], row.get("wrapper_start_ticks"))
                if receipt["status"] == "running":
                    child = validate_live(receipt["child_pid"], job["argv"], receipt["cwd"], row.get("child_start_ticks"))
                    row.update(child_pid=receipt["child_pid"], child_start_ticks=child["start_ticks"])
                elif receipt["status"] != "waiting_for_memory":
                    raise NeedsAttention(f"Unknown receipt status for {identifier}")
            except NeedsAttention:
                # A short worker can exit between the earlier probe and argv check.
                # Re-read only an actually disappeared process, never forgive a live
                # argv/cwd/start-time mismatch or create another attempt.
                disappeared = process_identity(receipt["wrapper_pid"]) is None or (
                    receipt.get("child_pid") is not None and process_identity(receipt["child_pid"]) is None)
                if disappeared:
                    for _ in range(10):
                        time.sleep(0.1)
                        if read(receipt_path).get("status") in {"completed", "failed"}:
                            return self.reconcile()  # Full receipt/marker identity checks.
                raise
            if row["status"] == "pending":
                self.event("job_adopted", job=identifier, child_pid=receipt.get("child_pid"))
            row.update(status="running", wrapper_pid=receipt["wrapper_pid"], wrapper_start_ticks=wrapper["start_ticks"])
        self.save()

    def active_records(self):
        records = []
        known_paths = set()
        for identifier, job in self.jobs.items():
            if not job["gpu"]:
                continue
            path = self.campaign / "jobs" / job["name"] / "receipt.json"
            known_paths.add(path)
            row = self.state["jobs"][identifier]
            if row["status"] not in {"launching", "running"}:
                continue
            receipt = read(path) if path.exists() else {"status": "launching", **row}
            # Existing workers retain their admitted receipt budget; overrides are
            # only for new wrappers and reservations before their receipt exists.
            receipt.setdefault("peak_mib", self.peak_for(job, row["gpu"]))
            records.append(receipt)
        # Respect independently admitted workers in this campaign as well.
        for path in (self.campaign / "jobs").glob("*/receipt.json"):
            if path in known_paths:
                continue
            record = read(path)
            if record.get("status") == "running" and record.get("gpu") in self.peaks:
                validate_live(record["child_pid"], record["argv"], record["cwd"])
                records.append(record)
        return records

    def cached_gpu(self, job):
        if not job["gpu"]:
            return None
        seed_dir = self.campaign / job["dataset"] / f"seed_{job['seed']}"
        split = "test" if job["stage"] == "seed-test" else "val"
        devices = set()
        for path in seed_dir.glob(f"*/*/{split}/eval_config.json"):
            candidate = path.parents[1].name
            if job["stage"] == "i3-dev" and candidate != "i3":
                continue
            if job["stage"] == "seed-dev" and candidate not in {"i8", "r0", "r1", "r2", "r4"}:
                continue
            if job["stage"] == "merge-all" and not candidate.startswith(("ta_", "ssr_", "ties_")):
                continue
            if job["stage"] == "i3-train":
                continue
            devices.add(int(read(path)["precision"]["cuda_visible_devices"]))
        if len(devices) > 1:
            raise NeedsAttention(f"Cached GPU identity is inconsistent: {job['id']}")
        return next(iter(devices), None)

    def peak_for(self, job, gpu):
        return self.job_peaks.get(job["id"], self.peaks[gpu])

    def launch(self, job, gpu, hashes):
        row = self.state["jobs"][job["id"]]
        receipt_path = self.campaign / "jobs" / job["name"] / "receipt.json"
        if receipt_path.exists():
            raise NeedsAttention("Refusing to overwrite an existing attempt")
        receipt = {"gpu": gpu, "peak_mib": self.peak_for(job, gpu) if gpu is not None else 0,
                   "margin_mib": self.margin}
        command = self.wrapper_argv(job, receipt)
        # Persist intent first: a crash in the spawn window is ambiguous, not retriable.
        row.update(status="launching", gpu=gpu, condition_hashes=hashes, wrapper_argv=command)
        self.save()
        directory = receipt_path.parent
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "dispatcher_wrapper.log").open("ab") as log:
            child = subprocess.Popen(command, cwd=self.plan["cwd"], stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        self.processes[job["id"]] = child
        row["wrapper_pid"] = child.pid
        identity = process_identity(child.pid)
        if identity is not None:
            row["wrapper_start_ticks"] = identity["start_ticks"]
        self.save()
        self.event("job_launched", job=job["id"], gpu=gpu, wrapper_pid=child.pid)

    def tick(self):
        self.reconcile()
        launched = 0
        snapshot = None
        for identifier, job in self.jobs.items():
            row = self.state["jobs"][identifier]
            if row["status"] != "pending" or any(self.state["jobs"][dep]["status"] not in TERMINAL for dep in job["deps"]):
                continue
            allowed, hashes = self.conditions(job)
            if not allowed:
                row.update(status="skipped", reason="predeclared_gate_false", condition_hashes=hashes)
                self.event("job_skipped", job=identifier, gates=hashes)
                continue
            gpu = None
            if job["gpu"]:
                if snapshot is None:
                    snapshot = gpu_snapshot()
                pinned = row.get("gpu")
                cached = self.cached_gpu(job)
                if pinned is not None and cached is not None and pinned != cached:
                    raise NeedsAttention(f"Cached GPU differs from planned binding: {identifier}")
                pinned = cached if pinned is None else pinned
                choices = snapshot if pinned is None else {pinned: snapshot[pinned]}
                job_peaks = {device: self.peak_for(job, device) for device in self.peaks}
                # Cover observed non-allocator startup context before loading.
                # Worker argv, runtime margin and existing receipts stay intact.
                gpu = choose_gpu(choices, self.active_records(), job_peaks,
                                 self.margin + self.startup_context_headroom_mib)
                if gpu is None:
                    continue
            self.validate_context()
            self.launch(job, gpu, hashes)
            launched += 1
        self.state["status"] = "completed" if all(row["status"] in TERMINAL for row in self.state["jobs"].values()) else "running"
        self.save()
        return launched

    def run(self, once=False):
        try:
            self.validate_context()
            while True:
                self.tick()
                if once or self.state["status"] == "completed":
                    return 0
                time.sleep(self.poll_seconds)
        except Exception as exc:
            self.state.update(status="needs_attention", error=f"{type(exc).__name__}: {exc}")
            self.save()
            self.event("needs_attention", error=self.state["error"])
            print(self.state["error"], file=sys.stderr, flush=True)
            return 2


def cpu_job(campaign, identifier):
    plan = read(campaign / "dispatch/plan.json")
    job = next(item for item in plan["jobs"] if item["id"] == identifier)
    if job["gpu"]:
        raise ValueError("CPU receipt runner cannot run a GPU job")
    directory = campaign / "jobs" / job["name"]
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / "receipt.json"
        if path.exists():
            raise FileExistsError("Existing attempt requires inspection")
        record = {"status": "waiting_for_memory", "created_utc": now(), "wrapper_pid": os.getpid(),
                  "argv": job["argv"], "cwd": plan["cwd"], "gpu": None}
        write(path, record)
        try:
            with (directory / "worker.log").open("x") as log:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
                child = subprocess.Popen(job["argv"], cwd=plan["cwd"], env=env, stdout=log, stderr=subprocess.STDOUT)
                record.update(status="running", child_pid=child.pid, started_utc=now())
                write(path, record)
                code = child.wait()
            record.update(status="completed" if code == 0 else "failed", exit_code=code)
        except Exception as exc:
            record.update(status="failed", exit_code=1, error=repr(exc))
        record["finished_utc"] = now()
        write(path, record)
        return record["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--scope", choices=("all", "crossner"), default="all")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--poll-seconds", type=float, default=5)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--cpu-job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.cpu_job:
        return cpu_job(campaign, args.cpu_job)
    directory = campaign / "dispatch"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "dispatcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "Another dispatcher holds this campaign lock\n")
        plan = build_plan(campaign, args.python, args.scope)
        dispatcher = Dispatcher(campaign, plan, args.poll_seconds)
        return dispatcher.run(args.once)


if __name__ == "__main__":
    sys.exit(main())
