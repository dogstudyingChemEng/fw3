"""Supplemental DAG, process identity, and fail-closed dispatch checks on CPU."""

import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/dispatch_supplement.py"
spec = importlib.util.spec_from_file_location("supplement_dispatch", SCRIPT)
dispatch = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dispatch
spec.loader.exec_module(dispatch)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "campaign"
    protocol = {"crossner_seeds": [13, 42, 123],
                "fewnerd_seeds": [13, 42, 123, 2026, 3407],
                "allowed_gpus": [0, 1, 2, 3], "worker_peak_mib": 15360,
                "worker_margin_mib": 1024, "b1_mode": "full", "plan_version": "cpu-fixture"}
    write_json(root / "protocol.json", protocol)
    data = root / "frozen_input.json"
    write_json(data, {"fixture": "no GPU workloads"})
    write_json(root / "m0_frozen.json", {
        "ready_for_formal_runs": True, "protocol_sha256": digest(root / "protocol.json"),
        "frozen_files": {str(data): digest(data)},
    })
    return root


def option(job, name, default=None):
    argv = job["argv"]
    return argv[argv.index(name) + 1] if name in argv else default


def module(job):
    return option(job, "-m")


def matching(jobs, name, stage, dataset=None, seed=None):
    return [job for job in jobs
            if module(job) == name and option(job, "--stage") == stage
            and (dataset is None or option(job, "--dataset", "crossner") == dataset)
            and (seed is None or option(job, "--seed") == str(seed))]


def ancestors(job_id, jobs, visiting=None):
    visiting = set() if visiting is None else visiting
    assert job_id not in visiting, "The dispatch plan must be acyclic"
    visiting = visiting | {job_id}
    result = set(jobs[job_id]["deps"])
    for dependency in jobs[job_id]["deps"]:
        assert dependency in jobs, f"Unknown dependency: {dependency}"
        result.update(ancestors(dependency, jobs, visiting))
    return result


def test_full_plan_covers_all_seeds_and_freezes_before_tests(campaign):
    plan = dispatch.build_plan(campaign, sys.executable)
    jobs = plan["jobs"]
    by_id = {job["id"]: job for job in jobs}
    assert len(by_id) == len(jobs)
    for job in jobs:
        assert job["name"] and job["argv"] and job["marker"]
        assert isinstance(job["identity"], dict)
        assert isinstance(job["gpu"], bool)
        ancestors(job["id"], by_id)
    assert plan["context"]["protocol_sha256"] == digest(campaign / "protocol.json")
    assert plan["context"]["m0_freeze_sha256"] == digest(campaign / "m0_frozen.json")
    assert plan["resource_policy"]["startup_context_headroom_mib"] == 512
    run_module = "scfc_lora.supplement.run"
    campaign_module = "scfc_lora.supplement.campaign"
    for dataset, seeds in (("crossner", [13, 42, 123]), ("fewnerd", [13, 42, 123, 2026, 3407])):
        freeze, = matching(jobs, campaign_module, "freeze", dataset)
        summarize, = matching(jobs, campaign_module, "summarize", dataset)
        assert not freeze["gpu"] and not summarize["gpu"]
        for seed in seeds:
            development, = matching(jobs, run_module, "seed-dev", dataset, seed)
            i3_stage = "i3-dev" if dataset == "crossner" else "i3-train"
            i3, = matching(jobs, run_module, i3_stage, dataset, seed)
            test, = matching(jobs, run_module, "seed-test", dataset, seed)
            assert all(job["gpu"] for job in (development, i3, test))
            assert development["id"] in ancestors(freeze["id"], by_id)
            assert i3["id"] in ancestors(freeze["id"], by_id)
            assert i3["id"] in ancestors(test["id"], by_id)
            assert freeze["id"] in ancestors(test["id"], by_id)
            assert test["id"] in ancestors(summarize["id"], by_id)
            if dataset == "crossner":
                merges = [job for job in jobs if module(job) == "scfc_lora.supplement.merge_worker"
                          and option(job, "--seed") == str(seed)]
                assert merges, "Every CrossNER seed requires the merge baselines"
                for merge in merges:
                    assert development["id"] in ancestors(merge["id"], by_id)
                    assert merge["id"] in ancestors(freeze["id"], by_id)
    assert not matching(jobs, run_module, "i3-dev", "fewnerd")
    report, = matching(jobs, campaign_module, "report")
    assert not report["gpu"]
    for summary in matching(jobs, campaign_module, "summarize"):
        assert summary["id"] in ancestors(report["id"], by_id)


def test_b4_jobs_are_conditional_and_follow_complete_crossner_summary(campaign):
    plan = dispatch.build_plan(campaign, sys.executable)
    by_id = {job["id"]: job for job in plan["jobs"]}
    summary, = matching(plan["jobs"], "scfc_lora.supplement.campaign", "summarize", "crossner")
    b4 = [job for job in plan["jobs"] if option(job, "--dataset") == "fewnerd"]
    assert b4
    for job in b4:
        assert {"path": "m3_go.json", "key": "run_b4", "equals": True} in job["conditions"]
        if option(job, "--stage") == "i3-train":
            assert {"path": "i3_branch.json", "key": "enabled", "equals": True} in job["conditions"]
        assert summary["id"] in ancestors(job["id"], by_id)


def test_crossner_only_plan_excludes_b4_but_keeps_final_report(campaign):
    plan = dispatch.build_plan(campaign, sys.executable, scope="crossner")
    assert not any(option(job, "--dataset") == "fewnerd" for job in plan["jobs"])
    assert len(matching(plan["jobs"], "scfc_lora.supplement.run", "seed-test", "crossner")) == 3
    assert len(matching(plan["jobs"], "scfc_lora.supplement.campaign", "report")) == 1


def test_reservations_count_only_unmaterialized_peak_for_target_gpu():
    peaks = {0: 16604, 1: 16604, 2: 16604, 3: 19524}
    records = [
        {"status": "running", "gpu": 3, "peak_mib": 15000, "child_pid": 101},
        {"status": "launching", "gpu": 3, "peak_mib": 21000},
        {"status": "waiting_for_memory", "gpu": 3, "peak_mib": 16000, "child_pid": 102},
        {"status": "running", "gpu": 1, "peak_mib": 20000, "child_pid": 103},
        {"status": "completed", "gpu": 3, "peak_mib": 30000, "child_pid": 104},
    ]
    usage = {101: 11000, 102: 21000, 103: 5000, 104: 0, 999: 5000}
    assert dispatch.outstanding_reservations(records, usage, 3, peaks) == 4000 + 21000
    assert dispatch.outstanding_reservations(records, usage, 1, peaks) == 15000


def test_manual_low_peak_jobs_keep_their_explicit_reservation():
    records = [{"status": "running", "gpu": 3, "peak_mib": 4096, "child_pid": 101}]
    assert dispatch.outstanding_reservations(records, {101: 1024}, 3, {3: 19524}) == 3072
    records.append({"status": "launching", "gpu": 3})
    assert dispatch.outstanding_reservations(records, {101: 1024}, 3, {3: 19524}) == 3072 + 19524


def test_gpu_choice_allows_busy_gpu3_and_accounts_for_pending_same_gpu_jobs():
    peaks = {0: 16604, 1: 16604, 2: 16604, 3: 19524}
    snapshot = {0: {"free_mib": 15000, "usage": {}},
                1: {"free_mib": 30000, "usage": {101: 0}},
                2: {"free_mib": 1000, "usage": {}},
                3: {"free_mib": 24000, "usage": {999: 16000}}}
    records = [{"status": "running", "gpu": 1, "peak_mib": 20000, "child_pid": 101}]
    assert dispatch.choose_gpu(snapshot, records, peaks, margin_mib=1024) == 3


def test_gpu_choice_permits_colocation_only_after_reserved_headroom_is_covered():
    peaks = {0: 16604}
    records = [{"status": "running", "gpu": 0, "peak_mib": 16604, "child_pid": 101}]
    snapshot = {0: {"free_mib": 25000, "usage": {101: 2000}}}
    assert dispatch.choose_gpu(snapshot, records, peaks, margin_mib=1024) is None
    snapshot[0]["usage"][101] = 16000
    assert dispatch.choose_gpu(snapshot, records, peaks, margin_mib=1024) == 0
    snapshot[0]["usage"][101] = 18000
    assert dispatch.outstanding_reservations(records, snapshot[0]["usage"], 0, peaks) == 0


@pytest.fixture
def live_cpu_process(tmp_path):
    argv = [sys.executable, "-u", "-c",
            "import sys; print('ready', flush=True); sys.stdin.read()"]
    child = subprocess.Popen(argv, cwd=tmp_path, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        yield child, argv, tmp_path
    finally:
        child.stdin.close()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)
        child.stdout.close()
        child.stderr.close()


def test_process_identity_matches_actual_command_cwd_and_start_ticks(live_cpu_process):
    child, argv, cwd = live_cpu_process
    identity = dispatch.process_identity(child.pid)
    assert identity["argv"] == argv
    assert Path(identity["cwd"]) == cwd
    assert int(identity["start_ticks"]) > 0
    actual = dispatch.validate_live(child.pid, argv, cwd, identity["start_ticks"])
    assert actual["start_ticks"] == identity["start_ticks"]


@pytest.mark.parametrize("changed", ["argv", "cwd", "start_ticks"])
def test_live_validation_rejects_process_identity_mismatches(live_cpu_process, changed):
    child, argv, cwd = live_cpu_process
    expected_ticks = dispatch.process_identity(child.pid)["start_ticks"]
    if changed == "argv":
        argv = [*argv, "different-command"]
    elif changed == "cwd":
        cwd = cwd / "different-directory"
        cwd.mkdir()
    else:
        expected_ticks = int(expected_ticks) + 1
    with pytest.raises(dispatch.NeedsAttention):
        dispatch.validate_live(child.pid, argv, cwd, expected_ticks)
    assert child.poll() is None, "Identity validation must not terminate an unrelated process"


def test_zombie_and_reaped_processes_are_not_live(tmp_path):
    child = subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"], cwd=tmp_path)
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            stat = Path(f"/proc/{child.pid}/stat").read_text()
            if stat.rsplit(") ", 1)[1].split()[0] == "Z":
                break
            time.sleep(0.01)
        else:
            pytest.fail("The tiny CPU child did not exit before the deadline")
        assert dispatch.process_identity(child.pid) is None
    finally:
        child.wait(timeout=5)
    assert dispatch.process_identity(child.pid) is None
    with pytest.raises(dispatch.NeedsAttention):
        dispatch.validate_live(child.pid, child.args, tmp_path)


def fixture_plan(campaign, *, argv=None, gpu=False):
    plan = dispatch.build_plan(campaign, sys.executable)
    job = dict(plan["jobs"][0], id="cpu_fixture", name="cpu_fixture_attempt1",
               argv=argv or [sys.executable, "-c", "raise SystemExit(0)"], deps=[],
               gpu=gpu, marker="fixture_complete.json", identity={"fixture": "ok"},
               conditions=[], stage=None)
    plan["jobs"] = [job]
    plan["cwd"] = str(campaign)
    return plan, job


def receipt_path(campaign, job):
    return campaign / "jobs" / job["name"] / "receipt.json"


def terminal_receipt(plan, job, *, code=0):
    return {"status": "completed" if code == 0 else "failed", "exit_code": code,
            "argv": job["argv"], "cwd": plan["cwd"], "gpu": None}


@pytest.mark.parametrize("code", [0, 7])
def test_cpu_handler_records_actual_exit_and_dispatch_never_retries(campaign, monkeypatch, code):
    command = (
        "import json, os; from pathlib import Path; "
        "Path('fixture_complete.json').write_text(json.dumps({'fixture': 'ok'})); "
        "print(json.dumps({'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')})); "
        f"raise SystemExit({code})"
    )
    plan, job = fixture_plan(campaign, argv=[sys.executable, "-c", command])
    scheduler = dispatch.Dispatcher(campaign, plan)
    invocation = [sys.executable, str(SCRIPT), "--campaign", str(campaign), "--cpu-job", job["id"]]
    result = subprocess.run(invocation, env=dict(os.environ, CUDA_VISIBLE_DEVICES="3"),
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == code, result.stderr
    receipt = json.loads(receipt_path(campaign, job).read_text())
    assert receipt["exit_code"] == code
    assert receipt["status"] == ("completed" if code == 0 else "failed")
    assert receipt["gpu"] is None
    log = (receipt_path(campaign, job).parent / "worker.log").read_text()
    assert json.loads(log)["cuda"] == ""
    original_receipt = receipt_path(campaign, job).read_bytes()
    launches = []
    monkeypatch.setattr(scheduler, "launch", lambda *args: launches.append(args))
    assert scheduler.run(once=True) == (0 if code == 0 else 2)
    assert scheduler.state["status"] == ("completed" if code == 0 else "needs_attention")
    assert not launches
    assert scheduler.run(once=True) == (0 if code == 0 else 2)
    assert receipt_path(campaign, job).read_bytes() == original_receipt
    duplicate = subprocess.run(invocation, capture_output=True, text=True, timeout=10)
    assert duplicate.returncode != 0
    assert receipt_path(campaign, job).read_bytes() == original_receipt


@pytest.mark.parametrize("changed", ["missing_marker", "marker_identity", "receipt_argv", "receipt_cwd"])
def test_zero_exit_requires_matching_receipt_and_completion_marker(campaign, monkeypatch, changed):
    plan, job = fixture_plan(campaign)
    scheduler = dispatch.Dispatcher(campaign, plan)
    marker = {"fixture": "wrong" if changed == "marker_identity" else "ok"}
    if changed != "missing_marker":
        write_json(campaign / job["marker"], marker)
    receipt = terminal_receipt(plan, job)
    if changed == "receipt_argv":
        receipt["argv"] = [sys.executable, "-c", "print('unrelated job')"]
    elif changed == "receipt_cwd":
        receipt["cwd"] = str(campaign.parent)
    write_json(receipt_path(campaign, job), receipt)
    launches = []
    monkeypatch.setattr(scheduler, "launch", lambda *args: launches.append(args))
    assert scheduler.run(once=True) == 2
    assert scheduler.state["status"] == "needs_attention"
    assert scheduler.run(once=True) == 2
    assert not launches


def test_missing_live_pid_without_terminal_receipt_stops_without_relaunch(campaign, monkeypatch):
    plan, job = fixture_plan(campaign)
    scheduler = dispatch.Dispatcher(campaign, plan)
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait(timeout=5)
    receipt = {"status": "running", "argv": job["argv"], "cwd": plan["cwd"],
               "wrapper_pid": child.pid, "child_pid": child.pid, "gpu": None}
    write_json(receipt_path(campaign, job), receipt)
    original = receipt_path(campaign, job).read_bytes()
    launches = []
    monkeypatch.setattr(scheduler, "launch", lambda *args: launches.append(args))
    monkeypatch.setattr(dispatch.time, "sleep", lambda seconds: None)
    assert scheduler.run(once=True) == 2
    assert scheduler.state["status"] == "needs_attention"
    assert scheduler.run(once=True) == 2
    assert not launches
    assert receipt_path(campaign, job).read_bytes() == original


def test_completed_marker_mutation_is_not_accepted_on_restart(campaign):
    plan, job = fixture_plan(campaign)
    scheduler = dispatch.Dispatcher(campaign, plan)
    write_json(campaign / job["marker"], {"fixture": "ok", "result": 1})
    write_json(receipt_path(campaign, job), terminal_receipt(plan, job))
    scheduler.reconcile()
    assert scheduler.state["jobs"][job["id"]]["status"] == "succeeded"
    write_json(campaign / job["marker"], {"fixture": "ok", "result": 2})
    restarted = dispatch.Dispatcher(campaign, plan)
    with pytest.raises(dispatch.NeedsAttention, match="Completed output changed"):
        restarted.reconcile()


@pytest.mark.parametrize("gate", [True, False, 1, "true", None])
def test_b4_gate_is_strict_boolean_and_false_gate_skips_without_launch(campaign, monkeypatch, gate):
    plan, job = fixture_plan(campaign)
    job["conditions"] = [{"path": "m3_go.json", "key": "run_b4", "equals": True}]
    write_json(campaign / "m3_go.json", {"run_b4": gate})
    scheduler = dispatch.Dispatcher(campaign, plan)
    launches = []

    def record_launch(ready, gpu, hashes):
        launches.append((ready["id"], gpu, hashes))
        scheduler.state["jobs"][ready["id"]]["status"] = "running"

    monkeypatch.setattr(scheduler, "launch", record_launch)
    result = scheduler.run(once=True)
    if gate is True:
        assert result == 0
        assert len(launches) == 1
    elif gate is False:
        assert result == 0
        assert scheduler.state["jobs"][job["id"]]["status"] == "skipped"
        assert not launches
    else:
        assert result == 2
        assert scheduler.state["status"] == "needs_attention"
        assert not launches


def test_skipped_b4_gate_cannot_be_changed_to_launch_on_restart(campaign, monkeypatch):
    plan, job = fixture_plan(campaign)
    job["conditions"] = [{"path": "m3_go.json", "key": "run_b4", "equals": True}]
    write_json(campaign / "m3_go.json", {"run_b4": False})
    scheduler = dispatch.Dispatcher(campaign, plan)
    assert scheduler.run(once=True) == 0
    write_json(campaign / "m3_go.json", {"run_b4": True})
    restarted = dispatch.Dispatcher(campaign, plan)
    launches = []
    monkeypatch.setattr(restarted, "launch", lambda *args: launches.append(args))
    assert restarted.run(once=True) == 2
    assert not launches


@pytest.mark.parametrize("new_margin", [1024, 768])
def test_existing_wrapper_without_optional_budget_flags_is_adopted(campaign, live_cpu_process, monkeypatch, new_margin):
    if new_margin != 1024:
        write_json(campaign / "dispatch/resource_overrides.json", {
            "margin_mib": new_margin, "reason": "Resource-only recovery; retain live attempt"})
    child, child_argv, cwd = live_cpu_process
    wrapper_script = cwd / "fake_wrapper.py"
    wrapper_script.write_text("import sys\nprint('ready', flush=True)\nsys.stdin.read()\n")
    monkeypatch.setattr(dispatch, "WRAPPER", wrapper_script)
    plan, job = fixture_plan(campaign, argv=child_argv, gpu=True)
    plan["cwd"] = str(cwd)
    legacy_argv = [sys.executable, str(wrapper_script), "--name", job["name"],
                   "--gpu", "3", "--campaign", str(campaign), "--", *child_argv]
    wrapper = subprocess.Popen(legacy_argv, cwd=cwd, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert wrapper.stdout.readline().strip() == "ready"
        receipt = {"status": "running", "argv": child_argv, "cwd": str(cwd),
                   "wrapper_pid": wrapper.pid, "child_pid": child.pid, "gpu": 3,
                   "peak_mib": 15360, "margin_mib": 1024}
        write_json(receipt_path(campaign, job), receipt)
        scheduler = dispatch.Dispatcher(campaign, plan)
        assert scheduler.margin == new_margin
        assert scheduler.startup_context_headroom_mib == 512
        original_receipt = receipt_path(campaign, job).read_bytes()
        scheduler.reconcile()
        row = scheduler.state["jobs"][job["id"]]
        assert row["status"] == "running"
        assert row["wrapper_pid"] == wrapper.pid and row["child_pid"] == child.pid
        assert row["wrapper_start_ticks"] == dispatch.process_identity(wrapper.pid)["start_ticks"]
        assert receipt_path(campaign, job).read_bytes() == original_receipt
        assert scheduler.active_records()[0]["margin_mib"] == 1024
        expected = scheduler.wrapper_argv(job, receipt)
        assert dispatch.validate_live(wrapper.pid, expected, cwd)["argv"] == legacy_argv
        wrong_gpu = [*expected]
        wrong_gpu[wrong_gpu.index("--gpu") + 1] = "2"
        with pytest.raises(dispatch.NeedsAttention):
            dispatch.validate_live(wrapper.pid, wrong_gpu, cwd)
    finally:
        wrapper.stdin.close()
        wrapper.wait(timeout=5)
        wrapper.stdout.close()
        wrapper.stderr.close()


def test_cpu_handler_refuses_gpu_jobs(campaign):
    plan, job = fixture_plan(campaign, gpu=True)
    dispatch.Dispatcher(campaign, plan)
    with pytest.raises(ValueError, match="cannot run a GPU job"):
        dispatch.cpu_job(campaign, job["id"])
    assert not receipt_path(campaign, job).exists()


@pytest.mark.parametrize("terminal", ["success", "wrong_marker", "wrong_receipt", "failed"])
def test_process_exit_race_rechecks_full_terminal_receipt_without_relaunch(campaign, monkeypatch, terminal):
    plan, job = fixture_plan(campaign)
    scheduler = dispatch.Dispatcher(campaign, plan)
    running = {"status": "running", "argv": job["argv"], "cwd": plan["cwd"],
               "wrapper_pid": 900001, "child_pid": 900002, "gpu": None}
    write_json(receipt_path(campaign, job), running)
    observed = {"disappeared": False, "validations": 0, "sleeps": []}

    def process_identity(pid):
        return None if observed["disappeared"] else {"argv": job["argv"], "cwd": plan["cwd"],
                                                      "start_ticks": 123}

    def disappears_between_probe_and_validation(*args, **kwargs):
        observed["validations"] += 1
        observed["disappeared"] = True
        final = terminal_receipt(plan, job, code=7 if terminal == "failed" else 0)
        if terminal == "wrong_receipt":
            final["argv"] = [sys.executable, "-c", "print('another command')"]
        write_json(receipt_path(campaign, job), final)
        write_json(campaign / job["marker"], {"fixture": "wrong" if terminal == "wrong_marker" else "ok"})
        raise dispatch.NeedsAttention("Process exited between probes")

    launches = []
    monkeypatch.setattr(dispatch, "process_identity", process_identity)
    monkeypatch.setattr(dispatch, "validate_live", disappears_between_probe_and_validation)
    monkeypatch.setattr(dispatch.time, "sleep", observed["sleeps"].append)
    monkeypatch.setattr(scheduler, "launch", lambda *args: launches.append(args))
    assert scheduler.run(once=True) == (0 if terminal == "success" else 2)
    assert observed["validations"] == 1
    assert observed["sleeps"] == [0.1]
    assert not launches
    assert scheduler.state["status"] == ("completed" if terminal == "success" else "needs_attention")


def test_live_identity_mismatch_is_not_forgiven_as_an_exit_race(campaign, monkeypatch):
    plan, job = fixture_plan(campaign)
    scheduler = dispatch.Dispatcher(campaign, plan)
    running = {"status": "running", "argv": job["argv"], "cwd": plan["cwd"],
               "wrapper_pid": 900001, "child_pid": 900002, "gpu": None}
    write_json(receipt_path(campaign, job), running)
    monkeypatch.setattr(dispatch, "process_identity", lambda pid: {
        "argv": [sys.executable, "-c", "print('wrong process')"], "cwd": plan["cwd"], "start_ticks": 123,
    })

    def mismatched_identity(*args, **kwargs):
        write_json(receipt_path(campaign, job), terminal_receipt(plan, job))
        write_json(campaign / job["marker"], {"fixture": "ok"})
        raise dispatch.NeedsAttention("PID command does not match")

    sleeps = []
    monkeypatch.setattr(dispatch, "validate_live", mismatched_identity)
    monkeypatch.setattr(dispatch.time, "sleep", sleeps.append)
    assert scheduler.run(once=True) == 2
    assert not sleeps
    assert scheduler.state["status"] == "needs_attention"


def test_changed_frozen_dependency_prevents_any_launch(campaign, monkeypatch):
    plan, _ = fixture_plan(campaign)
    scheduler = dispatch.Dispatcher(campaign, plan)
    write_json(campaign / "frozen_input.json", {"fixture": "changed after freeze"})
    launches = []
    monkeypatch.setattr(scheduler, "launch", lambda *args: launches.append(args))
    assert scheduler.run(once=True) == 2
    assert "Frozen dependency changed" in scheduler.state["error"]
    assert not launches


def test_cli_refuses_second_dispatcher_before_reading_protocol(tmp_path):
    directory = tmp_path / "dispatch"
    directory.mkdir()
    with (directory / "dispatcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run([sys.executable, str(SCRIPT), "--campaign", str(tmp_path), "--once"],
                                capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert "Another dispatcher" in result.stderr
    assert not (tmp_path / "protocol.json").exists()
    assert not (directory / "plan.json").exists()


def test_resource_override_only_changes_requested_attempt_and_margin(campaign):
    before = dispatch.build_plan(campaign, sys.executable)
    original_protocol = (campaign / "protocol.json").read_bytes()
    override = {"margin_mib": 768, "attempt_numbers": {"crossner_i3_seed13": 2},
                "reason": "Inspected terminal admission timeout before training step zero"}
    path = campaign / "dispatch/resource_overrides.json"
    write_json(path, override)
    after = dispatch.build_plan(campaign, sys.executable)
    assert before["resource_policy"]["margin_mib"] == 1024
    assert after["resource_policy"]["margin_mib"] == 768
    assert after["resource_overrides"] == {"path": str(path), "sha256": digest(path), "content": override}
    assert before["context"] == after["context"]
    for old, new in zip(before["jobs"], after["jobs"]):
        if old["id"] == "crossner_i3_seed13":
            assert new == {**old, "name": "crossner_i3_seed13_attempt2"}
        else:
            assert new == old  # Running I3 seed42 and merge seed13 keep their attempts.
    assert (campaign / "protocol.json").read_bytes() == original_protocol


@pytest.mark.parametrize("override", [
    [], {}, {"reason": "only a reason"},
    {"margin_mib": 768}, {"margin_mib": 768, "reason": "  "},
    {"margin_mib": 768, "reason": 4},
    {"margin_mib": -1, "reason": "bad"}, {"margin_mib": 16385, "reason": "bad"},
    {"margin_mib": True, "reason": "bad"}, {"margin_mib": 768.0, "reason": "bad"},
    {"attempt_numbers": [], "reason": "bad"},
    {"attempt_numbers": {"missing_job": 2}, "reason": "bad"},
    {"attempt_numbers": {"crossner_i3_seed13": 0}, "reason": "bad"},
    {"attempt_numbers": {"crossner_i3_seed13": -1}, "reason": "bad"},
    {"attempt_numbers": {"crossner_i3_seed13": True}, "reason": "bad"},
    {"attempt_numbers": {"crossner_i3_seed13": "2"}, "reason": "bad"},
    {"margin_mib": 768, "eval_batch": 128, "reason": "not a resource override"},
])
def test_resource_override_rejects_unknown_fields_jobs_and_invalid_values(campaign, override):
    write_json(campaign / "dispatch/resource_overrides.json", override)
    with pytest.raises(ValueError):
        dispatch.build_plan(campaign, sys.executable)


def test_resource_override_does_not_rebase_existing_plan_state_or_failed_receipt(campaign):
    original = dispatch.build_plan(campaign, sys.executable)
    scheduler = dispatch.Dispatcher(campaign, original)
    scheduler.state.update(status="needs_attention", error="explicit failed attempt")
    scheduler.save()
    failed = campaign / "jobs/crossner_i3_seed13_attempt1/receipt.json"
    write_json(failed, {"status": "failed", "exit_code": 1})
    paths = [campaign / "dispatch/plan.json", campaign / "dispatch/state.json", failed]
    snapshots = {path: path.read_bytes() for path in paths}
    write_json(campaign / "dispatch/resource_overrides.json", {
        "margin_mib": 768, "attempt_numbers": {"crossner_i3_seed13": 2}, "reason": "manual review"})
    with pytest.raises(dispatch.NeedsAttention, match="Persisted dispatch plan differs"):
        dispatch.Dispatcher(campaign, dispatch.build_plan(campaign, sys.executable))
    assert all(path.read_bytes() == contents for path, contents in snapshots.items())
    assert not (campaign / "jobs/crossner_i3_seed13_attempt2").exists()


@pytest.mark.parametrize("change", ["edit", "remove", "add"])
def test_resource_override_change_after_plan_prevents_launch(campaign, monkeypatch, change):
    path = campaign / "dispatch/resource_overrides.json"
    override = {"margin_mib": 768, "reason": "manual resource review"}
    if change != "add":
        write_json(path, override)
    plan = dispatch.build_plan(campaign, sys.executable)
    scheduler = dispatch.Dispatcher(campaign, plan)
    if change == "remove":
        path.unlink()
    else:
        write_json(path, {**override, "margin_mib": 512})
    launches = []
    monkeypatch.setattr(scheduler, "launch", lambda *args: launches.append(args))
    assert scheduler.run(once=True) == 2
    assert "Resource override" in scheduler.state["error"]
    assert not launches


def test_resource_override_accepts_zero_margin_and_positive_attempt_one(campaign):
    write_json(campaign / "dispatch/resource_overrides.json", {
        "margin_mib": 0, "attempt_numbers": {"crossner_i3_seed13": 1}, "reason": "explicit boundary fixture"})
    plan = dispatch.build_plan(campaign, sys.executable)
    assert plan["resource_policy"]["margin_mib"] == 0
    assert next(job for job in plan["jobs"] if job["id"] == "crossner_i3_seed13")["name"].endswith("_attempt1")


@pytest.mark.parametrize("peaks", [[], {"unknown": 12800}, {"crossner_i3_seed13": 0},
                                   {"crossner_i3_seed13": -1}, {"crossner_i3_seed13": True},
                                   {"crossner_i3_seed13": 12800.0}])
def test_job_peak_override_rejects_invalid_maps_and_values(campaign, peaks):
    write_json(campaign / "dispatch/resource_overrides.json", {
        "job_peak_mib": peaks, "reason": "Invalid fixture"})
    with pytest.raises(ValueError):
        dispatch.build_plan(campaign, sys.executable)


def test_job_peak_override_preserves_scientific_jobs_and_other_budgets(campaign):
    original = dispatch.build_plan(campaign, sys.executable)
    write_json(campaign / "dispatch/resource_overrides.json", {
        "job_peak_mib": {"crossner_i3_seed13": 12800, "crossner_merge_seed42": 11520},
        "margin_mib": 512, "reason": "Recorded per-workload capacity probes"})
    updated = dispatch.build_plan(campaign, sys.executable)
    assert updated["jobs"] == original["jobs"]
    assert updated["context"] == original["context"]
    scheduler = dispatch.Dispatcher(campaign, updated)
    assert scheduler.peak_for(scheduler.jobs["crossner_i3_seed13"], 1) == 12800
    assert scheduler.peak_for(scheduler.jobs["crossner_merge_seed42"], 3) == 11520
    assert scheduler.peak_for(scheduler.jobs["crossner_core_seed13"], 1) == 16604
    assert scheduler.peak_for(scheduler.jobs["fewnerd_core_seed13"], 3) == 19524


@pytest.mark.parametrize("gpu,free_mib,expected_launches", [(1, 13621, 0), (2, 14015, 1)])
def test_pending_job_prefilters_startup_context_without_changing_worker_budget(
        campaign, monkeypatch, gpu, free_mib, expected_launches):
    write_json(campaign / "dispatch/resource_overrides.json", {
        "job_peak_mib": {"crossner_i3_seed13": 12800}, "margin_mib": 512,
        "reason": "Capacity probe allows this fresh I3 worker"})
    plan = dispatch.build_plan(campaign, sys.executable)
    job = next(row for row in plan["jobs"] if row["id"] == "crossner_i3_seed13")
    plan["jobs"] = [job]
    scheduler = dispatch.Dispatcher(campaign, plan)
    monkeypatch.setattr(dispatch, "gpu_snapshot", lambda: {gpu: {"free_mib": free_mib, "usage": {}}})
    launched = []

    def record_launch(job, gpu, hashes):
        launched.append((job["id"], gpu))
        scheduler.state["jobs"][job["id"]].update(status="launching", gpu=gpu)

    monkeypatch.setattr(scheduler, "launch", record_launch)
    assert scheduler.tick() == expected_launches
    assert launched == ([("crossner_i3_seed13", gpu)] if expected_launches else [])
    assert scheduler.margin == 512 and scheduler.peak_for(job, gpu) == 12800
    command = scheduler.wrapper_argv(job, {"gpu": gpu, "peak_mib": 12800, "margin_mib": scheduler.margin})
    assert command[command.index("--peak-mib") + 1] == "12800"
    assert command[command.index("--margin-mib") + 1] == "512"


def test_startup_context_requires_explicit_rebuild_of_legacy_plan(campaign):
    legacy = dispatch.build_plan(campaign, sys.executable)
    del legacy["resource_policy"]["startup_context_headroom_mib"]
    scheduler = dispatch.Dispatcher(campaign, legacy)
    assert scheduler.startup_context_headroom_mib == 0
    paths = [campaign / "dispatch/plan.json", campaign / "dispatch/state.json"]
    snapshots = {path: path.read_bytes() for path in paths}
    updated = dispatch.build_plan(campaign, sys.executable)
    assert updated["jobs"] == legacy["jobs"] and updated["context"] == legacy["context"]
    assert {key: value for key, value in updated["resource_policy"].items()
            if key != "startup_context_headroom_mib"} == legacy["resource_policy"]
    with pytest.raises(dispatch.NeedsAttention, match="Persisted dispatch plan differs"):
        dispatch.Dispatcher(campaign, updated)
    assert all(path.read_bytes() == original for path, original in snapshots.items())


def test_new_wrapper_and_reservation_use_override_but_live_receipt_keeps_old_peak(campaign, monkeypatch):
    write_json(campaign / "dispatch/resource_overrides.json", {
        "job_peak_mib": {"crossner_merge_seed42": 11520}, "margin_mib": 512,
        "reason": "Measured merged inference peak"})
    plan = dispatch.build_plan(campaign, sys.executable)
    job = next(row for row in plan["jobs"] if row["id"] == "crossner_merge_seed42")
    plan["jobs"] = [job]
    scheduler = dispatch.Dispatcher(campaign, plan)
    commands = []

    class FakeProcess:
        pid = 123456

    def fake_popen(command, **kwargs):
        commands.append(command)
        return FakeProcess()

    monkeypatch.setattr(dispatch.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(dispatch, "process_identity", lambda pid: None)
    scheduler.launch(job, 3, {})
    command = commands[0]
    assert command[command.index("--peak-mib") + 1] == "11520"
    assert command[command.index("--margin-mib") + 1] == "512"
    assert command[command.index("--") + 1:] == job["argv"]
    record = scheduler.active_records()[0]
    assert record["peak_mib"] == 11520
    assert dispatch.outstanding_reservations([record], {}, 3, scheduler.peaks) == 11520
    # A previously admitted worker continues using its own receipt, irrespective
    # of the new budget proposed for a future attempt of this logical job.
    write_json(receipt_path(campaign, job), {"status": "running", "gpu": 3,
               "child_pid": 789, "peak_mib": 19524, "margin_mib": 1024})
    scheduler.state["jobs"][job["id"]]["status"] = "running"
    record = scheduler.active_records()[0]
    assert record["peak_mib"] == 19524 and record["margin_mib"] == 1024
    assert dispatch.outstanding_reservations([record], {789: 11000}, 3, scheduler.peaks) == 8524
