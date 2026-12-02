from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "scripts/v3/queue_campaign.py"
SPEC = importlib.util.spec_from_file_location("campaign_queue", SOURCE)
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


def write_process(proc, pid=123, state="S", start_ticks=456, artifact="/old/orderA_storage"):
    directory = proc / str(pid)
    directory.mkdir(parents=True, exist_ok=True)
    # Linux stat field 22 is the twentieth item after the closing comm parenthesis.
    tail = [state] + ["0"] * 18 + [str(start_ticks)] + ["0"] * 3
    (directory / "stat").write_text(f"{pid} (python (worker)) " + " ".join(tail))
    command = ["python", str(queue.ROOT / "scripts/v3/run_select.py"), "--artifact-dir", artifact]
    (directory / "cmdline").write_bytes(b"\0".join(token.encode() for token in command) + b"\0")


def test_original_process_is_identified_without_signals(tmp_path):
    write_process(tmp_path)
    assert queue.original_process_state(123, Path("/old/orderA_storage"), 456, tmp_path) == {
        "alive": True, "reason": "original_running", "start_ticks": 456}
    assert not queue.original_process_state(999, Path("/old/orderA_storage"), 456, tmp_path)["alive"]


@pytest.mark.parametrize(("state", "ticks", "artifact", "reason"), [
    ("Z", 456, "/old/orderA_storage", "zombie_or_dead"),
    ("S", 789, "/old/orderA_storage", "pid_reused"),
    ("R", 456, "/other/orderA_storage", "pid_command_mismatch"),
])
def test_exited_zombie_and_reused_pids_do_not_block(tmp_path, state, ticks, artifact, reason):
    write_process(tmp_path, state=state, start_ticks=ticks, artifact=artifact)
    result = queue.original_process_state(123, Path("/old/orderA_storage"), 456, tmp_path)
    assert result["alive"] is False
    assert result["reason"] == reason


def test_unreadable_identity_waits_conservatively(monkeypatch):
    def unreadable(*args):
        raise PermissionError("cannot read process")
    monkeypatch.setattr(queue, "read_process_identity", unreadable)
    result = queue.original_process_state(123, Path("/old/orderA_storage"))
    assert result["alive"] is True
    assert result["reason"] == "identity_unreadable"


def test_single_gpu_command_removes_every_conflicting_override():
    prepared = ["python", "launch_campaign.py", "--gpus", "0,1,2,3", "--root", "/new",
                "--memory-fractions", "0=.9,1=.8", "--gpus=1,2", "--memory-fractions=0=.7",
                "--reuse-independent-cache-source", "/old"]
    command = queue.build_single_gpu_command(prepared, 2, .625)
    assert command == ["python", "launch_campaign.py", "--root", "/new",
                       "--reuse-independent-cache-source", "/old", "--gpus", "2",
                       "--memory-fractions", "2=0.625"]
    assert "0,1,2,3" in prepared


@pytest.mark.parametrize(("total", "free", "desired", "expected"), [
    (40960, 40960, .9, .9),
    (40960, 30720, .9, .65),
    (40960, 40960, .45, .45),
    (16384, 16384, 1, .875),  # 2 GiB headroom is larger than ten percent.
    (40960, 18431, .9, None),  # Below 14 GiB after headroom.
    (40960, 40960, .3, None),  # The desired cap itself is too small.
])
def test_memory_budget_respects_headroom_and_minimum(total, free, desired, expected):
    result = queue.select_memory_fraction(total, free, desired)
    assert result == pytest.approx(expected) if expected is not None else result is None


@pytest.mark.parametrize("values", [(0, 0, .9), (40000, 41000, .9), (40000, -1, .9),
                                    (40000, 40000, float("nan")), (40000, 40000, 1.1)])
def test_invalid_memory_readings_are_rejected(values):
    with pytest.raises(ValueError):
        queue.select_memory_fraction(*values)


def test_source_and_passed_validation_must_match(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    source = tmp_path / "scfc_select_v3/jvp_signatures.py"
    source.parent.mkdir()
    source.write_text("validated implementation")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    evidence = tmp_path / "validation.json"
    payload = {"status": "passed", "source_sha256": {"jvp_signatures.py": digest},
               "checks": {"module": {"passed": True}}}
    evidence.write_text(json.dumps(payload))
    ready = {"jvp_source_sha256": digest}
    command = ["--signature-backend", "jvp", "--signature-validation", str(evidence)]
    queue.validate_sources(ready, command)
    source.write_text("changed implementation")
    with pytest.raises(ValueError, match="launch_ready"):
        queue.validate_sources(ready, command)
    source.write_text("validated implementation")
    payload["status"] = "failed"
    evidence.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="not passed"):
        queue.validate_sources(ready, command)
    payload["status"] = "passed"
    payload["source_sha256"]["jvp_signatures.py"] = "wrong"
    evidence.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="numerical validation"):
        queue.validate_sources(ready, command)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    ready_path = tmp_path / "launch_ready.json"
    ready = {"command": ["python", "launch_campaign.py", "--root", str(tmp_path),
                         "--memory-fractions", "0=.9,1=.9,2=.9,3=.9"],
             "old_processes_continue": {name: 100 + gpu for gpu, name in queue.JOB_NAMES.items()}}
    ready_path.write_text(json.dumps(ready))
    digest = hashlib.sha256(ready_path.read_bytes()).hexdigest()
    monkeypatch.setattr(queue, "read_prepared", lambda path: (ready, digest, tmp_path,
                        dict.fromkeys(queue.JOB_NAMES, .9), tmp_path / "old"))
    monkeypatch.setattr(queue, "validate_sources", lambda *args: None)
    return ready_path


def test_queue_waits_for_old_jobs_and_memory_then_preserves_all_launches(prepared, monkeypatch):
    poll = [0]
    launched = []
    queries = []

    def observe(pid, artifact, start):
        assert not launched or poll[0] >= 1
        if poll[0] == 0:
            return {"alive": True, "reason": "original_running", "start_ticks": pid + 1}
        assert start == pid + 1
        return {"alive": False, "reason": "missing"}

    def memory(gpu):
        assert poll[0] > 0, "must not query a GPU while its old job is running"
        queries.append(gpu)
        return 40960, (17000 if gpu == 3 and poll[0] == 1 else 30720)

    def launch(command, **kwargs):
        gpu = int(queue.one_option(command, "--gpus"))
        assert gpu not in launched, "must never launch a job twice"
        assert queue.one_option(command, "--memory-fractions") == f"{gpu}=0.65"
        launched.append(gpu)
        record = {"gpu": gpu, "name": queue.JOB_NAMES[gpu], "pid": 500 + gpu,
                  "output": str(prepared.parent / queue.JOB_NAMES[gpu]), "signature_backend": "jvp"}
        records = prepared.parent / "launch_records"
        records.mkdir(exist_ok=True)
        (records / f"gpu{gpu}.json").write_text(json.dumps(record))
        return SimpleNamespace(returncode=0, stdout="launched", stderr="")

    def sleep(seconds):
        assert seconds == 30
        poll[0] += 1
        assert poll[0] < 4, "queue failed to finish"

    monkeypatch.setattr(queue, "original_process_state", observe)
    monkeypatch.setattr(queue, "query_gpu_memory", memory)
    monkeypatch.setattr(queue.subprocess, "run", launch)
    monkeypatch.setattr(queue.time, "sleep", sleep)
    queue.run_queue(prepared, 30)
    status = json.loads((prepared.parent / "queue_status.json").read_text())
    assert status["status"] == "all_jobs_launched"
    assert launched == [0, 1, 2, 3]
    assert queries == [0, 1, 2, 3, 3]
    records = {path.name: path.read_bytes() for path in (prepared.parent / "launch_records").iterdir()}
    queue.run_queue(prepared, 30)
    assert launched == [0, 1, 2, 3]
    assert records == {path.name: path.read_bytes() for path in (prepared.parent / "launch_records").iterdir()}


def test_spawn_failure_is_persisted_and_never_automatically_retried(prepared, monkeypatch):
    attempts = []
    monkeypatch.setattr(queue, "original_process_state", lambda *args: {"alive": False, "reason": "missing"})
    monkeypatch.setattr(queue, "query_gpu_memory", lambda gpu: (40960, 40960))

    def fail(command, **kwargs):
        attempts.append(command)
        raise OSError("failed to spawn launcher")

    monkeypatch.setattr(queue.subprocess, "run", fail)
    with pytest.raises(OSError, match="failed to spawn"):
        queue.run_queue(prepared, 30)
    status = json.loads((prepared.parent / "queue_status.json").read_text())
    assert status["status"] == "failed"
    assert "failed to spawn launcher" in status["error"]
    with pytest.raises(RuntimeError, match="previous queue attempt failed"):
        queue.run_queue(prepared, 30)
    assert len(attempts) == 1


def test_existing_unrecorded_output_is_never_overwritten(prepared):
    old_output = prepared.parent / queue.JOB_NAMES[0]
    old_output.mkdir()
    marker = old_output / "result.json"
    marker.write_text("keep this result")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        queue.run_queue(prepared, 30)
    assert marker.read_text() == "keep this result"


def three_gpu_schedule():
    return [
        {"name": "orderA_storage", "gpu": 0},
        {"name": "orderB_storage", "gpu": 1},
        {"name": "orderA_accuracy", "gpu": 2},
        {"name": "orderB_accuracy", "gpu": 0, "after": ["orderA_storage"]},
    ]


def test_schedule_forbids_gpu3_and_requires_same_gpu_dependency():
    schedule = three_gpu_schedule()
    assert queue.prepared_schedule({"schedule": schedule}) == schedule
    schedule[-1]["gpu"] = 3
    with pytest.raises(ValueError, match="GPU3"):
        queue.prepared_schedule({"schedule": schedule})
    schedule[-1]["gpu"] = 0
    schedule[-1]["after"] = []
    with pytest.raises(ValueError, match="sharing a GPU"):
        queue.prepared_schedule({"schedule": schedule})


def test_schedule_command_replaces_jobs_and_decouples_physical_gpu():
    command = queue.build_scheduled_command(["python", "launch", "--jobs", "orderA_storage",
                                            "--gpus", "3", "--memory-fractions=3=.8"],
                                           "orderB_accuracy", 0, .9)
    assert command == ["python", "launch", "--gpus", "0", "--memory-fractions", "0=0.9",
                       "--jobs", "orderB_accuracy"]
    with pytest.raises(ValueError, match="GPU3"):
        queue.build_scheduled_command(command, "orderB_accuracy", 3, .9)


def test_new_schedule_serializes_four_jobs_on_three_gpus(prepared, monkeypatch):
    ready = json.loads(prepared.read_text())
    ready["schedule"] = three_gpu_schedule()
    prepared.write_text(json.dumps(ready))
    digest = hashlib.sha256(prepared.read_bytes()).hexdigest()
    monkeypatch.setattr(queue, "read_prepared", lambda path: (ready, digest, prepared.parent,
                        dict.fromkeys([0, 1, 2], .9), prepared.parent / "old"))
    old_status = prepared.parent / "queue_status.json"
    old_status.write_text("preserved old queue")
    poll = [0]
    launches = []
    queried = []

    def observe(pid, artifact, ticks):
        if pid < 500:
            return {"alive": False, "reason": "missing"}
        return {"alive": poll[0] == 0, "reason": "original_running" if poll[0] == 0 else "missing"}

    def memory(gpu):
        queried.append(gpu)
        assert gpu in {0, 1, 2}
        return 40960, 40960

    def launch(command, **kwargs):
        name = queue.one_option(command, "--jobs")
        gpu = int(queue.one_option(command, "--gpus"))
        assert name not in [row[0] for row in launches]
        if name == "orderB_accuracy":
            assert poll[0] == 1, "must wait for first GPU0 job to finish"
        launches.append((name, gpu))
        record = {"gpu": gpu, "name": name, "pid": 500 + len(launches), "start_ticks": 42,
                  "output": str(prepared.parent / name), "signature_backend": "jvp",
                  "order": ["conll2003", "scierc"], "policy": "storage_first"}
        records = prepared.parent / "launch_records"
        records.mkdir(exist_ok=True)
        (records / f"{name}.json").write_text(json.dumps(record))
        return SimpleNamespace(returncode=0, stdout="launched", stderr="")

    def sleep(seconds):
        poll[0] += 1
        assert poll[0] == 1
        output = prepared.parent / "orderA_storage"
        output.mkdir()
        (output / "run_summary.json").write_text(json.dumps({"status": "complete",
            "order": ["conll2003", "scierc"], "policy": "storage_first"}))

    monkeypatch.setattr(queue, "original_process_state", observe)
    monkeypatch.setattr(queue, "query_gpu_memory", memory)
    monkeypatch.setattr(queue.subprocess, "run", launch)
    monkeypatch.setattr(queue.time, "sleep", sleep)
    queue.run_queue(prepared, 30)
    assert launches == [("orderA_storage", 0), ("orderB_storage", 1), ("orderA_accuracy", 2),
                        ("orderB_accuracy", 0)]
    assert queried == [0, 1, 2, 0]
    assert old_status.read_text() == "preserved old queue"
    status_path = prepared.parent / "launch_ready_status.json"
    assert json.loads(status_path.read_text())["status"] == "all_jobs_launched"
    queue.run_queue(prepared, 30)
    assert len(launches) == 4


def test_dependency_failure_never_launches_next_job(tmp_path, monkeypatch):
    name = "orderA_storage"
    record = {"pid": 123, "output": str(tmp_path / name), "order": ["conll2003"], "policy": "storage_first"}
    jobs = {name: {"state": "launched", "launch_record": record}}
    monkeypatch.setattr(queue, "original_process_state", lambda *args: {"alive": False, "reason": "missing"})
    with pytest.raises(RuntimeError, match="without a completed"):
        queue.dependency_complete(tmp_path, name, jobs)
    output = tmp_path / name
    output.mkdir()
    summary = {"status": "frontier_pending", "order": ["conll2003"], "policy": "storage_first"}
    (output / "run_summary.json").write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match="did not complete"):
        queue.dependency_complete(tmp_path, name, jobs)
    summary["status"] = "complete"
    summary["order"] = ["scierc"]
    (output / "run_summary.json").write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match="does not match"):
        queue.dependency_complete(tmp_path, name, jobs)


def alternative_schedule():
    schedule = three_gpu_schedule()[:3]
    schedule.append({"name": "orderB_accuracy", "slots": [
        {"gpu": row["gpu"], "after": [row["name"]]} for row in schedule]})
    return schedule


@pytest.mark.parametrize("mutation", [
    lambda row: row["slots"].append({"gpu": 3, "after": ["orderA_storage"]}),
    lambda row: row["slots"].append({"gpu": 0, "after": ["orderA_storage"]}),
    lambda row: row["slots"][1].update(after=[]),
    lambda row: row.update(gpu=0),
    lambda row: row.update(slots=[]),
])
def test_invalid_alternative_slots_are_rejected(mutation):
    schedule = alternative_schedule()
    mutation(schedule[-1])
    with pytest.raises(ValueError):
        queue.prepared_schedule({"schedule": schedule})


def record_for(campaign, name, gpu, pid):
    return {"gpu": gpu, "name": name, "pid": pid, "start_ticks": pid + 5,
            "output": str(campaign / name), "signature_backend": "jvp",
            "order": ["conll2003", "scierc"], "policy": "storage_first"}


def complete_summary(campaign, record):
    output = campaign / record["name"]
    output.mkdir(exist_ok=True)
    (output / "run_summary.json").write_text(json.dumps({
        "status": "complete", "order": record["order"], "policy": record["policy"]}))


@pytest.mark.parametrize("first_available_gpu", [1, 2])
def test_alternative_queue_uses_first_completed_gpu_and_restores_named_records(prepared, monkeypatch, first_available_gpu):
    ready = json.loads(prepared.read_text())
    ready["schedule"] = alternative_schedule()
    prepared.write_text(json.dumps(ready))
    digest = hashlib.sha256(prepared.read_bytes()).hexdigest()
    monkeypatch.setattr(queue, "read_prepared", lambda path: (ready, digest, prepared.parent,
                        dict.fromkeys([0, 1, 2], .9), prepared.parent / "old"))
    records_dir = prepared.parent / "launch_records"
    records_dir.mkdir()
    records = {}
    for row in ready["schedule"][:3]:
        record = record_for(prepared.parent, row["name"], row["gpu"], 500 + row["gpu"])
        records[row["gpu"]] = record
        (records_dir / f"{row['name']}.json").write_text(json.dumps(record))
    original_bytes = {path: path.read_bytes() for path in records_dir.iterdir()}
    polls, queried, launched = [0], [], []

    def observe(pid, artifact, ticks):
        if pid < 500 or (polls[0] and pid == 500 + first_available_gpu):
            return {"alive": False, "reason": "missing"}
        return {"alive": True, "reason": "original_running"}

    def memory(gpu):
        assert gpu == first_available_gpu, "only a successfully released GPU may be queried"
        queried.append(gpu)
        return 40960, 30720

    def launch(command, **kwargs):
        assert queue.one_option(command, "--jobs") == "orderB_accuracy"
        assert queue.one_option(command, "--gpus") == str(first_available_gpu)
        assert queue.one_option(command, "--memory-fractions") == f"{first_available_gpu}=0.65"
        record = record_for(prepared.parent, "orderB_accuracy", first_available_gpu, 900)
        (records_dir / "orderB_accuracy.json").write_text(json.dumps(record))
        launched.append(record)
        return SimpleNamespace(returncode=0, stdout="launched", stderr="")

    def sleep(seconds):
        polls[0] += 1
        assert polls[0] == 1
        complete_summary(prepared.parent, records[first_available_gpu])

    monkeypatch.setattr(queue, "original_process_state", observe)
    monkeypatch.setattr(queue, "query_gpu_memory", memory)
    monkeypatch.setattr(queue.subprocess, "run", launch)
    monkeypatch.setattr(queue.time, "sleep", sleep)
    queue.run_queue(prepared, 30)
    assert queried == [first_available_gpu]
    assert len(launched) == 1
    assert all(path.read_bytes() == raw for path, raw in original_bytes.items())
    status_path = prepared.parent / "launch_ready_status.json"
    status = json.loads(status_path.read_text())
    assert status["jobs"]["orderB_accuracy"]["gpu"] == first_available_gpu
    assert status["jobs"]["orderB_accuracy"]["selected_slot"]["after"] == [queue.JOB_NAMES[first_available_gpu]]
    # Restart from an absent status, as a new controller/config does: named records
    # determine the actual physical GPU and prevent any of the four launches repeating.
    status_path.unlink()
    queue.run_queue(prepared, 30)
    assert len(launched) == 1
    assert json.loads(status_path.read_text())["jobs"]["orderB_accuracy"]["gpu"] == first_available_gpu


@pytest.mark.parametrize("first_reason", ["failed_summary", "pid_command_mismatch", "low_memory"])
def test_alternatives_skip_failed_ambiguous_or_memory_limited_slots(tmp_path, monkeypatch, first_reason):
    row = alternative_schedule()[-1]
    jobs = {}
    for gpu in range(3):
        record = record_for(tmp_path, queue.JOB_NAMES[gpu], gpu, 500 + gpu)
        jobs[record["name"]] = {"state": "launched", "launch_record": record}
        if gpu != 0 or first_reason != "failed_summary":
            complete_summary(tmp_path, record)

    def observe(pid, *args):
        return {"alive": False, "reason": "pid_command_mismatch" if pid == 500 and first_reason == "pid_command_mismatch" else "missing"}

    queried = []

    def memory(gpu):
        queried.append(gpu)
        return 40960, 17000 if gpu == 0 and first_reason == "low_memory" else 30720

    monkeypatch.setattr(queue, "original_process_state", observe)
    monkeypatch.setattr(queue, "query_gpu_memory", memory)
    job = {}
    assert queue.available_slot(tmp_path, row, jobs, dict.fromkeys([0, 1, 2], .9), job) == (1, .65)
    assert job["selected_slot"] == {"gpu": 1, "after": ["orderB_storage"]}
    assert queried == ([0, 1] if first_reason == "low_memory" else [1])
    assert job["slot_observations"][0]["state"] == ("waiting_memory" if first_reason == "low_memory" else "blocked_dependency")


def test_recorded_gpu_outside_alternatives_is_rejected(tmp_path):
    records = tmp_path / "launch_records"
    records.mkdir()
    (records / "orderB_accuracy.json").write_text(json.dumps(record_for(tmp_path, "orderB_accuracy", 3, 900)))
    with pytest.raises(ValueError, match="outside the allowed slots"):
        queue.load_scheduled_record(tmp_path, alternative_schedule()[-1])
