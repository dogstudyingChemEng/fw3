import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/v3/queue_controls_free_memory.py"
spec = importlib.util.spec_from_file_location("queue_controls", SCRIPT)
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def job(tmp_path, key, *, code=0, deps=(), gpu=False):
    output = tmp_path / "outputs" / key
    program = ("import pathlib,json,os,sys; "
               f"p=pathlib.Path({str(output)!r}); p.mkdir(parents=True); "
               "(p/'done.json').write_text(json.dumps({'status':'done','cuda':os.environ.get('CUDA_VISIBLE_DEVICES')})); "
               f"sys.exit({code})")
    return {"id": key, "argv": [sys.executable, "-c", program], "output_dir": str(output),
            "expected_output": "done.json", "status_field": "status", "status_value": "done",
            "depends_on": list(deps), "gpu": gpu}


def queue(tmp_path, jobs):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cwd": str(tmp_path), "jobs": jobs, "max_cpu_jobs": 2}))
    return q.ControlQueue(manifest, tmp_path / "state.json", tmp_path / "logs")


def drain(instance):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if instance.tick():
            return
        time.sleep(.05)
    raise AssertionError("test queue did not finish")


def test_failure_does_not_unlock_dependencies_and_independent_job_continues(tmp_path):
    instance = queue(tmp_path, [job(tmp_path, "bad", code=7), job(tmp_path, "dependent", deps=["bad"]),
                                job(tmp_path, "independent")])
    drain(instance)
    assert instance.state["jobs"]["bad"]["status"] == "failed"
    assert instance.state["jobs"]["dependent"]["status"] == "blocked_dependency"
    assert instance.state["jobs"]["independent"]["status"] == "completed"
    assert not (tmp_path / "outputs/dependent").exists()
    assert json.loads((tmp_path / "outputs/independent/done.json").read_text())["cuda"] == ""


def test_gpu3_and_overlapping_outputs_are_rejected(tmp_path):
    bad = job(tmp_path, "bad", gpu=True)
    bad["preferred_gpu"] = 3
    with pytest.raises(ValueError, match="physical 0,1,2"):
        queue(tmp_path, [bad])
    first, second = job(tmp_path, "first"), job(tmp_path, "second")
    second["output_dir"] = first["output_dir"]
    with pytest.raises(ValueError, match="overlap"):
        queue(tmp_path, [first, second])


def test_gpu_slots_and_uuid_mapping_enforce_memory_limit(tmp_path, monkeypatch):
    jobs = [job(tmp_path, str(i), gpu=True) for i in range(4)]
    instance = queue(tmp_path, jobs)
    monkeypatch.setattr(q, "gpu_inventory", lambda: {0: {"uuid": "GPU-zero", "memory_used_mib": 10000, "memory_free_mib": 30960},
                                                    1: {"uuid": "GPU-one", "memory_used_mib": 30000, "memory_free_mib": 10960},
                                                    2: {"uuid": "GPU-two", "memory_used_mib": 16078, "memory_free_mib": 24882}})
    launched = []

    def launch(key, gpu, uuid):
        launched.append((key, gpu, uuid))
        instance.state["jobs"][key].update(status="running", physical_gpu=gpu)

    monkeypatch.setattr(instance, "_launch", launch)
    instance.tick()
    assert launched == [("0", 0, "GPU-zero"), ("1", 2, "GPU-two")]


def test_existing_output_or_log_never_overwritten(tmp_path):
    instance = queue(tmp_path, [job(tmp_path, "existing"), job(tmp_path, "logged")])
    output = tmp_path / "outputs/existing"
    output.mkdir(parents=True)
    (output / "keep.txt").write_text("preserve")
    log = tmp_path / "logs/logged.log"
    log.write_text("old log")
    drain(instance)
    assert all(r["status"] == "needs_inspection" for r in instance.state["jobs"].values())
    assert (output / "keep.txt").read_text() == "preserve"
    assert log.read_text() == "old log"


def test_pid_reuse_is_not_adopted_or_signalled(tmp_path, monkeypatch):
    instance = queue(tmp_path, [job(tmp_path, "resumed")])
    instance.state["jobs"]["resumed"].update(status="running", pid=98765, start_ticks=10,
                                              worker_argv=["correct"], physical_gpu=0)
    monkeypatch.setattr(q, "process_identity", lambda pid: {"pid": pid, "start_ticks": 11,
                                                          "argv": ["other"], "zombie": False})
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("queue must not signal processes"))
    instance.tick()
    assert instance.state["jobs"]["resumed"]["status"] == "needs_inspection"


def test_completion_needs_exit_receipt_and_valid_json_status(tmp_path):
    instance = queue(tmp_path, [job(tmp_path, "wrong_status")])
    instance.jobs["wrong_status"]["status_value"] = "different"
    drain(instance)
    assert instance.state["jobs"]["wrong_status"]["status"] == "needs_inspection"
    record = {"receipt_path": str(tmp_path / "absent.exit.json")}
    instance._finish("wrong_status", record)
    assert record["status"] == "needs_inspection"


def test_resumption_uses_receipt_and_manifest_lock(tmp_path):
    instance = queue(tmp_path, [job(tmp_path, "resume")])
    instance.tick()
    other = q.ControlQueue(instance.manifest_path, instance.state_path, instance.log_dir)
    drain(other)
    assert other.state["jobs"]["resume"]["status"] == "completed"
    with instance.lock():
        with pytest.raises(RuntimeError, match="another queue"):
            with other.lock():
                pass
    instance.children["resume"].wait()
    instance.manifest_path.write_text(instance.manifest_path.read_text() + " ")
    with pytest.raises(ValueError, match="different manifest"):
        q.ControlQueue(instance.manifest_path, instance.state_path, instance.log_dir)
