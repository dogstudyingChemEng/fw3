import json

import pytest

from scripts.check_supplement_completion import audit_execution, digest, recompute_m3


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def report(passes=1):
    rows = {}
    for index, seed in enumerate((13, 42, 123)):
        passed = index < passes
        rows[str(seed)] = {"P": {"all_feasible": passed,
                                  "per_scene": {str(i): {"recovery": 1.0 if passed else 0.94}
                                                for i in range(5)},
                                  "cost": {"payload_savings": 0.1}}}
    gate = recompute_m3({"per_seed": rows}, [13, 42, 123])
    return {"per_seed": rows, "m3_gate": gate, "status": "complete", "plan_version": "fixture"}


def campaign(tmp_path, passes=1):
    protocol = {"plan_version": "fixture", "crossner_seeds": [13, 42, 123], "fewnerd_seeds": [1, 2, 3, 4, 5]}
    put(tmp_path / "protocol.json", protocol)
    frozen = {"ready_for_formal_runs": True, "protocol_sha256": digest(tmp_path / "protocol.json"),
              "frozen_files": {str(tmp_path / "protocol.json"): digest(tmp_path / "protocol.json")}}
    put(tmp_path / "m0_frozen.json", frozen)
    cross = report(passes)
    put(tmp_path / "crossner/summary.json", cross)
    put(tmp_path / "m3_go.json", cross["m3_gate"])
    put(tmp_path / "i3_branch.json", {"enabled": True})
    put(tmp_path / "summary.json", {"status": "incomplete"})
    names = [f"crossner_{kind}_seed{seed}" for seed in protocol["crossner_seeds"]
             for kind in ("core", "i3", "merge", "test")]
    names += [f"fewnerd_{kind}_seed{seed}" for seed in protocol["fewnerd_seeds"]
              for kind in ("core", "i3", "test")]
    names += ["i3_branch", "crossner_freeze", "crossner_summarize",
              "fewnerd_freeze", "fewnerd_summarize", "report"]
    jobs, state_jobs = [], {}
    for name in names:
        conditions = [{"path": "m3_go.json", "key": "run_b4", "equals": True}] if name.startswith("fewnerd") else []
        if name.startswith("fewnerd_i3_seed"):
            conditions.append({"path": "i3_branch.json", "key": "enabled", "equals": True})
        job = {"id": name, "name": name + "_attempt1", "conditions": conditions,
               "marker": f"markers/{name}.json", "identity": {"id": name}}
        jobs.append(job)
        if conditions and passes < 2:
            state_jobs[name] = {"status": "skipped"}
        else:
            receipt = tmp_path / "jobs" / job["name"] / "receipt.json"
            marker = tmp_path / job["marker"]
            put(receipt, {"status": "completed", "exit_code": 0})
            put(marker, {"id": name})
            state_jobs[name] = {"status": "succeeded", "receipt_sha256": digest(receipt), "marker_sha256": digest(marker)}
    plan = {"scope": "all", "jobs": jobs,
            "context": {"protocol_sha256": digest(tmp_path / "protocol.json"),
                        "m0_freeze_sha256": digest(tmp_path / "m0_frozen.json")}}
    put(tmp_path / "dispatch/plan.json", plan)
    put(tmp_path / "dispatch/state.json", {"status": "completed", "jobs": state_jobs,
                                          "plan_sha256": digest(tmp_path / "dispatch/plan.json")})
    return tmp_path


def test_negative_gate_is_complete_without_fabricating_b4(tmp_path):
    root = campaign(tmp_path)
    original = (root / "summary.json").read_bytes()
    result = audit_execution(root)
    assert result["status"] == "execution_complete"
    assert result["blocks"]["fewnerd"]["status"] == "not_run_by_predeclared_gate"
    assert result["original_campaign_report_status"] == "incomplete"
    assert (root / "summary.json").read_bytes() == original


def test_positive_gate_requires_actual_b4_summary(tmp_path):
    root = campaign(tmp_path, passes=2)
    result = audit_execution(root)
    assert result["status"] == "incomplete"
    assert any("Required B4" in issue for issue in result["issues"])
    put(root / "fewnerd/summary.json", {"status": "complete", "plan_version": "fixture",
                                       "per_seed": {str(i): {} for i in range(1, 6)}})
    assert audit_execution(root)["status"] == "execution_complete"


def test_zero_exit_and_marker_cannot_be_overridden_by_state(tmp_path):
    root = campaign(tmp_path)
    put(root / "jobs/crossner_test_seed13_attempt1/receipt.json", {"status": "failed", "exit_code": 1})
    result = audit_execution(root)
    assert result["status"] == "incomplete"
    assert any("successful exit" in issue for issue in result["issues"])


def test_false_gate_cannot_hide_missing_crossner_job(tmp_path):
    root = campaign(tmp_path)
    state = json.loads((root / "dispatch/state.json").read_text())
    state["jobs"]["crossner_test_seed13"] = {"status": "skipped"}
    put(root / "dispatch/state.json", state)
    assert any("Unjustified skipped" in issue for issue in audit_execution(root)["issues"])


def test_dropped_registered_job_is_incomplete(tmp_path):
    root = campaign(tmp_path)
    plan = json.loads((root / "dispatch/plan.json").read_text())
    plan["jobs"] = [job for job in plan["jobs"] if job["id"] != "fewnerd_i3_seed5"]
    put(root / "dispatch/plan.json", plan)
    state = json.loads((root / "dispatch/state.json").read_text())
    state["jobs"].pop("fewnerd_i3_seed5")
    state["plan_sha256"] = digest(root / "dispatch/plan.json")
    put(root / "dispatch/state.json", state)
    assert any("registered execution jobs" in issue for issue in audit_execution(root)["issues"])


def test_recompute_rejects_claimed_feasibility_with_failure():
    value = report(1)
    value["per_seed"]["42"]["P"]["all_feasible"] = True
    with pytest.raises(ValueError, match="feasibility"):
        recompute_m3(value, [13, 42, 123])


def test_gate_requires_positive_savings():
    value = report(2)
    value["per_seed"]["13"]["P"]["cost"]["payload_savings"] = 0
    assert not recompute_m3(value, [13, 42, 123])["run_b4"]


def test_added_gate_cannot_excuse_skipped_mandatory_test(tmp_path):
    root = campaign(tmp_path)
    plan = json.loads((root / "dispatch/plan.json").read_text())
    for job in plan["jobs"]:
        if job["id"] == "crossner_test_seed13":
            job["conditions"] = [{"path": "m3_go.json", "key": "run_b4", "equals": True}]
    put(root / "dispatch/plan.json", plan)
    state = json.loads((root / "dispatch/state.json").read_text())
    state["jobs"]["crossner_test_seed13"] = {"status": "skipped"}
    state["plan_sha256"] = digest(root / "dispatch/plan.json")
    put(root / "dispatch/state.json", state)
    result = audit_execution(root)
    assert result["status"] == "incomplete"
    assert any("Unjustified skipped job: crossner_test_seed13" in issue for issue in result["issues"])


@pytest.mark.parametrize("gate_file,key,value", [("m3_go.json", "run_b4", 0),
                                                 ("i3_branch.json", "enabled", 1),
                                                 ("i3_branch.json", "enabled", "false")])
def test_gate_values_must_be_boolean(tmp_path, gate_file, key, value):
    root = campaign(tmp_path)
    data = json.loads((root / gate_file).read_text())
    data[key] = value
    put(root / gate_file, data)
    result = audit_execution(root)
    assert result["status"] == "incomplete"
    assert any("strict boolean" in issue for issue in result["issues"])


@pytest.mark.parametrize("field,value", [("recovery", True), ("recovery", "1.0"),
                                        ("savings", True), ("savings", float("nan"))])
def test_recompute_rejects_non_numeric_scientific_fields(field, value):
    data = report(3)
    row = data["per_seed"]["13"]["P"]
    if field == "recovery":
        row["per_scene"]["0"]["recovery"] = value
    else:
        row["cost"]["payload_savings"] = value
    with pytest.raises(ValueError, match="finite number"):
        recompute_m3(data, [13, 42, 123])
