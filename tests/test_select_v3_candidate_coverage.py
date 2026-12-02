"""Synthetic artifact fixtures test the auditor, never scientific outcomes."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location("candidate_coverage", Path(__file__).parents[1] / "scripts/v3/audit_candidate_coverage.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def fingerprint(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def evaluation(scenes, previous, score, full=False):
    values = {**({} if previous is None else previous["scene_f1"]), scenes[-1]: score}
    return {"metrics": {scene: {"span_multiset": {"f1": f1}} for scene, f1 in values.items()},
            "scene_f1": values, "new_scene_f1": score,
            "old_scene_f1": {scene: values[scene] for scene in scenes[:-1]},
            "old_scene_delta": {scene: 0. for scene in scenes[:-1]},
            "macro_f1": sum(values.values()) / len(values), "micro_f1": score, "worst_f1": min(values.values()),
            "evaluation_stage": "full_dev_selected" if full else "screen", "subset": not full,
            "subset_size": None if full else 2048}


@pytest.fixture
def run(tmp_path):
    root = tmp_path / "synthetic_coverage_run"
    order = ["alpha", "beta", "gamma", "delta"]
    write(root / "run_config.json", {"order": order, "deployment_policy": "accuracy_first", "signature_backend": "jvp"})
    groups, previous, previous_full, decisions = {}, None, None, []
    for index, scene in enumerate(order):
        directory = root / f"step{index}_{scene}"
        candidates = []
        def add(cid, family, group, params):
            score = .85 if family == "A" and index == 2 else (.8 if family == "D" else .7)
            ev = evaluation(order[:index + 1], previous, score)
            candidates.append({"candidate_id": cid, "family": family, "group_id": group,
                               "parameters": {**params, "global_deployment_bytes": 7},
                               "deployment_bytes": 3, "evaluation": ev,
                               "vector": {"deployment_bytes": 7, **{key: ev[key] for key in
                                          ("macro_f1", "micro_f1", "worst_f1", "old_scene_f1", "old_scene_delta")}},
                               "full_dev_evaluation": None})
        for group in groups:
            for eta in audit.ETAS:
                add(f"{group}|A|{eta}", "A", group, {"eta": eta})
            for rank in audit.RANKS:
                add(f"{group}|B|{rank}", "B", group, {"eta": audit.ETAS[0], "rank": rank})
            for budget in audit.BUDGETS:
                add(f"{group}|C|{budget}", "C", group, {"eta": audit.ETAS[0], "budget": budget})
        add(f"{scene}|D", "D", None, {"mode": "full_lora"})
        chosen = candidates[0] if index == 2 else candidates[-1]
        chosen["full_dev_evaluation"] = evaluation(order[:index + 1], previous_full, chosen["evaluation"]["new_scene_f1"], True)
        for row in candidates:
            bundle = directory / ("deployment" if row is chosen else
                                  "candidate_deployments/" + hashlib.sha256(row["candidate_id"].encode()).hexdigest()[:20])
            bundle.mkdir(parents=True)
            (bundle / "payload.bin").write_bytes(b"1234567")
        ranking = {name: [] for name in ("parameter_frobenius", "function_response", "actual_dev_gain")}
        for row in candidates:
            if row["family"] not in {"B", "C"}:
                continue
            common = {key: row[key] for key in ("candidate_id", "family", "group_id")}
            common.update({key: row["evaluation"][key] for key in ("new_scene_f1", "evaluation_stage", "subset", "subset_size")})
            baseline = next(c for c in candidates if c["family"] == "A" and c["group_id"] == row["group_id"]
                            and c["parameters"]["eta"] == row["parameters"]["eta"])
            ranking["parameter_frobenius"].append({**common, "score": 2.})
            ranking["function_response"].append({**common, "score": 1., "status": "cached", "cached_modules_missing": []})
            ranking["actual_dev_gain"].append({**common, "score": row["evaluation"]["new_scene_f1"] - baseline["evaluation"]["new_scene_f1"],
                "status": "comparable", "baseline_candidate_id": baseline["candidate_id"], "baseline_new_scene_f1": baseline["evaluation"]["new_scene_f1"]})
        for rows in ranking.values():
            rows.sort(key=lambda row: (-row["score"], row["candidate_id"]))
        ranking["signature_backend"] = "JVPSignatureBank"
        write(directory / "candidate_results.json", {"candidates": candidates})
        write(directory / "pareto_frontier.json", {"frontier": [chosen]})
        write(directory / "scene_performance.json", {row["candidate_id"]: row["evaluation"] for row in candidates})
        write(directory / "storage_accounting.json", {"steady_bytes": 7})
        write(directory / "routing_results.json", {"status": "complete"})
        write(directory / "update_cost.json", {"selected_candidate": chosen})
        write(directory / "audit.json", {"thresholds": None,
             "compatibility": {group: {"seed_scene": seed, **dict.fromkeys(audit.SIMILARITIES, .1)} for group, seed in groups.items()},
             "shared_f1_change_vs_independent": {row["candidate_id"]: row["evaluation"]["new_scene_f1"] - .8 for row in candidates if row["family"] != "D"},
             "residual_ranking": ranking})
        decisions.append({"scene_id": scene, "selected": chosen})
        previous, previous_full = chosen["evaluation"], chosen["full_dev_evaluation"]
        if chosen["family"] == "D":
            groups[f"candidate_{scene}"] = scene
    write(root / "run_summary.json", {"status": "complete", "order": order, "policy": "accuracy_first",
                                       "decisions": decisions, "dictionary_consolidation": "not_run"})
    return root


def test_complete_history_coverage_costs_and_read_only(run, tmp_path):
    before = fingerprint(run)
    result = audit.audit_coverage([run], tmp_path / "audit.json")
    assert result["status"] == "passed"
    steps = result["runs"][0]["steps"]
    assert [step["candidate_count"] for step in steps] == [1, 13, 25, 25]
    assert steps[-1]["expected_groups_from_history"] == {"candidate_alpha": "alpha", "candidate_beta": "beta"}
    assert steps[0]["historical_local_cost_fields"][0] == {"candidate_id": "alpha|D", "historical_local_bytes": 3, "canonical_global_bytes": 7}
    assert fingerprint(run) == before
    assert "complements raw-prediction" in result["scope"]


def mutate(path, fn):
    value = json.loads(path.read_text())
    fn(value)
    write(path, value)


@pytest.mark.parametrize("problem", ["missing_group", "missing_candidate", "duplicate_d", "wrong_rank", "old_scene", "cost"])
def test_rejects_missing_history_group_candidate_grid_and_global_cost(run, tmp_path, problem):
    path = run / "step2_gamma/candidate_results.json"
    def change(payload):
        rows = payload["candidates"]
        if problem == "missing_group":
            payload["candidates"] = [row for row in rows if row["group_id"] != "candidate_beta"]
        elif problem == "missing_candidate":
            rows.pop(1)
        elif problem == "duplicate_d":
            duplicate = copy.deepcopy(rows[-1])
            duplicate["candidate_id"] += "copy"
            rows.append(duplicate)
        elif problem == "wrong_rank":
            next(row for row in rows if row["family"] == "B")["parameters"]["rank"] = 99
        elif problem == "old_scene":
            rows[0]["evaluation"]["old_scene_delta"].pop("alpha")
        else:
            rows[0]["vector"]["deployment_bytes"] += 1
    mutate(path, change)
    report = audit.audit_coverage([run], tmp_path / "audit.json")
    assert report["status"] == "failed"
    assert report["runs"][0]["steps"][2]["error"]


@pytest.mark.parametrize("problem", ["similarity", "shared_gain", "ranking_coverage", "ranking_order", "baseline"])
def test_rejects_incomplete_or_contradictory_analysis(run, tmp_path, problem):
    def change(payload):
        if problem == "similarity":
            del payload["compatibility"]["candidate_alpha"]["schema_similarity"]
        elif problem == "shared_gain":
            key = next(iter(payload["shared_f1_change_vs_independent"]))
            payload["shared_f1_change_vs_independent"][key] += .2
        elif problem == "ranking_coverage":
            payload["residual_ranking"]["actual_dev_gain"].pop()
        elif problem == "ranking_order":
            payload["residual_ranking"]["function_response"].reverse()
        else:
            payload["residual_ranking"]["actual_dev_gain"][0]["baseline_candidate_id"] = "gamma|D"
    mutate(run / "step2_gamma/audit.json", change)
    result = audit.audit_coverage([run], tmp_path / "audit.json")
    assert result["status"] == "failed"


def test_missing_function_cache_is_incomplete_not_passed(run, tmp_path):
    def change(payload):
        row = payload["residual_ranking"]["function_response"][0]
        row.update(score=None, status="cache_missing", cached_modules_missing=["q_proj"])
    mutate(run / "step2_gamma/audit.json", change)
    result = audit.audit_coverage([run], tmp_path / "audit.json")
    assert result["status"] == "incomplete"
    assert result["runs"][0]["steps"][2]["incomplete"]
    assert result["runs"][0]["steps"][3]["status"] == "passed"


def test_partial_run_and_unstarted_fourth_run_remain_pending(run, tmp_path):
    (run / "run_summary.json").unlink()
    (run / "step3_delta/audit.json").unlink()
    result = audit.audit_coverage([run, tmp_path / "not_started"], tmp_path / "audit.json")
    assert result["status"] == "pending"
    assert all(row["status"] == "pending" for row in result["runs"])


def test_completed_run_with_absent_step_is_incomplete(run, tmp_path):
    (run / "step2_gamma/audit.json").unlink()
    result = audit.audit_coverage([run], tmp_path / "audit.json")
    assert result["status"] == "incomplete"
    assert result["runs"][0]["steps"][3]["history_available"] is False


def test_pending_routing_does_not_prove_completion(run, tmp_path):
    (run / "run_summary.json").unlink()
    write(run / "step2_gamma/routing_results.json", {"status": "pending_selected_state_routing"})
    result = audit.audit_coverage([run], tmp_path / "audit.json")
    assert result["status"] == "pending"
    assert result["runs"][0]["steps"][2]["pending"] == ["routing still pending"]


def test_recorded_runtime_failure_is_not_only_pending(run, tmp_path):
    (run / "run_summary.json").unlink()
    write(run / "failure.json", {"error": "RuntimeError", "message": "fixture failed"})
    result = audit.audit_coverage([run], tmp_path / "audit.json")
    assert result["status"] == "failed"


def test_reject_output_in_source_or_overwriting(run, tmp_path):
    with pytest.raises(audit.CoverageError, match="outside"):
        audit.audit_coverage([run], run / "audit.json")
    path = tmp_path / "existing.json"
    path.write_text("preserve")
    with pytest.raises(audit.CoverageError, match="new output"):
        audit.audit_coverage([run], path)
    assert path.read_text() == "preserve"
