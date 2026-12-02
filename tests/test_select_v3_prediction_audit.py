"""Synthetic tooling fixtures only; never scientific experiment evidence."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from scfc_lora.evaluation_engine import aggregate_metrics
from scfc_lora.span_metrics import compute_span_metrics

_SCRIPT = Path(__file__).parents[1] / "scripts/v3/audit_predictions.py"
_SPEC = importlib.util.spec_from_file_location("audit_predictions", _SCRIPT)
audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def rows_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fingerprint(root):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "scene_types", lambda scene: ["X"])
    root = tmp_path / "SYNTHETIC_TOOLING_RUN"
    scenes = ["alpha", "beta"]
    rows_by_scene, metrics = {}, {}
    for scene in scenes:
        rows = []
        for index in range(2):
            entity = {"start_token": 0, "end_token": 1, "type": "X", "text": "word"}
            parsed = [entity] if index == 0 else []
            rows.append({"uid": f"{scene}:{index}", "scene_id": scene, "example_id": index,
                         "text": "word", "tokens": ["word"], "token_count": 1, "gold_entities": [entity],
                         "parsed_prediction": parsed, "raw_generation": json.dumps(parsed),
                         "json_syntax_valid": True, "json_structure_valid": True,
                         "generated_tokens": 8, "hit_max_new_tokens": False})
        path = root / "predictions" / f"{scene}.jsonl"
        rows_file(path, rows)
        rows_by_scene[scene] = rows
        metrics[scene] = {**compute_span_metrics(rows, ["X"]), "prediction_path": str(path),
                          "prediction_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    write(root / "run_config.json", {"order": scenes, "deployment_policy": "accuracy_first"})
    write(root / "run_summary.json", {"status": "complete"})
    for index, scene in enumerate(scenes):
        seen = scenes[:index + 1]
        directory = root / f"step{index}_{scene}"
        per_scene = {name: copy.deepcopy(metrics[name]) for name in seen}
        aggregate = aggregate_metrics(per_scene)
        f1s = {name: metric["span_multiset"]["f1"] for name, metric in per_scene.items()}
        evaluation = {"metrics": per_scene, "scene_f1": f1s, "macro_f1": aggregate["macro_span_f1"],
                      "micro_f1": aggregate["micro_span"]["f1"], "worst_f1": min(f1s.values()),
                      "new_scene_f1": f1s[scene], "old_scene_f1": {name: f1s[name] for name in seen[:-1]},
                      "old_scene_delta": {name: 0. for name in seen[:-1]},
                      "evaluation_stage": "screen", "subset": True, "subset_size": 2048}
        full = {**copy.deepcopy(evaluation), "evaluation_stage": "full_dev_selected", "subset": False, "subset_size": None}
        vector = {key: evaluation[key] for key in ("macro_f1", "micro_f1", "worst_f1", "old_scene_f1", "old_scene_delta")}
        candidates = [{"candidate_id": "selected", "evaluation": evaluation, "vector": vector, "full_dev_evaluation": full},
                      {"candidate_id": "reused", "evaluation": copy.deepcopy(evaluation), "vector": copy.deepcopy(vector), "full_dev_evaluation": None}]
        write(directory / "candidate_results.json", {"candidates": candidates})
        all_rows = [row for name in seen for row in rows_by_scene[name]]
        top = [{"scene": name, "rank": rank + 1, "probability": 1 / len(seen)} for rank, name in enumerate(seen)]
        route_path = directory / "routing" / "routes.jsonl"
        rows_file(route_path, [{"uid": row["uid"], "top": top} for row in all_rows])
        routing = {"status": "complete", "scenes": seen, "split": "dev", "subset_size": 2048,
                   "samples": len(all_rows), "routes_path": str(route_path), "methods": {}}
        for method in ("selected", "independent"):
            routing["methods"][method] = {}
            for mode in ("oracle", "routed_top1", "routed_top2"):
                mode_rows = []
                for row in all_rows:
                    routed = row["scene_id"] if mode == "oracle" else seen[0 if mode == "routed_top1" else -1]
                    extra = {} if mode == "oracle" else {"route_rank": seen.index(routed) + 1, "route_probability": 1 / len(seen)}
                    mode_rows.append({**row, "routed_scene": routed, "mean_self_logprob": -.4 + seen.index(routed) * .1, **extra})
                path = directory / "routing" / f"{method}_{mode}.jsonl"
                rows_file(path, mode_rows)
                values = {name: compute_span_metrics([row for row in mode_rows if row["scene_id"] == name], ["X"]) for name in seen}
                routing["methods"][method][mode] = {**aggregate_metrics(values), "prediction_path": str(path),
                    "samples": len(mode_rows), "worst_span_f1": min(value["span_multiset"]["f1"] for value in values.values()),
                    "scene_routing_accuracy": sum(row["scene_id"] == row["routed_scene"] for row in mode_rows) / len(mode_rows)}
        write(directory / "routing_results.json", routing)
    return root


def test_recomputes_candidates_full_and_routes_deduplicating_without_writes(run, tmp_path):
    before = fingerprint(run)
    result = audit.audit_predictions([run], tmp_path / "audit.json")
    assert result["status"] == "passed"
    assert result["unique_prediction_files"] == 14
    assert all(step["routing"]["modes_checked"] == 6 for step in result["runs"][0]["steps"])
    alpha = next(row for row in result["files"] if row["path"].endswith("predictions/alpha.jsonl"))
    assert alpha["references_checked"] == 6
    assert fingerprint(run) == before


@pytest.mark.parametrize("corruption", ["hash", "count", "vector", "missing"])
def test_fails_on_raw_or_stored_metric_mismatch(run, tmp_path, corruption):
    path = run / "step1_beta/candidate_results.json"
    payload = json.loads(path.read_text())
    candidate = payload["candidates"][1]
    if corruption == "hash":
        candidate["evaluation"]["metrics"]["alpha"]["prediction_sha256"] = "0" * 64
    elif corruption == "count":
        candidate["evaluation"]["metrics"]["alpha"]["span_multiset"]["tp"] += 1
    elif corruption == "vector":
        candidate["vector"]["micro_f1"] = .9
    else:
        candidate["evaluation"]["metrics"]["alpha"]["prediction_path"] = str(tmp_path / "missing.jsonl")
    write(path, payload)
    result = audit.audit_predictions([run], tmp_path / "audit.json")
    assert result["status"] == "failed"
    assert result["runs"][0]["error"]
    assert json.loads((tmp_path / "audit.json").read_text())["status"] == "failed"


def test_rejects_wrong_routed_label_even_if_aggregate_accuracy_is_unchanged(run, tmp_path):
    summary = json.loads((run / "step1_beta/routing_results.json").read_text())
    path = Path(summary["methods"]["selected"]["routed_top1"]["prediction_path"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["routed_scene"] = "beta"
        row["route_rank"] = 2
    rows_file(path, rows)
    result = audit.audit_predictions([run], tmp_path / "audit.json")
    assert result["status"] == "failed"
    assert "top1_scene" in result["runs"][0]["error"]


def test_pending_routing_does_not_claim_completed_audit(run, tmp_path):
    (run / "run_summary.json").unlink()
    write(run / "step1_beta/routing_results.json", {"status": "pending_selected_state_routing"})
    result = audit.audit_predictions([run], tmp_path / "audit.json")
    assert result["status"] == "pending"
    assert result["runs"][0]["steps"][-1]["routing"]["status"] == "pending"
    assert result["runs"][0]["steps"][-1]["full_dev_checked"] is True


def test_top2_winner_must_beat_retained_alternative(run, tmp_path):
    summary = json.loads((run / "step1_beta/routing_results.json").read_text())
    for mode in ("oracle", "routed_top2"):
        path = Path(summary["methods"]["selected"][mode]["prediction_path"])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if row["routed_scene"] == "beta":
                row["mean_self_logprob"] = -.8
        rows_file(path, rows)
    result = audit.audit_predictions([run], tmp_path / "audit.json")
    assert result["status"] == "failed"
    assert "top2_known_options" in result["runs"][0]["error"]


def test_refuses_source_output_and_existing_output(run, tmp_path):
    with pytest.raises(audit.AuditError, match="outside"):
        audit.audit_predictions([run], run / "audit.json")
    output = tmp_path / "existing.json"
    output.write_text("preserve")
    with pytest.raises(audit.AuditError, match="already exists"):
        audit.audit_predictions([run], output)
    assert output.read_text() == "preserve"
