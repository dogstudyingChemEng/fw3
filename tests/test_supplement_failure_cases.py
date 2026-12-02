"""CPU fixtures for selected-only illustrative failure reporting."""
from copy import deepcopy
from dataclasses import asdict
import json

import pytest

from scripts import report_supplement_failure_cases as cases
from scfc_lora.span_data import SpanEntity, SpanExample, gold_entities
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.supplement.decisions import POLICIES


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def example(identifier, scene="scene4"):
    return SpanExample(identifier, ("Alice", "left"), "Alice left",
                       (SpanEntity("Alice", "person", 0, 1),), scene)


def prediction(ex, entities):
    return {"example_id": ex.example_id, "scene_id": ex.scene_id, "text": ex.text,
            "token_count": len(ex.tokens), "gold_entities": gold_entities(ex),
            "parsed_prediction": entities, "raw_generation": json.dumps({"entities": entities})}


def method_row(metrics, reference, candidates):
    def evaluated(metric):
        scenes = {scene: {"candidate": candidates[scene], "f1": value[metric]["f1"],
                          "i8_f1": reference[scene][metric]["f1"],
                          "recovery": value[metric]["f1"] / reference[scene][metric]["f1"]
                          if reference[scene][metric]["f1"] else None}
                  for scene, value in metrics.items()}
        violated = [scene for scene, value in scenes.items() if value["recovery"] is not None and value["recovery"] < .95]
        undefined = [scene for scene, value in scenes.items() if value["recovery"] is None]
        return {"per_scene": scenes, "mean_f1": sum(x["f1"] for x in scenes.values()) / len(scenes),
                "all_feasible": not violated and not undefined, "violation_scenes": violated,
                "undefined_reference_scenes": undefined}
    row = evaluated("entity_set")
    row["span_evaluation"] = evaluated("span_multiset")
    row["mean_span_f1"] = row["span_evaluation"]["mean_f1"]
    row["cost"] = {"payload_bytes": 100, "package_bytes": 200, "reference_payload_bytes": 100,
                   "reference_package_bytes": 200, "payload_savings": 0., "package_savings": 0.}
    for scene in metrics:
        row["per_scene"][scene]["metric_counts"] = {m: metrics[scene][m] for m in cases.METRICS}
    return row


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(cases, "require_frozen", lambda _: None)
    # Frozen _metric's package/eval identity checks have separate tests; these
    # fixtures exercise raw/manifest/summary checks without real tensor packages.
    monkeypatch.setattr(cases, "_metric", lambda *args: None)
    protocol = {"plan_version": "fixture", "epsilon": .05, "crossner_seeds": [13, 42, 123],
                "fewnerd_seeds": [13, 42, 123, 2026, 3407]}
    write(tmp_path / "protocol.json", protocol)
    write(tmp_path / "m0_frozen.json", {})
    scenes = {f"scene{i}": [example(f"scene{i}/{j}", f"scene{i}") for j in range(3)] for i in range(5)}
    manifest = {"manifest_version": 1, "dataset": "crossner",
                "scenes": {s: {"types": ["person"], "train": [], "val": [], "test": [asdict(e) for e in es]}
                           for s, es in scenes.items()}}
    manifest_path = tmp_path / "m0_data/crossner_manifest.json"
    write(manifest_path, manifest)
    reference = {s: compute_span_metrics([prediction(e, gold_entities(e)) for e in es], ["person"])
                 for s, es in scenes.items()}
    freeze = {"kind": "validation_only_decision_freeze", "split_used": "val", "dataset": "crossner",
              "plan_version": "fixture", "protocol": protocol, "expected_seeds": ["13", "42", "123"],
              "policy_ids": list(POLICIES), "source": "scene0", "schema_types": {s: ["person"] for s in scenes},
              "manifest_sha256": cases.file_hash(manifest_path), "deployment_file_sha256": {},
              "seeds": {}, "baselines": {}, "test_union": {},
              "i3_branch": {"enabled": True, "frozen_before_test": True}}
    summary = {"status": "complete", "dataset": "crossner", "plan_version": "fixture", "source": "scene0",
               "test_freeze": "crossner/test_freeze.json", "expected_seeds": [13, 42, 123], "per_seed": {}}
    for seed in ("13", "42", "123"):
        freeze["seeds"][seed], freeze["baselines"][seed] = {"policies": {}}, {}
        freeze["test_union"][seed] = {s: ["i8", "r2", "i3"] for s in scenes}
        summary["per_seed"][seed] = {}
        for name in [*POLICIES, "I3"]:
            candidates = {s: "i8" for s in scenes}
            values = deepcopy(reference)
            if seed == "13" and name in ("P", "I3"):
                candidate = "r2" if name == "P" else "i3"
                candidates["scene4"] = candidate
                pred = [{"text": "Alice", "type": "person", "start_token": 1, "end_token": 2}] if name == "P" else []
                rows = [prediction(e, pred) for e in scenes["scene4"]]
                values["scene4"] = compute_span_metrics(rows, ["person"])
                directory = tmp_path / "crossner/seed_13/scene4" / candidate / "test"
                write(directory / "metrics.json", values["scene4"])
                write(directory / "eval_config.json", {})
                (directory / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            target = freeze["baselines"][seed] if name == "I3" else freeze["seeds"][seed]["policies"]
            target[name] = {"choices": candidates}
            summary["per_seed"][seed][name] = method_row(values, reference, candidates)
    directory = tmp_path / "crossner/seed_13/scene4/i8/test"
    write(directory / "metrics.json", reference["scene4"])
    write(directory / "eval_config.json", {})
    (directory / "predictions.jsonl").write_text("\n".join(json.dumps(prediction(e, gold_entities(e))) for e in scenes["scene4"]))
    write(tmp_path / "crossner/test_freeze.json", freeze)
    write(tmp_path / "crossner/summary.json", summary)
    return tmp_path


def test_complete_cross_only_reads_selected_violations_and_pending_fewnerd(campaign):
    # If opened, both invalid files would fail parsing. Neither is eligible.
    for path in ("crossner/seed_13/scene4/r4/test/predictions.jsonl", "fewnerd/seed_13/source/i8/test/predictions.jsonl"):
        target = campaign / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("DO NOT READ")
    report = cases.build_report(campaign)
    cross = report["blocks"]["crossner"]
    assert report["status"] == "pending" and cross["status"] == "complete"
    assert report["blocks"]["fewnerd"]["status"] == "pending"
    assert len(cross["aggregate_scene_results"]) == 60
    assert [(r["method"], r["metric"]) for r in cross["violations"]] == [
        ("P", "span_multiset"), ("I3", "entity_set"), ("I3", "span_multiset")]
    assert len(cross["raw_prediction_files_read"]) == 3
    assert all(len(r["cases"]) == 3 for r in cross["violations"])
    assert cross["violations"][0]["cases"][0]["boundary_position_evidence"][0]["text_at_predicted_interval"] == "left"
    assert not any("fewnerd" in key or "/r4/" in key for key in report["input_sha256"])
    assert "未定义" in cases.markdown(report)


def test_selection_is_order_independent_ties_use_id_and_limit():
    examples = [example("z"), example("a"), example("b"), example("c")]
    baseline = [prediction(e, gold_entities(e)) for e in examples]
    method = [prediction(e, []) for e in examples]
    selected = cases.select_cases(baseline, method, examples, ["person"], "entity_set", 2)
    reversed_result = cases.select_cases(baseline[::-1], method[::-1], examples[::-1], ["person"], "entity_set", 2)
    assert [r["example_id"] for r in selected["cases"]] == ["a", "b"]
    assert [r["example_id"] for r in reversed_result["cases"]] == ["a", "b"]
    assert selected["qualifying_single_example_count"] == 4


def test_no_better_baseline_does_not_fabricate_example():
    ex = example("x")
    row = prediction(ex, [])
    result = cases.select_cases([row], [row], [ex], ["person"], "span_multiset", 3)
    assert result["cases"] == [] and result["case_status"] == "no_single_example_meets_fixed_rule"


def test_selection_prioritizes_tp_loss_then_fp_increase():
    examples = [example("a"), example("b"), example("c")]
    baseline = [prediction(e, gold_entities(e)) for e in examples]
    false_positive = {"text": "Bob", "type": "person", "start_token": 1, "end_token": 2}
    method = [prediction(examples[0], []), prediction(examples[1], [false_positive]),
              prediction(examples[2], [*gold_entities(examples[2]), false_positive])]
    result = cases.select_cases(baseline, method, examples, ["person"], "entity_set", 3)
    assert [row["example_id"] for row in result["cases"]] == ["b", "a", "c"]


def test_undefined_reference_stays_none_and_is_not_a_violation(campaign):
    path = campaign / "crossner/summary.json"
    summary = json.loads(path.read_text())
    for methods in summary["per_seed"].values():
        for row in methods.values():
            for value in (row, row["span_evaluation"]):
                value["mean_f1"] -= value["per_scene"]["scene0"]["f1"] / 5
                value["per_scene"]["scene0"].update(f1=0., i8_f1=0., recovery=None)
                value["all_feasible"] = False
                value["undefined_reference_scenes"] = ["scene0"]
            row["mean_span_f1"] = row["span_evaluation"]["mean_f1"]
    write(path, summary)
    block = cases.build_report(campaign)["blocks"]["crossner"]
    assert block["status"] == "complete"
    assert len(block["undefined_references"]) == 12
    assert all(row["recovery"] is None and row["recovery_minus_threshold"] is None
               for row in block["undefined_references"])
    assert all(row["scene"] != "scene0" for row in block["violations"])


@pytest.mark.parametrize("change", ["missing", "gold", "identity", "metric", "freeze_choice"])
def test_missing_or_inconsistent_selected_evidence_is_invalid_never_zero(campaign, change):
    path = campaign / "crossner/seed_13/scene4/i3/test/predictions.jsonl"
    if change == "missing":
        path.unlink()
    elif change in ("gold", "identity"):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["gold_entities" if change == "gold" else "example_id"] = [] if change == "gold" else "wrong"
        path.write_text("\n".join(json.dumps(r) for r in rows))
    elif change == "metric":
        path = path.parent / "metrics.json"
        value = json.loads(path.read_text())
        value["entity_set"]["tp"] = 99
        write(path, value)
    else:
        path = campaign / "crossner/test_freeze.json"
        value = json.loads(path.read_text())
        value["seeds"]["13"]["policies"]["P"]["choices"]["scene4"] = "r4"
        write(path, value)
    block = cases.build_report(campaign)["blocks"]["crossner"]
    assert block["status"] == "invalid_evidence"
    assert "violations" not in block and "aggregate_scene_results" not in block


def test_incomplete_summary_does_not_read_freeze_or_predictions(campaign):
    write(campaign / "crossner/summary.json", {"status": "incomplete"})
    (campaign / "crossner/test_freeze.json").write_text("INVALID")
    result = cases.build_report(campaign)
    assert result["blocks"]["crossner"]["status"] == "pending"
    assert not any("predictions" in key or "test_freeze" in key for key in result["input_sha256"])


def test_boundary_evidence_requires_actual_text_type_and_lost_span():
    ex = example("x")
    base = prediction(ex, gold_entities(ex))
    wrong = {"text": "Alice", "type": "person", "start_token": 1, "end_token": 2}
    assert cases.boundary_evidence(base, prediction(ex, [wrong]), ex.tokens)
    assert not cases.boundary_evidence(base, prediction(ex, [{**wrong, "text": "Bob"}]), ex.tokens)
    assert not cases.boundary_evidence(base, prediction(ex, [{**wrong, "type": "place"}]), ex.tokens)
    assert not cases.boundary_evidence(base, prediction(ex, [wrong, *gold_entities(ex)]), ex.tokens)
    repeated = SpanExample("repeat", ("Alice", "met", "Alice"), "Alice met Alice",
                           (SpanEntity("Alice", "person", 0, 1), SpanEntity("Alice", "person", 2, 3)), "scene4")
    # Correctly extracting the other occurrence is a missing-mention case, not
    # evidence that the surviving prediction has a wrong token position.
    assert not cases.boundary_evidence(prediction(repeated, gold_entities(repeated)),
                                       prediction(repeated, [gold_entities(repeated)[1]]), repeated.tokens)
