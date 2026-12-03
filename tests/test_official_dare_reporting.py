"""Small raw-evidence fixtures, never model predictions or scientific results."""
from copy import deepcopy
import json

import pytest

from scripts import report_official_dare as report
from scfc_lora.span_data import SpanEntity, SpanExample, gold_entities
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.supplement.runtime import atomic_json, examples_hash, file_hash


@pytest.fixture
def unit(tmp_path):
    examples = [SpanExample("crossner/ai/val/0", ("Alice", "runs"), "Alice runs",
                            (SpanEntity("Alice", "person", 0, 1),), "ai"),
                SpanExample("crossner/ai/val/1", ("Bob", "runs"), "Bob runs",
                            (SpanEntity("Bob", "person", 0, 1),), "ai")]
    rows = []
    for index, example in enumerate(examples):
        predicted = gold_entities(example) if index == 0 else []
        rows.append({"example_id": example.example_id, "scene_id": "ai",
                     "text": example.text, "token_count": 2,
                     "gold_entities": gold_entities(example), "parsed_prediction": predicted,
                     "raw_generation": json.dumps({"entities": predicted}), "json_syntax_valid": True,
                     "json_structure_valid": True, "hit_max_new_tokens": False})
    directory = tmp_path / "val"
    directory.mkdir()
    package = tmp_path / "package.pt"
    package.write_bytes(b"synthetic unit-test package identity")
    cfg = {"eval_batch": 256, "max_length": 384, "max_new_tokens": 160}
    identity = {"scene": "ai", "candidate": "p0", "split": "val", "seed": 13,
                "deployment_sha256": file_hash(package)}
    atomic_json(directory / "eval_config.json", {"identity": identity, "batch_size": 256,
        "max_length": 384, "max_new_tokens": 160, "example_ids": [e.example_id for e in examples],
        "schema_types": ["person"], "examples_sha256": examples_hash(examples),
        "prompt_parser_sha256": file_hash(report.ROOT / "scfc_lora/span_prompt.py"),
        "metric_sha256": file_hash(report.ROOT / "scfc_lora/span_metrics.py")})
    atomic_json(directory / "metrics.json", compute_span_metrics(rows, ["person"]))
    (directory / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return directory, examples, ["person"], cfg, identity, package


def test_raw_recompute_and_seed_aggregation(unit):
    row = report.audit_unit(report.Reader(), *unit)
    assert row["samples"] == 2
    assert row["metrics"]["entity_set"]["f1"] == pytest.approx(2 / 3)
    aggregate = report.aggregate_scenes({"ai": row, "music": row})
    assert aggregate["samples"] == 4
    assert aggregate["macro_entity_f1"] == pytest.approx(2 / 3)
    seeds = report.aggregate_seeds({"13": 0.2, "42": 0.3, "123": 0.4})
    assert seeds["mean"] == pytest.approx(0.3)
    assert seeds["sample_std"] == pytest.approx(0.1)
    assert seeds["n"] == 3


def test_forged_metric_summary_rejected(unit):
    path = unit[0] / "metrics.json"
    value = json.loads(path.read_text())
    value["entity_set"]["f1"] = 0.999
    atomic_json(path, value)
    with pytest.raises(ValueError, match="Raw metrics disagree"):
        report.audit_unit(report.Reader(), *unit)


def test_missing_raw_evidence_rejected(unit):
    (unit[0] / "predictions.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        report.audit_unit(report.Reader(), *unit)


def test_incomplete_predictions_rejected(unit):
    path = unit[0] / "predictions.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="Incomplete or extra"):
        report.audit_unit(report.Reader(), *unit)


def test_raw_parser_fabrication_rejected_even_with_matching_metrics(unit):
    path = unit[0] / "predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]["parsed_prediction"] = rows[1]["gold_entities"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    atomic_json(unit[0] / "metrics.json", compute_span_metrics(rows, ["person"]))
    with pytest.raises(ValueError, match="Raw generation/parser disagreement"):
        report.audit_unit(report.Reader(), *unit)


def test_test_split_cannot_be_summarized_as_dev(unit):
    path = unit[0] / "eval_config.json"
    value = json.loads(path.read_text())
    value["identity"]["split"] = "test"
    atomic_json(path, value)
    identity = {**unit[4], "split": "test"}
    with pytest.raises(ValueError, match="Only development"):
        report.audit_unit(report.Reader(), *unit[:4], identity, unit[5])


def test_incomplete_status_never_looks_complete():
    output = report.markdown({"status": "incomplete", "missing": "/tmp/missing.json"})
    assert "未完成" in output
    assert "完整开发集推理" not in output


def test_numerical_summary_requires_per_module_evidence(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("# synthetic numerical witness fixture\n")
    comparison = {"passed": True, "max_absolute": 0.0, "max_relative_frobenius": 0.0,
                  "tolerance_relative": 1e-6,
                  "per_module": {"q": {"max_absolute": 0.0, "relative_frobenius": 0.0}}}
    witness = {"status": "passed", "source_count": 5, "module_count": 1, "module_order": ["q"],
        "drop_rate": 0.0, "lambda_mean": 1.0, "scaling_coefficient": 0.2,
        "official_calls": {"mask_merging": 1, "task_arithmetic_p0_witness": 1},
        "rng_replay_matches": True, "native_rng_after_sha256": "rng", "replay_rng_after_sha256": "rng",
        "upstream": {"git_clean": True, "path": str(tmp_path),
                     "file_sha256": {"source.py": file_hash(source)},
                     "imported_module_paths": {"official": str(source)}},
        "same_mask_reference": comparison, "p0_task_arithmetic": deepcopy(comparison)}
    spec = {"drop_rate": 0.0, "lambda_mean": 1.0, "official_scaling": 0.2}
    report.audit_numerical(report.Reader(), witness, spec, 5)
    witness["same_mask_reference"]["per_module"]["q"]["relative_frobenius"] = 0.1
    with pytest.raises(ValueError, match="aggregate differs"):
        report.audit_numerical(report.Reader(), witness, spec, 5)
