import json
from pathlib import Path

import pytest

from scfc_lora.span_data import SpanEntity, SpanExample, has_overlap, load_span_examples
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.span_prompt import build_span_prompt, build_span_target, parse_span_json


def test_normalized_loader_preserves_nested_overlap():
    examples = load_span_examples("data_repaired/normalized/scierc/train.jsonl", "scierc")
    nested = next(example for example in examples if has_overlap(example))
    assert nested.example_id == "CVPR_2003_18_abs-2"
    assert len(nested.entities) == 4
    assert {entity.type for entity in nested.entities} >= {"Task", "Method"}


def test_prompt_free_span_prompt_has_no_schema_or_scene():
    prompt = build_span_prompt("Alpha beta gamma .")
    assert "Alpha beta gamma ." in prompt
    assert "start_token" in prompt and "end_token" in prompt
    assert "schema" not in prompt.lower()
    assert "scierc" not in prompt.lower()
    assert "Generic" not in prompt


def test_span_target_and_parser_are_deterministic():
    example = SpanExample("x", ("x",), "x", (SpanEntity("x", "Task", 0, 1),), "scene")
    target = build_span_target(example)
    assert target == '{"entities":[{"text":"x","type":"Task","start_token":0,"end_token":1}]}'
    assert parse_span_json(target)[0]["end_token"] == 1
    with pytest.raises(ValueError, match="invalid span JSON"):
        parse_span_json("not json")


def test_exact_span_multiset_counts_duplicates_and_invalid_entities_as_fp():
    rows = [
        {
            "text": "a b",
            "token_count": 2,
            "gold_entities": [{"text": "a", "type": "Task", "start_token": 0, "end_token": 1}, {"text": "a", "type": "Task", "start_token": 0, "end_token": 1}],
            "parsed_prediction": [{"text": "a", "type": "Task", "start_token": 0, "end_token": 1}, {"text": "bad", "type": "Task", "start_token": 4, "end_token": 5}],
            "json_syntax_valid": True,
            "json_structure_valid": True,
        }
    ]
    metrics = compute_span_metrics(rows, ["Task"])
    assert metrics["span_multiset"] == {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5}
