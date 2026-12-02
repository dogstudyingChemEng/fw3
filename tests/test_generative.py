import json
from types import SimpleNamespace

import pytest
import torch

from scfc_lora.data import Entity, Example
from scfc_lora.entity_set_metrics import compute_entity_set_metrics
from scfc_lora.generative_full import ensure_empty_output_dir
from scfc_lora.generative import (
    GenerativeLoRAExtractor,
    build_features,
    build_prompt,
    build_sequence,
    build_target_json,
    parse_entities_json,
)


def test_target_json_single_multiple_and_empty_entities():
    one = Example("Alice met Bob.", [Entity("Alice", "person", 0, 5)], "scene")
    many = Example(
        "Alice met Bob.",
        [Entity("Bob", "person", 10, 13), Entity("Alice", "person", 0, 5)],
        "scene",
    )
    empty = Example("Nothing here.", [], "scene")

    assert build_target_json(one) == '{"entities":[{"text":"Alice","type":"person"}]}'
    assert build_target_json(many) == (
        '{"entities":[{"text":"Alice","type":"person"},{"text":"Bob","type":"person"}]}'
    )
    assert build_target_json(empty) == '{"entities":[]}'


def test_schema_conditioned_prompt_contains_types_text_and_format_without_scene():
    prompt = build_prompt("Alice met Bob.", ["per", "loc", "org", "misc"])
    assert "Alice met Bob." in prompt
    assert "per, loc, org, misc" in prompt
    assert '{"entities":[{"text":"...","type":"..."}]}' in prompt
    assert "You are an expert in named entity recognition." in prompt
    assert "Answer:" in prompt
    assert "scene" not in prompt.lower()
    assert "schema" not in prompt.lower()
    assert "conll2003" not in prompt.lower()


class CaptureTokenizer:
    eos_token_id = 99
    pad_token_id = 0
    padding_side = "right"

    def __init__(self):
        self.scalar_texts = []
        self.batch_texts = []

    def __call__(self, text, add_special_tokens=False, padding=False, truncation=False, return_tensors=None):
        if isinstance(text, (list, tuple)):
            self.batch_texts = list(text)
            rows = [[index + 1] for index in range(len(text))]
            result = {"input_ids": torch.tensor(rows, dtype=torch.long), "attention_mask": torch.ones((len(rows), 1), dtype=torch.long)}
            return result
        self.scalar_texts.append(text)
        return {"input_ids": [1, 2]}

    def decode(self, token_ids, skip_special_tokens=True):
        return ""


class CaptureModel:
    def eval(self):
        return self

    def generate(self, input_ids, attention_mask, **kwargs):
        suffix = torch.full((input_ids.shape[0], 1), 99, dtype=torch.long)
        return torch.cat([input_ids.cpu(), suffix], dim=1)


def test_training_single_and_batch_paths_share_exact_prompt():
    types = ["per", "loc", "org", "misc"]
    example = Example("Alice met Bob.", [Entity("Alice", "per", 0, 5)], "conll2003")
    tokenizer = CaptureTokenizer()
    build_features(example, tokenizer, types, max_length=100)
    training_prompt = tokenizer.scalar_texts[0]
    expected = build_prompt(example.text, types)
    assert training_prompt == expected

    extractor = SimpleNamespace(tokenizer=tokenizer, device=torch.device("cpu"))
    model = CaptureModel()
    tokenizer.scalar_texts.clear()
    GenerativeLoRAExtractor.generate_text(extractor, model, example.text, types)
    assert tokenizer.scalar_texts == [expected]

    tokenizer.batch_texts.clear()
    texts = [example.text, "Bob arrived."]
    GenerativeLoRAExtractor.generate_batch_texts(extractor, model, texts, types)
    assert tokenizer.batch_texts == [build_prompt(text, types) for text in texts]
    assert tokenizer.batch_texts != texts


def test_prompt_labels_are_masked_and_output_eos_is_trained():
    input_ids, labels = build_sequence([11, 12, 13], [21, 22], eos_token_id=99)
    assert input_ids == [11, 12, 13, 21, 22, 99]
    assert labels[:3] == [-100, -100, -100]
    assert labels[3:] == [21, 22, 99]


def test_valid_json_returns_entities_and_invalid_json_has_explicit_error():
    raw = '{"entities":[{"text":"Alice","type":"person"}]}'
    assert parse_entities_json(raw) == [{"text": "Alice", "type": "person"}]
    with pytest.raises(ValueError, match="invalid entity JSON"):
        parse_entities_json("not json")
    with pytest.raises(ValueError, match="'entities' must be a list"):
        parse_entities_json(json.dumps({"entities": {}}))


def test_entity_set_audit_deduplicates_and_keeps_invalid_predictions():
    rows = [
        {
            "text": "Alice met Bob.",
            "gold_entities": [
                {"text": "Alice", "type": "per"},
                {"text": "Alice", "type": "per"},
                {"text": "Bob", "type": "loc"},
            ],
            "parsed_prediction": [
                {"text": "Alice", "type": "per"},
                {"text": "Alice", "type": "per"},
                {"text": "Ghost", "type": "illegal"},
            ],
        },
        {
            "text": "Carol.",
            "gold_entities": [{"text": "Carol", "type": "org"}],
            "parsed_prediction": None,
        },
        {"text": "Nothing.", "gold_entities": [], "parsed_prediction": []},
        {
            "text": "Eve.",
            "gold_entities": [{"text": "Eve", "type": "per"}],
            "parsed_prediction": [{"text": "NotInText", "type": "per"}],
        },
    ]
    metrics = compute_entity_set_metrics(rows, schema_types=["per", "loc", "org"])
    assert metrics["samples"] == 4
    assert metrics["entity_set"]["tp"] == 1
    assert metrics["entity_set"]["fp"] == 2
    assert metrics["entity_set"]["fn"] == 3
    assert metrics["entity_set"]["entity_set_precision"] == pytest.approx(1 / 3)
    assert metrics["entity_set"]["entity_set_recall"] == pytest.approx(1 / 4)
    assert metrics["entity_set"]["entity_set_f1"] == pytest.approx(2 / 7)
    assert metrics["per_type"]["per"]["tp"] == 1
    assert metrics["per_type"]["per"]["fp"] == 1
    assert metrics["per_type"]["per"]["fn"] == 1
    assert metrics["per_type"]["loc"]["fn"] == 1
    assert metrics["per_type"]["org"]["fn"] == 1
    assert metrics["per_type"]["illegal"]["fp"] == 1


def test_nonempty_full_run_output_directory_is_rejected(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    (output_dir / "existing.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        ensure_empty_output_dir(output_dir)
