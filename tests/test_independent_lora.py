"""Stage-2 independent_lora module tests.

These tests use the real local LLaMA base model because the invariants concern
the PEFT adapter structure itself.  They do not train a full run.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scfc_lora.generative_span import SpanGenerativeLoRAExtractor
from scfc_lora.independent_lora import (
    IndependentConfig,
    build_model,
    build_training_features,
    load_scene,
    schema_types,
    trainable_parameter_count,
)


MODEL = "/home/kanghouyu/models/Llama-3.2-1B"
CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="requires CUDA for the local LLaMA base model")


@pytest.fixture(scope="module")
def extractor():
    return SpanGenerativeLoRAExtractor(MODEL, "cuda", "bfloat16", True)


def test_only_seed_differs_between_three_configs():
    configs = [IndependentConfig(seed=s) for s in (13, 42, 123)]
    payloads = [json.loads(json.dumps(config.__dict__)) for config in configs]
    for payload in payloads:
        payload.pop("seed")
    assert payloads[0] == payloads[1] == payloads[2]
    assert [c.seed for c in configs] == [13, 42, 123]


def test_base_and_lm_head_frozen_trainable_is_lora_only(extractor):
    model, trainable = build_model(extractor)
    names = [name for name, _ in trainable]
    assert names and all("lora_" in name for name in names)
    assert not any("lm_head" in name for name in names)
    frozen = [name for name, p in model.named_parameters() if not p.requires_grad]
    assert any("embed_tokens" in name for name in frozen)
    # LLaMA-3.2 ties lm_head.weight to embed_tokens.weight, so the tied head is
    # frozen through the shared frozen embedding matrix and is not listed twice.
    head = model.base_model.model.lm_head.weight
    embedding = model.base_model.model.model.embed_tokens.weight
    assert head.data_ptr() == embedding.data_ptr()
    assert not embedding.requires_grad
    assert trainable_parameter_count(model) == 851968
    del model
    torch.cuda.empty_cache()


def _randomize_adapter(model, seed: int) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator).to(parameter.dtype))


def _adapter_tensors(model):
    return {name: p.detach().float().cpu() for name, p in model.named_parameters() if "lora_" in name}


def test_adapter_isolation_and_reload_identity(extractor, tmp_path):
    model_a, _ = build_model(extractor)
    _randomize_adapter(model_a, 101)
    path_a = tmp_path / "a"
    model_a.save_pretrained(path_a)
    tensors_a = _adapter_tensors(model_a)
    del model_a
    torch.cuda.empty_cache()

    model_b, _ = build_model(extractor)
    _randomize_adapter(model_b, 202)
    path_b = tmp_path / "b"
    model_b.save_pretrained(path_b)
    tensors_b = _adapter_tensors(model_b)
    del model_b
    torch.cuda.empty_cache()

    assert set(tensors_a) == set(tensors_b)
    assert any(not torch.equal(tensors_a[k], tensors_b[k]) for k in tensors_a)

    loaded_a = extractor.load_adapter(path_a)
    loaded_a_tensors = _adapter_tensors(loaded_a)
    for key, value in tensors_a.items():
        assert torch.equal(loaded_a_tensors[key], value), key
    del loaded_a
    torch.cuda.empty_cache()

    loaded_b = extractor.load_adapter(path_b)
    loaded_b_tensors = _adapter_tensors(loaded_b)
    for key, value in tensors_b.items():
        assert torch.equal(loaded_b_tensors[key], value), key
    del loaded_b
    torch.cuda.empty_cache()


def test_save_reload_greedy_generation_is_deterministic(extractor, tmp_path):
    model, _ = build_model(extractor)
    _randomize_adapter(model, 303)
    adapter_dir = tmp_path / "adapter"
    model.save_pretrained(adapter_dir)
    texts = ["Alpha beta gamma .", "A short second text for generation ."]
    first = extractor.generate_batch_texts(model, texts, max_new_tokens=12)
    del model
    torch.cuda.empty_cache()
    reloaded = extractor.load_adapter(adapter_dir)
    second = extractor.generate_batch_texts(reloaded, texts, max_new_tokens=12)
    assert first == second
    assert [row["generated_tokens"] for row in first] == [row["generated_tokens"] for row in second]
    del reloaded
    torch.cuda.empty_cache()


def test_run_independent_end_to_end_smoke(tmp_path):
    from scfc_lora.independent_lora import run_independent

    target = tmp_path / "run"
    config = IndependentConfig(seed=13, min_epochs=3, max_epochs=3, patience=2)
    evaluation = run_independent(
        "scierc",
        target,
        config,
        run_id="test-smoke",
        dependency_closure={"independent_lora": "test"},
        limit=4,
        no_test=True,
    )
    assert evaluation["status"].startswith("complete")
    assert evaluation["train"]["epochs_run"] >= 3
    assert (target / "dev_predictions.jsonl").exists()
    assert (target / "best_adapter" / "adapter_model.safetensors").exists()
    assert evaluation["costs"]["deployment_persistent_bytes"] > 0
    with pytest.raises(FileExistsError):
        run_independent(
            "scierc",
            target,
            config,
            run_id="test-smoke-2",
            dependency_closure={},
            limit=2,
            no_test=True,
        )


def test_feature_builder_never_truncates_target_and_records_skips(extractor):
    _, dev, _ = load_scene("scierc", limit=4)
    features, skipped = build_training_features(dev, extractor.tokenizer, max_length=1)
    assert len(features) + len(skipped) == 4
    assert all("exceeds max_length" in item["reason"] for item in skipped)
    features2, skipped2 = build_training_features(dev, extractor.tokenizer, max_length=512)
    assert len(skipped2) == 0 and len(features2) == 4
    for feature in features2:
        target_ids = feature["input_ids"][feature["prompt_length"] :]
        assert feature["labels"][: feature["prompt_length"]] == [-100] * feature["prompt_length"]
        assert feature["labels"][feature["prompt_length"] :] == target_ids
        assert target_ids[-1] == extractor.tokenizer.eos_token_id
    assert schema_types("scierc")
