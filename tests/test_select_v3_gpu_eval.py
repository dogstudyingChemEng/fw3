from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scfc_select_v3 import gpu_evaluate as gpu


class FakeComposed:
    def __init__(self, maximum_batch: int = 2) -> None:
        self.model = torch.nn.Dropout(.5)
        self.device = torch.device("cpu")
        self.maximum_batch = maximum_batch
        self.calls: list[tuple[list[str], int]] = []
        self.removed: list[str] = []

    def activate(self, slots):
        self.slots = list(slots)

    def remove_slot(self, slot):
        self.removed.append(slot)

    def generate_batch(self, prompts, *, batch_size, **kwargs):
        assert not self.model.training
        self.calls.append((list(prompts), batch_size))
        if batch_size > self.maximum_batch:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return [{"raw_text": "[]", "generated_tokens": 1, "hit_max_new_tokens": False,
                 "prompt": prompt} for prompt in prompts]


@pytest.fixture
def evaluator(tmp_path: Path, monkeypatch):
    examples = tmp_path / "dev.jsonl"
    examples.write_text("".join(json.dumps({"id": str(index), "tokens": [str(index)], "entities": []}) + "\n"
                                for index in range(7)))
    schema = tmp_path / "schema.json"
    schema.write_text("{}")
    monkeypatch.setitem(gpu.SCENES, "s", {"dev": str(examples), "test": str(examples), "max_new_tokens": 4})
    monkeypatch.setattr(gpu, "SCHEMA_PATH", schema)
    monkeypatch.setattr(gpu, "scene_types", lambda scene: ["entity"])
    monkeypatch.setattr(gpu, "install_deltas", lambda *args: None)
    monkeypatch.setattr(gpu, "install_adapter_exact", lambda *args: None)
    composed = FakeComposed()
    return gpu.GPUEvaluator(tmp_path / "run", device="cpu", batch_size=8,
                            composed=composed, progress_every_batches=0)


def test_adaptive_oom_preserves_order_and_propagates_non_oom():
    composed = FakeComposed()
    wrapper = gpu.AdaptiveComposed(composed, 8)
    prompts = [f"prompt-{index}" for index in range(7)]
    output = wrapper.generate_batch(prompts, batch_size=8, max_new_tokens=4)
    assert [item["prompt"] for item in output] == prompts
    assert wrapper.effective_batch_size == 1
    assert wrapper.oom_retries == [{"from_batch_size": 7, "to_batch_size": 3},
                                   {"from_batch_size": 3, "to_batch_size": 1}]

    def fail(*args, **kwargs):
        raise RuntimeError("bad model state")
    composed.generate_batch = fail
    with pytest.raises(RuntimeError, match="bad model state"):
        wrapper.generate_batch(["x"], max_new_tokens=4)


def test_oom_at_minimum_batch_is_not_silently_ignored():
    composed = FakeComposed(maximum_batch=0)
    with pytest.raises(torch.OutOfMemoryError):
        gpu.AdaptiveComposed(composed, 1).generate_batch(["x"], max_new_tokens=4)


def test_gpu_batch_recommendation_uses_device_memory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=40 * 1024**3))
    assert gpu.recommended_batch_size("cuda:0") == 128
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=80 * 1024**3))
    assert gpu.recommended_batch_size("cuda:0") == 256
    assert gpu.recommended_batch_size("cpu") == 32


def test_predictions_are_unique_complete_and_content_cached(evaluator):
    payload = {"m": torch.tensor([1., 2.])}
    first = evaluator.evaluate_deltas("s", payload, subset=True, subset_size=4, cache_key="candidate-1")
    assert first["evaluated_samples"] == 4
    assert first["effective_batch_size"] == 2
    assert first["oom_retries"] == [{"from_batch_size": 4, "to_batch_size": 2}]
    rows = [json.loads(line) for line in Path(first["prediction_path"]).read_text().splitlines()]
    assert [row["example_id"] for row in rows] == ["0", "1", "3", "5"]
    assert not list(Path(first["prediction_path"]).parent.glob("*.partial.jsonl"))
    calls = len(evaluator.composed.calls)
    reused = evaluator.evaluate_deltas("s", {"m": payload["m"].clone()}, subset=True, subset_size=4,
                                       cache_key="different-candidate-id")
    assert reused["cache_hit"]
    assert len(evaluator.composed.calls) == calls
    assert reused["prediction_path"] == first["prediction_path"]
    changed = evaluator.evaluate_deltas("s", {"m": torch.tensor([1., 3.])}, subset=True, subset_size=4,
                                        cache_key="candidate-1")
    assert changed["prediction_path"] != first["prediction_path"]
    assert Path(first["prediction_path"]).exists()
    full = evaluator.evaluate_deltas("s", payload, subset=False, subset_size=None)
    assert full["evaluated_samples"] == 7
    assert full["prediction_path"] != first["prediction_path"]


def test_old_binding_uses_actual_payload_and_keeps_screen_full_separate(evaluator, tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"model")
    (adapter / "adapter_config.json").write_text("{}")
    binding = {"family": "D", "full_adapter": str(adapter)}
    evaluator.set_binding_resolver(lambda scene: binding, lambda scene, binding: {"m": torch.ones(1)})
    screen = evaluator.evaluate_old("s", subset=True, subset_size=4)
    full = evaluator.evaluate_old("s", subset=False, subset_size=None)
    assert (screen["evaluated_samples"], full["evaluated_samples"]) == (4, 7)
    assert evaluator.evaluate_old("s", subset=True, subset_size=4)["cache_hit"]
    (adapter / "adapter_model.safetensors").write_bytes(b"new-model")
    changed = evaluator.evaluate_old("s", subset=True, subset_size=4)
    assert not changed["cache_hit"]
    assert changed["prediction_path"] != screen["prediction_path"]
    binding.update(family="A", full_adapter=None)
    shared = evaluator.evaluate_old("s", subset=True, subset_size=4)
    assert shared["cache_identity"]["representation"] == "dense_delta"


def test_content_hash_and_test_freeze(evaluator):
    tensor = torch.ones(3, dtype=torch.bfloat16)
    assert gpu.content_digest({"x": tensor}) == gpu.content_digest({"x": tensor.clone()})
    with pytest.raises(RuntimeError, match="test evaluation is disabled"):
        evaluator.evaluate_deltas("s", {"x": tensor}, split="test")
    assert not evaluator.composed.calls
