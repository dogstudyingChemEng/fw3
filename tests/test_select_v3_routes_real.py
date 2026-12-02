"""Routing tests exercise label-free selection and measured shared conditions."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from scfc_lora.span_data import SpanEntity, SpanExample
from scfc_select_v3 import route_eval


def test_top2_never_chooses_by_gold_or_true_scene():
    candidates = [
        {"routed_scene": "correct", "route_rank": 1, "mean_self_logprob": -2.,
         "gold_f1": 1.0, "true_scene": "correct"},
        {"routed_scene": "wrong", "route_rank": 2, "mean_self_logprob": -.2,
         "gold_f1": 0.0, "true_scene": "correct"},
    ]
    assert route_eval.select_top2(candidates)["routed_scene"] == "wrong"
    candidates[0]["mean_self_logprob"] = -.2
    assert route_eval.select_top2(candidates)["routed_scene"] == "correct"


def test_route_ties_are_deterministic_and_no_parameter_state_enters_route():
    prototypes = {"z": torch.tensor([1., 0.]), "a": torch.tensor([1., 0.])}
    rows = route_eval.routes_from_representations(torch.tensor([[1., 0.]]), prototypes)
    assert [entry["scene"] for entry in rows[0]] == ["a", "z"]
    assert [entry["probability"] for entry in rows[0]] == [.5, .5]


def test_chunked_self_likelihood_matches_full_logits():
    torch.manual_seed(3)
    embedding = torch.nn.Embedding(9, 4)
    head = torch.nn.Linear(4, 9, bias=False)

    class Backbone(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(last_hidden_state=embedding(input_ids))

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, text, **kwargs):
            return {"input_ids": [int(x) for x in text.split()]}

    composed = SimpleNamespace(tokenizer=Tokenizer(), device="cpu",
                               model=SimpleNamespace(model=Backbone(), lm_head=head))
    prompts = ["1 2", "3 4 2"]
    generated = [[3, 5, 6], [6, 1]]
    got = route_eval.mean_generated_logprobs(composed, prompts, generated, batch_size=2, logit_chunk_size=1)
    expected = []
    for prompt, ids in zip(prompts, generated):
        pre = [int(x) for x in prompt.split()]
        logits = head(embedding(torch.tensor(pre + ids))).log_softmax(-1)
        expected.append(float(torch.stack([logits[len(pre) - 1 + index, token]
                                           for index, token in enumerate(ids)]).mean().detach()))
    assert got == pytest.approx(expected, abs=1e-6)


def test_comparison_uses_one_route_table_and_same_examples_for_both_methods(tmp_path, monkeypatch):
    examples = {
        "a": [SpanExample("1", ("One",), "One", (SpanEntity("One", "A", 0, 1),), "a")],
        "b": [SpanExample("1", ("Two",), "Two", (SpanEntity("Two", "B", 0, 1),), "b")],
    }
    monkeypatch.setattr(route_eval, "load_scene_examples", lambda scene, split: examples[scene])
    route_calls = []

    def representations(composed, texts, batch):
        route_calls.append(list(texts))
        return torch.tensor([[1., 0.], [1., 0.]])

    monkeypatch.setattr(route_eval, "_representations", representations)
    active = []
    monkeypatch.setattr(route_eval, "_active_binding",
                        lambda composed, state, scene, adapters: active.append((scene, adapters is not None)) or nullcontext())

    def generate(evaluator, items, scene, schema_types, batch):
        result = []
        for ex in items:
            # b has higher self likelihood for every input; top-2 must choose b
            # even for scene a, where this worsens actual extraction.
            prediction = [{"text": ex.text, "type": scene.upper(), "start_token": 0, "end_token": 1}]
            result.append({"uid": f"{ex.scene_id}:{ex.example_id}", "example_id": ex.example_id,
                           "scene_id": ex.scene_id, "routed_scene": scene, "token_count": 1,
                           "gold_entities": route_eval.gold_entities(ex), "parsed_prediction": prediction,
                           "text": ex.text, "raw_generation": "{}", "json_syntax_valid": True,
                           "json_structure_valid": True, "mean_self_logprob": -.1 if scene == "b" else -1.})
        return result

    monkeypatch.setattr(route_eval, "_generate_rows", generate)
    state = SimpleNamespace(bindings={"a": object(), "b": object()})
    evaluator = SimpleNamespace(batch_size=4, composed=object())
    assets = {"prototypes": {"a": torch.tensor([1., 0.]), "b": torch.tensor([0., 1.])},
              "schema_registry": {"scenes": {"a": {"entity_types": ["A"]}, "b": {"entity_types": ["B"]}}}}
    result = route_eval.evaluate_routing_comparison(
        evaluator=evaluator, state=state, independent_adapters={"a": "aa", "b": "bb"},
        output_dir=tmp_path / "routes", assets=assets, subset_size=2048)
    assert route_calls == [["One", "Two"]]
    assert len(active) == 4
    assert result["methods"]["selected"]["oracle"]["micro_span"]["f1"] == 1.
    assert result["methods"]["selected"]["routed_top1"]["micro_span"]["f1"] == .5
    assert result["methods"]["selected"]["routed_top2"]["micro_span"]["f1"] == .5
    for mode in ("oracle", "routed_top1", "routed_top2"):
        assert result["methods"]["selected"][mode]["samples"] == 2
        assert result["methods"]["independent"][mode]["samples"] == 2
    assert result["top2_policy"]["uses_gold_for_selection"] is False
    assert (tmp_path / "routes" / "routing_results.json").exists()
    with pytest.raises(FileExistsError):
        route_eval.evaluate_routing_comparison(evaluator=evaluator, state=state,
                                              independent_adapters={"a": "aa", "b": "bb"},
                                              output_dir=tmp_path / "routes", assets=assets)


def test_prototype_cache_requires_matching_provenance(tmp_path, monkeypatch):
    import json
    scene = "a"
    source = tmp_path / "old_cache"
    source.mkdir()
    torch.save(torch.tensor([0., 1.]), source / "a.pt")
    # The tensor alone has no model/train provenance and must not be trusted.
    manifest = {"scene_id": scene, "base_model": "test", "train_sha256": "train"}
    monkeypatch.setattr(route_eval, "_prototype_manifest", lambda scene: manifest)
    monkeypatch.setattr(route_eval, "load_scene_examples", lambda scene, split: [SimpleNamespace(text="One")])
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"scenes": {"a": {"entity_types": ["A"]}}}))
    monkeypatch.setattr(route_eval, "SCHEMA_PATH", schema)
    calls = []
    def reps(composed, texts, batch):
        calls.append(texts)
        return torch.tensor([[1., 0.]])
    monkeypatch.setattr(route_eval, "_representations", reps)
    evaluator = SimpleNamespace(composed=object(), batch_size=2)
    first = route_eval.prepare_routing_assets(evaluator, [scene], tmp_path / "new_assets", prototype_source=source)
    assert torch.equal(first["prototypes"][scene], torch.tensor([1., 0.]))
    assert len(calls) == 1
    # A fresh destination may safely reuse the newly written verified cache.
    second = route_eval.prepare_routing_assets(evaluator, [scene], tmp_path / "more_assets",
                                               prototype_source=tmp_path / "new_assets" / "prototype_cache")
    assert torch.equal(second["prototypes"][scene], first["prototypes"][scene])
    assert len(calls) == 1
