"""CPU-only tests for the composable adapter engine, router and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from scfc_lora.composed_training import TrainConfig, train_composed
from scfc_lora.evaluation_engine import aggregate_metrics, evaluate_examples, route_representations
from scfc_lora.generative import collate_features
from scfc_lora.generative_span import build_span_features
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.scene_router import SceneRouter, build_router, masked_mean
from scfc_lora.span_data import SpanEntity, SpanExample
from scfc_lora.span_prompt import build_span_prompt

MODEL = "/home/kanghouyu/models/Llama-3.2-1B"


@pytest.fixture(scope="module")
def tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


@pytest.fixture()
def composed(tokenizer):
    torch.manual_seed(7)
    config = LlamaConfig(
        vocab_size=128256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(config)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.eval()
    return ComposedLM(model, tokenizer, "cpu")


def _base_logits(composed, text: str):
    ids = composed.tokenizer(text, add_special_tokens=False, return_tensors="pt")
    with torch.no_grad():
        return composed.model(**ids).logits


def test_injection_covers_every_q_and_v(composed):
    assert len(composed.modules) == 4
    assert all(key.endswith("q_proj") or key.endswith("v_proj") for key in composed.modules)


def test_zero_gate_matches_base(composed):
    text = "A short sentence used to test adapter gating."
    base = _base_logits(composed, text)
    composed.add_lora("probe")
    with torch.no_grad():
        for module in composed.modules.values():
            module.slots["probe"].B.normal_(0, 0.1)
    composed.set_gate("probe", 1.0)
    with torch.no_grad():
        active = composed.model(**composed.tokenizer(text, add_special_tokens=False, return_tensors="pt")).logits
    assert not torch.allclose(base, active)
    composed.set_gate("probe", 0.0)
    with torch.no_grad():
        gated = composed.model(**composed.tokenizer(text, add_special_tokens=False, return_tensors="pt")).logits
    assert torch.allclose(base, gated, atol=1e-6)


def test_basis_equals_full_svd_delta(composed):
    composed.add_lora("lora", r=4, alpha=4, dropout=0.0)
    atoms = {}
    for key in composed.module_keys():
        delta = composed.delta(key, ["lora"])
        u, s, vh = torch.linalg.svd(delta, full_matrices=False)
        atoms[key] = (u[:, :4], vh[:4, :], s[:4])
    composed.add_basis("basis", atoms)
    for key in composed.module_keys():
        assert torch.allclose(composed.delta(key, ["lora"]), composed.delta(key, ["basis"]), atol=1e-4)


def test_matrix_basis_delta(composed):
    atoms = {}
    for key, module in composed.modules.items():
        torch.manual_seed(len(key))
        c = torch.randn(3, 3)
        u = torch.linalg.qr(torch.randn(module.out_features, 3))[0]
        vh = torch.linalg.qr(torch.randn(module.in_features, 3))[0].T
        atoms[key] = (u, vh, c)
    composed.add_matrix_basis("matrix", atoms)
    for key in composed.module_keys():
        u, vh, c = atoms[key]
        assert torch.allclose(composed.delta(key, ["matrix"]), u @ c @ vh, atol=1e-4)


def test_per_example_gating_matches_individual_forward(composed):
    composed.add_lora("a", r=2, alpha=2, dropout=0.0)
    composed.add_lora("b", r=2, alpha=2, dropout=0.0)
    texts = ["First example text .", "Second example text ."]
    ids = composed.tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
    composed.set_gate("a", torch.tensor([1.0, 0.0]))
    composed.set_gate("b", torch.tensor([0.0, 1.0]))
    with torch.no_grad():
        mixed = composed.model(**ids).logits
    composed.set_gate("a", 1.0)
    composed.set_gate("b", 0.0)
    with torch.no_grad():
        only_a = composed.model(**ids).logits
    composed.set_gate("a", 0.0)
    composed.set_gate("b", 1.0)
    with torch.no_grad():
        only_b = composed.model(**ids).logits
    assert torch.allclose(mixed[0], only_a[0], atol=1e-6)
    assert torch.allclose(mixed[1], only_b[1], atol=1e-6)


def test_state_clone_restore(composed):
    composed.add_lora("s", r=2, alpha=2, dropout=0.0)
    state = composed.clone_state()
    with torch.no_grad():
        for module in composed.modules.values():
            module.slots["s"].B.add_(1.0)
    composed.restore_state(state)
    restored = composed.clone_state()
    for key in state:
        assert torch.equal(state[key], restored[key])


def test_peft_roundtrip(composed, tmp_path):
    composed.add_lora("s", r=4, alpha=8, dropout=0.0)
    with torch.no_grad():
        for module in composed.modules.values():
            module.slots["s"].B.normal_(0, 0.1)
    deltas = composed.deltas(["s"])
    composed.save_peft(tmp_path / "adapter", ["s"], base_model_name=MODEL)
    tensors = ComposedLM.load_peft_tensors(tmp_path / "adapter")
    for key, delta in deltas.items():
        a, b, scale = tensors[key]
        assert torch.allclose(b @ a * scale, delta, atol=5e-3, rtol=1e-3)


def test_generate_score_hidden_mean(composed):
    composed.add_lora("s", r=2, alpha=2, dropout=0.0)
    composed.set_gate("s", 1.0)
    generations = composed.generate_batch([build_span_prompt("Alpha beta .")], max_new_tokens=4, batch_size=1)
    assert len(generations) == 1 and "generated_token_ids" in generations[0]
    scores = composed.score_generated([build_span_prompt("Alpha beta .")], [generations[0]["generated_token_ids"]])
    assert len(scores[0]) == len(generations[0]["generated_token_ids"])
    with_lp = composed.generate_batch([build_span_prompt("Alpha beta .")], max_new_tokens=4, batch_size=1, return_token_logprobs=True)
    assert len(with_lp[0]["token_logprobs"]) == len(with_lp[0]["generated_token_ids"])
    assert all(abs(a - b) < 1e-4 for a, b in zip(with_lp[0]["token_logprobs"], scores[0]))
    reps, truncated = composed.extract_hidden_mean(["Alpha beta .", "Gamma delta ."])
    assert reps.shape == (2, 64)
    assert truncated == [0, 0]


def test_scene_router_mean_then_normalize_and_matrix_topk():
    router = SceneRouter()
    router.register("x", torch.tensor([[3.0, 0.0], [1.0, 0.0]]))
    router.register("y", torch.tensor([[0.0, 1.0]]))
    assert torch.allclose(router.prototypes["x"].tensor, torch.tensor([1.0, 0.0]))
    reps = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    routes = route_representations(router, reps, k=2)
    assert routes[0][0][0] == "x" and routes[1][0][0] == "y"
    probs = router.probabilities(torch.tensor([1.0, 0.0]))
    assert abs(sum(probs.values()) - 1.0) < 1e-6


def test_build_router_with_composed(composed):
    router, stats = build_router(
        composed,
        {"a": ["First short text .", "Second short text ."], "b": ["Different words here ."]},
        batch_size=2,
    )
    assert set(router.prototypes) == {"a", "b"}
    assert stats["scenes"]["a"]["train_samples"] == 2


def test_aggregate_metrics_macro_and_micro():
    per_scene = {
        "a": {
            "span_multiset": {"tp": 2, "fp": 1, "fn": 1, "precision": 2 / 3, "recall": 2 / 3, "f1": 2 / 3},
            "entity_set": {"tp": 2, "fp": 1, "fn": 1, "precision": 0, "recall": 0, "f1": 2 / 3},
        },
        "b": {
            "span_multiset": {"tp": 1, "fp": 3, "fn": 0, "precision": 0.25, "recall": 1.0, "f1": 0.4},
            "entity_set": {"tp": 1, "fp": 3, "fn": 0, "precision": 0, "recall": 0, "f1": 0.4},
        },
    }
    out = aggregate_metrics(per_scene)
    assert out["macro_span_f1"] == pytest.approx((2 / 3 + 0.4) / 2)
    assert out["micro_span"]["tp"] == 3 and out["micro_span"]["fp"] == 4 and out["micro_span"]["fn"] == 1


def test_composed_training_loop_records_early_stopping(composed, tokenizer, tmp_path):
    example = SpanExample(
        "e1",
        ("Alpha", "beta", "."),
        "Alpha beta .",
        (SpanEntity("Alpha", "T", 0, 1),),
        "scene",
    )
    features = [build_span_features(example, tokenizer, 512)]
    features[0]["scene_id"] = "scene"
    composed.add_lora("shared", r=2, alpha=2, dropout=0.0)
    composed.add_lora("scene_scene", r=2, alpha=2, dropout=0.0)

    def gate_builder(scenes, size, device):
        return {"shared": 1.0, "scene_scene": 1.0}

    calls = {"n": 0}

    def eval_fn(epoch):
        calls["n"] += 1
        score = 0.10 * calls["n"]
        return {"macro_span_f1": score, "micro_span": {"f1": score}, "prediction_paths": {}}

    config = TrainConfig(min_epochs=2, max_epochs=4, patience=1, min_delta=0.001, batch_size=1)
    metrics = train_composed(
        composed,
        features,
        ["shared", "scene_scene"],
        gate_builder,
        eval_fn,
        config,
        tmp_path,
        phase_name="p",
    )
    assert metrics["epochs_run"] == 4
    assert metrics["best_epoch"] == 4
    assert (tmp_path / "p_best_state.pt").exists()
    assert (tmp_path / "p_checkpoint-epoch1" / "state.pt").exists()


def _make_adapter(composed, path, seed, r=4):
    torch.manual_seed(seed)
    composed.add_lora(f"tmp_{seed}", r=r, alpha=r, dropout=0.0)
    with torch.no_grad():
        for module in composed.modules.values():
            module.slots[f"tmp_{seed}"].B.normal_(0, 0.05)
    composed.save_peft(path, [f"tmp_{seed}"], base_model_name=MODEL)
    return path


def test_adapter_delta_keys_are_normalized(tokenizer):
    from scfc_lora.shared_baseline import adapter_deltas

    composed = ComposedLM(LlamaForCausalLM(LlamaConfig(vocab_size=128256, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)), tokenizer, "cpu")
    path = _make_adapter(composed, Path("/tmp") / "scfc_test_adapter_norm", 11)
    deltas = adapter_deltas(path)
    assert set(deltas) == set(composed.module_keys())
    assert all(not key.startswith("base_model.") for key in deltas)


def test_d003_first_scene_equals_temporary_lora(tokenizer, tmp_path):
    from scfc_lora.shared_baseline import adapter_deltas, build_d003

    torch.manual_seed(1)
    config = LlamaConfig(vocab_size=128256, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    model_a = LlamaForCausalLM(config)
    for p in model_a.parameters():
        p.requires_grad = False
    composed_a = ComposedLM(model_a, tokenizer, "cpu")
    adapter = _make_adapter(composed_a, tmp_path / "first", 5, r=4)
    expected = adapter_deltas(adapter)

    torch.manual_seed(1)
    model_b = LlamaForCausalLM(config)
    for p in model_b.parameters():
        p.requires_grad = False
    composed_b = ComposedLM(model_b, tokenizer, "cpu")
    info = build_d003(composed_b, ["s1", "s2"], adapter)
    for key in composed_b.module_keys():
        actual = composed_b.delta(key, ["d003_coeff_s1"])
        assert torch.allclose(actual, expected[key], atol=1e-4), key
    assert info["shared_atom_bytes"] > 0


def test_share_static_reconstructs_scene_deltas(tokenizer, tmp_path):
    from scfc_lora.shared_baseline import adapter_deltas, build_share_static

    torch.manual_seed(3)
    config = LlamaConfig(vocab_size=128256, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    model = LlamaForCausalLM(config)
    for p in model.parameters():
        p.requires_grad = False
    composed = ComposedLM(model, tokenizer, "cpu")
    scenes = ["a", "b", "c"]
    adapters = {scene: _make_adapter(composed, tmp_path / scene, index + 20, r=2) for index, scene in enumerate(scenes)}
    expected = {scene: adapter_deltas(path) for scene, path in adapters.items()}
    slots, components = build_share_static(composed, scenes, adapters, rank=8)
    for scene in scenes:
        for key in composed.module_keys():
            actual = composed.delta(key, slots[scene])
            rel = float((actual - expected[scene][key]).norm() / expected[scene][key].norm().clamp_min(1e-12))
            # Three rank-2 adapters stack to rank <= 6, inside the rank-8 basis,
            # so the float64 pseudo-inverse reconstruction is exact.
            assert rel < 1e-3, (scene, key, rel)
    assert components["shared_basis_bytes"] > 0 and components["scene_coefficient_bytes"] > 0
    assert components["pseudo_inverse_dtype"] == "float64"


def test_kmerge_offline_is_deterministic_and_covers_scenes():
    from scfc_lora.shared_baseline import kmerge_offline_experts

    scenes = ["a", "b", "c", "d"]
    protos = {scene: torch.tensor(vec, dtype=torch.float32) for scene, vec in zip(scenes, ([1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0.1, 0.9, 0]))}
    counts = {scene: 10 for scene in scenes}
    log1, log2 = [], []
    first = kmerge_offline_experts(scenes, protos, counts, k=2, log=log1)
    second = kmerge_offline_experts(scenes, protos, counts, k=2, log=log2)
    assert len(first) == 2
    assert sorted(sum((expert.members for expert in first), [])) == scenes
    assert [expert.members for expert in first] == [expert.members for expert in second]
    assert log1 == log2
    assert sum(sum(expert.weights.values()) for expert in first) == pytest.approx(2.0)


def test_kmerge_stream_add_then_merge():
    from scfc_lora.shared_baseline import kmerge_stream_experts

    scenes = ["a", "b", "c"]
    protos = {"a": torch.tensor([1.0, 0.0]), "b": torch.tensor([0.0, 1.0]), "c": torch.tensor([0.9, 0.1])}
    counts = {scene: 5 for scene in scenes}
    log = []
    experts = kmerge_stream_experts(scenes, protos, counts, k=2, log=log)
    assert len(experts) == 2
    assert any(event["event"] == "add_slot" for event in log)
    assert any(event["event"] == "merge_into_slot" for event in log)
    merged = next(expert for event in log if event["event"] == "merge_into_slot" for expert in experts if set(expert.members) >= set(event["slot_members"]) | {event["scene"]})
    assert merged.history_count >= 2
