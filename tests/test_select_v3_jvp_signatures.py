from __future__ import annotations

import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from scfc_lora.function_signature import SignatureConfig, sparse_project
from scfc_lora.lora_composition import ComposedLM
from scfc_select_v3.jvp_signatures import JVPSignatureBank


class ToyTokenizer:
    eos_token_id = 31
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        return {"input_ids": [1] + [2 + sum(map(ord, word)) % 27 for word in text.split()]}


class ToyAttention(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        q, k, v = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        causal = torch.ones(q.shape[1], q.shape[1], dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(causal, -float("inf"))
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask.bool().unsqueeze(1), -float("inf"))
        probabilities = scores.softmax(-1)
        return self.o_proj(probabilities @ v), probabilities


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = ToyAttention()


class ToyBody(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 8)
        self.layers = nn.ModuleList([ToyLayer()])
        self.raise_after_attention = False

    def forward(self, input_ids, attention_mask=None, **kwargs):
        hidden = self.embed(input_ids)
        for layer in self.layers:
            attention, _ = layer.self_attn(hidden_states=hidden, attention_mask=attention_mask)
            hidden = hidden + attention
        if self.raise_after_attention:
            raise RuntimeError("capture failure")
        return SimpleNamespace(last_hidden_state=hidden)


class ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ToyBody()


@pytest.fixture
def calibration(tmp_path):
    path = tmp_path / "calibration.jsonl"
    path.write_text("".join(json.dumps({"id": index, "text": f"these fixed calibration words describe a test sentence {index}"}) + "\n"
                            for index in range(256)))
    return path


@pytest.fixture
def composed():
    torch.manual_seed(17)
    model = ToyLM().double()
    model.requires_grad_(False)
    return ComposedLM(model, ToyTokenizer(), "cpu")


def make_bank(composed, calibration, tmp_path, **kwargs):
    return JVPSignatureBank(composed, tmp_path / "cache", calibration_path=calibration,
                            config=SignatureConfig(output_dim=16, density_denominator=2),
                            linearization_dtype=torch.float64, calibration_limit=4,
                            text_batch_size=2, **kwargs)


def test_zero_additivity_and_signed_scaling_of_nonlinear_attention(composed, calibration, tmp_path):
    bank = make_bank(composed, calibration, tmp_path)
    module = "model.layers.0.self_attn.q_proj"
    u = torch.randn(8, 8, dtype=torch.float64) * .2
    v = torch.randn(8, 8, dtype=torch.float64) * .2
    directions = torch.stack([u, v, 1.7 * u - .4 * v, torch.zeros_like(u)])
    result = bank.signatures_for_deltas(module, directions, use_cache=False)
    assert result.shape == (4, 64)
    assert torch.count_nonzero(result[3]) == 0
    assert torch.linalg.norm(result[0]) > .01
    torch.testing.assert_close(result[2], 1.7 * result[0] - .4 * result[1], rtol=2e-6, atol=2e-7)
    # The absolute baseline response is nonzero; returning it would fail this test.
    assert bank.response_for_delta(module, u, scale=0).abs().max() > .01


def test_jvp_matches_centered_finite_difference_and_curvature(composed, calibration, tmp_path):
    bank = make_bank(composed, calibration, tmp_path)
    module = "model.layers.0.self_attn.q_proj"
    delta = torch.randn(8, 8, dtype=torch.float64)
    exact = bank.signature_for_delta(module, delta)[:16].numpy()
    errors = []
    for epsilon in (.1, .01, .001):
        plus = bank.response_for_delta(module, delta, scale=epsilon)
        minus = bank.response_for_delta(module, delta, scale=-epsilon)
        approximate = sparse_project((plus - minus) / (2 * epsilon), 0, 0, bank.config)
        errors.append(float(np.linalg.norm(approximate - exact)))
    assert errors[1] < errors[0] / 20
    assert errors[2] < errors[1] / 20
    assert errors[2] / np.linalg.norm(exact) < 2e-5
    value_zero = bank.response_for_delta(module, delta, scale=0)
    value_one = bank.response_for_delta(module, delta, scale=1)
    value_two = bank.response_for_delta(module, delta, scale=2)
    assert torch.linalg.norm(value_two - 2 * value_one + value_zero) > .001


def test_atoms_api_batching_and_default_production_dimensions(composed, calibration, tmp_path):
    bank = make_bank(composed, calibration, tmp_path, direction_batch_size=2)
    module = "model.layers.0.self_attn.v_proj"
    u, vh = torch.randn(8, 3, dtype=torch.float64), torch.randn(3, 8, dtype=torch.float64)
    atoms = bank.atom_signatures(module, u, vh)
    for index in range(3):
        reference = bank.signature_for_delta(module, torch.outer(u[:, index], vh[index]))
        torch.testing.assert_close(atoms[index], reference, rtol=1e-6, atol=1e-6)
    production = JVPSignatureBank(composed, tmp_path / "production", calibration_path=calibration)
    zeros = production.signature_for_delta(module, torch.zeros(8, 8))
    assert zeros.shape == (65536,)
    assert torch.count_nonzero(zeros) == 0
    assert not production._contexts


def test_cache_provenance_rejects_legacy_values_and_base_mutation(composed, calibration, tmp_path):
    bank = make_bank(composed, calibration, tmp_path)
    key = "model.layers.0.self_attn.q_proj"
    delta = torch.randn(8, 8)
    path = bank._cache_path(key, delta)
    assert bank.cached_signature_for_delta(key, delta) is None
    assert not bank._contexts
    result = bank.signature_for_delta(key, delta)
    torch.testing.assert_close(bank.cached_signature_for_delta(key, delta), result)
    payload = torch.load(path, weights_only=True)
    assert payload["provenance"]["semantics"] == "strict_jvp"
    assert payload["provenance"]["calibration_text_count"] == 4
    assert payload["provenance"]["local_linearization_dtype"] == "torch.float64"
    torch.testing.assert_close(bank.signature_for_delta(key, delta), result)
    # A bare tensor from an absolute-response cache must never be accepted.
    torch.save(result, path)
    with pytest.raises(ValueError, match="provenance mismatch"):
        bank.signature_for_delta(key, delta)
    clone = copy.deepcopy(composed)
    with torch.no_grad():
        clone.modules[key].base.weight.add_(.01)
    changed = make_bank(clone, calibration, tmp_path)
    assert changed._cache_path(key, delta) != path
    with torch.no_grad():
        composed.modules[key].base.weight.add_(.01)
    with pytest.raises(RuntimeError, match="base weights changed"):
        bank.signature_for_delta(key, delta)


def test_capture_restores_gates_training_and_removes_hooks_on_failure(composed, calibration, tmp_path):
    key = "model.layers.0.self_attn.q_proj"
    composed.modules[key].gates = {"unused_slot": .75}
    composed.model.train()
    before_training = [module.training for module in composed.model.modules()]
    bank = make_bank(composed, calibration, tmp_path)
    composed.model.model.raise_after_attention = True
    attention = composed.model.model.layers[0].self_attn
    with pytest.raises(RuntimeError, match="capture failure"):
        bank.signature_for_delta(key, torch.ones(8, 8))
    assert composed.modules[key].gates == {"unused_slot": .75}
    assert [module.training for module in composed.model.modules()] == before_training
    assert not attention._forward_pre_hooks
    assert not bank._contexts


def test_tiny_llama_sdpa_rope_grouped_query_has_linear_jvp(calibration, tmp_path):
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                                       num_attention_heads=4, num_key_value_heads=2, vocab_size=32,
                                       max_position_embeddings=64, attention_dropout=0.)
    config._attn_implementation = "sdpa"
    model = transformers.LlamaForCausalLM(config).double().eval()
    model.requires_grad_(False)
    composed = ComposedLM(model, ToyTokenizer(), "cpu")
    bank = make_bank(composed, calibration, tmp_path)
    for key, module in composed.modules.items():
        u = torch.randn(module.out_features, module.in_features, dtype=torch.float64) * .01
        v = torch.randn_like(u) * .01
        response = bank.signatures_for_deltas(key, torch.stack([u, v, u + v]), use_cache=False)
        torch.testing.assert_close(response[2], response[0] + response[1], rtol=3e-6, atol=1e-7)
    model.config.rope_theta *= 2
    with pytest.raises(RuntimeError, match="configuration"):
        bank.signature_for_delta(key, u)
