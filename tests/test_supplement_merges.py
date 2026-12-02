"""Reference equations and calibration isolation for supplemental merges."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from scfc_lora.lora_composition import ComposedLM
from scfc_lora.supplement.merges import (
    capture_base_inputs,
    select_calibration_inputs,
    source_svd_factors,
    ssr_packages,
    ta_packages,
    ties_matrix,
    ties_packages,
)
from scfc_lora.supplement.packages import dense_delta, payload_bytes, validate_package


def sources(n_scenes=3, rank=2):
    torch.manual_seed(921)
    result = {}
    for index in range(n_scenes):
        result[f"scene{index}"] = {
            "kind": "lora", "format_version": 1, "metadata": {},
            "modules": {"q_proj": {"A": torch.randn(rank, 9), "B": torch.randn(7, rank), "scale": 2.0}}}
    return result


def rank_reference(matrix, rank):
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vh[:rank]


def test_ta_mean_scaling_grid_reuses_svd_and_materializes_each_bf16_package(monkeypatch):
    original_svd = torch.linalg.svd
    calls = []

    def tracked(*args, **kwargs):
        calls.append(args[0].shape)
        return original_svd(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", tracked)
    inputs = sources()
    grid = ta_packages(inputs, ranks=[2, 4, 6], lambdas=[0.5, 1, 3])
    assert len(calls) == 1
    mean = torch.stack([dense_delta(package)["q_proj"] for package in inputs.values()]).mean(0)
    for value, by_rank in grid.items():
        for rank, package in by_rank.items():
            validate_package(package)
            reference = rank_reference(mean, rank) * value
            rebuilt = dense_delta(package)["q_proj"]
            assert torch.linalg.vector_norm(rebuilt - reference) / torch.linalg.vector_norm(reference) < 0.006
            assert payload_bytes(package) == 2 * rank * (7 + 9)
            assert package["modules"]["q_proj"]["scale"] == 1.0


def test_ties_disjoint_mean_cancels_sign_ties_and_does_not_density_rescale():
    a = torch.tensor([[4.0, -3.0, 1.0], [2.0, 0.0, -2.0]])
    b = torch.tensor([[-4.0, -1.0, 3.0], [1.0, 0.0, 2.0]])
    expected = torch.tensor([[0.0, -2.0, 2.0], [1.5, 0.0, 0.0]])
    torch.testing.assert_close(ties_matrix([a, b], density=1.0), expected)
    # At one surviving element per source, equal opposite maxima elect zero.
    torch.testing.assert_close(ties_matrix([a, b], density=0.2), torch.zeros_like(a))


def test_ties_rank_outputs_match_the_explicit_trimmed_matrix():
    inputs = sources()
    output = ties_packages(inputs, ranks=[2, 4, 6], density=0.2)
    merged = ties_matrix([dense_delta(package)["q_proj"] for package in inputs.values()], density=0.2)
    for rank, package in output.items():
        target = rank_reference(merged, rank)
        actual = dense_delta(package)["q_proj"]
        assert torch.linalg.vector_norm(actual - target) / torch.linalg.vector_norm(target) < 0.006


def test_ssr_matches_explicit_q_pinv_g_and_reports_source_gram_not_output_rank():
    inputs = sources()
    factors = source_svd_factors(inputs, source_rank=2)
    torch.manual_seed(512)
    # Three calibration tokens total force a rank-deficient 6x6 Gram.
    calibration = {scene: {"q_proj": torch.randn(9, 1)} for scene in inputs}
    packages, diagnostics = ssr_packages(inputs, calibration, ranks=[2, 4, 6], source_rank=2, factors=factors)
    scenes = sorted(inputs)
    aa = [factors[scene]["q_proj"][0] for scene in scenes]
    bb = [factors[scene]["q_proj"][1] for scene in scenes]
    a_comb, b_comb = torch.cat(aa), torch.cat(bb, 1)
    gram, q = torch.zeros(6, 6), torch.zeros(6, 6)
    for index, scene in enumerate(scenes):
        x = calibration[scene]["q_proj"]
        z = a_comb @ x
        gram += z @ z.T
        q[index * 2:(index + 1) * 2] += (aa[index] @ x) @ z.T
    merged = b_comb @ (q @ torch.linalg.pinv(gram)) @ a_comb
    for rank, package in packages.items():
        target = rank_reference(merged, rank)
        actual = dense_delta(package)["q_proj"]
        assert torch.linalg.vector_norm(actual - target) / torch.linalg.vector_norm(target) < 0.006
    module = diagnostics["per_module"]["q_proj"]
    assert module["gram_shape"] == [6, 6]
    assert module["effective_rank"] <= 3
    assert module["condition_number"] is None
    assert module["finite"]
    assert module["route_frobenius"] > 0
    assert module["calibration_tokens"] == {scene: 1 for scene in scenes}


class Tokenizer:
    def __call__(self, text, **kwargs):
        ids = [int(x) for x in text.split()][:kwargs["max_length"]]
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(9, 9, bias=False)
        self.v_proj = nn.Linear(9, 7, bias=False)

    def forward(self, input_ids, attention_mask):
        x = F.one_hot(input_ids % 9, 9).float()
        return self.v_proj(self.q_proj(x))


def test_capture_disables_adapters_restores_gates_and_reuses_sentence_prefixes():
    torch.manual_seed(327)
    composed = ComposedLM(TinyModel(), Tokenizer(), "cpu")
    composed.add_lora("active", r=2, alpha=4)
    composed.set_gate("active", 1.0)
    for module in composed.modules.values():
        with torch.no_grad():
            module.slots["active"].B.fill_(10)
    composed.model.train()
    examples = [SimpleNamespace(text="1 2 3 4"), SimpleNamespace(text="4 5")]
    captured, metadata = capture_base_inputs(composed, {"a": examples}, max_texts=2, max_length=3)
    assert metadata["scenes"]["a"]["tokens_per_text"] == [3, 2]
    assert composed.model.training
    assert all(module.gates == {"active": 1.0} for module in composed.modules.values())
    x = F.one_hot(torch.tensor([1, 2, 3]), 9).float()
    expected_base_output = composed.modules["q_proj"].base(x)
    torch.testing.assert_close(captured["a"]["v_proj"][0], expected_base_output.T)
    first = select_calibration_inputs(captured, 1)
    both = select_calibration_inputs(captured, 2)
    assert first["a"]["q_proj"].shape == (9, 3)
    assert both["a"]["q_proj"].shape == (9, 5)


def test_capture_restores_gates_on_invalid_calibration_count():
    composed = ComposedLM(TinyModel(), Tokenizer(), "cpu")
    composed.add_lora("active", r=2, alpha=4)
    composed.set_gate("active", 0.7)
    with pytest.raises(ValueError, match="fewer"):
        capture_base_inputs(composed, {"a": ["1 2"]}, max_texts=2)
    assert all(module.gates == {"active": 0.7} for module in composed.modules.values())


def test_merges_reject_quantized_source_in_place_of_training_checkpoint():
    inputs = sources()
    inputs["scene0"]["modules"]["q_proj"]["A"] = inputs["scene0"]["modules"]["q_proj"]["A"].bfloat16()
    with pytest.raises(ValueError, match="FP32 training"):
        ta_packages(inputs, ranks=[2], lambdas=[1])


def test_ssr_thin_qr_agrees_with_independent_dense_source_svd():
    inputs = sources()
    dense_sources = {scene: dense_delta(package) for scene, package in inputs.items()}
    torch.manual_seed(246)
    calibration = {scene: {"q_proj": torch.randn(9, 20)} for scene in inputs}
    qr_outputs, _ = ssr_packages(inputs, calibration, [2, 4, 6], source_rank=2)
    dense_outputs, _ = ssr_packages(dense_sources, calibration, [2, 4, 6], source_rank=2)
    for rank in qr_outputs:
        qr_delta = dense_delta(qr_outputs[rank])["q_proj"]
        reference = dense_delta(dense_outputs[rank])["q_proj"]
        assert torch.linalg.vector_norm(qr_delta - reference) / torch.linalg.vector_norm(reference) < 0.006
