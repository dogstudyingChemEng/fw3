"""Tests for the frozen function-signature and SCFC projection protocol."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from scfc_lora.function_signature import (
    SignatureConfig,
    SignatureEngine,
    build_signatures,
    calibration_positions,
    load_calibration,
    projection_entries,
    projection_material_dimensions,
    sparse_project,
)
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.scfc_projection import (
    DictionaryAtom,
    ModuleDictionary,
    SCFCDictionary,
    coefficient_nnz,
    fista_lasso,
    parameter_projection_error,
)

MODEL = "/home/kanghouyu/models/Llama-3.2-1B"


@pytest.fixture(scope="module")
def calibration():
    return load_calibration()


@pytest.fixture()
def tiny(tokenizer):
    torch.manual_seed(5)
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
    return ComposedLM(model, tokenizer, "cpu")


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.pad_token = tok.eos_token
    return tok


def test_calibration_is_fixed_and_in_range(calibration):
    assert len(calibration) == 256
    assert [row["id"] for row in calibration] == list(range(256))
    assert all(8 <= len(row["text"].split()) <= 48 for row in calibration)


def test_position_formula_avoids_bos():
    positions = calibration_positions(20)
    assert positions == [1 + int(0.25 * 18), 1 + int(0.5 * 18), 1 + int(0.75 * 18), 19]
    assert all(0 < p < 20 for p in positions)


def test_projection_is_exact_density_and_sparse_storage():
    config = SignatureConfig(output_dim=16, density_denominator=4)
    columns, signs = projection_entries(64, layer_id=2, text_id=7, config=config)
    assert columns.shape == (16, 16)
    assert signs.shape == (16, 16)
    assert set(np.unique(signs)).issubset({-1, 1})
    for row in columns:
        assert len(set(row.tolist())) == 16
    assert projection_material_dimensions(64, config) == 16 * 16


def test_projection_linearity_relative_error_below_threshold():
    rng = np.random.default_rng(0)
    config = SignatureConfig(output_dim=64, density_denominator=4)
    u = rng.normal(size=(4, 8)).astype(np.float32)
    v = rng.normal(size=(4, 8)).astype(np.float32)
    entries = projection_entries(32, layer_id=1, text_id=3, config=config)
    a, b = 2.5, -1.75
    left = sparse_project(a * u + b * v, 1, 3, config, entries=entries)
    right = a * sparse_project(u, 1, 3, config, entries=entries) + b * sparse_project(
        v, 1, 3, config, entries=entries
    )
    relative = float(np.linalg.norm(left - right) / max(1e-12, np.linalg.norm(left)))
    assert relative < 1e-5


def test_signature_shapes_and_qv_distinct(tiny):
    engine = SignatureEngine(tiny)
    tiny.add_lora("s", r=2, alpha=2, dropout=0.0)
    with torch.no_grad():
        for module in tiny.modules.values():
            module.slots["s"].B.normal_(0, 0.1)
    deltas = tiny.deltas(["s"])
    keys = tiny.module_keys()
    signatures = engine.signatures(deltas)
    assert set(signatures) == set(keys)
    assert all(value.shape == (65536,) and value.dtype == np.float32 for value in signatures.values())
    q_key = next(key for key in keys if key.endswith("q_proj"))
    v_key = next(key for key in keys if key.endswith("v_proj"))
    assert not np.allclose(signatures[q_key], signatures[v_key])


def test_recursive_signature_reproducible(tiny):
    engine = SignatureEngine(tiny)
    tiny.add_lora("s", r=2, alpha=2, dropout=0.0)
    with torch.no_grad():
        for module in tiny.modules.values():
            module.slots["s"].B.normal_(0, 0.1)
    deltas = tiny.deltas(["s"])
    first = engine.signatures(deltas)
    second = engine.signatures(deltas)
    for key in first:
        assert np.array_equal(first[key], second[key])


def _toy_atom(atom_id: str, module: str, dim: int = 4, seed: int = 0, features: int = 64):
    rng = np.random.default_rng(seed)
    u = torch.tensor(rng.normal(size=(dim,)), dtype=torch.float32)
    v = torch.tensor(rng.normal(size=(dim,)), dtype=torch.float32)
    u = u / u.norm()
    v = v / v.norm()
    signature = rng.normal(size=(features,)).astype(np.float32)
    return DictionaryAtom(atom_id, module, 0, u, v, signature)


def test_dictionary_fit_recovers_signed_coefficients_and_coverage():
    atoms = [_toy_atom(f"a{i}", "m", seed=i) for i in range(3)]
    module = ModuleDictionary("m", atoms)
    target = 1.5 * atoms[0].signature - 0.8 * atoms[1].signature + 0.0 * atoms[2].signature
    fit = module.fit(target, eta=1e-6, max_iter=2000)
    coefficients = fit["coefficients"].numpy()
    assert coefficients[0] == pytest.approx(1.5, abs=1e-2)
    assert coefficients[1] == pytest.approx(-0.8, abs=1e-2)
    assert abs(coefficients[2]) < 1e-2
    assert module.coverage(target, fit["normalized_coefficients"]) > 0.999
    assert fit["converged"]


def test_fista_stops_on_coefficient_change():
    D = torch.eye(2)
    y = torch.tensor([1.0, -2.0])
    result = fista_lasso(y, D, 1e-8, max_iter=5000, tol=1e-8)
    assert result.relative_change <= 1e-8
    assert torch.allclose(result.coefficients, y, atol=1e-5)


def test_parameter_lstsq_and_coverage_not_clipped():
    atoms = [_toy_atom(f"a{i}", "m", seed=10 + i) for i in range(2)]
    module = ModuleDictionary("m", atoms)
    target = 2.0 * atoms[0].weight_delta - 1.0 * atoms[1].weight_delta
    coefficients, error = module.parameter_lstsq(target)
    assert error < 1e-5
    assert coefficients[0] == pytest.approx(2.0, abs=1e-4)
    assert coefficients[1] == pytest.approx(-1.0, abs=1e-4)
    target_phi = 3.0 * atoms[0].signature
    fit = module.fit(target_phi, eta=1e-6)
    # A reconstruction can over-explain noise; coverage is deliberately not clipped.
    coverage = module.coverage(target_phi, fit["normalized_coefficients"])
    assert isinstance(coverage, float)


def test_scfc_dictionary_eta_grid_shapes_and_bytes():
    atoms = [_toy_atom(f"a{i}", "m", seed=20 + i) for i in range(3)]
    dictionary = SCFCDictionary({"m": ModuleDictionary("m", atoms)})
    target = atoms[0].signature * 1.0 + atoms[1].signature * 0.5
    grid = dictionary.fit_eta_grid({"m": target})
    assert set(grid) == {1e-6, 1e-5, 1e-4, 1e-3}
    assert all("modules" in result and "m" in result["modules"] for result in grid.values())
    assert coefficient_nnz(grid[1e-6]) >= 1
    assert dictionary.deployment_bytes() > 0
    errors = parameter_projection_error(dictionary, {"m": atoms[0].weight_delta})
    assert errors["m"] < 1e-5
