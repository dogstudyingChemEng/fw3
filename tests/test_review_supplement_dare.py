"""DARE mathematics, RNG isolation and deployment-format regression tests."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scfc_lora.lora_composition import ComposedLM
from scfc_lora.review_supplement.dare import (
    dare_config_id,
    dare_packages,
    default_dare_configs,
    drop_and_rescale,
    gpu_svd_preflight,
    mask_seed,
    mask_uniform,
)
from scfc_lora.supplement.packages import dense_delta, install_lora, load_package, payload_bytes, save_package


def sources():
    generator = torch.Generator().manual_seed(921)
    return {name: {"kind": "lora", "format_version": 1, "metadata": {}, "modules": {
        "q_proj": {"A": torch.randn(2, 9, generator=generator),
                   "B": torch.randn(7, 2, generator=generator), "scale": scale}}}
            for name, scale in [("a", 2.0), ("b", 0.5), ("c", 3.0)]}


def config(p=0.3, value=1.0, rank=4):
    return {"drop_rate": p, "lambda_value": value, "rank": rank}


def rank_reference(matrix, rank):
    u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    return (u[:, :rank] * singular[:rank]) @ vh[:rank]


def test_grid_has_24_matched_and_one_fixed_anchor():
    grid = default_dare_configs()
    assert len(grid) == 25
    assert [c for c in grid if c["rank"] == 8] == [config(0.5, 1.0, 8)]
    assert {c["lambda_value"] for c in grid} == {0.5, 1, 2}
    assert len(default_dare_configs("full")) == 36
    with pytest.raises(ValueError):
        default_dare_configs("adaptive")


def test_masks_nested_source_specific_and_do_not_modify_global_rng():
    state = torch.random.get_rng_state().clone()
    u = mask_uniform((8, 9), seed=13, source="a", module="q")
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.equal(u, mask_uniform((8, 9), seed=13, source="a", module="q"))
    assert not torch.equal(u, mask_uniform((8, 9), seed=13, source="b", module="q"))
    assert not torch.equal(u, mask_uniform((8, 9), seed=13, source="a", module="v"))
    assert mask_seed(13, "a|b", "c") != mask_seed(13, "a", "b|c")
    low = drop_and_rescale(torch.ones_like(u), u, 0.1)
    high = drop_and_rescale(torch.ones_like(u), u, 0.7)
    assert torch.all((high == 0) | (low != 0))
    assert torch.all(high[high != 0] == 1 / 0.3)


def test_drop_rescale_dense_elements_matches_explicit_equation():
    delta = torch.tensor([[2., -4., 0.], [8., 1., -2.]])
    u = torch.tensor([[0.1, 0.7, 0.9], [0.6, 0.0, 0.5]])
    expected = torch.tensor([[0., -8., 0.], [16., 0., -4.]])
    torch.testing.assert_close(drop_and_rescale(delta, u, 0.5), expected)
    torch.testing.assert_close(drop_and_rescale(delta, u, 0.0), delta)


def test_dare_matches_dense_reference_reuses_svd_and_survives_save_reload(monkeypatch, tmp_path):
    inputs = sources()
    configs = [config(p, value, rank) for p in (0., .3, .7)
               for value in (.5, 1., 2.) for rank in (2, 4)]
    svd_calls = []
    original = torch.linalg.svd

    def tracked(matrix, **kwargs):
        svd_calls.append((matrix.shape, matrix.dtype, kwargs))
        return original(matrix, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", tracked)
    outputs, diagnostics = dare_packages(inputs, seed=13, svd_device="cpu", configs=configs,
                                         allow_cpu_for_tests=True)
    assert len(svd_calls) == 3
    assert all(shape == (7, 9) and dtype == torch.float32 and kwargs == {"full_matrices": False}
               for shape, dtype, kwargs in svd_calls)
    assert diagnostics["svd_calls"] == diagnostics["expected_svd_calls"] == 3
    monkeypatch.setattr(torch.linalg, "svd", original)
    for entry in configs:
        p, value, rank = entry["drop_rate"], entry["lambda_value"], entry["rank"]
        explicit = sum(
            dense_delta(inputs[scene])["q_proj"]
            * (mask_uniform((7, 9), seed=13, source=scene, module="q_proj") >= p)
            / (1 - p) / len(inputs) for scene in sorted(inputs))
        reference = rank_reference(explicit, rank) * value
        package = outputs[dare_config_id(p, value, rank)]
        path = tmp_path / f'{dare_config_id(p, value, rank)}.pt'
        receipt = save_package(package, path)
        loaded = load_package(path)
        rebuilt = dense_delta(loaded)["q_proj"]
        error = torch.linalg.vector_norm(rebuilt - reference) / torch.linalg.vector_norm(reference)
        assert error < .007
        assert payload_bytes(package) == receipt["parameter_payload_bytes"] == 2 * rank * (7 + 9)
        assert loaded["modules"]["q_proj"]["scale"] == 1
        assert loaded["modules"]["q_proj"]["A"].dtype == torch.bfloat16
        assert diagnostics["per_config_reconstruction"][dare_config_id(p, value, rank)]["q_proj"]["finite"]


def test_p_zero_is_scaled_arithmetic_mean_and_source_order_is_irrelevant():
    inputs = sources()
    cfg = [config(0., 1., 7)]
    outputs, _ = dare_packages(inputs, seed=13, svd_device="cpu", configs=cfg, allow_cpu_for_tests=True)
    reverse, _ = dare_packages(dict(reversed(list(inputs.items()))), seed=13, svd_device="cpu",
                              configs=cfg, allow_cpu_for_tests=True)
    key = dare_config_id(0., 1., 7)
    expected = sum(dense_delta(item)["q_proj"] for item in inputs.values()) / len(inputs)
    actual = dense_delta(outputs[key])["q_proj"]
    assert torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected) < .007
    assert torch.equal(outputs[key]["modules"]["q_proj"]["A"], reverse[key]["modules"]["q_proj"]["A"])


def test_bf16_package_loads_through_old_install_lora_with_fp32_adapter_forward(tmp_path):
    """Exercise the deployed arithmetic path, not only dense reconstruction."""
    inputs = sources()
    originals = {name: {key: value.clone() if isinstance(value, torch.Tensor) else value
                        for key, value in package["modules"]["q_proj"].items()}
                 for name, package in inputs.items()}
    packages, _ = dare_packages(inputs, seed=13, svd_device="cpu", configs=[config(.3, 2., 4)],
                               allow_cpu_for_tests=True)
    path = tmp_path / "deploy.pt"
    save_package(packages[dare_config_id(.3, 2., 4)], path)
    deployed = load_package(path)
    factors = deployed["modules"]["q_proj"]
    model = nn.Module()
    model.q_proj = nn.Linear(9, 7, bias=False, dtype=torch.bfloat16)
    base_weights = model.q_proj.weight.detach().clone()
    composed = ComposedLM(model, tokenizer=None, device="cpu")
    install_lora(composed, "adapter", deployed)
    slot = composed.modules["q_proj"].slots["adapter"]
    assert factors["A"].dtype == factors["B"].dtype == torch.bfloat16
    assert slot.A.dtype == slot.B.dtype == torch.float32
    assert slot.scale == 1.0
    assert not slot.A.requires_grad and not slot.B.requires_grad
    assert composed.modules["q_proj"].gates["adapter"] == 1.0
    assert composed.modules["q_proj"].base.weight.dtype == torch.bfloat16
    generator = torch.Generator().manual_seed(91)
    x = torch.randn(2, 3, 9, generator=generator).bfloat16()
    expected_update = F.linear(F.linear(x.float(), factors["A"].float()),
                               factors["B"].float()).to(x.dtype)
    expected = F.linear(x, base_weights) + expected_update
    actual = composed.model.q_proj(x)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(slot(x), expected_update, rtol=0, atol=0)
    torch.testing.assert_close(composed.modules["q_proj"].base.weight, base_weights, rtol=0, atol=0)
    # The install operation and DARE construction must leave frozen sources intact.
    for name, package in inputs.items():
        for key, old_value in originals[name].items():
            value = package["modules"]["q_proj"][key]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, old_value, rtol=0, atol=0)
            else:
                assert value == old_value


def test_zero_matrix_is_valid_and_reconstruction_diagnostic_explicit():
    inputs = sources()
    for package in inputs.values():
        package["modules"]["q_proj"]["B"].zero_()
    out, diag = dare_packages(inputs, seed=13, svd_device="cpu", configs=[config()], allow_cpu_for_tests=True)
    key = dare_config_id(.3, 1., 4)
    assert torch.count_nonzero(dense_delta(out[key])["q_proj"]) == 0
    assert diag["per_config_reconstruction"][key]["q_proj"]["zero_reference"]


def test_formal_cpu_construction_and_cuda_unavailability_are_not_silent_fallback(monkeypatch):
    with pytest.raises(ValueError, match="requires CUDA"):
        dare_packages(sources(), seed=13, svd_device="cpu", configs=[config()])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="refusing silent CPU"):
        dare_packages(sources(), seed=13, configs=[config()])
    with pytest.raises(ValueError, match="requires CUDA"):
        gpu_svd_preflight(device="cpu")


@pytest.mark.parametrize("bad", [config(1.), config(-.1), config(value=0), config(value=float('nan')),
                                  config(rank=0), config(rank=1.5), config(rank=100)])
def test_invalid_grids_rejected(bad):
    with pytest.raises(ValueError):
        dare_packages(sources(), seed=13, svd_device="cpu", configs=[bad], allow_cpu_for_tests=True)


def test_training_factor_precision_and_module_shapes_are_required():
    inputs = sources()
    inputs["a"]["modules"]["q_proj"]["A"] = inputs["a"]["modules"]["q_proj"]["A"].bfloat16()
    with pytest.raises(ValueError, match="FP32 training"):
        dare_packages(inputs, seed=13, svd_device="cpu", configs=[config()], allow_cpu_for_tests=True)
    inputs = sources()
    inputs["a"]["modules"]["q_proj"]["B"] = torch.ones(8, 2)
    with pytest.raises(ValueError, match="module shapes"):
        dare_packages(inputs, seed=13, svd_device="cpu", configs=[config()], allow_cpu_for_tests=True)


def test_duplicate_grid_and_approximate_driver_rejected_and_tf32_restored():
    before = torch.backends.cuda.matmul.allow_tf32
    with pytest.raises(ValueError, match="duplicate"):
        dare_packages(sources(), seed=13, svd_device="cpu", configs=[config(), config()], allow_cpu_for_tests=True)
    with pytest.raises(ValueError, match="exact dense"):
        dare_packages(sources(), seed=13, svd_device="cpu", configs=[config()], allow_cpu_for_tests=True,
                      svd_driver="gesvda")
    assert torch.backends.cuda.matmul.allow_tf32 == before


def test_nonfinite_accumulation_is_rejected_before_svd(monkeypatch):
    from scfc_lora.review_supplement.dare import _svd

    def should_not_run(*args, **kwargs):
        pytest.fail("nonfinite input reached the decomposition backend")

    monkeypatch.setattr(torch.linalg, "svd", should_not_run)
    with pytest.raises(ValueError, match="finite matrix"):
        _svd(torch.tensor([[float("inf"), 0.]]), torch.device("cpu"), "gesvd")
    with pytest.raises(ValueError, match="FP32 device path"):
        _svd(torch.ones(2, 3, dtype=torch.bfloat16), torch.device("cpu"), "gesvd")
