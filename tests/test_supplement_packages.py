"""Numerical and deployment-cost checks for supplemental low-rank packages."""

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from scfc_lora.lora_composition import ComposedLM
from scfc_lora.supplement.packages import (
    dense_delta,
    deployment_receipt,
    export_lora,
    fit_coefficients,
    install_basis,
    install_lora,
    load_package,
    make_dictionary,
    make_dictionary_from_lora,
    package_from_deltas,
    packages_from_deltas,
    payload_bytes,
    reconstruction_diagnostics,
    save_package,
    validate_package,
)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(9, 7, bias=False)
        self.v_proj = nn.Linear(9, 5, bias=False)


def source_model():
    torch.manual_seed(481)
    model = ComposedLM(ToyModel(), tokenizer=None, device="cpu")
    model.add_lora("trained", r=3, alpha=16, dropout=0.05)
    for module in model.modules.values():
        with torch.no_grad():
            module.slots["trained"].B.normal_(0, 0.2)
    model.model.eval()
    return model


def test_serialized_factors_are_the_evaluated_factors_and_scale_is_applied_once(tmp_path):
    composed = source_model()
    package = export_lora(composed, "trained")
    path = tmp_path / "independent.pt"
    receipt = save_package(package, path)
    loaded = load_package(path)
    assert receipt["file_bytes"] == path.stat().st_size
    assert receipt["serialization_overhead_bytes"] > 0
    assert all(v["A"].dtype == v["B"].dtype == torch.bfloat16 for v in loaded["modules"].values())
    composed.remove_slot("trained")
    install_lora(composed, "deployed", loaded)
    x = torch.randn(2, 4, 9, dtype=torch.bfloat16)
    for key, module in composed.modules.items():
        values = loaded["modules"][key]
        expected = (F.linear(F.linear(x.float(), values["A"].float()), values["B"].float())
                    * (16 / 3)).to(x.dtype)
        assert torch.equal(module.slots["deployed"](x), expected)
        assert torch.allclose(module.slots["deployed"].delta(), dense_delta(loaded)[key])
        assert not module.slots["deployed"].A.requires_grad
    with pytest.raises(FileExistsError):
        save_package(package, path)


def test_source_qr_svd_retains_sigma_without_ridge_and_matches_dense_svd():
    composed = source_model()
    full = export_lora(composed, "trained", factor_dtype=torch.float32)
    reference = dense_delta(full)
    dictionary, coefficients, diagnostics = make_dictionary_from_lora(full, rank=3)
    assert coefficients["metadata"]["ridge"] is None
    for key, values in coefficients["modules"].items():
        expected = torch.linalg.svdvals(reference[key])[:3]
        torch.testing.assert_close(values["c"], expected, rtol=2e-6, atol=2e-6)
        assert dictionary["modules"][key]["U"].dtype == torch.bfloat16
        assert diagnostics["per_module"][key]["stored_rank"] == 3
    errors = reconstruction_diagnostics(reference, dictionary, coefficients)
    assert errors["finite"]
    assert 0 < errors["relative_frobenius"] < 0.01
    # The FP32 path isolates QR/SVD algebra from BF16 storage rounding.
    exact_dictionary, exact_coeff, _ = make_dictionary_from_lora(full, rank=3, factor_dtype=torch.float32)
    assert reconstruction_diagnostics(reference, exact_dictionary, exact_coeff)["relative_frobenius"] < 1e-6
    dense_dictionary, dense_coeff, _ = make_dictionary(reference, rank=3, factor_dtype=torch.float32)
    for key in reference:
        torch.testing.assert_close(dense_delta(exact_dictionary, exact_coeff)[key],
                                   dense_delta(dense_dictionary, dense_coeff)[key],
                                   atol=3e-6, rtol=3e-6)


def test_projection_uses_saved_atoms_and_matches_explicit_dictionary():
    composed = source_model()
    source = export_lora(composed, "trained", factor_dtype=torch.float32)
    dictionary, _, _ = make_dictionary_from_lora(source, rank=3)
    target = export_lora(composed, "trained")
    dense_target = dense_delta(target)
    coefficient_package = fit_coefficients(dictionary, dense_target)
    factor_coefficients = fit_coefficients(dictionary, target)
    for key, values in dictionary["modules"].items():
        u, vh = values["U"].double(), values["Vh"].double()
        design = torch.stack([torch.outer(u[:, i], vh[i]).reshape(-1) for i in range(3)], 1)
        expected = torch.linalg.solve(design.T @ design + torch.eye(3).double() * 1e-8,
                                      design.T @ dense_target[key].double().reshape(-1))
        torch.testing.assert_close(coefficient_package["modules"][key]["c"], expected.float())
        torch.testing.assert_close(factor_coefficients["modules"][key]["c"], expected.float(),
                                   rtol=2e-6, atol=2e-6)


def test_basis_reload_has_no_second_lora_scale_and_shared_files_count_once(tmp_path):
    composed = source_model()
    source = export_lora(composed, "trained", factor_dtype=torch.float32)
    dictionary, source_coefficients, _ = make_dictionary_from_lora(source, rank=3)
    dp, cp = tmp_path / "dictionary.pt", tmp_path / "source_coeff.pt"
    save_package(dictionary, dp)
    save_package(source_coefficients, cp)
    loaded_d, loaded_c = load_package(dp), load_package(cp)
    composed.remove_slot("trained")
    install_basis(composed, "source_r0", loaded_d, loaded_c)
    x = torch.randn(2, 9)
    for key, module in composed.modules.items():
        values, c = loaded_d["modules"][key], loaded_c["modules"][key]["c"]
        expected = F.linear(F.linear(x, values["Vh"].float()) * c, values["U"].float())
        torch.testing.assert_close(module.slots["source_r0"](x), expected)
        assert set(module.slots) == {"source_r0"}  # No rank-zero residual module.
    receipt = deployment_receipt([dp, cp, dp])
    assert len(receipt["files"]) == 2
    assert receipt["parameter_payload_bytes"] == payload_bytes(dictionary) + payload_bytes(source_coefficients)
    assert payload_bytes(source_coefficients) == 2 * 3 * 4
    assert receipt["file_bytes"] == dp.stat().st_size + cp.stat().st_size


def test_rank_truncated_merge_cost_and_error_are_measured_from_saved_package(tmp_path):
    torch.manual_seed(142)
    deltas = {"q_proj": torch.randn(7, 9), "v_proj": torch.randn(5, 9)}
    rank2 = package_from_deltas(deltas, rank=2)
    path = tmp_path / "merge.pt"
    save_package(rank2, path)
    loaded = load_package(path)
    assert payload_bytes(loaded) == 2 * 2 * ((7 + 9) + (5 + 9))
    assert all(v["scale"] == 1 for v in loaded["modules"].values())
    # The saved rank-2 model should attain the SVD optimum up to quantization.
    for key, rebuilt in dense_delta(loaded).items():
        optimum = float(torch.linalg.vector_norm(torch.linalg.svdvals(deltas[key])[2:]))
        error = float(torch.linalg.vector_norm(deltas[key] - rebuilt))
        assert abs(error - optimum) < 0.01


def test_zero_source_retains_declared_storage_rank_and_no_nan():
    dictionary, coefficients, diagnostic = make_dictionary({"q_proj": torch.zeros(7, 9)}, rank=3)
    assert dictionary["modules"]["q_proj"]["U"].shape == (7, 3)
    assert torch.equal(coefficients["modules"]["q_proj"]["c"], torch.zeros(3))
    assert diagnostic["per_module"]["q_proj"]["effective_rank"] == 0
    assert reconstruction_diagnostics({"q_proj": torch.zeros(7, 9)}, dictionary, coefficients)["relative_frobenius"] == 0


def test_multiple_output_ranks_share_one_decomposition(monkeypatch):
    actual_svd = torch.linalg.svd
    calls = []

    def counted_svd(*args, **kwargs):
        calls.append(args[0].shape)
        return actual_svd(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", counted_svd)
    outputs = packages_from_deltas({"q_proj": torch.randn(7, 9)}, [2, 3, 4])
    assert len(calls) == 1
    assert [outputs[rank]["modules"]["q_proj"]["A"].shape[0] for rank in (2, 3, 4)] == [2, 3, 4]


def test_bad_module_sets_ranks_and_nonfinite_data_are_rejected():
    composed = source_model()
    package = export_lora(composed, "trained")
    incomplete = deepcopy(package)
    del incomplete["modules"]["v_proj"]
    with pytest.raises(ValueError, match="exactly all"):
        install_lora(composed, "wrong", incomplete)
    invalid = deepcopy(package)
    invalid["modules"]["q_proj"]["A"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        validate_package(invalid)
    with pytest.raises(ValueError, match="requested rank"):
        make_dictionary_from_lora(package, rank=0)
