"""Check accelerated preparation against the frozen v2 kernels on CPU."""
from __future__ import annotations

import copy

import pytest
import torch

from scfc_select_v2 import candidates as v2
from scfc_select_v2.state import AtomDictionary, GroupState
from scfc_select_v3 import compute


class LinearBank:
    def atom_signatures(self, module_key, u, vh):
        return torch.stack([torch.outer(u[:, i].float(), vh[i].float()).flatten() for i in range(u.shape[1])])

    def signature_for_delta(self, module_key, delta):
        return delta.detach().float().cpu().flatten()


def test_rank_grid_reuses_svd_and_matches_v2(monkeypatch):
    generator = torch.Generator().manual_seed(61)
    errors = {"a": torch.randn(32, 32, generator=generator), "b": torch.randn(16, 32, generator=generator)}
    original = torch.linalg.svd
    calls = []

    def observed_svd(value, **kwargs):
        calls.append(value.shape)
        return original(value, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", observed_svd)
    fast = compute.joint_low_rank_residuals(errors, device="cpu")
    assert len(calls) == len(errors)
    for rank, actual in fast.items():
        expected = v2.joint_low_rank_residual(errors, rank)
        for module_key in errors:
            assert torch.equal(actual.delta(module_key), expected.delta(module_key))
            assert all(t.device.type == "cpu" for t in actual.modules[module_key])


@pytest.mark.parametrize("budget", [0.0, *v2.BLOCK_BUDGETS, 1.0])
def test_sparse_vectorization_matches_v2_order_values_and_ties(budget):
    generator = torch.Generator().manual_seed(62)
    errors = {"z": torch.randn(64, 32, generator=generator), "a": torch.randn(32, 64, generator=generator)}
    # Tied high-norm blocks exercise module-key and flat-index ordering.
    for matrix in errors.values():
        matrix[:16] = 5
        matrix[16:32] = -5
    actual = compute.block_sparse_residuals(errors, [budget], device="cpu")[budget]
    expected = v2.block_sparse_residual(errors, budget)
    for key in errors:
        assert torch.equal(actual.modules[key]["indices"], expected.modules[key]["indices"])
        assert torch.equal(actual.modules[key]["values"], expected.modules[key]["values"])
        assert torch.equal(actual.delta(key), expected.delta(key))
        assert torch.equal(compute._residual_delta(actual, key, torch.device("cpu")), expected.delta(key))


def test_all_tied_sparse_blocks_use_lexical_module_then_index():
    errors = {"z": torch.ones(32, 32), "a": torch.ones(32, 32)}
    result = compute.block_sparse_residuals(errors, [0.5], device="cpu")[0.5]
    assert result.modules["a"]["indices"].tolist() == [0, 1, 2, 3]
    assert result.modules["z"]["indices"].numel() == 0


def test_zero_rank_and_zero_seed_are_portable(monkeypatch):
    error = {"m": torch.zeros(16, 32)}
    result = compute.joint_low_rank_residuals(error, [0, 1, 4], device="cpu")
    for residual in result.values():
        assert residual.ranks() == {"m": 0}
        assert torch.equal(residual.delta("m"), error["m"])
    monkeypatch.setattr(compute, "adapter_deltas", lambda path: error)
    monkeypatch.setattr(compute, "adapter_weight_bytes", lambda path: 123)
    group = compute.build_group_from_seed("g", "s", "adapter", device="cpu")
    assert group.modules["m"].k == 1
    assert group.modules["m"].u.device.type == "cpu"
    assert group.seed_adapter_bytes == 123


def test_seed_dictionary_matches_v2(monkeypatch):
    from scfc_select_v2 import state
    generator = torch.Generator().manual_seed(63)
    deltas = {"m": torch.randn(32, 16, generator=generator)}
    for module in (compute, state):
        monkeypatch.setattr(module, "adapter_deltas", lambda path: deltas)
        monkeypatch.setattr(module, "adapter_weight_bytes", lambda path: 321)
    expected = state.build_group_from_seed("g", "s", "adapter")
    actual = compute.build_group_from_seed("g", "s", "adapter", device="cpu")
    assert torch.equal(actual.modules["m"].u, expected.modules["m"].u)
    assert torch.equal(actual.modules["m"].vh, expected.modules["m"].vh)


def test_full_candidate_grid_matches_v2():
    generator = torch.Generator().manual_seed(64)
    modules = {}
    for key in ("b", "a"):
        u = torch.linalg.qr(torch.randn(32, 2, generator=generator))[0].bfloat16()
        vh = torch.linalg.qr(torch.randn(32, 2, generator=generator))[0].T.bfloat16()
        modules[key] = AtomDictionary(key, u, vh)
    group = GroupState("g", "s", "adapter", modules, 100)
    temporary = {key: torch.randn(32, 32, generator=generator) for key in modules}
    phi = {key: value.flatten() for key, value in temporary.items()}
    expected = v2.make_candidates(copy.deepcopy(group), temporary, phi, LinearBank(), selected_eta=1e-5)
    actual = compute.make_candidates(copy.deepcopy(group), temporary, phi, LinearBank(), selected_eta=1e-5, device="cpu")
    assert len(actual) == 12
    assert [c.candidate_id for c in actual] == [c.candidate_id for c in expected]
    for found, reference in zip(actual, expected):
        assert found.parameters == reference.parameters
        assert found.added_bytes == reference.added_bytes
        for key in temporary:
            assert torch.equal(found.coefficients[key], reference.coefficients[key])
            torch.testing.assert_close(found.materialized[key], reference.materialized[key], rtol=0, atol=0)


def test_cuda_request_falls_back_in_cpu_only_environment(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert compute.resolve_device("cuda:0") == torch.device("cpu")


def test_bad_sparse_shape_is_rejected():
    with pytest.raises(ValueError, match="divisible by 16"):
        compute.block_sparse_residuals({"bad": torch.zeros(17, 16)}, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="optional CUDA kernel parity")
def test_cuda_svd_reconstruction_and_sparse_membership_match_cpu():
    generator = torch.Generator().manual_seed(65)
    # Distinct singular values avoid ambiguity in the selected singular
    # subspace. Compare reconstructed matrices, not SVD sign conventions.
    left = torch.linalg.qr(torch.randn(32, 16, generator=generator))[0]
    right = torch.linalg.qr(torch.randn(48, 16, generator=generator))[0]
    error = (left * torch.arange(16, 0, -1).float()) @ right.T
    cpu = compute.joint_low_rank_residuals({"m": error}, [1, 2, 4, 8], device="cpu")
    cuda = compute.joint_low_rank_residuals({"m": error}, [1, 2, 4, 8], device="cuda")
    for rank in cpu:
        actual, expected = cuda[rank].delta("m"), cpu[rank].delta("m")
        relative_error = torch.linalg.norm(actual - expected) / torch.linalg.norm(expected)
        # Portable factors are BF16; differing device SVDs may round adjacent
        # BF16 values. This is a numerical parity bound, not a model F1 gate.
        assert relative_error < 0.01
        assert all(value.device.type == "cpu" for value in cuda[rank].modules["m"])

    # Integer-valued constant blocks have exact ties across devices and give a
    # strict check of module/index tie ordering as well as gathered payloads.
    sparse_errors = {"z": torch.ones(32, 48), "a": torch.ones(32, 32)}
    sparse_errors["z"][:16, :16] = 3
    sparse_errors["a"][16:, 16:] = 2
    cpu_sparse = compute.block_sparse_residuals(sparse_errors, device="cpu")
    cuda_sparse = compute.block_sparse_residuals(sparse_errors, device="cuda")
    for budget in cpu_sparse:
        for key in sparse_errors:
            for field in ("indices", "values"):
                assert torch.equal(cuda_sparse[budget].modules[key][field], cpu_sparse[budget].modules[key][field])
            assert torch.equal(
                compute._residual_delta(cuda_sparse[budget], key, torch.device("cuda")).cpu(),
                cpu_sparse[budget].delta(key),
            )


def test_preparation_does_not_retain_autograd_graphs():
    error = {"m": torch.randn(32, 32, requires_grad=True)}
    for residual in compute.joint_low_rank_residuals(error, device="cpu").values():
        for tensor in residual.modules["m"]:
            assert not tensor.requires_grad
            assert tensor.grad_fn is None
