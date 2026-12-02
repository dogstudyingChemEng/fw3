"""Zero-JVP response handling without changing nonzero v2 fitting results."""
from __future__ import annotations

import pytest
import torch

from scfc_select_v2.candidates import fit_coefficients as v2_fit
from scfc_select_v2.state import AtomDictionary, GroupState
from scfc_select_v3 import fitting


def group(signatures):
    count = signatures.shape[0]
    module = AtomDictionary("m", torch.zeros(2, count), torch.zeros(count, 2), signatures)
    return GroupState("g", "scene", "adapter", {"m": module}, 0)


def test_all_zero_responses_return_zero_without_running_solver(monkeypatch):
    def unexpected_solver(*args, **kwargs):
        raise AssertionError("no active response columns require fitting")

    monkeypatch.setattr(fitting, "fista_lasso_gram", unexpected_solver)
    result = fitting.fit_coefficients(group(torch.zeros(3, 5)), {"m": torch.arange(5.)}, 1e-5)["m"]
    assert result.dtype == torch.bfloat16 and result.is_contiguous()
    assert torch.equal(result, torch.zeros(3, dtype=torch.bfloat16))


def test_mixed_zero_responses_preserve_signed_physical_coefficients():
    signatures = torch.tensor([[1., 0., 0.], [0., 0., 0.], [0., 2., 0.]])
    result = fitting.fit_coefficients(group(signatures), {"m": torch.tensor([2., -3., 9.])}, .1)["m"]
    # Orthonormal normalized responses have analytic soft-thresholded weights;
    # the third physical coefficient includes its response norm of two.
    assert torch.equal(result, torch.tensor([1.9, 0., -1.45], dtype=torch.bfloat16))


@pytest.mark.parametrize("eta", [1e-6, 1e-5, 1e-4, 1e-3])
def test_nonzero_fits_are_bitwise_identical_to_v2(eta):
    generator = torch.Generator().manual_seed(818)
    state = group(torch.randn(5, 48, generator=generator))
    target = {"m": torch.randn(48, generator=generator)}
    assert torch.equal(fitting.fit_coefficients(state, target, eta)["m"], v2_fit(state, target, eta)["m"])


@pytest.mark.parametrize("where,value", [("signature", float("nan")), ("signature", float("inf")),
                                         ("target", float("nan")), ("eta", float("inf")), ("tol", float("nan"))])
def test_rejects_nonfinite_inputs_even_when_responses_are_zero(where, value):
    signatures, target, eta, tol = torch.zeros(2, 4), torch.ones(4), 1e-5, 1e-8
    if where == "signature":
        signatures[0, 0] = value
    elif where == "target":
        target[0] = value
    elif where == "eta":
        eta = value
    else:
        tol = value
    with pytest.raises(ValueError, match="non-finite"):
        fitting.fit_coefficients(group(signatures), {"m": target}, eta, tol=tol)


def test_does_not_silently_drop_tiny_nonzero_responses():
    with pytest.raises(ValueError, match="too small"):
        fitting.fit_coefficients(group(torch.tensor([[1e-21, 0.], [0., 0.]])), {"m": torch.ones(2)}, 1e-5)
