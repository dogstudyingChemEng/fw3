"""Numerical and deployment checks for the isolated controlled experiment code."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from scfc_lora.scfc_projection import fista_lasso_gram
from scfc_select_v2.candidates import BLOCK_BUDGETS, ETA_GRID, RANK_GRID
from scfc_select_v2.state import AtomDictionary, GroupState
from scfc_select_v3 import compute, controls_candidates as controls
from scfc_select_v3.deployment import (
    byte_count,
    deployment_files,
    load_bundle,
    materialize_binding,
    write_bundle,
)
from scfc_select_v3.state import ParameterBinding, ParameterOrganizationState


class IdentityBank:
    def atom_signatures(self, key, u, vh):
        return torch.stack([torch.outer(u[:, j].float(), vh[j].float()).flatten() for j in range(u.shape[1])])

    def signature_for_delta(self, key, delta):
        return delta.detach().float().cpu().flatten()


def random_problem(seed=851):
    generator = torch.Generator().manual_seed(seed)
    u = torch.linalg.qr(torch.randn(32, 3, generator=generator))[0].bfloat16()
    vh = torch.linalg.qr(torch.randn(32, 3, generator=generator))[0].T.bfloat16()
    group = GroupState("g", "seed", "unused", {"m": AtomDictionary("m", u, vh)}, 0)
    return group, {"m": torch.randn(32, 32, generator=generator)}


@pytest.mark.parametrize("eta", [0.0, *ETA_GRID, 0.2])
def test_gram_iteration_is_reference_fista_with_same_statistics(eta):
    generator = torch.Generator().manual_seed(852)
    dictionary = torch.randn(47, 5, generator=generator)
    target = torch.randn(47, generator=generator)
    expected = fista_lasso_gram(target, dictionary, eta)
    actual = controls._fista_from_gram(dictionary.T @ dictionary, dictionary.T @ target, eta,
                                     max_iter=5000, tol=1e-8)
    assert torch.equal(actual, expected.coefficients)


@pytest.mark.parametrize("eta", [0.0, 1e-5, 0.2])
def test_analytic_parameter_statistics_match_explicit_matrix_atoms(eta):
    group, target = random_problem()
    module = group.modules["m"]
    dictionary = IdentityBank().atom_signatures("m", module.u, module.vh).T
    norms = dictionary.norm(dim=0)
    expected = fista_lasso_gram(target["m"].flatten(), dictionary / norms, eta).coefficients / norms
    actual = controls.fit_parameter_coefficients(group, target, eta)["m"]
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected.bfloat16().float(), rtol=0, atol=0)


def test_parameter_projection_closed_form_handles_zero_and_scaled_atoms():
    u = torch.eye(4, dtype=torch.bfloat16)[:, :3]
    vh = torch.eye(4, dtype=torch.bfloat16)[:3]
    vh[1].zero_()
    vh[2] *= 2
    group = GroupState("g", "seed", "unused", {"m": AtomDictionary("m", u, vh)}, 0)
    target = {"m": torch.diag(torch.tensor([2.0, 100.0, -3.0, 7.0]))}
    actual = controls.fit_parameter_coefficients(group, target, 0.1)["m"]
    assert torch.equal(actual, torch.tensor([1.9, 0, -1.45], dtype=torch.bfloat16))
    assert group.modules["m"].signatures is None


def test_no_dense_atom_stack_is_used_for_parameter_projection(monkeypatch):
    group, target = random_problem()

    def prohibited(*args, **kwargs):
        raise AssertionError("parameter projection must not build stacked matrix atoms or JVPs")

    monkeypatch.setattr(torch, "outer", prohibited)
    monkeypatch.setattr(controls, "ensure_group_signatures", prohibited)
    result = controls.make_controlled_candidates(group, target, metric="parameter", include_families=("A",))
    assert len(result) == len(ETA_GRID)


def test_jvp_arm_preserves_existing_candidate_tensors_exactly():
    group, target = random_problem()
    phi = {key: value.flatten() for key, value in target.items()}
    expected = compute.make_candidates(copy.deepcopy(group), target, phi, IdentityBank(),
                                       selected_eta=1e-5, device="cpu")
    actual = controls.make_controlled_candidates(copy.deepcopy(group), target, metric="jvp", bank=IdentityBank(),
                                                 phi_temporary=phi, selected_eta=1e-5)
    assert len(actual) == len(expected) == len(ETA_GRID) + len(RANK_GRID) + len(BLOCK_BUDGETS)
    for found, reference in zip(actual, expected):
        assert found.family == reference.family
        assert found.parameters["projection_metric"] == "jvp"
        assert found.parameters["storage_dtype"] == "bfloat16"
        assert torch.equal(found.coefficients["m"], reference.coefficients["m"])
        assert torch.equal(found.materialized["m"], reference.materialized["m"])


def test_parameter_and_identity_jvp_have_same_candidates_and_budgets():
    group, target = random_problem()
    kwargs = dict(etas=(1e-5,), selected_eta=1e-5, ranks=(1, 2), block_budgets=(0.25, 0.5))
    parameter = controls.make_controlled_candidates(copy.deepcopy(group), target, metric="parameter", **kwargs)
    jvp = controls.make_controlled_candidates(copy.deepcopy(group), target, metric="jvp", bank=IdentityBank(),
                                              phi_temporary={"m": target["m"].flatten()}, **kwargs)
    assert [item.family for item in parameter] == ["A", "B", "B", "C", "C"]
    for found, reference in zip(parameter, jvp):
        assert {k: v for k, v in found.parameters.items() if k != "projection_metric"} == {
            k: v for k, v in reference.parameters.items() if k != "projection_metric"
        }
        torch.testing.assert_close(found.coefficients["m"], reference.coefficients["m"], rtol=0, atol=0)
        torch.testing.assert_close(found.materialized["m"], reference.materialized["m"], rtol=0, atol=0)
        if found.residual is not None:
            torch.testing.assert_close(found.residual.delta("m"), reference.residual.delta("m"), rtol=0, atol=0)


def test_parameter_residual_candidates_refit_against_the_stored_residual():
    group, target = random_problem(seed=853)
    candidates = controls.make_controlled_candidates(group, target, metric="parameter", etas=(0.1,),
                                                      selected_eta=0.1, ranks=(1,), block_budgets=(0.5,))
    base_coefficients = candidates[0].coefficients["m"]
    for item in candidates[1:]:
        reduced = {"m": target["m"] - item.residual.delta("m")}
        expected = controls.fit_parameter_coefficients(group, reduced, 0.1)
        assert torch.equal(item.coefficients["m"], expected["m"])
        assert not torch.equal(item.coefficients["m"], base_coefficients)


def test_projection_metric_really_changes_the_fit_for_nonidentity_response():
    # One shared atom covers two coordinates; the response weights the first
    # coordinate more strongly. The two objectives have different optima.
    u = torch.zeros(16, 1, dtype=torch.bfloat16)
    u[:2, 0] = 1
    vh = torch.zeros(1, 16, dtype=torch.bfloat16)
    vh[0, 0] = 1
    group = GroupState("g", "seed", "unused", {"m": AtomDictionary("m", u, vh)}, 0)
    target = {"m": torch.zeros(16, 16)}
    target["m"][0, 0] = 1

    class WeightedBank(IdentityBank):
        def signature_for_delta(self, key, delta):
            flat = super().signature_for_delta(key, delta).clone()
            flat[0] *= 4
            return flat

        def atom_signatures(self, key, u, vh):
            return torch.stack([self.signature_for_delta(key, torch.outer(u[:, j].float(), vh[j].float()))
                                for j in range(u.shape[1])])

    bank = WeightedBank()
    common = dict(etas=(0.0,), include_families=("A",))
    a = controls.make_controlled_candidates(copy.deepcopy(group), target, metric="parameter", **common)[0]
    b = controls.make_controlled_candidates(copy.deepcopy(group), target, metric="jvp", bank=bank,
                                            phi_temporary={"m": bank.signature_for_delta("m", target["m"])}, **common)[0]
    assert torch.equal(a.coefficients["m"], torch.tensor([0.5], dtype=torch.bfloat16))
    assert torch.equal(b.coefficients["m"], torch.tensor([16 / 17], dtype=torch.bfloat16))


def write_source_adapter(root):
    root.mkdir()
    prefix = "base_model.model.model.layers.0.self_attn.q_proj"
    a = torch.eye(16, dtype=torch.bfloat16)[:4].contiguous()
    b = (torch.eye(16, dtype=torch.bfloat16)[:, :4] * torch.tensor([8, 4, 2, 1])).bfloat16().contiguous()
    save_file({f"{prefix}.lora_A.weight": a, f"{prefix}.lora_B.weight": b}, str(root / "adapter_model.safetensors"))
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 4, "lora_alpha": 8,
              "target_modules": ["q_proj"], "bias": "none", "inference_mode": True,
              "base_model_name_or_path": "test-base", "rank_pattern": {}, "alpha_pattern": {}}
    (root / "adapter_config.json").write_text(json.dumps(config))
    return root


def test_direct_rank_adapter_is_bf16_rank_reduced_and_portably_reloadable(tmp_path):
    source = write_source_adapter(tmp_path / "source")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    candidates = controls.make_direct_rank_candidates("scene", source, tmp_path / "controls", ranks=(1, 2, 4))
    key = "model.layers.0.self_attn.q_proj"
    sizes = []
    for item, rank in zip(candidates, (1, 2, 4)):
        assert item.family == "D" and item.group_id is None and item.coefficients is None and item.residual is None
        stored = load_file(str(tmp_path / "controls" / "scene" / f"rank{rank}" / "adapter_model.safetensors"))
        assert all(value.dtype == torch.bfloat16 for value in stored.values())
        assert all(rank in value.shape for value in stored.values())
        diagonal = torch.zeros(16)
        diagonal[:rank] = torch.tensor([16, 8, 4, 2])[:rank]
        assert torch.equal(item.materialized[key], torch.diag(diagonal))
        state = ParameterOrganizationState(bindings={"scene": ParameterBinding("scene", "D", full_adapter=item.full_adapter)})
        payload = deployment_files(state, router={"prototype": [1.0]}, schemas={"scene": ["type"]})
        bundle = tmp_path / f"bundle{rank}"
        measured = write_bundle(bundle, payload)
        assert sum(measured.values()) == byte_count(payload)
        restored, _ = load_bundle(bundle)
        assert not restored.groups
        assert torch.equal(materialize_binding(restored, "scene")[key], item.materialized[key])
        sizes.append(item.deployment_bytes)
    assert sizes[0] < sizes[1] < sizes[2]
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    with pytest.raises(FileExistsError, match="overwrite"):
        controls.make_direct_rank_candidates("scene", source, tmp_path / "controls", ranks=(1,))


def test_direct_rank_rejects_writing_inside_historical_source(tmp_path):
    source = write_source_adapter(tmp_path / "source")
    before = sorted(p.name for p in source.iterdir())
    with pytest.raises(ValueError, match="disjoint"):
        controls.make_direct_rank_candidates("scene", source, source / "new_controls", ranks=(1,))
    assert sorted(p.name for p in source.iterdir()) == before


@pytest.mark.parametrize("kwargs,match", [
    ({"metric": "unknown"}, "metric"),
    ({"metric": "jvp"}, "selected_eta"),
    ({"metric": "parameter", "selected_eta": 0.2}, "registered"),
    ({"metric": "parameter", "etas": (-1.0,), "selected_eta": -1.0}, "nonnegative"),
    ({"metric": "parameter", "selected_eta": 1e-5, "ranks": (-1,)}, "positive"),
    ({"metric": "parameter", "selected_eta": 1e-5, "block_budgets": (1.5,)}, "fractions"),
])
def test_invalid_control_protocol_is_rejected(kwargs, match):
    group, target = random_problem()
    with pytest.raises(ValueError, match=match):
        controls.make_controlled_candidates(group, target, **kwargs)


@pytest.mark.parametrize("where", ["target", "factor"])
def test_parameter_fit_rejects_nonfinite_data(where):
    group, target = random_problem()
    if where == "target":
        target["m"][0, 0] = float("nan")
    else:
        group.modules["m"].u[0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        controls.fit_parameter_coefficients(group, target, 1e-5)
