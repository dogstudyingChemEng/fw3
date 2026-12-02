"""Synthetic CPU transactions verify real files, refit/evaluation contracts and rollback."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from scfc_lora.dictionary_consolidation import ResidualRef
from scfc_select_v2.state import AtomDictionary, GroupState, LowRankResidual
from scfc_select_v3 import consolidation as api
from scfc_select_v3.deployment import deployment_files, load_bundle, materialize_binding, write_bundle
from scfc_select_v3.state import ParameterBinding, ParameterOrganizationState


def fingerprint(path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest() for p in path.rglob("*") if p.is_file()}


def disk_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


@pytest.fixture
def parent(tmp_path):
    # The proposal's all-ones atom differs from this initial coordinate atom.
    u, vh = torch.zeros(16, 1).bfloat16(), torch.zeros(1, 16).bfloat16()
    u[0, 0] = vh[0, 0] = 1
    basis = AtomDictionary("m", u, vh)
    state = ParameterOrganizationState(groups={"g": GroupState("g", "old", "", {"m": basis}, 0),
                                               "h": GroupState("h", "outside", "", {"m": copy.deepcopy(basis)}, 0)}, version=7,
                                       schema_registry={"scenes": {scene: {"entity_types": ["X"]} for scene in ("old", "new", "unaffected", "outside")}})
    for scene in ("old", "new", "unaffected", "outside"):
        residual = None if scene in {"unaffected", "outside"} else LowRankResidual({"m": (torch.ones(16, 8).bfloat16(),
                    torch.ones(8).bfloat16(), torch.ones(8, 16).bfloat16())})
        group_id = "h" if scene == "outside" else "g"
        state.bind(ParameterBinding(scene, "A" if residual is None else "B", group_id, {"m": torch.ones(1).bfloat16()}, residual, schema_id=scene))
    router = {"temperature": .07, "prototypes": {scene: torch.tensor([1., 0.]) for scene in state.bindings}}
    bundle = tmp_path / "source_deployment"
    write_bundle(bundle, deployment_files(state, router=router))
    manager = api.ConsolidationManager(tmp_path / "control" / "versions.json")
    manager.register_parent("v7", bundle)
    refs = [ResidualRef(scene, "m", f"residual-{scene}", torch.ones(16) / 4, torch.ones(16) / 4,
                        1., np.array([1., 0.], dtype=np.float32)) for scene in ("old", "new")]
    return manager, refs, bundle


def reduced_refit(*, parent_state, proposal, affected_scenes, next_version):
    state = copy.deepcopy(parent_state)
    module_key, fit = proposal["module_key"], proposal["fit"]
    for group_id in {state.bindings[scene].group_id for scene in affected_scenes}:
        module = state.groups[group_id].modules[module_key]
        module.u = torch.cat([module.u, fit["u"].to(module.u).reshape(-1, 1)], dim=1)
        module.vh = torch.cat([module.vh, fit["v"].to(module.vh).reshape(1, -1)], dim=0)
        module.signatures = None
    for scene in affected_scenes:
        binding = state.bindings[scene]
        module = state.groups[binding.group_id].modules[module_key]
        atom = torch.outer(module.u[:, -1].float(), module.vh[-1].float())
        coefficient = 0. if binding.residual is None else float((binding.residual.delta(module_key) * atom).sum() / atom.square().sum())
        coefficients = binding.coefficients[module_key]
        binding.coefficients[module_key] = torch.cat([coefficients, coefficients.new_tensor([coefficient])])
        binding.family, binding.residual = "A", None
    state.version = next_version
    return api.RefitResult(state, list(affected_scenes),
                           {scene: {"method": "synthetic explicit coefficient refit", "proposal": proposal["candidate_id"]}
                            for scene in affected_scenes})


def metrics(**kwargs):
    assert kwargs["split"] == "dev" and kwargs["subset"] is False and kwargs["subset_size"] is None
    assert kwargs["stage"] == "consolidation_full_dev"
    assert set(kwargs["scenes"]) == set(kwargs["state"].bindings)
    return {"split": "dev", "subset": False, "subset_size": None,
            "metrics": {scene: {"span_multiset": {"tp": 8, "fp": 2, "fn": 2, "f1": .8},
                                "samples": 10, "split": "dev", "subset": False, "subset_size": None}
                        for scene in kwargs["scenes"]}}


def run_transaction(parent, tmp_path, **overrides):
    manager, refs, _ = parent
    kwargs = dict(manager=manager, residuals=refs, parent_version="v7", version_prefix="merge1",
                  refit_affected=reduced_refit, evaluate_state=metrics,
                  output_dir=tmp_path / "transaction", policy="storage_first")
    kwargs.update(overrides)
    return api.consolidate_optional(**kwargs)


def test_actual_cost_reload_and_durable_rollback_exact(parent, tmp_path):
    manager, _, bundle = parent
    before = fingerprint(bundle)
    original, _ = manager.load()
    catalog_before = manager.registry_path.stat().st_size
    calls = []

    def evaluate(**kwargs):
        calls.append((kwargs["state"].version, kwargs["scenes"]))
        return metrics(**kwargs)

    result = run_transaction(parent, tmp_path, evaluate_state=evaluate)
    assert result["status"] == "committed"
    assert calls == [(7, ("new", "old", "outside", "unaffected")), (8, ("new", "old", "outside", "unaffected"))]
    accounting = result["storage_accounting"]
    assert accounting["steady_bytes"] == accounting["after_bytes"] == disk_bytes(result["bundle_path"])
    assert accounting["before_bytes"] == disk_bytes(bundle)
    assert accounting["incremental_bytes"] == accounting["after_bytes"] - accounting["before_bytes"] < 0
    assert accounting["peak_bytes"] == sum(accounting["peak_components"].values())
    assert len([key for key in accounting["peak_components"] if key.startswith("candidate:")]) == 1
    controller = result["controller_catalog"]
    assert controller["before_bytes"] == catalog_before
    assert controller["after_bytes"] == controller["retained_after_bytes"] == manager.registry_path.stat().st_size
    assert controller["publication_overlap_bytes"] == catalog_before + manager.registry_path.stat().st_size
    assert accounting["peak_bytes"] == disk_bytes(bundle) + disk_bytes(tmp_path / "transaction/candidate_deployments") + disk_bytes(tmp_path / "transaction/update_staging") + controller["publication_overlap_bytes"]
    loaded, loaded_router = load_bundle(result["bundle_path"])
    assert loaded.version == 8 and loaded.schema_registry == original.schema_registry
    assert torch.equal(materialize_binding(loaded, "unaffected")["m"], materialize_binding(original, "unaffected")["m"])
    assert loaded_router["temperature"] == .07
    assert fingerprint(bundle) == before
    reloaded_manager = api.ConsolidationManager(manager.registry_path)
    assert reloaded_manager.current_version == result["active_version"]
    restored = reloaded_manager.rollback(result["active_version"], "synthetic rollback check")
    assert restored["active_version"] == "v7" and restored["state"].version == 7
    for scene in original.bindings:
        assert torch.equal(materialize_binding(restored["state"], scene)["m"], materialize_binding(original, scene)["m"])
    assert fingerprint(bundle) == before
    assert api.ConsolidationManager(manager.registry_path).current_version == "v7"
    assert restored["controller_catalog"]["before_bytes"] == controller["after_bytes"]
    assert restored["controller_catalog"]["after_bytes"] == manager.registry_path.stat().st_size


def test_theoretical_saving_cannot_override_actual_dominance(parent, tmp_path):
    def enlarged(**kwargs):
        result = reduced_refit(**kwargs)
        result.state.groups["large"] = GroupState("large", "old", "", {
            "m": AtomDictionary("m", torch.ones(256, 64), torch.ones(64, 256))}, 0)
        return result

    result = run_transaction(parent, tmp_path, refit_affected=enlarged)
    proposal = next(row for row in result["candidates"] if row["kind"] == "proposal")
    assert proposal["theoretical_net_byte_change_diagnostic_only"] < 0
    assert proposal["vector"]["deployment_bytes"] > result["candidates"][0]["vector"]["deployment_bytes"]
    assert result["status"] == "retained_parent"
    assert [row["candidate_id"] for row in result["frontier"]] == ["v7"]
    assert result["storage_accounting"]["incremental_bytes"] == 0


def test_theoretical_positive_cost_does_not_filter_a_real_saving(parent, tmp_path, monkeypatch):
    old_fit = api.joint_rank1_fit

    def proposal_only(atoms):
        return {**old_fit(atoms), "net_byte_change": 999999}

    monkeypatch.setattr(api, "joint_rank1_fit", proposal_only)
    assert run_transaction(parent, tmp_path)["status"] == "committed"


def test_shared_group_closure_appends_atom_and_refits_third_user(parent, tmp_path):
    original, _ = parent[0].load()
    observed = []

    def refit(**kwargs):
        observed.append(kwargs["affected_scenes"])
        return reduced_refit(**kwargs)

    result = run_transaction(parent, tmp_path, refit_affected=refit)
    assert observed == [("new", "old", "unaffected")]
    proposal = next(row for row in result["candidates"] if row["kind"] == "proposal")
    assert proposal["residual_contributors"] == ["new", "old"]
    assert proposal["affected_scenes"] == ["new", "old", "unaffected"]
    assert set(proposal["refit_evidence"]) == set(proposal["affected_scenes"])
    assert proposal["proposal_atom_validation"]["matched_groups"]["g"]["atom_index"] == 1
    deployed = result["state"]
    assert deployed.groups["g"].modules["m"].k == 2
    assert deployed.bindings["unaffected"].coefficients["m"].tolist() == [1., 0.]
    assert deployed.groups["h"].modules["m"].k == 1
    for scene in original.bindings:
        assert torch.equal(materialize_binding(deployed, scene)["m"], materialize_binding(original, scene)["m"])


def test_removing_residual_without_incorporating_proposal_atom_is_rejected(parent, tmp_path):
    def ignores_atom(**kwargs):
        result = reduced_refit(**kwargs)
        module = result.state.groups["g"].modules["m"]
        module.u, module.vh = module.u[:, :1], module.vh[:1]
        for scene in kwargs["affected_scenes"]:
            result.state.bindings[scene].coefficients["m"] = torch.ones(1).bfloat16()
        return result

    with pytest.raises(ValueError, match="rank-1 atom was not incorporated"):
        run_transaction(parent, tmp_path, refit_affected=ignores_atom)
    assert parent[0].current_version == "v7"


def test_atom_validation_accepts_bf16_rounding_and_equivalent_signed_factors(parent):
    state, _ = parent[0].load()
    fit = {"u": torch.linspace(.01, .99, 16), "v": torch.linspace(-.83, .77, 16)}
    module = state.groups["g"].modules["m"]
    module.u = (3 * fit["u"]).bfloat16().reshape(-1, 1)
    module.vh = (-fit["v"] / 3).bfloat16().reshape(1, -1)
    result = api._validate_proposal_atom(state, ["new", "old"], "m", fit)
    assert result["matched_groups"]["g"]["factor_rounding_relative_tolerance"] == 4 * torch.finfo(torch.bfloat16).eps


@pytest.mark.parametrize("missing", ["result", "scene", "evidence"])
def test_explicit_affected_scene_refit_is_mandatory(parent, tmp_path, missing):
    def broken(**kwargs):
        result = reduced_refit(**kwargs)
        if missing == "result":
            return result.state
        if missing == "scene":
            result.refitted_scenes = ["old"]
        else:
            result.evidence = {}
        return result

    with pytest.raises(ValueError, match="refit|affected"):
        run_transaction(parent, tmp_path, refit_affected=broken)
    assert parent[0].current_version == "v7"
    assert json.loads((tmp_path / "transaction/failure.json").read_text())["active_version"] == "v7"


@pytest.mark.parametrize("bad", ["coverage", "subset", "count"])
def test_all_old_new_scenes_require_matching_full_dev(parent, tmp_path, bad):
    def incomplete(**kwargs):
        result = metrics(**kwargs)
        if kwargs["state"].version == 8:
            if bad == "coverage":
                del result["metrics"]["new"]
            elif bad == "subset":
                result["metrics"]["new"]["subset"] = True
            else:
                result["metrics"]["new"]["samples"] = 9
        return result

    with pytest.raises(ValueError, match="old/new|full-dev|sample"):
        run_transaction(parent, tmp_path, evaluate_state=incomplete)
    assert parent[0].current_version == "v7"


def test_no_implicit_f1_gate_and_no_implicit_policy(parent, tmp_path):
    def lower_f1(**kwargs):
        result = metrics(**kwargs)
        if kwargs["state"].version > 7:
            for metric in result["metrics"].values():
                metric["span_multiset"] = {"tp": 7, "fp": 3, "fn": 3, "f1": .7}
        return result

    pending = run_transaction(parent, tmp_path, evaluate_state=lower_f1, policy=None)
    assert pending["status"] == "frontier_pending" and parent[0].current_version == "v7"
    assert len(pending["frontier"]) == 2
    selected = run_transaction(parent, tmp_path, evaluate_state=lower_f1,
                               output_dir=tmp_path / "explicit", version_prefix="merge2")
    assert selected["status"] == "committed"
    assert selected["selected_candidate"]["vector"]["worst_f1"] == .7


def test_every_proposal_is_refitted_evaluated_and_gets_a_unique_serialized_version(parent, tmp_path):
    _, refs, _ = parent
    more_refs = [ResidualRef(scene, "m", f"other-{scene}", torch.ones(16) / 4, torch.ones(16) / 4,
                            2., np.array([0., 1.], dtype=np.float32)) for scene in ("old", "new")]
    evaluated = []

    def evaluate(**kwargs):
        evaluated.append(kwargs["state"].version)
        return metrics(**kwargs)

    result = run_transaction(parent, tmp_path, residuals=[*refs, *more_refs], evaluate_state=evaluate)
    assert evaluated == [7, 8, 9]
    assert len(result["candidates"]) == 3
    assert sorted(load_bundle(row["bundle_path"])[0].version for row in result["candidates"]) == [7, 8, 9]
    cost = result["storage_accounting"]
    assert cost["peak_bytes"] == disk_bytes(parent[2]) + disk_bytes(tmp_path / "transaction/candidate_deployments") + disk_bytes(tmp_path / "transaction/update_staging") + result["controller_catalog"]["publication_overlap_bytes"]
    assert cost["peak_components"]["controller_catalog_publication"] == parent[0].registry_path.stat().st_size


@pytest.mark.parametrize("change", ["unaffected", "schemas"])
def test_unchanged_scenes_and_schemas_are_enforced(parent, tmp_path, change):
    def bad_refit(**kwargs):
        result = reduced_refit(**kwargs)
        if change == "unaffected":
            result.state.groups["h"].modules["m"].u *= 2
        else:
            result.state.schema_registry["scenes"]["new"]["entity_types"].append("Y")
        return result

    with pytest.raises(ValueError, match=change):
        run_transaction(parent, tmp_path, refit_affected=bad_refit)
    assert parent[0].current_version == "v7"


def test_unique_registered_parent_versions_and_empty_output(parent, tmp_path):
    manager, _, bundle = parent
    with pytest.raises(ValueError, match="already registered"):
        manager.register_parent("v7", bundle)
    with pytest.raises(ValueError, match="unregistered"):
        run_transaction(parent, tmp_path, parent_version="unknown")
    assert not (tmp_path / "transaction").exists()
    with pytest.raises(ValueError, match="outside source"):
        run_transaction(parent, tmp_path, output_dir=bundle / "nested")
    result = run_transaction(parent, tmp_path, policy=None)
    with pytest.raises(ValueError, match="already registered"):
        run_transaction(parent, tmp_path, output_dir=tmp_path / "duplicate_ids")
    with pytest.raises(FileExistsError, match="new or empty"):
        run_transaction(parent, tmp_path, version_prefix="different")
    with pytest.raises(ValueError, match="currently active"):
        manager.rollback(result["candidates"][1]["candidate_id"], "not active")
    with pytest.raises(ValueError, match="registered parent"):
        manager.rollback("v7", "root has no parent")


def test_registered_bundle_tampering_is_detected(parent):
    manager, _, bundle = parent
    (bundle / "version.json").write_text('{"format_version":3,"version":99}')
    with pytest.raises(ValueError, match="deployment changed"):
        manager.load()


@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_rollback_recovers_valid_parent_when_active_child_is_unreadable(parent, tmp_path, damage):
    manager, _, parent_bundle = parent
    original = fingerprint(parent_bundle)
    result = run_transaction(parent, tmp_path)
    child_bundle = Path(result["bundle_path"])
    if damage == "corrupt":
        (child_bundle / "version.json").write_text("damaged child metadata")
    else:
        shutil.rmtree(child_bundle)
    # Recovery uses persisted ancestry and a verified parent, even in a new
    # process that cannot load the currently active child.
    restored_manager = api.ConsolidationManager(manager.registry_path)
    restored = restored_manager.rollback(result["active_version"], "recover damaged active deployment")
    assert restored["active_version"] == "v7"
    assert restored["state"].version == 7
    assert restored["child_validation"]["status"] == "failed"
    assert restored["child_validation"]["message"]
    assert fingerprint(parent_bundle) == original
    persisted = api.ConsolidationManager(manager.registry_path)
    assert persisted.current_version == "v7"
    assert persisted.load()[0].version == 7
    assert persisted.events[-1]["child_validation"]["status"] == "failed"
