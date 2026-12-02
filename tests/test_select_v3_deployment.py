"""Portable state and whole-system byte regressions, using real files."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from scfc_select_v2.state import AtomDictionary, BlockSparseResidual, GroupState, LowRankResidual
from scfc_select_v3.candidates import Candidate
from scfc_select_v3.deployment import byte_count, deployment_files, load_bundle, materialize_binding, write_bundle
from scfc_select_v3.pipeline import V3Config, V3Selector
from scfc_select_v3.state import ParameterBinding, ParameterOrganizationState


def _adapter(root: Path, name: str, size: int = 65536) -> Path:
    adapter = root / name
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(bytes(range(256)) * (size // 256))
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 2, "source": name}))
    (adapter / "README.md").write_text("This training documentation is not needed at deployment.")
    return adapter


def _size(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _payload_size(adapter: Path) -> int:
    return sum((adapter / name).stat().st_size for name in ("adapter_model.safetensors", "adapter_config.json"))


def _group(adapter: Path) -> GroupState:
    u = torch.stack([torch.arange(16), torch.arange(16).flip(0)], dim=1).to(torch.bfloat16)
    vh = torch.stack([torch.ones(16), torch.arange(16)], dim=0).to(torch.bfloat16)
    return GroupState("g", "old", str(adapter), {"m": AtomDictionary("m", u, vh)}, _payload_size(adapter))


def test_all_families_reload_after_source_adapters_are_removed(tmp_path: Path):
    adapter = _adapter(tmp_path, "source")
    group = _group(adapter)
    group.modules["m"].signatures = torch.arange(2 * 65536).reshape(2, 65536).float()
    low_rank = LowRankResidual({"m": (torch.ones(16, 1).bfloat16(), torch.tensor([.25]).bfloat16(),
                                      torch.ones(1, 16).bfloat16())})
    block = torch.arange(256).reshape(1, 16, 16).bfloat16()
    sparse = BlockSparseResidual({"m": {"shape": (16, 16), "indices": torch.tensor([0]), "values": block}})
    state = ParameterOrganizationState(groups={"g": group}, version=8,
                                       schema_registry={"scenes": {scene: {"types": [scene]} for scene in "abcd"}})
    coefficients = {"m": torch.tensor([.5, .25]).bfloat16()}
    for scene, family, residual in (("a", "A", None), ("b", "B", low_rank), ("c", "C", sparse)):
        state.bind(ParameterBinding(scene, family, "g", coefficients, residual, schema_id=scene))
    state.bind(ParameterBinding("d", "D", full_adapter=str(adapter), schema_id="d"))
    router = {"prototypes": {"a": torch.tensor([.6, .8])}, "temperature": .07}
    original = {scene: materialize_binding(state, scene)["m"] for scene in "abc"}
    files = deployment_files(state, router=router)
    output = tmp_path / "bundle"
    measured = write_bundle(output, files)
    assert byte_count(files) == sum(measured.values()) == _size(output)
    weights = list(output.rglob("adapter_model.safetensors"))
    assert len(weights) == 1
    assert weights[0].read_bytes() == (adapter / "adapter_model.safetensors").read_bytes()
    assert not list(output.rglob("README.md"))
    # Removal of the source cannot affect a portable deployed version.
    original_config = (adapter / "adapter_config.json").read_bytes()
    for path in adapter.iterdir():
        path.unlink()
    adapter.rmdir()
    loaded, loaded_router = load_bundle(output)
    assert loaded.version == 8
    assert loaded.schema_registry == state.schema_registry
    assert loaded.groups["g"].modules["m"].signatures is None
    assert loaded.groups["g"].seed_adapter == ""
    assert torch.equal(loaded_router["prototypes"]["a"], router["prototypes"]["a"])
    for scene in "abc":
        assert torch.equal(materialize_binding(loaded, scene)["m"], original[scene])
        assert loaded.bindings[scene].family == state.bindings[scene].family
    assert isinstance(loaded.bindings["b"].residual, LowRankResidual)
    assert isinstance(loaded.bindings["c"].residual, BlockSparseResidual)
    relocated = Path(loaded.bindings["d"].full_adapter)
    assert relocated.is_relative_to(output)
    assert (relocated / "adapter_config.json").read_bytes() == original_config
    assert byte_count(deployment_files(loaded, router=loaded_router)) == byte_count(files)
    with pytest.raises(FileExistsError):
        write_bundle(output, files)


def test_signature_caches_do_not_change_deployment_files_or_cost(tmp_path: Path):
    adapter = _adapter(tmp_path, "adapter")
    state = ParameterOrganizationState(groups={"g": _group(adapter)})
    state.bind(ParameterBinding("s", "A", "g", {"m": torch.ones(2).bfloat16()}))
    before = deployment_files(state)
    state.groups["g"].modules["m"].signatures = torch.randn(2, 65536)
    after = deployment_files(state)
    assert set(before) == set(after)
    assert before == after
    assert byte_count(before) == byte_count(after)


class _BindingEvaluator:
    def __init__(self, state_getter):
        self.state_getter = state_getter
        self.old_calls = []

    @staticmethod
    def _metrics(score, subset):
        count = 10 if subset else 20
        tp = round(score * count)
        return {"span_multiset": {"f1": score, "tp": tp, "fp": count - tp, "fn": count - tp},
                "evaluated_samples": count, "subset": subset}

    def evaluate_adapter(self, scene, adapter, **kwargs):
        assert (Path(adapter) / "adapter_model.safetensors").is_file()
        score = .8 if scene == "old" else .9
        return self._metrics(score, kwargs["subset"])

    def evaluate_deltas(self, scene, payload, **kwargs):
        assert scene == "new"
        assert payload["m"].shape == (16, 16)
        return self._metrics(.5, kwargs["subset"])

    def evaluate_old(self, scene, **kwargs):
        binding = self.state_getter().bindings[scene]
        assert binding.family == "D"
        assert (Path(binding.full_adapter) / "adapter_model.safetensors").is_file()
        self.old_calls.append((scene, kwargs["subset"], kwargs["subset_size"]))
        # Different sample policies intentionally have different results, so a
        # copied full-dev baseline cannot masquerade as the screen result.
        return self._metrics(.8 if kwargs["subset"] else .7, kwargs["subset"])


@pytest.mark.parametrize("policy,expected_family", [("storage_first", "A"), ("accuracy_first", "D")])
def test_two_admissions_count_previous_adapter_and_one_staged_selected_version(tmp_path: Path, policy: str,
                                                                               expected_family: str):
    old_adapter = _adapter(tmp_path, "old_adapter", 131072)
    new_adapter = _adapter(tmp_path, "new_adapter", 65536)
    selector = V3Selector(V3Config(deployment_policy=policy))
    evaluator = _BindingEvaluator(lambda: selector.state)
    initial_empty_bytes = byte_count(deployment_files(selector.state, router={}))
    first = selector.admit_scene(
        scene_id="old", isolation_adapter=str(old_adapter), old_scenes=[], evaluator=evaluator,
        output_dir=tmp_path / "step0", candidates=[Candidate("old|D", "D", None, full_adapter=str(old_adapter))],
        router_parameters={"prototypes": {"old": torch.tensor([1., 0.])}},
        schema_registry={"scenes": {"old": {"types": ["O"]}}})
    first_disk_bytes = _size(tmp_path / "step0" / "deployment")
    assert first["selected"]["vector"]["deployment_bytes"] == first_disk_bytes
    assert first["storage_accounting"]["steady_bytes"] == first_disk_bytes
    assert first["storage_accounting"]["before_bytes"] == initial_empty_bytes
    previous_state = copy.deepcopy(selector.state)
    group = _group(old_adapter)
    coefficients = {"m": torch.tensor([.5, .25]).bfloat16()}
    second = selector.admit_scene(
        scene_id="new", isolation_adapter=str(new_adapter), old_scenes=["old"], evaluator=evaluator,
        output_dir=tmp_path / "step1", groups={"g": group},
        candidates=[Candidate("new|A", "A", "g", coefficients=coefficients,
                              materialized={"m": group.modules["m"].delta(coefficients["m"])}),
                    Candidate("new|D", "D", None, full_adapter=str(new_adapter))],
        router_parameters={"prototypes": {"old": torch.tensor([1., 0.]), "new": torch.tensor([0., 1.])}},
        schema_registry={"scenes": {"old": {"types": ["O"]}, "new": {"types": ["N"]}}},
        old_scene_metrics={"old": evaluator._metrics(.8, True)},
        old_full_scene_metrics={"old": evaluator._metrics(.7, False)})
    accounting = second["storage_accounting"]
    assert second["selected"]["family"] == expected_family
    second_disk_bytes = _size(tmp_path / "step1" / "deployment")
    assert second["selected"]["vector"]["deployment_bytes"] == accounting["steady_bytes"] == second_disk_bytes
    assert accounting["before_bytes"] == first_disk_bytes
    assert accounting["after_bytes"] == second_disk_bytes
    assert accounting["incremental_bytes"] == second_disk_bytes - first_disk_bytes
    # Every prospective deployment contains the prior isolated payload, even
    # the new shared candidate. Counterfactual omission must cost those files.
    for row in second["candidate_results"]:
        assert row["vector"]["deployment_bytes"] > _payload_size(old_adapter)
    deployed_weights = list((tmp_path / "step1" / "deployment").rglob("adapter_model.safetensors"))
    assert len(deployed_weights) == (1 if expected_family == "A" else 2)
    assert previous_state.bindings["old"].full_adapter == selector.state.bindings["old"].full_adapter
    # Selected bundle was moved out of staging, so add its disk size once.
    staged_bytes = _size(tmp_path / "step1" / "candidate_deployments") + second_disk_bytes
    temporary_bytes = _size(tmp_path / "step1" / "update_staging")
    assert temporary_bytes == _payload_size(new_adapter)
    assert accounting["peak_bytes"] == first_disk_bytes + temporary_bytes + staged_bytes
    assert len(accounting["peak_components"]) == 4  # parent, temp, A and D
    assert sorted(evaluator.old_calls) == [("old", False, None), ("old", True, 2048), ("old", True, 2048)]
    for row in second["candidate_results"]:
        assert row["evaluation"]["old_scene_f1"]["old"] == .8
    assert second["selected"]["full_dev_evaluation"]["old_scene_f1"]["old"] == .7
    loaded, _ = load_bundle(tmp_path / "step1" / "deployment")
    assert loaded.bindings["new"].family == expected_family
