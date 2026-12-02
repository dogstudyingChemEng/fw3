"""Public storage APIs agree with portable artifacts and declared disk inventory."""
from pathlib import Path

import pytest
import torch

from scfc_select_v3.deployment import deployment_files, load_bundle, write_bundle
from scfc_select_v3.state import ParameterBinding, ParameterOrganizationState
from scfc_select_v3.storage import (
    account_storage, accounting_from_paths, adapter_payload_bytes, serialize_actual,
)


def _disk_bytes(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _adapter(path: Path, size: int = 65536) -> Path:
    path.mkdir()
    (path / "adapter_model.safetensors").write_bytes(b"w" * size)
    (path / "adapter_config.json").write_bytes(b'{"r":2}')
    (path / "README.md").write_bytes(b"training notes")
    return path


def test_state_cost_matches_written_bundle_including_each_d_copy_and_reload(tmp_path):
    adapter = _adapter(tmp_path / "source")
    state = ParameterOrganizationState(schema_registry={"scenes": ["a", "b"]}, version=9)
    for scene in ("a", "b"):
        state.bind(ParameterBinding(scene, "D", full_adapter=str(adapter)))
    router = {"prototypes": torch.eye(2)}
    schemas = {"scenes": {"a": ["A"], "b": ["B"]}}
    target = tmp_path / "deployment"
    write_bundle(target, deployment_files(state, router=router, schemas=schemas))
    disk = _disk_bytes(target)
    assert state.deployment_bytes(router=router, schemas=schemas) == disk
    assert len(list(target.rglob("adapter_model.safetensors"))) == 2
    assert disk > 2 * adapter_payload_bytes(adapter)
    for file in adapter.iterdir():
        file.unlink()
    adapter.rmdir()
    loaded, loaded_router = load_bundle(target)
    assert loaded.deployment_bytes(router=loaded_router) == disk
    assert loaded.schema_registry == schemas
    with pytest.raises(FileNotFoundError):
        state.deployment_bytes(router=router, schemas=schemas)


def test_snapshot_is_authoritative_and_versions_are_counted_once(tmp_path):
    before = {"parameters.pt": {"weights": torch.ones(4)}}
    after = {"parameters.pt": {"weights": torch.ones(8)}, "router.json": {"route": "s"}}
    old, new = tmp_path / "old", tmp_path / "new"
    write_bundle(old, {name: serialize_actual(payload) for name, payload in before.items()})
    write_bundle(new, {name: serialize_actual(payload) for name, payload in after.items()})
    temporary = b"staged candidate"
    result = account_storage(
        before=before, after=after, shared_dictionary={"ignored_descriptive_input": torch.ones(10000)},
        parent_version=dict(before), new_version=dict(reversed(list(after.items()))), temporary_candidates={"proposal": temporary},
    )
    assert result.before_bytes == _disk_bytes(old)
    assert result.steady_bytes == result.after_bytes == _disk_bytes(new)
    assert result.incremental_bytes == _disk_bytes(new) - _disk_bytes(old)
    assert result.peak_bytes == _disk_bytes(old) + _disk_bytes(new) + len(temporary)
    assert sum(result.components.values()) == result.steady_bytes
    assert sum(result.peak_components.values()) == result.peak_bytes
    assert "parent_version" not in result.peak_components
    assert "new_version" not in result.peak_components
    assert any("authoritative" in note for note in result.notes)


def test_path_costs_count_actual_sizes_and_overlapping_temporary_files_once(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    (old / "weights").write_bytes(b"a" * 10000)
    (new / "weights").write_bytes(b"b" * 90000)
    temporary = _adapter(tmp_path / "temporary", 1000)
    result = accounting_from_paths(
        old, new, parent_version=old, new_version=new,
        temporary_adapters={"training": temporary, "same_files": temporary},
        temporary_paths={"candidate": new, "same_adapter_weights": temporary / "adapter_model.safetensors"},
    )
    assert result.before_bytes == 10000
    assert result.after_bytes == result.steady_bytes == 90000
    assert result.incremental_bytes == 80000
    assert result.peak_bytes == 100000 + adapter_payload_bytes(temporary)
    assert sum(size for name, size in result.peak_components.items() if name.startswith("temporary_adapter:")) == adapter_payload_bytes(temporary)
    assert result.peak_components["temporary_path:candidate"] == 0
    assert result.peak_components["temporary_path:same_adapter_weights"] == 0
    same = accounting_from_paths(new, new, temporary_paths={"same": new})
    assert same.before_bytes == same.after_bytes == same.steady_bytes == same.peak_bytes == 90000
    assert same.incremental_bytes == 0


def test_component_only_mode_has_consistent_steady_and_incremental_costs(tmp_path):
    adapter = _adapter(tmp_path / "adapter", 1024)
    dictionary, router = {"atoms": torch.ones(4)}, {"scene": "s"}
    scene = {"family": "D", "full_adapter": str(adapter)}
    result = account_storage(shared_dictionary=dictionary, router=router, scene_parameters={"s": scene})
    output = tmp_path / "component_files"
    write_bundle(output, {"dictionary.pt": serialize_actual(dictionary), "router.json": serialize_actual(router),
                          "binding.json": serialize_actual({"family": "D"}),
                          "adapter_model.safetensors": (adapter / "adapter_model.safetensors").read_bytes(),
                          "adapter_config.json": (adapter / "adapter_config.json").read_bytes()})
    assert result.before_bytes == 0
    assert result.steady_bytes == result.after_bytes == result.incremental_bytes == result.peak_bytes == _disk_bytes(output)
    assert any("component-only" in note for note in result.notes)


@pytest.mark.parametrize("mode", ["adapter", "scene", "snapshot", "temporary", "path"])
def test_missing_declared_files_fail_instead_of_reporting_zero(tmp_path, mode):
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "adapter_model.safetensors").write_bytes(b"weights")
    with pytest.raises(FileNotFoundError):
        if mode == "adapter":
            adapter_payload_bytes(incomplete)
        elif mode == "scene":
            account_storage(scene_parameters={"s": {"full_adapter": str(incomplete)}})
        elif mode == "snapshot":
            account_storage(after={"_adapter_paths": {"s": incomplete}})
        elif mode == "temporary":
            account_storage(after={}, temporary_adapters={"s": incomplete})
        else:
            accounting_from_paths(tmp_path / "missing", incomplete)


def test_d_binding_without_adapter_is_invalid():
    binding = ParameterBinding("s", "D")
    state = ParameterOrganizationState(bindings={"s": binding})
    with pytest.raises(ValueError, match="lacks an adapter"):
        binding.deployment_bytes()
    with pytest.raises(ValueError, match="lacks an adapter"):
        state.deployment_bytes()


def test_additional_version_inventory_includes_adapter_files_and_missing_errors(tmp_path):
    adapter = _adapter(tmp_path / "adapter", 2048)
    version = {"binding.json": {"family": "D"}, "_adapter_paths": {"s": adapter}}
    result = account_storage(after={"active.bin": b"new"}, parent_version=version)
    assert result.peak_bytes == 3 + len(serialize_actual({"family": "D"})) + adapter_payload_bytes(adapter)
    (adapter / "adapter_config.json").unlink()
    with pytest.raises(FileNotFoundError):
        account_storage(after={"active.bin": b"new"}, parent_version=version)


def test_snapshot_removal_preserves_negative_incremental_bytes():
    result = account_storage(before={"old.bin": b"old payload"}, after={})
    assert result.steady_bytes == result.after_bytes == 0
    assert result.incremental_bytes == -len(b"old payload")
    assert result.peak_bytes == result.before_bytes == len(b"old payload")
