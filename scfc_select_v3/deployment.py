"""Reloadable deployment bundles; bytes are the files actually written.

Training/evaluation caches, dense evaluation deltas and function signatures
are not deployment data. Adapter weights are copied, never replaced by paths.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import torch

from scfc_select_v2.state import AtomDictionary, BlockSparseResidual, GroupState, LowRankResidual
from .state import ParameterBinding, ParameterOrganizationState
from .storage import serialize_actual


def _name(identifier: str) -> str:
    return hashlib.sha256(identifier.encode()).hexdigest()[:20]


def deployment_files(state: ParameterOrganizationState, *, router: Any = None,
                     schemas: Any = None) -> dict[str, bytes]:
    """Canonical portable files, shared by costing, writing and reload tests."""
    files: dict[str, bytes] = {}
    groups = {}
    for key, group in sorted(state.groups.items()):
        row = asdict(group)
        # Original source paths are provenance, not deployment dependencies.
        row["seed_adapter"] = ""
        for module in row["modules"].values():
            module.pop("signatures", None)
        groups[key] = row
    bindings = {}
    for scene, binding in sorted(state.bindings.items()):
        row = asdict(binding)
        row["residual_kind"] = ("low_rank" if isinstance(binding.residual, LowRankResidual)
                                else "block_sparse" if isinstance(binding.residual, BlockSparseResidual) else None)
        if binding.family == "D":
            if not binding.full_adapter:
                raise ValueError(f"D binding lacks an adapter: {scene}")
            directory = f"adapters/{_name(scene)}"
            for filename in ("adapter_model.safetensors", "adapter_config.json"):
                source = Path(binding.full_adapter) / filename
                files[f"{directory}/{filename}"] = source.read_bytes()
            row["full_adapter"] = directory
        bindings[scene] = row
    files["parameters.pt"] = serialize_actual({"groups": groups, "bindings": bindings})
    files["router.pt"] = serialize_actual(router if router is not None else {})
    files["schemas.json"] = serialize_actual(schemas if schemas is not None else state.schema_registry)
    files["version.json"] = serialize_actual({"format_version": 3, "version": state.version})
    return files


def byte_count(files: Mapping[str, bytes]) -> int:
    return sum(len(payload) for payload in files.values())


def write_bundle(directory: str | Path, files: Mapping[str, bytes]) -> dict[str, int]:
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"refusing to overwrite deployment: {directory}")
    for name, payload in files.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    measured = {name: (directory / name).stat().st_size for name in files}
    if sum(measured.values()) != byte_count(files):
        raise IOError("deployment measurement differs from bytes written")
    return measured


def _load_payload(path: Path) -> Any:
    import json
    data = path.read_bytes()
    if data.startswith(b"PK"):
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return json.loads(data)


def load_bundle(directory: str | Path) -> tuple[ParameterOrganizationState, Any]:
    root = Path(directory)
    payload = _load_payload(root / "parameters.pt")
    state = ParameterOrganizationState(schema_registry=_load_payload(root / "schemas.json"),
                                       version=_load_payload(root / "version.json")["version"])
    for key, row in payload["groups"].items():
        row["modules"] = {name: AtomDictionary(**module) for name, module in row["modules"].items()}
        state.groups[key] = GroupState(**row)
    for scene, row in payload["bindings"].items():
        kind = row.pop("residual_kind")
        if kind == "low_rank":
            row["residual"] = LowRankResidual(**row["residual"])
        elif kind == "block_sparse":
            row["residual"] = BlockSparseResidual(**row["residual"])
        if row["full_adapter"]:
            row["full_adapter"] = str(root / row["full_adapter"])
        state.bindings[scene] = ParameterBinding(**row)
    return state, _load_payload(root / "router.pt")


def materialize_binding(state: ParameterOrganizationState, scene: str) -> dict[str, torch.Tensor]:
    from scfc_select_v2.lora_io import adapter_deltas
    binding = state.bindings[scene]
    if binding.family == "D":
        return adapter_deltas(binding.full_adapter)
    group = state.groups[binding.group_id]
    values = {key: module.delta(binding.coefficients[key]) for key, module in group.modules.items()}
    if binding.residual is not None:
        values = {key: value + binding.residual.delta(key) for key, value in values.items()}
    return values
