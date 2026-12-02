"""Actual serialized byte accounting for steady, peak and incremental costs."""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field, asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import torch


def serialize_actual(value: Any) -> bytes:
    """Serialize the payload in its deployment representation and return bytes."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, torch.Tensor):
        buffer = io.BytesIO()
        torch.save(value.detach().cpu().contiguous(), buffer, pickle_protocol=2)
        return buffer.getvalue()
    def contains_tensor(item: Any) -> bool:
        if isinstance(item, torch.Tensor):
            return True
        if isinstance(item, Mapping):
            return any(contains_tensor(k) or contains_tensor(v) for k, v in item.items())
        if isinstance(item, (list, tuple, set)):
            return any(contains_tensor(v) for v in item)
        if is_dataclass(item):
            return contains_tensor(asdict(item))
        return False
    if is_dataclass(value):
        value = asdict(value)
    def strip_update_only(item: Any) -> Any:
        if is_dataclass(item):
            return strip_update_only(asdict(item))
        if isinstance(item, Mapping):
            return {key: strip_update_only(val) for key, val in item.items() if key not in {"signatures", "token_ids"}}
        if isinstance(item, list):
            return [strip_update_only(val) for val in item]
        if isinstance(item, tuple):
            return tuple(strip_update_only(val) for val in item)
        return item
    value = strip_update_only(value)
    if contains_tensor(value):
        buffer = io.BytesIO()
        torch.save(value, buffer, pickle_protocol=2)
        return buffer.getvalue()
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()


def serialized_bytes(value: Any) -> int:
    return len(serialize_actual(value))


def file_bytes(path: str | Path) -> int:
    path = Path(path)
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.is_dir() else path.stat().st_size


def _adapter_files(path: str | Path) -> list[Path]:
    path = Path(path)
    if not path.is_dir():
        if not path.is_file():
            raise FileNotFoundError(path)
        return [path]
    files = [path / name for name in ("adapter_model.safetensors", "adapter_config.json")]
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(file)
    return files


def adapter_payload_bytes(path: str | Path) -> int:
    """Required adapter payload files; missing weights/configuration are errors."""
    return sum(file.stat().st_size for file in _adapter_files(path))


@dataclass
class StorageAccounting:
    steady_bytes: int
    peak_bytes: int
    before_bytes: int
    after_bytes: int
    incremental_bytes: int
    components: dict[str, int] = field(default_factory=dict)
    peak_components: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


# Each entry is one independently serialized artifact, or one existing file.
# Physical identities allow overlapping path inventories to count a file once.
_Entries = list[tuple[str, int, str | None]]


def _path_entries(path: str | Path, prefix: str = "") -> _Entries:
    path = Path(path)
    if path.is_dir():
        files = sorted(file for file in path.rglob("*") if file.is_file())
        return [(prefix + str(file.relative_to(path)), file.stat().st_size, str(file.resolve()))
                for file in files]
    return [(prefix + path.name, path.stat().st_size, str(path.resolve()))]


def _adapter_entries(path: str | Path, prefix: str) -> _Entries:
    return [(prefix + file.name, file.stat().st_size, str(file.resolve()))
            for file in _adapter_files(path)]


def _snapshot_entries(snapshot: Mapping[str, Any] | str | Path | None) -> _Entries:
    if snapshot is None:
        return []
    if isinstance(snapshot, (str, Path)):
        return _path_entries(snapshot)
    entries = [(str(name), serialized_bytes(payload), None)
               for name, payload in snapshot.items() if name != "_adapter_paths"]
    for name, path in (snapshot.get("_adapter_paths") or {}).items():
        entries.extend(_adapter_entries(path, f"adapter:{name}/"))
    return entries


def _components(entries: _Entries, seen_paths: set[str] | None = None) -> dict[str, int]:
    seen = seen_paths if seen_paths is not None else set()
    components = {}
    for name, size, physical_path in entries:
        if physical_path is not None:
            if physical_path in seen:
                continue
            seen.add(physical_path)
        components[name] = components.get(name, 0) + size
    return components


def _same_snapshot(value: Any, snapshot: Any) -> bool:
    if value is snapshot:
        return True
    if isinstance(value, (str, Path)) and isinstance(snapshot, (str, Path)):
        return Path(value).resolve() == Path(snapshot).resolve()
    if isinstance(value, Mapping) and isinstance(snapshot, Mapping):
        if value.keys() != snapshot.keys():
            return False
        for name in value:
            if name == "_adapter_paths":
                left = {key: str(Path(path).resolve()) for key, path in (value[name] or {}).items()}
                right = {key: str(Path(path).resolve()) for key, path in (snapshot[name] or {}).items()}
                if left != right:
                    return False
            elif serialize_actual(value[name]) != serialize_actual(snapshot[name]):
                return False
        return True
    return False


def account_storage(
    *,
    before: Mapping[str, Any] | str | Path | None = None,
    after: Mapping[str, Any] | str | Path | None = None,
    shared_dictionary: Any = None,
    scene_parameters: Mapping[str, Any] | None = None,
    router: Any = None,
    schema_registry: Any = None,
    version_state: Any = None,
    temporary_candidates: Mapping[str, Any] | None = None,
    temporary_adapters: Mapping[str, str | Path] | None = None,
    parent_version: Any = None,
    new_version: Any = None,
    temporary_paths: Mapping[str, str | Path] | None = None,
) -> StorageAccounting:
    """Count the declared serialized inventory, without inferring process memory.

    A snapshot mapping describes separately serialized files (raw bytes remain
    raw); ``_adapter_paths`` adds required existing adapter payload files. A path
    snapshot includes every file in that tree. Supplied snapshots are
    authoritative: after defines steady storage, and before/after coexist at
    the declared update peak. Explicit steady components are ignored in this
    mode. With no snapshots, those components define the new deployment.

    Temporary payloads are separate serialized artifacts; temporary paths and
    adapters are existing files. Overlapping physical paths count once. Version
    arguments matching the corresponding snapshot are aliases, not extra copies;
    other version arguments declare additional artifacts present at peak. Version
    mappings use the same separate-file convention as snapshot mappings.
    Historical archives, training logs, caches or memory enter the total only
    if the caller explicitly includes them in these inventories.
    """
    snapshot_mode = before is not None or after is not None
    notes = ["declared serialized artifact inventory; not a process-memory measurement"]
    before_entries = _snapshot_entries(before)
    after_entries = _snapshot_entries(after)
    if snapshot_mode:
        notes.append("snapshots are authoritative; explicit steady component arguments do not add bytes")
    else:
        for name, payload in (("shared_dictionary", shared_dictionary), ("router", router),
                              ("schema_registry", schema_registry), ("version_state", version_state)):
            if payload is not None:
                after_entries.append((name, serialized_bytes(payload), None))
        for scene, payload in sorted((scene_parameters or {}).items()):
            if isinstance(payload, Mapping) and payload.get("family") == "D" and not payload.get("full_adapter"):
                raise ValueError(f"D binding lacks an adapter: {scene}")
            if isinstance(payload, Mapping) and payload.get("full_adapter"):
                after_entries.extend(_adapter_entries(payload["full_adapter"], f"scene:{scene}/"))
                payload = {key: value for key, value in payload.items() if key != "full_adapter"}
            after_entries.append((f"scene:{scene}", serialized_bytes(payload), None))
        notes.append("component-only mode treats each supplied component as a separate serialized artifact")
    components = _components(after_entries)
    before_bytes = sum(_components(before_entries).values())
    after_bytes = steady = sum(components.values())
    seen_paths: set[str] = set()
    peak_components = {"after_deployment": sum(_components(after_entries, seen_paths).values())}
    if before is not after:
        peak_components["parent_deployment"] = sum(_components(before_entries, seen_paths).values())
    for name, payload in sorted((temporary_candidates or {}).items()):
        peak_components[f"temporary:{name}"] = serialized_bytes(payload)
    for name, path in sorted((temporary_adapters or {}).items()):
        peak_components[f"temporary_adapter:{name}"] = sum(
            _components(_adapter_entries(path, ""), seen_paths).values())
    for name, path in sorted((temporary_paths or {}).items()):
        peak_components[f"temporary_path:{name}"] = sum(_components(_path_entries(path), seen_paths).values())
    for name, value, snapshot in (("parent_version", parent_version, before),
                                  ("new_version", new_version, after)):
        if value is None or (snapshot is not None and _same_snapshot(value, snapshot)):
            continue
        if isinstance(value, (str, Path, Mapping)):
            size = sum(_components(_snapshot_entries(value), seen_paths).values())
        else:
            size = serialized_bytes(value)
        peak_components[name] = size
    notes.append("peak is declared coexistence of parent, after and temporary artifacts; snapshot aliases and physical path overlaps count once")
    return StorageAccounting(
        steady_bytes=steady,
        peak_bytes=sum(peak_components.values()),
        before_bytes=before_bytes,
        after_bytes=after_bytes,
        incremental_bytes=after_bytes - before_bytes,
        components=components,
        peak_components=peak_components,
        notes=notes,
    )


def accounting_from_paths(before: str | Path, after: str | Path, **kwargs: Any) -> StorageAccounting:
    """Stat both trees, including all their files, plus declared temporary artifacts.

    The two versions coexist at peak; an identical or overlapping physical path
    counts once. Pass deployment directories, not run roots, to exclude logs.
    """
    return account_storage(before=Path(before), after=Path(after), **kwargs)
