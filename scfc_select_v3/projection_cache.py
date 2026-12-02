"""Exact, read-only reuse of the legacy sparse projection entries.

This cache contains integer projection indices and signs, never model outputs,
weights, deltas, or an alternative numerical decomposition. The generator calls
the unchanged legacy ``projection_entries`` function for every layer and text.
Only an atomically published, complete manifest makes a cache readable.

The returned mapping has the same keys as ``JVPSignatureBank._entries`` and can
be installed externally with ``bank._entries.update(load_projection_cache(...))``.
Each value is a view of a read-only memory map, allowing concurrent processes
to share the file-backed pages without allocating a private copy of the bank.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import inspect
import json
import multiprocessing
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from scfc_lora.function_signature import SignatureConfig, projection_entries


MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = 1
ProjectionEntries = dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_identity() -> dict[str, str]:
    path = Path(inspect.getfile(projection_entries))
    return {"module": "scfc_lora.function_signature", "function": "projection_entries",
            "file": path.name, "sha256": _file_sha256(path)}


def _config_json(config: SignatureConfig) -> dict[str, Any]:
    # JSON normalizes the positions tuple to an array on both read and write.
    return json.loads(json.dumps(asdict(config), allow_nan=False))


def _validate_request(input_dim: int, layer_ids: Sequence[int], text_count: int,
                      config: SignatureConfig) -> tuple[list[int], int]:
    def positive_int(value: Any, name: str) -> None:
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    positive_int(input_dim, "input_dim")
    positive_int(text_count, "text_count")
    if text_count > 256:
        raise ValueError("text_count must be in [1,256]")
    positive_int(config.output_dim, "config.output_dim")
    positive_int(config.density_denominator, "config.density_denominator")
    if type(config.seed) is not int:
        raise ValueError("config.seed must be an integer")
    layers = list(layer_ids)
    if not layers or any(type(layer) is not int or layer < 0 for layer in layers):
        raise ValueError("layer_ids must contain non-negative integers")
    if len(set(layers)) != len(layers):
        raise ValueError("layer_ids must be unique")
    fan = input_dim // config.density_denominator
    if fan < 1:
        raise ValueError("input dimension is too small for the fixed density")
    if input_dim > np.iinfo(np.int32).max:
        raise ValueError("input_dim exceeds int32 column storage")
    _config_json(config)
    return sorted(layers), fan


def _array_name(layer_id: int, name: str) -> str:
    return f"layer_{layer_id:04d}_{name}.npy"


def _prepare_layer(root: str, layer_id: int, input_dim: int, text_count: int,
                   config: SignatureConfig) -> dict[str, Any]:
    """One CPU worker owns exactly one pair of layer files at a time."""
    shape = (text_count, config.output_dim, input_dim // config.density_denominator)
    paths = {name: Path(root) / _array_name(layer_id, name) for name in ("columns", "signs")}
    # Fresh-output checks and the exclusive build marker prohibit overwriting a
    # previous run. Exclusive creation also guards against unexpected collisions.
    for path in paths.values():
        with path.open("xb"):
            pass
    columns = np.lib.format.open_memmap(paths["columns"], mode="w+", dtype=np.int32, shape=shape)
    signs = np.lib.format.open_memmap(paths["signs"], mode="w+", dtype=np.int8, shape=shape)
    try:
        for text_id in range(text_count):
            columns[text_id], signs[text_id] = projection_entries(input_dim, layer_id, text_id, config)
        columns.flush()
        signs.flush()
    finally:
        # No writable mappings escape the preparation process.
        del columns, signs
    result: dict[str, Any] = {"layer_id": layer_id}
    for name, path in paths.items():
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        result[name] = {"file": path.name, "sha256": _file_sha256(path), "size_bytes": path.stat().st_size,
                        "shape": list(shape), "dtype": "int32" if name == "columns" else "int8"}
    return result


def prepare_projection_cache(root: str | Path, *, input_dim: int,
                             layer_ids: Sequence[int], text_count: int = 256,
                             config: SignatureConfig = SignatureConfig(),
                             workers: int = 4) -> dict[str, Any]:
    """Create a new exact cache, refusing any nonempty destination.

    Failure leaves incomplete files for inspection and never publishes a
    complete manifest. A retry must use a fresh empty output directory. The
    production default is all 256 calibration IDs; smaller counts are useful
    only for explicitly limited validation runs.
    """
    layers, fan = _validate_request(input_dim, layer_ids, text_count, config)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"projection cache output must be new and empty: {root}")
    marker = root / ".building"
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(f"pid={os.getpid()}\n")
    source = _source_identity()
    if workers == 1:
        records = [_prepare_layer(str(root), layer, input_dim, text_count, config) for layer in layers]
    else:
        # Spawn avoids inheriting GPU/runtime state if a caller already imported
        # or initialized a model. Workers only execute the legacy CPU generator.
        with ProcessPoolExecutor(max_workers=min(workers, len(layers)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_prepare_layer, str(root), layer, input_dim, text_count, config)
                       for layer in layers]
            records = [future.result() for future in futures]
    if _source_identity() != source:
        raise ValueError("projection source changed during cache preparation")
    manifest = {"schema_version": SCHEMA_VERSION, "status": "complete", "source": source,
                "config": _config_json(config), "input_dim": input_dim, "text_count": text_count,
                "layer_ids": layers, "fan": fan, "layers": records,
                "total_array_bytes": sum(record[name]["size_bytes"] for record in records
                                          for name in ("columns", "signs"))}
    temporary = root / f".{MANIFEST_NAME}.tmp"
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, root / MANIFEST_NAME)
    marker.unlink()
    directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return manifest


def _load_array(root: Path, record: Any, *, layer_id: int, name: str,
                shape: tuple[int, int, int], input_dim: int) -> np.memmap:
    expected_dtype = np.dtype(np.int32 if name == "columns" else np.int8)
    expected_name = _array_name(layer_id, name)
    if not isinstance(record, dict) or record.get("file") != expected_name:
        raise ValueError(f"invalid {name} file declaration for layer {layer_id}")
    if record.get("shape") != list(shape) or record.get("dtype") != expected_dtype.name:
        raise ValueError(f"invalid {name} shape or dtype declaration for layer {layer_id}")
    path = root / expected_name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or nonregular projection cache array: {path}")
    if "size_bytes" in record and (type(record["size_bytes"]) is not int
                                   or record["size_bytes"] != path.stat().st_size):
        raise ValueError(f"projection cache array size mismatch: {path}")
    if record.get("sha256") != _file_sha256(path):
        raise ValueError(f"projection cache array SHA256 mismatch: {path}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(array, np.memmap) or array.shape != shape or array.dtype != expected_dtype:
        raise ValueError(f"invalid projection cache array shape or dtype: {path}")
    if array.flags.writeable or not array.flags.c_contiguous:
        raise ValueError(f"projection cache array must be read-only and C-contiguous: {path}")
    # Validate bounded slices instead of allocating layer-sized boolean masks.
    for entries in array:
        if name == "columns":
            if np.any(entries < 0) or np.any(entries >= input_dim):
                raise ValueError(f"projection cache column bounds violation: {path}")
        elif np.any((entries != -1) & (entries != 1)):
            raise ValueError(f"projection cache signs must be -1 or +1: {path}")
    return array


def load_projection_cache(root: str | Path, *, input_dim: int,
                          layer_ids: Sequence[int], text_count: int = 256,
                          config: SignatureConfig = SignatureConfig()) -> ProjectionEntries:
    """Verify and memory-map a complete cache, or return {} if none is complete.

    A missing manifest (including an interrupted preparation) is a normal cache
    miss. An existing manifest is a declaration and must match source, config,
    dimensions, every array checksum, and integer value constraints. Any failure
    raises ``ValueError``; a corrupt declared cache is never silently ignored.
    The loader never creates or rewrites files.
    """
    layers, fan = _validate_request(input_dim, layer_ids, text_count, config)
    root = Path(root)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.exists() and not manifest_path.is_symlink():
        return {}
    try:
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError("projection cache manifest must be a regular file")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("projection cache manifest must be an object")
        expected = {"schema_version": SCHEMA_VERSION, "status": "complete",
                    "source": _source_identity(), "config": _config_json(config),
                    "input_dim": input_dim, "text_count": text_count,
                    "layer_ids": layers, "fan": fan}
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"projection cache {key} mismatch")
        records = manifest.get("layers")
        if (not isinstance(records, list) or len(records) != len(layers)
                or any(not isinstance(record, dict) for record in records)
                or [record.get("layer_id") for record in records] != layers):
            raise ValueError("projection cache layers mismatch")
        shape = (text_count, config.output_dim, fan)
        result: ProjectionEntries = {}
        for record in records:
            layer = record["layer_id"]
            columns = _load_array(root, record.get("columns"), layer_id=layer, name="columns",
                                  shape=shape, input_dim=input_dim)
            signs = _load_array(root, record.get("signs"), layer_id=layer, name="signs",
                                shape=shape, input_dim=input_dim)
            for text_id in range(text_count):
                result[(layer, input_dim, text_id)] = (columns[text_id], signs[text_id])
        # Early v1 writers omitted footprint metadata. Derive actual file sizes
        # in either case and validate optional declarations when present.
        total_array_bytes = sum((root / record[name]["file"]).stat().st_size for record in records
                                for name in ("columns", "signs"))
        if "total_array_bytes" in manifest and (type(manifest["total_array_bytes"]) is not int
                                               or manifest["total_array_bytes"] != total_array_bytes):
            raise ValueError("projection cache total_array_bytes mismatch")
        return result
    except (OSError, TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"invalid projection cache at {root}: {exc}") from exc
