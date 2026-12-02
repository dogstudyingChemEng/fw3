"""Copy verified independent-adapter evaluations into a new v3 run.

Only completed entries with the *exact* current evaluator identity are usable.
No sharing coefficients, residual evaluations, or signature caches are imported.
Source runs may have stopped later; each imported extraction must be complete.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .gpu_evaluate import GPUEvaluator, content_digest


class _Unusable(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prediction_file(metrics: Mapping[str, Any], root: Path) -> Path:
    value = metrics.get("prediction_path")
    if not isinstance(value, str) or not value:
        raise _Unusable("missing prediction path")
    path = Path(value)
    possibilities = [path] if path.is_absolute() else [root / path, path]
    found = {item.resolve() for item in possibilities if item.is_file()}
    found = {item for item in found if item.is_relative_to(root / "predictions")}
    if len(found) != 1:
        raise _Unusable("prediction file missing, ambiguous, or outside source predictions")
    result = found.pop()
    if result.suffix != ".jsonl" or ".partial." in result.name:
        raise _Unusable("prediction file is partial or not JSONL")
    return result


def _verify_predictions(metrics: Mapping[str, Any], root: Path) -> tuple[Path, str]:
    expected = metrics.get("prediction_sha256")
    if (not isinstance(expected, str) or len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected)):
        raise _Unusable("missing or invalid prediction SHA256")
    samples = metrics.get("samples")
    if type(samples) is not int or samples < 0:
        raise _Unusable("missing or invalid sample count")
    if "evaluated_samples" in metrics and metrics["evaluated_samples"] != samples:
        raise _Unusable("inconsistent evaluated sample count")
    path = _prediction_file(metrics, root)
    if _sha256(path) != expected:
        raise _Unusable("prediction SHA256 mismatch")
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not isinstance(json.loads(line), dict):
                raise _Unusable("prediction row is not an object")
            count += 1
    if count != samples:
        raise _Unusable("prediction row count mismatch")
    return path, expected


@dataclass
class _Entry:
    key: str
    metrics: dict[str, Any]
    cache_path: Path
    cache_sha256: str
    prediction_path: Path
    prediction_sha256: str
    source_root: Path


def _read_entry(evaluator: GPUEvaluator, cache_path: Path, source_root: Path,
                adapter_digests: Mapping[str, str]) -> _Entry:
    raw = cache_path.read_bytes()
    metrics = json.loads(raw)
    if not isinstance(metrics, dict):
        raise _Unusable("cache entry is not an object")
    identity = metrics.get("cache_identity")
    if not isinstance(identity, dict) or identity.get("representation") != "adapter":
        raise _Unusable("not an independent adapter evaluation")
    scene = identity.get("scene_id")
    if scene not in adapter_digests:
        raise _Unusable("scene has no current independent adapter")
    if identity.get("split") not in {"dev", "test"}:
        raise _Unusable("unsupported evaluation split")
    if type(identity.get("subset")) is not bool:
        raise _Unusable("invalid subset policy")
    subset_size = identity.get("subset_size")
    if subset_size is not None and (type(subset_size) is not int or subset_size < 1):
        raise _Unusable("invalid subset size")
    current = evaluator._identity(
        scene, adapter_digests[scene], split=identity["split"],
        subset=identity["subset"], subset_size=subset_size, representation="adapter",
    )
    key = content_digest(current)
    if identity != current or metrics.get("canonical_cache_key") != key:
        raise _Unusable("current identity or canonical key does not match")
    if cache_path.name != evaluator._cache_file(key).name:
        raise _Unusable("cache filename does not match its canonical key")
    for field in ("scene_id", "split", "subset", "subset_size", "requested_batch_size"):
        if field not in metrics or metrics[field] != identity[field]:
            raise _Unusable(f"metrics {field} does not match identity")
    if (metrics.get("oom_retries") != []
            or metrics.get("effective_batch_size") != identity["requested_batch_size"]):
        raise _Unusable("missing batch provenance or OOM-adapted execution cannot be reused")
    if not isinstance(metrics.get("span_multiset"), dict) or "f1" not in metrics["span_multiset"]:
        raise _Unusable("missing extraction metrics")
    path, digest = _verify_predictions(metrics, source_root)
    return _Entry(key, metrics, cache_path, hashlib.sha256(raw).hexdigest(), path, digest, source_root)


def import_independent_cache(
    evaluator: GPUEvaluator,
    source_roots: Sequence[str | Path],
    temp_adapters: Mapping[str, str | Path],
) -> dict[str, Any]:
    """Import exact verified D predictions; return an auditable JSON summary.

    Call after evaluator initialization, before new evaluation starts. Paths in
    ``source_roots`` are run directories (each containing ``eval_cache``).
    Invalid/incomplete/incompatible or OOM-adapted entries are skipped. Two valid entries for
    one identity with different prediction bytes raise before any files copy.
    Existing destination entries must also be valid and agree; they are never
    overwritten. This helper never invokes model inference.
    """
    target = Path(evaluator.output_root).resolve()
    roots = sorted({Path(root).resolve() for root in source_roots})
    if any(target.is_relative_to(root) or root.is_relative_to(target) for root in roots):
        raise ValueError("source and destination run directories must not overlap")
    if any(not (target / name).resolve().is_relative_to(target) for name in ("predictions", "eval_cache")):
        raise ValueError("destination cache directories must remain inside the destination run")
    adapter_digests = {
        scene: content_digest({name: evaluator._file_digest(Path(adapter) / name)
                               for name in ("adapter_model.safetensors", "adapter_config.json")})
        for scene, adapter in temp_adapters.items()
    }
    summary: dict[str, Any] = {
        "policy": "exact_independent_adapter_identity_and_verified_prediction_bytes",
        "source_roots": [str(root) for root in roots],
        "imported": 0, "already_present": 0, "duplicate_sources": 0, "skipped": 0,
        "entries": [],
    }
    accepted: dict[str, _Entry] = {}
    for root in roots:
        files = sorted((root / "eval_cache").glob("*.json"))
        if not files:
            summary["entries"].append({"source_root": str(root), "status": "skipped",
                                       "reason": "no completed evaluation cache files"})
            summary["skipped"] += 1
        for path in files:
            try:
                if not path.resolve().is_relative_to(root / "eval_cache") or ".partial." in path.name:
                    raise _Unusable("partial or external cache entry")
                entry = _read_entry(evaluator, path, root, adapter_digests)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                summary["entries"].append({"source_cache": str(path), "status": "skipped", "reason": str(error)})
                summary["skipped"] += 1
                continue
            previous = accepted.get(entry.key)
            if previous is not None:
                if previous.prediction_sha256 != entry.prediction_sha256:
                    raise ValueError(f"conflicting prediction bytes for cache key {entry.key}: "
                                     f"{previous.cache_path} and {entry.cache_path}")
                summary["duplicate_sources"] += 1
                summary["entries"].append({"source_cache": str(path), "status": "duplicate",
                                           "canonical_cache_key": entry.key})
                continue
            accepted[entry.key] = entry

    pending = []
    for entry in accepted.values():
        if evaluator._cache_file(entry.key).is_symlink():
            raise ValueError("destination cache entry must not be a symbolic link")
        existing = evaluator._cached(entry.key)
        if existing is None:
            pending.append(entry)
            continue
        try:
            _, existing_hash = _verify_predictions(existing, target)
        except (OSError, ValueError, TypeError) as error:
            raise ValueError(f"existing destination cache is invalid for {entry.key}: {error}") from error
        if (existing.get("cache_identity") != entry.metrics["cache_identity"]
                or existing.get("canonical_cache_key") != entry.key
                or existing_hash != entry.prediction_sha256):
            raise ValueError(f"conflicting destination cache for key {entry.key}")
        summary["already_present"] += 1
        summary["entries"].append({"source_cache": str(entry.cache_path), "status": "already_present",
                                   "canonical_cache_key": entry.key})

    for entry in pending:
        destination = target / "predictions" / f"imported_{entry.key}_{uuid.uuid4().hex}.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with entry.prediction_path.open("rb") as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            if _sha256(destination) != entry.prediction_sha256:
                raise ValueError(f"source prediction changed during import: {entry.prediction_path}")
            metrics = {**entry.metrics, "prediction_path": str(destination), "cache_import": {
                "source_root": str(entry.source_root), "source_cache": str(entry.cache_path),
                "source_cache_sha256": entry.cache_sha256,
                "source_prediction_path": str(entry.prediction_path),
                "source_prediction_sha256": entry.prediction_sha256,
                "canonical_cache_key": entry.key, "identity_exact_match": True,
            }}
            evaluator._store(entry.key, metrics)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        summary["imported"] += 1
        summary["entries"].append({"source_cache": str(entry.cache_path), "status": "imported",
                                   "canonical_cache_key": entry.key, "prediction_path": str(destination)})
    return summary
