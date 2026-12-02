"""Reuse completed, exactly identified dense-update evaluations before a new run.

This is an initialization-only optimization. It never modifies a source run,
evaluates a model, imports a partial/OOM-adapted prediction, or substitutes one
parameter update for another. A future evaluation can hit an imported entry
only by computing the same dense tensor digest and complete evaluator identity.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from .cache_import import _Entry, _Unusable, _sha256, _verify_predictions
from .gpu_evaluate import GPUEvaluator, content_digest


_PATH_PROVENANCE = {"projection_precomputation", "validation_evidence", "scope", "source_file"}


def _is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _numeric_provenance(value: Mapping[str, Any]) -> str:
    """Compare JSON-equivalent metadata while excluding cache/evidence paths."""
    if not isinstance(value, Mapping) or value.get("backend") != "jvp" or value.get("semantics") != "strict_jvp":
        raise ValueError("dense cache reuse requires strict JVP provenance")
    if not _is_sha256(value.get("source_sha256")) or not _is_sha256(value.get("base_state_sha256")):
        raise ValueError("JVP provenance requires valid source and base hashes")
    if not isinstance(value.get("local_linearization_dtype"), str) or not value["local_linearization_dtype"]:
        raise ValueError("JVP provenance lacks the local linearization dtype")
    if not isinstance(value.get("model_metadata"), Mapping) or not value["model_metadata"]:
        raise ValueError("JVP provenance lacks model metadata")
    return json.dumps({key: item for key, item in value.items() if key not in _PATH_PROVENANCE},
                      sort_keys=True, allow_nan=False)


def _source_provenance(root: Path, current: Mapping[str, Any], current_numeric: str) -> dict[str, Any]:
    """Fail before copying anything if an explicitly supplied run is incompatible."""
    config_path = root / "run_config.json"
    if config_path.is_symlink() or not config_path.is_file():
        raise ValueError(f"source run_config is missing or symbolic: {root}")
    raw = config_path.read_bytes()
    config = json.loads(raw)
    if not isinstance(config, dict) or config.get("signature_backend") != "jvp":
        raise ValueError(f"source run is not a JVP experiment: {root}")
    provenance = config.get("signature_provenance")
    if not isinstance(provenance, dict) or _numeric_provenance(provenance) != current_numeric:
        raise ValueError(f"source JVP/base/model/numeric provenance differs: {root}")
    source_hashes = config.get("source_sha256", {})
    if not isinstance(source_hashes, dict):
        raise ValueError(f"source snapshot hashes are missing: {root}")
    checked = {}
    for name in ("gpu_evaluate.py", "jvp_signatures.py"):
        snapshot = root / "source_snapshot" / name
        if snapshot.is_symlink() or not snapshot.is_file() or not snapshot.resolve().is_relative_to(root):
            raise ValueError(f"source snapshot is missing or external: {snapshot}")
        digest = _sha256(snapshot)
        if digest != source_hashes.get(name) or digest != _sha256(Path(__file__).with_name(name)):
            raise ValueError(f"source snapshot differs from recorded/current implementation: {snapshot}")
        checked[name] = digest
    if checked["jvp_signatures.py"] != current["source_sha256"]:
        raise ValueError(f"source JVP snapshot differs from numerical provenance: {root}")
    return {"source_root": str(root), "run_config_sha256": hashlib.sha256(raw).hexdigest(),
            "source_snapshot_sha256": checked, "base_state_sha256": current["base_state_sha256"],
            "numeric_provenance_exact_match": True}


def _read_dense_entry(evaluator: GPUEvaluator, path: Path, root: Path) -> _Entry:
    raw = path.read_bytes()
    metrics = json.loads(raw)
    if not isinstance(metrics, dict):
        raise _Unusable("cache entry is not an object")
    identity = metrics.get("cache_identity")
    if not isinstance(identity, dict) or identity.get("representation") != "dense_delta":
        raise _Unusable("not a dense-delta evaluation")
    payload = identity.get("payload_sha256")
    if not _is_sha256(payload):
        raise _Unusable("invalid dense parameter SHA256")
    if identity.get("split") not in {"dev", "test"} or type(identity.get("subset")) is not bool:
        raise _Unusable("invalid evaluation split/subset policy")
    size = identity.get("subset_size")
    if size is not None and (type(size) is not int or size < 1):
        raise _Unusable("invalid subset size")
    current = evaluator._identity(identity.get("scene_id"), payload, split=identity["split"],
                                  subset=identity["subset"], subset_size=size, representation="dense_delta")
    key = content_digest(current)
    if identity != current or metrics.get("canonical_cache_key") != key:
        raise _Unusable("current evaluator identity or canonical key does not match")
    if path.name != evaluator._cache_file(key).name:
        raise _Unusable("cache filename does not match its canonical key")
    for field in ("scene_id", "split", "subset", "subset_size", "requested_batch_size"):
        if field not in metrics or metrics[field] != identity[field]:
            raise _Unusable(f"metrics {field} does not match identity")
    if metrics.get("oom_retries") != [] or metrics.get("effective_batch_size") != identity["requested_batch_size"]:
        raise _Unusable("missing batch provenance or OOM-adapted execution cannot be reused")
    if not isinstance(metrics.get("span_multiset"), dict) or "f1" not in metrics["span_multiset"]:
        raise _Unusable("missing extraction metrics")
    prediction, digest = _verify_predictions(metrics, root)
    return _Entry(key, metrics, path, hashlib.sha256(raw).hexdigest(), prediction, digest, root)


def import_dense_cache(
    evaluator: GPUEvaluator,
    source_roots: Sequence[str | Path],
    signature_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Copy exact dense-update predictions into an initialized, not-yet-running evaluator.

    Source runs may still be computing other entries. Only their completed
    cache records are read. Incompatible source provenance or conflicting
    completed predictions raises before copying; unusable individual entries
    are recorded as skipped. Independent adapters use the separate importer.
    """
    current_numeric = _numeric_provenance(signature_provenance)
    target = Path(evaluator.output_root).resolve()
    roots = sorted({Path(root).resolve() for root in source_roots})
    if any(target.is_relative_to(root) or root.is_relative_to(target) for root in roots):
        raise ValueError("source and destination run directories must not overlap")
    if any(not (target / name).resolve().is_relative_to(target) for name in ("predictions", "eval_cache")):
        raise ValueError("destination cache directories must remain inside the destination run")
    # Preflight every explicit source before any destination file is created.
    provenance = {root: _source_provenance(root, signature_provenance, current_numeric) for root in roots}
    summary: dict[str, Any] = {
        "policy": "exact_jvp_dense_delta_identity_and_verified_prediction_bytes",
        "scope": "initialization only; future hits require the exact dense parameter digest",
        "source_roots": [str(root) for root in roots], "source_provenance": list(provenance.values()),
        "imported": 0, "already_present": 0, "duplicate_sources": 0, "skipped": 0, "entries": [],
    }
    accepted: dict[str, _Entry] = {}
    for root in roots:
        files = sorted((root / "eval_cache").glob("*.json"))
        if not files:
            summary["entries"].append({"source_root": str(root), "status": "skipped", "reason": "no completed cache files"})
            summary["skipped"] += 1
        for path in files:
            try:
                if path.is_symlink() or not path.resolve().is_relative_to(root / "eval_cache") or ".partial." in path.name:
                    raise _Unusable("partial or external cache entry")
                entry = _read_dense_entry(evaluator, path, root)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                summary["entries"].append({"source_cache": str(path), "status": "skipped", "reason": str(error)})
                summary["skipped"] += 1
                continue
            previous = accepted.get(entry.key)
            if previous is not None:
                if previous.prediction_sha256 != entry.prediction_sha256:
                    raise ValueError(f"conflicting prediction bytes for cache key {entry.key}: {previous.cache_path} and {entry.cache_path}")
                summary["duplicate_sources"] += 1
                summary["entries"].append({"source_cache": str(path), "status": "duplicate", "canonical_cache_key": entry.key})
            else:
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
            _, digest = _verify_predictions(existing, target)
        except (OSError, ValueError, TypeError) as error:
            raise ValueError(f"existing destination cache is invalid for {entry.key}: {error}") from error
        if (existing.get("cache_identity") != entry.metrics["cache_identity"]
                or existing.get("canonical_cache_key") != entry.key or digest != entry.prediction_sha256
                or existing.get("oom_retries") != []
                or existing.get("effective_batch_size") != entry.metrics["requested_batch_size"]):
            raise ValueError(f"conflicting destination cache for key {entry.key}")
        summary["already_present"] += 1
        summary["entries"].append({"source_cache": str(entry.cache_path), "status": "already_present", "canonical_cache_key": entry.key})

    for entry in pending:
        destination = target / "predictions" / f"imported_dense_{entry.key}_{uuid.uuid4().hex}.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            if _sha256(entry.cache_path) != entry.cache_sha256:
                raise ValueError(f"source cache changed during import: {entry.cache_path}")
            with entry.prediction_path.open("rb") as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            if _sha256(destination) != entry.prediction_sha256:
                raise ValueError(f"source prediction changed during import: {entry.prediction_path}")
            metrics = {**entry.metrics, "prediction_path": str(destination), "cache_import": {
                "kind": "dense_delta", "source_root": str(entry.source_root), "source_cache": str(entry.cache_path),
                "source_cache_sha256": entry.cache_sha256, "source_prediction_path": str(entry.prediction_path),
                "source_prediction_sha256": entry.prediction_sha256, "canonical_cache_key": entry.key,
                "identity_exact_match": True, "source_run_config_sha256": provenance[entry.source_root]["run_config_sha256"],
                "source_base_state_sha256": signature_provenance["base_state_sha256"],
                "source_jvp_sha256": signature_provenance["source_sha256"],
            }}
            evaluator._store(entry.key, metrics)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        summary["imported"] += 1
        summary["entries"].append({"source_cache": str(entry.cache_path), "status": "imported",
                                  "canonical_cache_key": entry.key, "prediction_path": str(destination)})
    return summary
