"""Disk cache for adapter and rank-1 atom function signatures.

Signatures depend on the model, calibration set, projection seed and the exact
adapter weights.  The cache stores a metadata fingerprint alongside the arrays
and refuses to reuse mismatched entries.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from scfc_lora.function_signature import SignatureConfig, SignatureEngine


@contextmanager
def _cache_lock(path: Path):
    lock_path = Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _atomic_savez(path: Path, arrays: Mapping[str, Any]) -> None:
    temp = Path(str(path) + f".tmp.{os.getpid()}.npz")
    np.savez(temp, **arrays)
    os.replace(temp, path)


def _atomic_text(path: Path, text: str) -> None:
    temp = Path(str(path) + f".tmp.{os.getpid()}")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibration_sha() -> str:
    return sha256_file("specs/calibration_c_star.jsonl")


def _fingerprint(engine: SignatureEngine, extra: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "calibration_sha256": calibration_sha(),
        "projection_seed": engine.config.seed,
        "output_dim": engine.config.output_dim,
        "density_denominator": engine.config.density_denominator,
        **dict(extra),
    }


def _sanitize(key: str) -> str:
    return key.replace(".", "__").replace("|", "___")


def _restore(key: str) -> str:
    return key.replace("___", "|").replace("__", ".")


def adapter_signatures(
    engine: SignatureEngine,
    adapter_dir: str | Path,
    cache_dir: Path,
    *,
    seed: int,
    scene: str,
    model_name: str,
) -> dict[str, np.ndarray]:
    adapter_dir = Path(adapter_dir)
    cache_path = cache_dir / f"seed{seed}" / f"adapter_{scene}.npz"
    meta_path = cache_path.with_suffix(".meta.json")
    fingerprint = _fingerprint(
        engine,
        {
            "kind": "adapter",
            "scene": scene,
            "adapter_sha256": sha256_file(adapter_dir / "adapter_model.safetensors"),
            "model_name": model_name,
        },
    )
    with _cache_lock(cache_path):
        if cache_path.exists() and meta_path.exists():
            if json.loads(meta_path.read_text()) == fingerprint:
                payload = np.load(cache_path)
                return {_restore(key): payload[key].astype(np.float32) for key in payload.files}
        signatures = engine.signature_for_adapter(adapter_dir)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_savez(cache_path, {_sanitize(key): value for key, value in signatures.items()})
        _atomic_text(meta_path, json.dumps(fingerprint, indent=2) + "\n")
        return signatures


def named_atom_signatures(
    engine: SignatureEngine,
    named_deltas: Mapping[str, tuple[str, torch.Tensor]],
    cache_path: Path,
    *,
    tag: str,
    model_name: str,
) -> dict[str, np.ndarray]:
    meta_path = cache_path.with_suffix(".meta.json")
    digest = hashlib.sha256()
    for name in sorted(named_deltas):
        module_key, delta = named_deltas[name]
        digest.update(name.encode())
        digest.update(module_key.encode())
        digest.update(delta.detach().float().cpu().numpy().astype(np.float32).tobytes())
    fingerprint = _fingerprint(
        engine,
        {
            "kind": "named_atoms",
            "tag": tag,
            "names": sorted(named_deltas),
            "delta_sha256": digest.hexdigest(),
            "model_name": model_name,
        },
    )
    with _cache_lock(cache_path):
        if cache_path.exists() and meta_path.exists():
            if json.loads(meta_path.read_text()) == fingerprint:
                payload = np.load(cache_path)
                return {_restore(key): payload[key].astype(np.float32) for key in payload.files}
        signatures = engine.signatures_named(named_deltas)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_savez(cache_path, {_sanitize(key): value for key, value in signatures.items()})
        _atomic_text(meta_path, json.dumps(fingerprint, indent=2) + "\n")
        return signatures


def module_signature_hash(signatures: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in sorted(signatures):
        digest.update(key.encode())
        digest.update(np.asarray(signatures[key], dtype=np.float32).tobytes())
    return digest.hexdigest()
