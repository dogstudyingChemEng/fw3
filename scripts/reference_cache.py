"""Shared cache for independent-adapter dev reference evaluations.

Stage 7/8 reuse the same independent adapters across methods and scene orders.
This cache computes each (seed, scene) reference dev evaluation once, under a
file lock, and lets all later runs reuse the exact metrics.
"""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Sequence

from scfc_common import evaluate_state_dev
from scfc_lora.shared_baseline import adapter_deltas
from signature_cache import sha256_file


@contextmanager
def _lock(path: Path):
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    handle = lock.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def cached_reference_dev(
    composed,
    adapter_dir: Path,
    examples: Sequence[Any],
    schema_types: Sequence[str],
    max_new_tokens: int,
    prediction_path: Path,
    *,
    seed: int,
    scene: str,
    cache_root: Path,
    batch_size: int = 32,
) -> dict[str, Any]:
    cache_path = cache_root / "references" / f"seed{seed}" / f"{scene}.json"
    fingerprint = sha256_file(adapter_dir / "adapter_model.safetensors")
    with _lock(cache_path):
        if cache_path.exists():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if payload.get("adapter_sha256") == fingerprint and payload.get("samples") == len(examples):
                return payload["metrics"]
        metrics = evaluate_state_dev(
            composed,
            f"ref_{scene}",
            adapter_deltas(adapter_dir),
            examples,
            schema_types,
            max_new_tokens,
            prediction_path,
            batch_size=batch_size,
            split="dev",
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(str(cache_path) + f".tmp.{os.getpid()}")
        temp.write_text(
            json.dumps(
                {"adapter_sha256": fingerprint, "samples": len(examples), "scene": scene, "seed": seed, "metrics": metrics},
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(temp, cache_path)
        return metrics
