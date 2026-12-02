"""Append-only helpers for specs/run_registry.json and progress reporting."""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RUN_REGISTRY = ROOT / "specs" / "run_registry.json"
PROGRESS = ROOT / "artifacts" / "scfc_goal_progress.json"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def _lock(path: Path):
    lock_path = Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _atomic_write(path: Path, text: str) -> None:
    temp = Path(str(path) + f".tmp.{os.getpid()}")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def append_run(record: dict[str, Any]) -> None:
    with _lock(RUN_REGISTRY):
        data = json.loads(RUN_REGISTRY.read_text(encoding="utf-8"))
        data.setdefault("runs", [])
        if any(item.get("run_id") == record["run_id"] for item in data["runs"]):
            raise ValueError(f"run_id already registered: {record['run_id']}")
        data["runs"].append(record)
        _atomic_write(RUN_REGISTRY, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def append_event(run_id: str, status: str, **details: Any) -> None:
    with _lock(RUN_REGISTRY):
        data = json.loads(RUN_REGISTRY.read_text(encoding="utf-8"))
        data.setdefault("status_events", [])
        event = {"run_id": run_id, "status": status, "timestamp": _now()}
        event.update(details)
        data["status_events"].append(event)
        _atomic_write(RUN_REGISTRY, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def progress_update(phase: str, **details: Any) -> None:
    with _lock(PROGRESS):
        data = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else {}
        data.setdefault("phases", {})
        data.setdefault("failures", [])
        entry = data["phases"].setdefault(phase, {})
        entry.update(details)
        entry["updated_at"] = _now()
        _atomic_write(PROGRESS, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def record_failure(stage: str, run_id: str | None, artifact_dir: str | None, reason: str) -> None:
    with _lock(PROGRESS):
        data = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else {}
        data.setdefault("failures", [])
        data["failures"].append(
            {"stage": stage, "run_id": run_id, "artifact_dir": artifact_dir, "reason": reason, "timestamp": _now()}
        )
        _atomic_write(PROGRESS, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
