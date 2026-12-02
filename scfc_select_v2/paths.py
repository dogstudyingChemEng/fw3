"""Frozen paths, scene constants, and small filesystem helpers for v2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "scfc_select_v2"
SPEC_DIR = ART / "specs"
REGISTRY_DIR = ART / "registry"
CACHE_DIR = ART / "cache"
RUNS_DIR = ART / "runs"
AUDIT_DIR = ART / "audits"
FINAL_DIR = ART / "final"

BASE_MODEL = "/home/kanghouyu/models/Llama-3.2-1B"
SCHEMA_PATH = ROOT / "configs" / "schemas" / "level0_registry.json"
CALIBRATION_PATH = ROOT / "specs" / "calibration_c_star.jsonl"

SCENES = {
    "conll2003": {
        "train": "data_repaired/normalized/conll2003/train.jsonl",
        "dev": "data_repaired/normalized/conll2003/val.jsonl",
        "test": "data_repaired/normalized/conll2003/test.jsonl",
        "max_length": 640,
        "max_new_tokens": 418,
    },
    "scierc": {
        "train": "data_repaired/normalized/scierc/train.jsonl",
        "dev": "data_repaired/normalized/scierc/val.jsonl",
        "test": "data_repaired/normalized/scierc/test.jsonl",
        "max_length": 544,
        "max_new_tokens": 304,
    },
    "wnut17": {
        "train": "data_repaired/normalized/wnut17/train.jsonl",
        "dev": "data_repaired/normalized/wnut17/val.jsonl",
        "test": "data_repaired/normalized/wnut17/test.jsonl",
        "max_length": 320,
        "max_new_tokens": 147,
    },
    "fewnerd": {
        "train": "data_repaired/normalized/fewnerd/train.jsonl",
        "dev": "data_repaired/normalized/fewnerd/val.jsonl",
        "test": "data_repaired/normalized/fewnerd/test.jsonl",
        "max_length": 2304,
        "max_new_tokens": 1758,
    },
}

ORDER_A = ["conll2003", "scierc", "wnut17", "fewnerd"]
ORDER_B = list(reversed(ORDER_A))
ORDER = {"A": ORDER_A, "B": ORDER_B}
SEEDS = [13, 42, 123]


def spec(name: str) -> dict[str, Any]:
    return json.loads((SPEC_DIR / name).read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ensure_empty(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"non-empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def append_run_event(event: str, **fields: Any) -> None:
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    record = {"event": event, **fields}
    with (REGISTRY_DIR / "run_registry.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
