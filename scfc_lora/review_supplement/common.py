"""Shared immutable identities and data access for the post-review campaign."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from scfc_lora.supplement.data import load_scene_manifest
from scfc_lora.supplement.runtime import atomic_json, file_hash, require_frozen


ROOT = Path(__file__).resolve().parents[2]


def read(path: Path):
    return json.loads(Path(path).read_text())


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_once(path: Path, value) -> None:
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Immutable record differs: {path}")
        return
    atomic_json(path, value)


def configuration(campaign: Path, *, preflight: bool = False) -> dict:
    campaign = campaign.resolve()
    if preflight:
        return read(campaign / "protocol_draft.json")
    require_frozen(campaign)
    config = read(campaign / "protocol.json")
    if config["status"] != "m0_frozen" or config["extensions_excluded"] != ["X1", "X2", "X3"]:
        raise ValueError("Unexpected post-review protocol or enabled extension")
    return config


def scene_data(config: dict, dataset: str):
    if dataset not in {"crossner", "fewnerd"}:
        raise ValueError(dataset)
    return load_scene_manifest(Path(config["old_campaign"]) / "m0_data" / f"{dataset}_manifest.json")


def context(campaign: Path, dataset: str | None = None, seed: int | None = None) -> dict:
    return {"protocol_sha256": file_hash(campaign / "protocol.json"),
            "dataset": dataset, "seed": seed, "plan_version": read(campaign / "protocol.json")["plan_version"]}


def check_seed(config: dict, dataset: str, seed: int) -> None:
    if seed not in config[f"{dataset}_seeds"]:
        raise ValueError(f"Unregistered seed: {dataset}/{seed}")


def completion(path: Path, identity: dict, **values) -> dict:
    result = {"status": "complete", "identity": identity, "finished_at_utc": now(), **values}
    if path.exists():
        existing = read(path)
        if existing.get("identity") != identity or existing.get("status") != "complete":
            raise ValueError(f"Completion identity differs: {path}")
        return existing
    atomic_json(path, result)
    return result
