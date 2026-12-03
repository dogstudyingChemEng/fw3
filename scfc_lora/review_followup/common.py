"""Identities and frozen inputs for the two December 3 follow-up experiments."""
from __future__ import annotations

from pathlib import Path

from scfc_lora.review_supplement.common import now, read, write_once
from scfc_lora.supplement.data import load_scene_manifest
from scfc_lora.supplement.runtime import file_hash, require_frozen


def configuration(campaign: Path, *, preflight: bool = False) -> dict:
    campaign = campaign.resolve()
    if not preflight:
        require_frozen(campaign)
    config = read(campaign / ("protocol_draft.json" if preflight else "protocol.json"))
    if (config["experiment_id"] != "followup_20261203_v1"
            or config["crossner_seeds"] != [13, 42, 123]
            or config["alpha_control_ranks"] != [2, 4]
            or config["alpha_control_scale"] != 2.0
            or config["eval_batch"] != 256
            or config["crossner_steps"] != 200):
        raise ValueError("Unexpected follow-up protocol")
    return config


def scene_data(config: dict, dataset: str):
    if dataset != "crossner":
        raise ValueError("This follow-up is registered only for CrossNER")
    return load_scene_manifest(Path(config["old_campaign"]) / "m0_data/crossner_manifest.json")


def context(campaign: Path, dataset: str = "crossner", seed: int | None = None) -> dict:
    return {"protocol_sha256": file_hash(campaign / "protocol.json"),
            "dataset": dataset, "seed": seed, "experiment_id": "followup_20261203_v1"}


__all__ = ["configuration", "context", "now", "read", "scene_data", "write_once"]
