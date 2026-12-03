"""CrossNER paired controls with fixed LoRA scaling alpha/r = 2.

The candidate remains ``i2`` or ``i4`` so the original stable training seed is
preserved. Only alpha changes; outputs belong to this new campaign. Models use
their final checkpoint and are never selected using development or test scores.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import torch

from scfc_lora.supplement.packages import install_lora, load_package
from scfc_lora.supplement.run import train_candidate
from scfc_lora.supplement.runtime import (
    atomic_json, build_model, clear_slots, evaluate, examples_hash, file_hash, stable_seed,
)
from .common import context, read, scene_data, write_once


SCENES = ("ai", "literature", "music", "politics", "science")
RANKS = (2, 4)
SCALE = 2.0


def _settings(cfg: dict, seed: int, rank: int) -> dict:
    if isinstance(seed, bool) or seed not in cfg["crossner_seeds"]:
        raise ValueError("Unregistered CrossNER seed")
    if isinstance(rank, bool) or rank not in RANKS:
        raise ValueError("Alpha control is registered only for independent ranks 2 and 4")
    if cfg["crossner_steps"] != 200:
        raise ValueError("Alpha control must preserve the 200-step training protocol")
    local = dict(cfg, alpha=SCALE * rank)
    if local["alpha"] / rank != SCALE:
        raise ValueError("Alpha control requires alpha/r = 2")
    return local


def _inputs(campaign: Path, cfg: dict, seed: int, rank: int):
    local = _settings(cfg, seed, rank)
    scenes = scene_data(cfg, "crossner")
    if tuple(sorted(scenes)) != SCENES:
        raise ValueError("Alpha control requires all five registered CrossNER scenes")
    old = Path(cfg["old_campaign"])
    manifest = old / "m0_data" / "crossner_manifest.json"
    references = {scene: old / "crossner" / f"seed_{seed}" / scene / "i8" / "deploy.pt"
                  for scene in SCENES}
    identity = {
        **context(campaign, "crossner", seed),
        "experiment": "crossner_fixed_alpha_over_rank_control",
        "rank": rank, "alpha": local["alpha"], "alpha_over_rank": SCALE,
        "source_manifest": str(manifest.resolve()),
        "source_manifest_sha256": file_hash(manifest),
        "reference_i8_deployment_sha256": {
            scene: {"path": str(path.resolve()), "sha256": file_hash(path)}
            for scene, path in references.items()
        },
    }
    return local, scenes, identity


def _expected_training(local, scene, rank, seed, scenes):
    candidate = f"i{rank}"
    return {
        **{key: local[key] for key in
           ("model_path", "alpha", "dropout", "lr", "train_batch", "max_length")},
        "rank": rank, "steps": 200,
        "seed": stable_seed("crossner", scene, candidate, seed),
        "input_samples": len(scenes[scene]["train"]),
        "identity": {
            "dataset": "crossner", "scene": scene, "candidate": candidate,
            "examples_sha256": examples_hash(scenes[scene]["train"]),
            "prompt_target_sha256": file_hash(Path(__file__).parents[1] / "span_prompt.py"),
        },
    }


def _check_training_config(out, expected, *, required=False):
    config = out / "train_config.json"
    if not config.exists():
        if required or (out / "deploy.pt").exists():
            raise ValueError(f"Alpha model lacks training identity: {out}")
        return
    observed = read(config)
    if any(observed.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Alpha training identity differs; refusing mixed cache: {out}")


def _validate_models(base, local, scenes, seed, rank):
    files = {}
    for scene in SCENES:
        out = base / scene / f"i{rank}"
        expected = _expected_training(local, scene, rank, seed, scenes)
        _check_training_config(out, expected, required=True)
        metrics = read(out / "train_metrics.json")
        if metrics["steps"] != 200 or metrics["seed"] != expected["seed"]:
            raise ValueError(f"Alpha training is incomplete or has a different seed: {out}")
        path = out / "deploy.pt"
        package = load_package(path)
        if package["kind"] != "lora":
            raise ValueError(f"Alpha deployment is not an independent LoRA: {path}")
        for values in package["modules"].values():
            if (values["scale"] != SCALE or values["A"].shape[0] != rank
                    or values["B"].shape[1] != rank
                    or values["A"].dtype != torch.bfloat16
                    or values["B"].dtype != torch.bfloat16):
                raise ValueError(f"Alpha/r, rank, or deployment dtype differs: {path}")
        digest = file_hash(path)
        if read(out / "deployment.json")["sha256"] != digest:
            raise ValueError(f"Alpha deployment changed after serialization: {path}")
        files[scene] = digest
    return files


def _complete(path: Path, identity: dict, **values):
    if path.exists():
        current = read(path)
        if (current.get("status") != "complete" or current.get("identity") != identity
                or any(current.get(key) != value for key, value in values.items())):
            raise ValueError(f"Alpha completion differs: {path}")
        return current
    result = dict(status="complete", identity=identity,
                  finished_at_utc=datetime.now(timezone.utc).isoformat(), **values)
    atomic_json(path, result)
    return result


def train_run(campaign: Path, cfg: dict, seed: int, rank: int) -> dict:
    """Train five final-checkpoint models; preserve each old same-rank seed."""
    campaign = Path(campaign).resolve()
    local, scenes, identity = _inputs(campaign, cfg, seed, rank)
    base = campaign / "alpha_control" / f"seed_{seed}"
    candidate = f"i{rank}"
    marker = base / f"{candidate}_train_complete.json"
    write_once(base / f"{candidate}_train_identity.json", identity)
    for scene in SCENES:
        _check_training_config(base / scene / candidate,
                               _expected_training(local, scene, rank, seed, scenes))
    if not marker.exists():
        model = build_model(local["model_path"])
        for scene in SCENES:
            train_candidate(model, base, scene, candidate, scenes, local, "crossner", seed)
    files = _validate_models(base, local, scenes, seed, rank)
    return _complete(marker, identity, models=5, steps=1000, deployment_sha256=files)


def test_run(campaign: Path, cfg: dict, seed: int, rank: int) -> dict:
    """Reload the saved BF16 factors and evaluate only the frozen test split."""
    campaign = Path(campaign).resolve()
    local, scenes, identity = _inputs(campaign, cfg, seed, rank)
    base = campaign / "alpha_control" / f"seed_{seed}"
    candidate = f"i{rank}"
    trained = read(base / f"{candidate}_train_complete.json")
    if trained.get("status") != "complete" or trained.get("identity") != identity:
        raise ValueError("Alpha training completion identity differs")
    files = _validate_models(base, local, scenes, seed, rank)
    if trained["deployment_sha256"] != files:
        raise ValueError("Alpha checkpoint changed after training completion")
    packages = {scene: base / scene / candidate / "deploy.pt" for scene in SCENES}
    frozen = {
        "identity": identity, "selection": "fixed_rank_final_checkpoint_no_dev_selection",
        "files": {scene: {"path": str(path.resolve()), "sha256": files[scene],
                           "example_ids": [ex.example_id for ex in scenes[scene]["test"]]}
                  for scene, path in packages.items()},
    }
    write_once(base / f"{candidate}_test_freeze.json", frozen)
    write_once(campaign / "alpha_control" / "deployments" / f"seed_{seed}"
               / f"I{rank}-scale2" / "manifest.json", {
                   "version": 1, "choices": dict.fromkeys(SCENES, candidate),
                   "files": [str(path.relative_to(campaign)) for path in packages.values()],
               })
    model = build_model(local["model_path"])
    results = {}
    for scene, path in packages.items():
        clear_slots(model)
        install_lora(model, "adapter", load_package(path))
        results[scene] = evaluate(
            model, scenes[scene]["test"], scenes[scene]["types"],
            base / scene / candidate / "test", batch_size=local["eval_batch"],
            max_length=local["max_length"], max_new_tokens=local["max_new_tokens"],
            identity={**identity, "scene": scene, "candidate": candidate, "split": "test",
                      "files": {str(path.resolve()): files[scene]}},
        )
    return _complete(base / f"{candidate}_test_complete.json", identity,
                     samples=sum(row["samples"] for row in results.values()), per_scene=results)
