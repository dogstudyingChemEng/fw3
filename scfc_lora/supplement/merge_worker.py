"""Build and validate B1 merges from frozen CrossNER source checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from .data import load_scene_manifest
from .merges import (capture_base_inputs, select_calibration_inputs, source_svd_factors,
                     ssr_packages, ta_packages, ties_packages)
from .packages import load_package, payload_bytes, save_package
from .run import install_candidate
from .runtime import (atomic_json, build_model, clear_slots, evaluate, file_hash,
                      precision_settings, stable_seed)

DOMAINS = ("ai", "literature", "music", "politics", "science")
OUTPUT_RANKS = (8, 16, 18)
TA_LAMBDAS = (0.5, 1.0, 2.0, 3.0, 5.0)


def candidate_grid(mode: str) -> list[dict[str, Any]]:
    if mode not in {"full", "matched_only"}:
        raise ValueError(f"unknown frozen B1 mode: {mode}")
    result = []
    for rank in OUTPUT_RANKS:
        lambdas = (1.0,) if mode == "matched_only" and rank == 8 else TA_LAMBDAS
        counts = (8,) if mode == "matched_only" and rank == 8 else (8, 32)
        for value in lambdas:
            label = format(value, "g").replace(".", "p")
            result.append({"candidate": f"ta_l{label}_r{rank}", "method": "TA",
                           "rank": rank, "lambda": value, "evaluate_val": True})
        for count in counts:
            result.append({"candidate": f"ssr_n{count}_r{rank}", "method": "SSR",
                           "rank": rank, "calibration_sentences_per_domain": count,
                           "evaluate_val": True})
        result.append({"candidate": f"ties_r{rank}", "method": "TIES", "rank": rank,
                       "density": 0.2, "evaluate_val": False})
    return result


def check_frozen_campaign(campaign: Path, seed: int) -> tuple[dict[str, Any], str]:
    from .runtime import require_frozen
    require_frozen(campaign)
    protocol_path = campaign / "protocol.json"
    frozen_path = campaign / "m0_frozen.json"
    if not protocol_path.exists() or not frozen_path.exists():
        raise ValueError("B1 merge worker requires protocol.json and completed M0 freeze")
    cfg = json.loads(protocol_path.read_text())
    frozen = json.loads(frozen_path.read_text())
    protocol_hash = file_hash(protocol_path)
    if not frozen.get("ready_for_formal_runs") or frozen.get("protocol_sha256") != protocol_hash:
        raise ValueError("M0 is not ready or frozen protocol hash does not match")
    if seed not in cfg["crossner_seeds"]:
        raise ValueError("seed outside frozen CrossNER protocol")
    candidate_grid(cfg["b1_mode"])
    return cfg, protocol_hash


def source_identity(campaign: Path, seed: int, cfg: dict[str, Any], protocol_hash: str,
                    svd_device: str) -> tuple[Path, dict[str, Any]]:
    seed_dir = campaign / "crossner" / f"seed_{seed}"
    gate_path = seed_dir / "source_gate.json"
    if not gate_path.exists() or not json.loads(gate_path.read_text()).get("passed"):
        raise ValueError("B1 requires the source r0 validation gate to pass")
    source_hashes = {}
    for scene in DOMAINS:
        directory = seed_dir / scene / "i8"
        checkpoint = directory / "train_fp32.pt"
        train_config = json.loads((directory / "train_config.json").read_text())
        expected = {"rank": 8, "steps": cfg["crossner_steps"],
                    "seed": stable_seed("crossner", scene, "i8", seed)}
        if any(train_config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"source training identity mismatch: {scene}")
        for field in ("alpha", "dropout", "lr", "train_batch", "max_length", "model_path"):
            if train_config.get(field) != cfg[field]:
                raise ValueError(f"source training configuration mismatch: {scene}/{field}")
        if not (directory / "train_metrics.json").exists():
            raise ValueError(f"source training is incomplete: {scene}")
        source_hashes[scene] = file_hash(checkpoint)
    return seed_dir, {"protocol_sha256": protocol_hash, "seed": seed,
                      "dataset": "crossner", "b1_mode": cfg["b1_mode"],
                      "source_training_sha256": source_hashes,
                      "source_gate_sha256": file_hash(gate_path),
                      "scene_manifest_sha256": file_hash(campaign / "m0_data" / "crossner_manifest.json"),
                      "svd_device": svd_device}


def _existing_candidate(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    package = load_package(path)
    if package["metadata"].get("candidate_identity") != expected:
        raise ValueError(f"refusing incompatible merged checkpoint: {path}")
    size = payload_bytes(package)
    return {"path": str(path.resolve()), "kind": "lora", "parameter_payload_bytes": size,
            "file_bytes": path.stat().st_size, "serialization_overhead_bytes": path.stat().st_size - size,
            "sha256": file_hash(path)}


def _memory(composed: Any) -> dict[str, int]:
    if str(composed.device).startswith("cuda"):
        torch.cuda.synchronize(composed.device)
        return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(composed.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(composed.device)}
    return {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0}


def _calibration_cache(composed: Any, seed_dir: Path, scenes: dict[str, Any],
                        identity: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    directory = seed_dir / "merges"
    path = directory / "base_calibration.pt"
    expected = {"protocol_sha256": identity["protocol_sha256"],
                "scene_manifest_sha256": identity["scene_manifest_sha256"],
                "max_texts_per_domain": 32, "max_length": 128, "activation_source": "base_only"}
    if path.exists():
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if stored.get("identity") != expected:
            raise ValueError("incompatible base activation cache")
    else:
        clear_slots(composed)
        captured, counts = capture_base_inputs(composed, {scene: scenes[scene]["train"] for scene in DOMAINS},
                                               max_texts=32, max_length=128)
        stored = {"identity": expected, "captured": captured, "counts": counts}
        temporary = path.with_suffix(".pt.tmp")
        torch.save(stored, temporary)
        temporary.replace(path)
    manifest = {"identity": expected, "counts": stored["counts"],
                "path": str(path.resolve()), "sha256": file_hash(path), "file_bytes": path.stat().st_size,
                "training_example_ids": {scene: [ex.example_id for ex in scenes[scene]["train"][:32]]
                                          for scene in DOMAINS}}
    atomic_json(directory / "base_calibration_manifest.json", manifest)
    return stored["captured"], manifest


def build_merges(composed: Any, campaign: Path, seed: int, scenes: dict[str, Any],
                  cfg: dict[str, Any], protocol_hash: str, *, svd_device: str = "cuda:0") -> dict[str, Any]:
    seed_dir, identity = source_identity(campaign, seed, cfg, protocol_hash, svd_device)
    directory = seed_dir / "merges"
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "merge_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["identity"] != identity:
            raise ValueError("merge manifest identity differs from frozen campaign")
    else:
        manifest = {"identity": identity, "candidates": {}, "build_segments": []}
    grid = candidate_grid(cfg["b1_mode"])
    missing = []
    for spec in grid:
        candidate = spec["candidate"]
        path = directory / candidate / "deploy.pt"
        expected = {"sources": identity, "spec": spec}
        if path.exists():
            receipt = _existing_candidate(path, expected)
            old = manifest["candidates"].get(candidate)
            if old and old["deployment"]["sha256"] != receipt["sha256"]:
                raise ValueError(f"merged checkpoint changed: {candidate}")
            manifest["candidates"][candidate] = {"spec": spec, "deployment": receipt}
        else:
            missing.append(spec)
    atomic_json(manifest_path, manifest)
    if not missing:
        manifest["build_complete"] = True
        atomic_json(manifest_path, manifest)
        return manifest
    sources = {scene: load_package(seed_dir / scene / "i8" / "train_fp32.pt") for scene in DOMAINS}
    clear_slots(composed)

    def save_candidate(spec: dict[str, Any], package: dict[str, Any]) -> None:
        candidate = spec["candidate"]
        path = directory / candidate / "deploy.pt"
        package["metadata"]["candidate_identity"] = {"sources": identity, "spec": spec}
        receipt = save_package(package, path)
        atomic_json(path.parent / "deployment.json", receipt)
        manifest["candidates"][candidate] = {"spec": spec, "deployment": receipt}
        atomic_json(manifest_path, manifest)
        print(json.dumps({"event": "merged_candidate_saved", "seed": seed, "candidate": candidate,
                          "payload_bytes": receipt["parameter_payload_bytes"]}), flush=True)

    def record_segment(method: str, start: float) -> None:
        manifest["build_segments"].append({"method": method, "elapsed_seconds": time.perf_counter() - start,
                                            "precision": precision_settings(), **_memory(composed)})
        atomic_json(manifest_path, manifest)

    if str(composed.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(composed.device)
    needed_ta = [spec for spec in missing if spec["method"] == "TA"]
    if needed_ta:
        start = time.perf_counter()
        outputs = ta_packages(sources, ranks=OUTPUT_RANKS, lambdas=TA_LAMBDAS, svd_device=svd_device)
        for spec in needed_ta:
            save_candidate(spec, outputs[spec["lambda"]][spec["rank"]])
        record_segment("TA", start)
        del outputs
    needed_ties = [spec for spec in missing if spec["method"] == "TIES"]
    if needed_ties:
        start = time.perf_counter()
        outputs = ties_packages(sources, ranks=OUTPUT_RANKS, density=0.2, svd_device=svd_device)
        for spec in needed_ties:
            save_candidate(spec, outputs[spec["rank"]])
        record_segment("TIES", start)
        del outputs
    needed_ssr = [spec for spec in missing if spec["method"] == "SSR"]
    if needed_ssr:
        start = time.perf_counter()
        captured, calibration_manifest = _calibration_cache(composed, seed_dir, scenes, identity)
        manifest["base_calibration_manifest"] = str(directory / "base_calibration_manifest.json")
        record_segment("base_calibration", start)
        start = time.perf_counter()
        factors = source_svd_factors(sources, source_rank=8, svd_device=svd_device)
        record_segment("SSR_source_factorization", start)
        for count in sorted({spec["calibration_sentences_per_domain"] for spec in needed_ssr}):
            start = time.perf_counter()
            inputs = select_calibration_inputs(captured, count)
            outputs, diagnostics = ssr_packages(sources, inputs, ranks=OUTPUT_RANKS, source_rank=8,
                                                svd_device=svd_device, factors=factors)
            diagnostics.update({"identity": identity, "calibration_sentences_per_domain": count,
                                "base_calibration_sha256": calibration_manifest["sha256"]})
            atomic_json(directory / f"ssr_n{count}_diagnostics.json", diagnostics)
            for spec in needed_ssr:
                if spec["calibration_sentences_per_domain"] == count:
                    save_candidate(spec, outputs[spec["rank"]])
            record_segment(f"SSR_n{count}", start)
            del inputs, outputs
    manifest["build_complete"] = len(manifest["candidates"]) == len(grid)
    atomic_json(manifest_path, manifest)
    return manifest


def evaluate_merges(composed: Any, campaign: Path, seed: int, scenes: dict[str, Any],
                     cfg: dict[str, Any], protocol_hash: str, *, svd_device: str = "cuda:0") -> dict[str, Any]:
    seed_dir, identity = source_identity(campaign, seed, cfg, protocol_hash, svd_device)
    directory = seed_dir / "merges"
    manifest = json.loads((directory / "merge_manifest.json").read_text())
    if manifest["identity"] != identity:
        raise ValueError("merge manifest identity does not match frozen evaluation")
    results = {}
    for spec in candidate_grid(cfg["b1_mode"]):
        candidate = spec["candidate"]
        path = directory / candidate / "deploy.pt"
        receipt = _existing_candidate(path, {"sources": identity, "spec": spec})
        if manifest["candidates"][candidate]["deployment"]["sha256"] != receipt["sha256"]:
            raise ValueError(f"merged checkpoint changed before val: {candidate}")
        if not spec["evaluate_val"]:
            results[candidate] = {"val_status": "not_evaluated", "reason": "fixed_TIES_baseline"}
            continue
        per_domain = {}
        for scene in DOMAINS:
            paths = install_candidate(composed, seed_dir, scene, candidate)
            eval_identity = {"scene": scene, "candidate": candidate, "split": "val",
                             "files": {str(p.resolve()): file_hash(p) for p in paths}}
            per_domain[scene] = evaluate(composed, scenes[scene]["val"], scenes[scene]["types"],
                                         seed_dir / scene / candidate / "val",
                                         batch_size=cfg["eval_batch"], max_length=cfg["max_length"],
                                         max_new_tokens=cfg["max_new_tokens"], identity=eval_identity)
        results[candidate] = {"val_status": "complete", "per_domain": per_domain,
                              "macro_entity_f1": sum(v["entity_set"]["f1"] for v in per_domain.values()) / len(DOMAINS)}
        atomic_json(directory / "merge_dev_results.json", {"identity": identity, "candidates": results,
                                                           "complete": False})
    report = {"identity": identity, "candidates": results, "complete": True}
    atomic_json(directory / "merge_dev_results.json", report)
    atomic_json(seed_dir / "merge_dev_complete.json", {"protocol_sha256": protocol_hash, "seed": seed,
                                                        "manifest": str(directory / "merge_manifest.json"),
                                                        "val_candidates": sum(spec["evaluate_val"] for spec in candidate_grid(cfg["b1_mode"]))})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stage", choices=("build", "val", "all"), default="all")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    cfg, protocol_hash = check_frozen_campaign(campaign, args.seed)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask not in {str(index) for index in cfg["allowed_gpus"]}:
        raise ValueError("set exactly one authorized physical GPU in CUDA_VISIBLE_DEVICES")
    scenes = load_scene_manifest(campaign / "m0_data" / "crossner_manifest.json")
    if set(scenes) != set(DOMAINS):
        raise ValueError("B1 requires exactly the frozen five CrossNER domains")
    source_identity(campaign, args.seed, cfg, protocol_hash, "cuda:0")
    composed = build_model(cfg["model_path"])
    if args.stage in {"build", "all"}:
        build_merges(composed, campaign, args.seed, scenes, cfg, protocol_hash)
    if args.stage in {"val", "all"}:
        evaluate_merges(composed, campaign, args.seed, scenes, cfg, protocol_hash)


if __name__ == "__main__":
    main()
