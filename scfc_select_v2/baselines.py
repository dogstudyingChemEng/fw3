"""Phase-3 v2 controls: K-Merge-inspired and v1 single-dictionary variants."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from scfc_lora.shared_baseline import (
    expert_prototype,
    kmerge_offline_experts,
    prototype_cosine,
)

from .candidates import (
    Candidate,
    ensure_group_signatures,
    fit_coefficients,
    joint_low_rank_residual,
    make_candidates,
    materialize_candidate,
)
from .diagnostics import _best, _greedy_rank1
from .evaluate import Evaluator, load_scene_examples, router_bytes, schema_bytes
from .lora_io import adapter_deltas, adapter_weight_bytes, full_temporary_lora_bytes, write_delta_adapter
from .paths import CACHE_DIR, ORDER, SCENES, append_run_event, ensure_empty, write_json
from .signatures import SignatureBank
from .state import LowRankResidual, build_group_from_seed, coefficient_deployment_bytes


def _f1(metrics: Mapping[str, Any]) -> float:
    return float(metrics.get("span_multiset", {}).get("f1", 0.0))


def _prototypes(
    composed,
    scenes: Sequence[str],
    cache_dir: Path,
) -> dict[str, torch.Tensor]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    prototypes: dict[str, torch.Tensor] = {}
    for scene in scenes:
        path = cache_dir / f"{scene}.pt"
        if path.exists():
            prototypes[scene] = torch.load(path, map_location="cpu", weights_only=True).float()
            continue
        examples = load_scene_examples(scene, "train")
        reps, _ = composed.extract_hidden_mean([example.text for example in examples], max_length=512, batch_size=16)
        prototype = reps.float().mean(dim=0)
        prototype = torch.nn.functional.normalize(prototype, dim=0)
        torch.save(prototype.half(), path)
        prototypes[scene] = prototype
    return prototypes


def run_kmerge(
    *,
    seed: int,
    order: str,
    temp_bank: Mapping[str, str],
    output_dir: str | Path,
    run_id: str,
    k: int = 2,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    ensure_empty(output_dir)
    started = time.time()
    evaluator = Evaluator(output_dir)
    scenes = ORDER[order]
    try:
        prototypes = _prototypes(evaluator.composed, scenes, output_dir / "prototype_cache")
        counts = {scene: len(load_scene_examples(scene, "train")) for scene in scenes}
        merge_log: list[dict[str, Any]] = []
        experts = kmerge_offline_experts(scenes, prototypes, counts, k=k, log=merge_log)
        scene_to_expert: dict[str, int] = {}
        for index, expert in enumerate(experts):
            for scene in expert.members:
                scene_to_expert[scene] = index
        deltas_by_scene = {scene: adapter_deltas(temp_bank[scene]) for scene in scenes}
        results: dict[str, Any] = {}
        expert_deltas: dict[int, dict[str, torch.Tensor]] = {}
        for index, expert in enumerate(experts):
            combined: dict[str, torch.Tensor] = {}
            for module_key in deltas_by_scene[scenes[0]]:
                combined[module_key] = sum(
                    float(weight) * deltas_by_scene[scene][module_key] for scene, weight in expert.weights.items()
                )
            expert_deltas[index] = combined
        expert_bytes = {}
        for index, expert in enumerate(experts):
            adapter = write_delta_adapter(
                expert_deltas[index], temp_bank[scenes[0]], output_dir / "deployment" / f"expert{index}"
            )
            expert_bytes[index] = sum(path.stat().st_size for path in adapter.glob("*") if path.is_file())
        for scene in scenes:
            index = scene_to_expert[scene]
            metrics = evaluator.evaluate_deltas(
                scene, expert_deltas[index], subset=False,
                cache_key=f"{scene}|kmerge|expert{index}|{run_id}", tag="kmerge",
            )
            results[scene] = {
                "expert": index,
                "dev_f1": _f1(metrics),
                "dev_span": metrics["span_multiset"],
                "member_scenes": experts[index].members,
            }
        rb = router_bytes(prototypes)
        sb = schema_bytes()
        total = sum(expert_bytes.values()) + rb + sb
        summary = {
            "run_id": run_id,
            "phase": 3,
            "method": "kmerge",
            "order": order,
            "seed": seed,
            "status": "complete_dev_only_no_test",
            "experts": [
                {"members": expert.members, "weights": expert.weights, "bytes": expert_bytes[index]}
                for index, expert in enumerate(experts)
            ],
            "merge_log": merge_log,
            "scenes": results,
            "cost": {
                "method_bytes": sum(expert_bytes.values()),
                "router_bytes": rb,
                "schema_bytes": sb,
                "deployment_total_bytes": total,
            },
            "elapsed_seconds": time.time() - started,
        }
        write_json(output_dir / "baseline.json", summary)
        append_run_event("run_finished", run_id=run_id, phase=3, method="kmerge",
                         status=summary["status"], output_dir=str(output_dir))
        return summary
    finally:
        evaluator.close()


def run_v1_single_dictionary(
    *,
    seed: int,
    order: str,
    temp_bank: Mapping[str, str],
    variant: str,
    output_dir: str | Path,
    run_id: str,
) -> dict[str, Any]:
    if variant not in {"coefficient", "fixed", "adaptive"}:
        raise ValueError(variant)
    output_dir = Path(output_dir)
    ensure_empty(output_dir)
    started = time.time()
    evaluator = Evaluator(output_dir)
    bank = SignatureBank(evaluator.composed, CACHE_DIR / "signatures")
    scenes = ORDER[order]
    group = build_group_from_seed("D0", scenes[0], temp_bank[scenes[0]])
    ensure_group_signatures(group, bank)
    records: dict[str, Any] = {}
    materialized_by_scene: dict[str, dict[str, torch.Tensor]] = {}
    try:
        for scene in scenes:
            temporary = adapter_deltas(temp_bank[scene])
            phi = bank.delta_signatures(temporary)
            a_candidates = make_candidates(group, temporary, phi, bank, include_families=("A",))
            screening = {
                candidate.candidate_id: evaluator.evaluate_deltas(
                    scene, candidate.materialized, subset=True,
                    cache_key=f"{scene}|v1A|{candidate.candidate_id}|{run_id}", tag="v1A",
                )
                for candidate in a_candidates
            }
            best_a = _best(a_candidates, screening)
            eta = best_a.eta
            if variant == "coefficient":
                coefficients, residual = best_a.coefficients, None
                materialized = best_a.materialized
                added_bytes = best_a.added_bytes
                detail = {"eta": eta}
            elif variant == "fixed":
                base = materialize_candidate(group, best_a.coefficients, None)
                error = {key: temporary[key].float() - base[key].float() for key in base}
                # v1 fixed_rank_candidates: top-2 rank-1 components per module.
                fixed = joint_low_rank_residual(error, 2)
                reduced = {
                    key: phi[key].float() - bank.signature_for_delta(key, fixed.delta(key)).float()
                    for key in group.modules
                }
                coefficients = fit_coefficients(group, reduced, eta)
                residual = fixed
                materialized = materialize_candidate(group, coefficients, residual)
                added_bytes = coefficient_deployment_bytes(coefficients) + residual.deployment_bytes()
                detail = {"eta": eta, "rank_per_module": 2}
            else:
                (coefficients, residual), history = _greedy_rank1(
                    group, temporary, phi, bank, eta, evaluator, scene
                )
                materialized = materialize_candidate(group, coefficients, residual)
                added_bytes = coefficient_deployment_bytes(coefficients) + (
                    residual.deployment_bytes() if residual else 0
                )
                detail = {"eta": eta, "greedy_history": history}
            metrics = evaluator.evaluate_deltas(
                scene, materialized, subset=False,
                cache_key=f"{scene}|v1full|{variant}|{run_id}", tag="v1full",
            )
            materialized_by_scene[scene] = materialized
            records[scene] = {
                "dev_f1": _f1(metrics),
                "dev_span": metrics["span_multiset"],
                "added_bytes": added_bytes,
                **detail,
            }
        deployment = output_dir / "deployment"
        per_scene_adapters = {}
        for scene in scenes:
            adapter = write_delta_adapter(
                materialized_by_scene[scene], temp_bank[scenes[0]], deployment / scene
            )
            per_scene_adapters[scene] = str(adapter)
        dictionary_bytes = adapter_weight_bytes(temp_bank[scenes[0]])
        method_bytes = dictionary_bytes + sum(record["added_bytes"] for record in records.values())
        rb = router_bytes({scene: torch.zeros(2048) for scene in scenes})
        sb = schema_bytes()
        summary = {
            "run_id": run_id,
            "phase": 3,
            "method": f"v1_single_dictionary_{variant}",
            "order": order,
            "seed": seed,
            "status": "complete_dev_only_no_test",
            "dictionary_seed_scene": scenes[0],
            "deployment_per_scene_adapters": per_scene_adapters,
            "scenes": records,
            "cost": {
                "dictionary_bytes": dictionary_bytes,
                "scene_added_bytes": {scene: record["added_bytes"] for scene, record in records.items()},
                "method_bytes": method_bytes,
                "router_bytes": rb,
                "schema_bytes": sb,
                "deployment_total_bytes": method_bytes + rb + sb,
            },
            "elapsed_seconds": time.time() - started,
        }
        write_json(output_dir / "baseline.json", summary)
        append_run_event("run_finished", run_id=run_id, phase=3,
                         method=summary["method"], status=summary["status"], output_dir=str(output_dir))
        return summary
    finally:
        evaluator.close()
