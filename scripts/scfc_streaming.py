"""SCFC scene-flow engine shared by Stages 7, 8, 9 and 10.

Processes scenes in a given order.  The first scene builds D0 from its
temporary LoRA by full SVD and uses the singular values as coefficients (eta=0,
no residual search or fallback).  Later scenes use the frozen eta grid, FISTA,
residual subtraction/refit and the adaptive acceptance rules.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from scfc_common import (
    ETA_GRID,
    aggregate_coverage,
    dictionary_from_adapter,
    evaluate_state_dev,
    fit_summary,
    state_deltas,
)
from scfc_lora.function_signature import SignatureEngine
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.scfc_residual import (
    acceptance_decision,
    attach_signatures,
    decompose_residual_atoms,
    fixed_rank_candidates,
    full_lora_bytes,
    full_residual_state,
    global_candidate_order,
    reduced_target_signatures,
)
from signature_cache import adapter_signatures, named_atom_signatures
from scfc_common import write_json


def state_hash(deltas: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(deltas):
        digest.update(key.encode())
        digest.update(deltas[key].detach().float().cpu().numpy().astype(np.float32).tobytes())
    return digest.hexdigest()


def run_scfc_streaming(
    composed: ComposedLM,
    payload: Mapping[str, Any],
    scenes: Sequence[str],
    *,
    seed: int,
    engine: SignatureEngine,
    adapter_dirs: Mapping[str, Path],
    out_dir: Path,
    dev_examples: Mapping[str, Sequence[Any]],
    types: Mapping[str, Sequence[str]],
    max_new: Mapping[str, int],
    independent_dev_f1: Mapping[str, float],
    variant: str,
    cache_root: Path,
    model_name: str,
    batch_size: int = 32,
) -> dict[str, Any]:
    if variant not in {"coefficient_only", "fixed_rank", "adaptive"}:
        raise ValueError(variant)
    signature_dir = cache_root / "signatures"
    adapter_sigs = {
        scene: adapter_signatures(
            engine, adapter_dirs[scene], signature_dir, seed=seed, scene=scene, model_name=model_name
        )
        for scene in scenes
    }
    from scfc_lora.shared_baseline import adapter_deltas

    adapter_delta_map = {scene: adapter_deltas(adapter_dirs[scene]) for scene in scenes}
    first_scene = scenes[0]
    dictionary, first_coefficients = dictionary_from_adapter(
        adapter_dirs[first_scene],
        engine,
        signature_dir / f"seed{seed}" / f"{first_scene}_d0_atoms.npz",
        scene_id=first_scene,
        model_name=model_name,
    )
    states: dict[str, Any] = {}
    scene_logs: list[dict[str, Any]] = []
    fallback_count = 0
    metric_cache: dict[str, dict[str, Any]] = {}

    def evaluate(deltas, scene, path, split="dev"):
        key = state_hash(deltas)
        if split == "dev" and key in metric_cache:
            return metric_cache[key]
        metrics = evaluate_state_dev(
            composed,
            f"{variant}_{scene}_{len(metric_cache)}",
            deltas,
            dev_examples[scene],
            types[scene],
            max_new[scene],
            path,
            batch_size=batch_size,
            split=split,
        )
        if split == "dev":
            metric_cache[key] = metrics
        return metrics

    first_deltas = state_deltas(dictionary, first_coefficients)
    first_metrics = evaluate(first_deltas, first_scene, out_dir / "scene1_dev.jsonl")
    first_f1 = float(first_metrics["span_multiset"]["f1"])
    states[first_scene] = {
        "coefficients": first_coefficients,
        "residual_atoms": [],
        "dev_f1": first_f1,
        "eta": None,
        "target_reached": True,
        "fallback": False,
        "coefficient_count": int(sum(value.numel() for value in first_coefficients.values())),
        "residual_bytes": 0,
        "coverage": 1.0,
        "dev_span": first_metrics["span_multiset"],
    }
    scene_logs.append(
        {
            "scene": first_scene,
            "eta_grid": [],
            "chosen_eta": None,
            "coefficient_only_f1": first_f1,
            "target_new": independent_dev_f1[first_scene] - 0.01,
            "note": "first scene: SVD initialization, eta=0, no residual search or fallback",
        }
    )
    for scene in scenes[1:]:
        phi = adapter_sigs[scene]
        target_deltas = adapter_delta_map[scene]
        target_new = independent_dev_f1[scene] - 0.01
        grid = dictionary.fit_eta_grid(phi, ETA_GRID)
        eta_rows = []
        eta_metrics = {}
        for eta in ETA_GRID:
            fit = grid[float(eta)]
            coefficients = {key: value["coefficients"] for key, value in fit["modules"].items()}
            deltas = state_deltas(dictionary, coefficients)
            metrics = evaluate(deltas, scene, out_dir / f"{scene}_eta{eta}_dev.jsonl")
            eta_metrics[float(eta)] = (metrics, fit, coefficients, deltas)
            eta_rows.append(
                {
                    "eta": float(eta),
                    "dev_f1": float(metrics["span_multiset"]["f1"]),
                    "coefficient_count": fit["coefficient_count"],
                    "converged_all": fit["converged_all"],
                    "iterations_max": fit["iterations_max"],
                    "coverage": aggregate_coverage(dictionary, phi, fit),
                    "fit": fit_summary(fit),
                }
            )
        chosen_row = max(eta_rows, key=lambda row: (row["dev_f1"], -row["coefficient_count"], -row["eta"]))
        eta = float(chosen_row["eta"])
        coefficient_metrics, fit, coefficients, coefficient_deltas = eta_metrics[eta]
        coefficient_f1 = float(coefficient_metrics["span_multiset"]["f1"])
        state = {
            "coefficients": coefficients,
            "residual_atoms": [],
            "dev_f1": coefficient_f1,
            "eta": eta,
            "target_reached": bool(coefficient_f1 >= target_new),
            "fallback": False,
            "coefficient_count": chosen_row["coefficient_count"],
            "residual_bytes": 0,
            "coverage": chosen_row["coverage"],
            "dev_span": coefficient_metrics["span_multiset"],
        }
        decisions = []
        if variant == "fixed_rank":
            residual = {key: target_deltas[key].float() - coefficient_deltas[key] for key in target_deltas}
            atoms_by_module = decompose_residual_atoms(residual, scene_id=scene, r_max=4)
            _attach(engine, atoms_by_module, signature_dir, seed, scene, eta, model_name)
            fixed_atoms = fixed_rank_candidates(atoms_by_module, per_module=2)
            reduced_phi = reduced_target_signatures(phi, fixed_atoms, list(target_deltas))
            fixed_fit = dictionary.fit_eta(reduced_phi, eta)
            fixed_coefficients = {key: value["coefficients"] for key, value in fixed_fit["modules"].items()}
            fixed_deltas = state_deltas(dictionary, fixed_coefficients, fixed_atoms)
            fixed_metrics = evaluate(fixed_deltas, scene, out_dir / f"{scene}_fixed_dev.jsonl")
            state = {
                "coefficients": fixed_coefficients,
                "residual_atoms": fixed_atoms,
                "dev_f1": float(fixed_metrics["span_multiset"]["f1"]),
                "eta": eta,
                "target_reached": bool(float(fixed_metrics["span_multiset"]["f1"]) >= target_new),
                "fallback": False,
                "coefficient_count": int(sum((value["coefficients"].abs() > 1e-12).sum().item() for value in fixed_fit["modules"].values())),
                "residual_bytes": sum(atom.component_bytes() for atom in fixed_atoms),
                "residual_rank": len(fixed_atoms),
                "coverage": aggregate_coverage(dictionary, reduced_phi, fixed_fit),
                "dev_span": fixed_metrics["span_multiset"],
            }
        elif variant == "adaptive":
            residual = {key: target_deltas[key].float() - coefficient_deltas[key] for key in target_deltas}
            atoms_by_module = decompose_residual_atoms(residual, scene_id=scene, r_max=4)
            _attach(engine, atoms_by_module, signature_dir, seed, scene, eta, model_name)
            full_bytes = full_lora_bytes(target_deltas)
            adaptive_coefficients = {key: value.clone() for key, value in coefficients.items()}
            adaptive_atoms = []
            adaptive_f1 = coefficient_f1
            adaptive_metrics = coefficient_metrics
            adaptive_fit = fit
            accepted_counts = {}
            fell_back = False
            reached = coefficient_f1 >= target_new
            if not reached:
                for candidate in global_candidate_order(atoms_by_module):
                    if accepted_counts.get(candidate.module_key, 0) >= 4:
                        continue
                    trial_atoms = adaptive_atoms + [candidate]
                    trial_phi = reduced_target_signatures(phi, trial_atoms, list(target_deltas))
                    trial_fit = dictionary.fit_eta(trial_phi, eta)
                    trial_coefficients = {key: value["coefficients"] for key, value in trial_fit["modules"].items()}
                    trial_deltas = state_deltas(dictionary, trial_coefficients, trial_atoms)
                    trial_metrics = evaluate(
                        trial_deltas,
                        scene,
                        out_dir / f"{scene}_adaptive_{candidate.atom_id.replace('|','_')}_dev.jsonl",
                    )
                    trial_f1 = float(trial_metrics["span_multiset"]["f1"])
                    decision = acceptance_decision(
                        trial_f1, adaptive_f1, target_new, candidate.component_bytes(), full_bytes
                    )
                    decisions.append(
                        {
                            "candidate_id": candidate.atom_id,
                            "module": candidate.module_key,
                            "scaled_signature_norm": candidate.scaled_signature_norm(),
                            "candidate_bytes": candidate.component_bytes(),
                            "relative_cost": decision.relative_cost,
                            "f1": trial_f1,
                            "gain": decision.gain,
                            "accepted": decision.accepted,
                            "rule": decision.rule,
                        }
                    )
                    if decision.accepted:
                        adaptive_coefficients = trial_coefficients
                        adaptive_atoms = trial_atoms
                        adaptive_f1 = trial_f1
                        adaptive_metrics = trial_metrics
                        adaptive_fit = trial_fit
                        accepted_counts[candidate.module_key] = accepted_counts.get(candidate.module_key, 0) + 1
                        if decision.reached_target:
                            reached = True
                            break
                if not reached:
                    fallback_count += 1
                    fell_back = True
                    _zero, full_atoms = full_residual_state(target_deltas)
                    adaptive_coefficients = {key: torch.zeros_like(value) for key, value in coefficients.items()}
                    adaptive_atoms = full_atoms
                    adaptive_f1 = independent_dev_f1[scene]
                    adaptive_metrics = None
            state = {
                "coefficients": adaptive_coefficients,
                "residual_atoms": adaptive_atoms,
                "dev_f1": float(adaptive_f1),
                "eta": eta,
                "target_reached": bool(adaptive_f1 >= target_new),
                "fallback": bool(fell_back),
                "coefficient_count": int(sum((value.abs() > 1e-12).sum().item() for value in adaptive_coefficients.values())),
                "residual_bytes": sum(atom.component_bytes() for atom in adaptive_atoms),
                "residual_rank": len(adaptive_atoms),
                "target_new": target_new,
                "decisions": decisions,
                "coverage": (
                    aggregate_coverage(dictionary, reduced_target_signatures(phi, adaptive_atoms, list(target_deltas)), adaptive_fit)
                    if adaptive_atoms and not fell_back
                    else (0.0 if fell_back else chosen_row["coverage"])
                ),
                "dev_span": (
                    adaptive_metrics["span_multiset"]
                    if adaptive_metrics is not None and not fell_back
                    else None
                ),
            }
        states[scene] = state
        scene_logs.append(
            {
                "scene": scene,
                "eta_grid": eta_rows,
                "chosen_eta": eta,
                "coefficient_only_f1": coefficient_f1,
                "target_new": target_new,
                "variant_state": {key: value for key, value in state.items() if key != "residual_atoms"},
                "decisions": decisions,
            }
        )
        write_json(out_dir / f"{scene}_scene_log.json", scene_logs[-1])
    deployment_bytes = dictionary.deployment_bytes() + sum(
        sum(value.numel() * 4 for value in state["coefficients"].values())
        + sum(atom.component_bytes() for atom in state["residual_atoms"])
        for state in states.values()
    )
    summary = {
        "variant": variant,
        "scene_order": list(scenes),
        "seed": seed,
        "dictionary": {
            "version": dictionary.version,
            "atom_count": dictionary.atom_count(),
            "deployment_bytes": dictionary.deployment_bytes(),
        },
        "states": {
            scene: {
                **(state | {"residual_atoms": None}),
                "residual_manifest": [
                    {"atom_id": atom.atom_id, "module_key": atom.module_key, "sigma": atom.sigma,
                     "component_bytes": atom.component_bytes()}
                    for atom in state["residual_atoms"]
                ],
            }
            for scene, state in states.items()
        },
        "scene_logs": scene_logs,
        "fallback_count": fallback_count,
        "deployment_bytes": deployment_bytes,
    }
    return {"summary": summary, "states": states, "dictionary": dictionary}


def _attach(engine, atoms_by_module, signature_dir, seed, scene, eta, model_name):
    named = {}
    for module_key, atoms in atoms_by_module.items():
        for atom in atoms:
            named[atom.atom_id] = (module_key, torch.outer(atom.u.float(), atom.v.float()))
    if not named:
        return
    signatures = named_atom_signatures(
        engine,
        named,
        signature_dir / f"seed{seed}" / f"stream_{scene}_eta{eta}_residual_atoms.npz",
        tag=f"stream_{scene}_eta{eta}_residual_atoms_seed{seed}",
        model_name=model_name,
    )
    attach_signatures(atoms_by_module, signatures)
