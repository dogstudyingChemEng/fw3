#!/usr/bin/env python3
"""Stage-5 SCFC projection/residual ablations (Order A, seed 13).

Variants: coefficient-only, fixed-rank residual, adaptive residual, full
residual.  The first scene uses the frozen SVD initialization and no eta grid,
residual search or fallback.  Later scenes use the frozen eta grid, FISTA,
residual subtraction/refit, acceptance rules A/B, and low-sharing fallback.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registry_util import append_event, append_run, progress_update, record_failure
from scfc_common import (
    ETA_GRID,
    aggregate_coverage,
    dictionary_from_adapter,
    evaluate_state_dev,
    fit_summary,
    install_state_slot,
    state_deltas,
    write_json,
)
from scfc_lora.function_signature import SignatureEngine
from scfc_lora.independent_lora import DATA_VERSION, PROMPT_VERSION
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
    residual_deltas,
)
from scfc_lora.shared_baseline import adapter_deltas, ORDER_A
from signature_cache import adapter_signatures, named_atom_signatures, sha256_file
from stage_utils import (
    all_representations,
    data_split,
    ensure_empty,
    load_all_scenes,
    scene_router_from_reps,
    types_by_scene,
)

MODEL = "/home/kanghouyu/models/Llama-3.2-1B"
STAGE2_ROOT = Path("artifacts/final_scfc_lora_experiments/stage2_independent")
DEPENDENCY_CLOSURE = {
    "span_data": "1.0.0",
    "prompt": "1.0.0",
    "generative_core": "1.0.0",
    "span_metrics": "1.0.0",
    "independent_lora": "1.0.0",
    "lora_composition": "1.0.1",
    "function_signature": "1.0.1",
    "scfc_projection": "1.0.1",
    "scfc_residual": "1.0.1",
    "evaluation_engine": "1.0.1",
    "evaluation_audit": "1.0.0",
}


def adapter_path(scene: str, seed: int, root: Path = STAGE2_ROOT) -> Path:
    return root / f"seed{seed}" / scene / "best_adapter"


def state_hash(deltas: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(deltas):
        digest.update(key.encode())
        digest.update(deltas[key].detach().float().cpu().numpy().astype(np.float32).tobytes())
    return digest.hexdigest()


class MetricCache:
    def __init__(self) -> None:
        self.entries: dict[str, dict[str, dict[str, Any]]] = {"dev": {}, "test": {}}

    def get(self, split: str, deltas: Mapping[str, torch.Tensor]) -> dict[str, Any] | None:
        return self.entries[split].get(state_hash(deltas))

    def put(self, split: str, deltas: Mapping[str, torch.Tensor], metrics: dict[str, Any]) -> None:
        self.entries[split][state_hash(deltas)] = metrics


def evaluate_cached(
    composed: ComposedLM,
    slot: str,
    deltas: Mapping[str, torch.Tensor],
    examples: Sequence[Any],
    types: Sequence[str],
    max_new: int,
    path: Path,
    *,
    split: str,
    cache: MetricCache,
    batch_size: int,
) -> tuple[dict[str, Any], bool]:
    cached = cache.get(split, deltas)
    if cached is not None:
        return cached, True
    metrics = evaluate_state_dev(
        composed, slot, deltas, examples, types, max_new, path, batch_size=batch_size, split=split
    )
    cache.put(split, deltas, metrics)
    return metrics, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/final_scfc_lora_experiments/stage5_residual_ablation/seed13"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--validation-target-f1", type=float, default=None, help="validation-only override to exercise adaptive acceptance/fallback")
    parser.add_argument("--model-name", default=MODEL)
    parser.add_argument("--stage2-root", type=Path, default=STAGE2_ROOT)
    parser.add_argument("--cache-root", type=Path, default=Path("artifacts/final_scfc_lora_experiments/shared_assets"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--reference-prefix", default=None)
    args = parser.parse_args()
    if args.validation and args.limit is None:
        args.limit = 16
    ensure_empty(args.artifact_dir)
    scenes = list(ORDER_A)
    run_id = args.run_id or f"stage5_residual_ablation_seed{args.seed}"
    reference_prefix = args.reference_prefix or f"stage5_reference_seed{args.seed}"
    if not args.validation:
        append_run(
            {
                "run_id": run_id,
                "method": "scfc_residual_ablation",
                "scene_order": scenes,
                "seed": args.seed,
                "data_version": DATA_VERSION,
                "prompt_version": PROMPT_VERSION,
                "algorithm_version": "0A.1",
                "dependency_closure": DEPENDENCY_CLOSURE,
                "new_or_reuse": "reuses_stage2_adapters",
                "upstream_run_ids": [f"stage2_independent_seed{args.seed}_{scene}" for scene in scenes],
                "output_dir": str(args.artifact_dir),
                "mode": "scene_flow_analysis",
                "enters_main_table": True,
                "status": "started",
            }
        )
    start_all = time.perf_counter()
    try:
        composed = ComposedLM.from_pretrained(args.model_name, device="cuda", torch_dtype="bfloat16", local_files_only=True)
        payload = load_all_scenes(scenes, composed.tokenizer, limit=args.limit)
        types = types_by_scene(payload, scenes)
        dev = data_split(payload, scenes, "dev")
        test = data_split(payload, scenes, "test")
        cache_root = args.cache_root
        signature_dir = cache_root / "signatures"
        engine = SignatureEngine(composed)
        adapter_sigs: dict[str, dict[str, np.ndarray]] = {}
        adapter_delta_map: dict[str, dict[str, torch.Tensor]] = {}
        signature_seconds = 0.0
        for scene in scenes:
            start = time.perf_counter()
            adapter_sigs[scene] = adapter_signatures(
                engine, adapter_path(scene, args.seed, args.stage2_root), signature_dir, seed=args.seed, scene=scene, model_name=args.model_name
            )
            adapter_delta_map[scene] = adapter_deltas(adapter_path(scene, args.seed, args.stage2_root))
            signature_seconds += time.perf_counter() - start
        metric_cache = MetricCache()

        # Independent reference evaluations double as the full-residual state.
        references: dict[str, dict[str, Any]] = {}
        for scene in scenes:
            deltas = adapter_delta_map[scene]
            metrics, reused = evaluate_cached(
                composed,
                f"ref_{scene}",
                deltas,
                dev[scene],
                types[scene],
                payload["max_new"][scene],
                args.artifact_dir / "references" / f"dev_{scene}.jsonl",
                split="dev",
                cache=metric_cache,
                batch_size=args.batch_size,
            )
            test_metrics, test_reused = evaluate_cached(
                composed,
                f"ref_{scene}",
                deltas,
                test[scene],
                types[scene],
                payload["max_new"][scene],
                args.artifact_dir / "references" / f"test_{scene}.jsonl",
                split="test",
                cache=metric_cache,
                batch_size=args.batch_size,
            )
            references[scene] = {
                "dev_f1": float(metrics["span_multiset"]["f1"]),
                "test_f1": float(test_metrics["span_multiset"]["f1"]),
                "dev": metrics["span_multiset"],
                "test": test_metrics["span_multiset"],
                "run_id": f"{reference_prefix}_{scene}",
            }
            write_json(args.artifact_dir / "references" / f"{scene}.json", references[scene])
            if not args.validation:
                append_run(
                    {
                        "run_id": f"{reference_prefix}_{scene}",
                        "method": "independent_reference_evaluation",
                        "scene_order": [scene],
                        "seed": args.seed,
                        "data_version": DATA_VERSION,
                        "prompt_version": PROMPT_VERSION,
                        "algorithm_version": "0A.1",
                        "dependency_closure": DEPENDENCY_CLOSURE,
                        "new_or_reuse": "reuse_adapter_new_evaluation",
                        "upstream_run_ids": [f"stage2_independent_seed{args.seed}_{scene}"],
                        "output_dir": str(args.artifact_dir / "references" / f"{scene}.json"),
                        "mode": "evaluation_only",
                        "enters_main_table": False,
                        "status": "completed",
                    }
                )

        first_scene = scenes[0]
        dictionary, first_coefficients = dictionary_from_adapter(
            adapter_path(first_scene, args.seed, args.stage2_root),
            engine,
            signature_dir / f"seed{args.seed}" / f"d0_atoms_{first_scene}.npz",
            scene_id=first_scene,
            model_name=args.model_name,
        )
        write_json(
            args.artifact_dir / "dictionary_D0.json",
            {
                "version": dictionary.version,
                "atom_count": dictionary.atom_count(),
                "deployment_bytes": dictionary.deployment_bytes(),
                "modules": {
                    key: {"atoms": len(module.atoms), "scales": module.scales.tolist()}
                    for key, module in dictionary.modules.items()
                },
            },
        )

        variant_names = ["coefficient_only", "fixed_rank", "adaptive", "full_residual"]
        states: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in variant_names}
        scene_logs: list[dict[str, Any]] = []
        fista_seconds = 0.0
        residual_signature_seconds = 0.0
        fallback_count = 0

        # First scene: SVD initialization only.
        first_deltas = state_deltas(dictionary, first_coefficients)
        first_dev, _ = evaluate_cached(
            composed,
            f"first_{first_scene}",
            first_deltas,
            dev[first_scene],
            types[first_scene],
            payload["max_new"][first_scene],
            args.artifact_dir / "scene1" / "dev.jsonl",
            split="dev",
            cache=metric_cache,
            batch_size=args.batch_size,
        )
        first_test, _ = evaluate_cached(
            composed,
            f"first_{first_scene}",
            first_deltas,
            test[first_scene],
            types[first_scene],
            payload["max_new"][first_scene],
            args.artifact_dir / "scene1" / "test.jsonl",
            split="test",
            cache=metric_cache,
            batch_size=args.batch_size,
        )
        for variant in variant_names:
            states[variant][first_scene] = {
                "coefficients": first_coefficients,
                "residual_atoms": [],
                "dev_f1": float(first_dev["span_multiset"]["f1"]),
                "test_f1": float(first_test["span_multiset"]["f1"]),
                "target_reached": True,
                "fallback": False,
                "eta": None,
                "coefficient_count": int(sum(value.numel() for value in first_coefficients.values())),
                "residual_bytes": 0,
                "dev_span": first_dev["span_multiset"],
            }
        scene_logs.append(
            {
                "scene": first_scene,
                "eta_grid": [],
                "chosen_eta": None,
                "coefficient_only_f1": float(first_dev["span_multiset"]["f1"]),
                "target_new": float(first_dev["span_multiset"]["f1"]) - 0.01,
                "note": "first scene: SVD initialization; eta=0; no residual search or fallback",
            }
        )

        for scene in scenes[1:]:
            phi = adapter_sigs[scene]
            target_deltas = adapter_delta_map[scene]
            target_new = references[scene]["dev_f1"] - 0.01
            if args.validation and args.validation_target_f1 is not None:
                target_new = max(target_new, float(args.validation_target_f1))
            fit_start = time.perf_counter()
            grid = dictionary.fit_eta_grid(phi, ETA_GRID)
            fista_seconds += time.perf_counter() - fit_start
            eta_rows = []
            eta_metrics: dict[float, dict[str, Any]] = {}
            for eta in ETA_GRID:
                fit = grid[float(eta)]
                coefficients = {key: value["coefficients"] for key, value in fit["modules"].items()}
                deltas = state_deltas(dictionary, coefficients)
                metrics, _ = evaluate_cached(
                    composed,
                    f"eta_{scene}_{eta}".replace(".", "_"),
                    deltas,
                    dev[scene],
                    types[scene],
                    payload["max_new"][scene],
                    args.artifact_dir / "eta_grid" / f"{scene}_eta{eta}.jsonl",
                    split="dev",
                    cache=metric_cache,
                    batch_size=args.batch_size,
                )
                eta_metrics[float(eta)] = metrics
                eta_rows.append(
                    {
                        "eta": float(eta),
                        "dev_f1": float(metrics["span_multiset"]["f1"]),
                        "coefficient_count": fit["coefficient_count"],
                        "converged_all": fit["converged_all"],
                        "iterations_max": fit["iterations_max"],
                        "coverage": aggregate_coverage(dictionary, phi, fit),
                        "fit": fit_summary(fit),
                        "prediction_path": str(args.artifact_dir / "eta_grid" / f"{scene}_eta{eta}.jsonl"),
                    }
                )
            chosen_row = max(eta_rows, key=lambda row: (row["dev_f1"], -row["coefficient_count"], -row["eta"]))
            eta = float(chosen_row["eta"])
            fit = grid[eta]
            coefficients = {key: value["coefficients"] for key, value in fit["modules"].items()}
            coefficient_deltas = state_deltas(dictionary, coefficients)
            coefficient_metrics = eta_metrics[eta]
            coefficient_f1 = float(coefficient_metrics["span_multiset"]["f1"])
            coefficient_coverage = aggregate_coverage(dictionary, phi, fit)
            states["coefficient_only"][scene] = {
                "coefficients": coefficients,
                "residual_atoms": [],
                "dev_f1": coefficient_f1,
                "test_f1": None,
                "target_reached": bool(coefficient_f1 >= target_new),
                "fallback": False,
                "eta": eta,
                "coefficient_count": chosen_row["coefficient_count"],
                "residual_bytes": 0,
                "coverage": coefficient_coverage,
                "dev_span": coefficient_metrics["span_multiset"],
            }

            # Residual decomposition after the coefficient-only state.
            residual = {key: target_deltas[key].float() - coefficient_deltas[key] for key in target_deltas}
            atoms_by_module = decompose_residual_atoms(residual, scene_id=scene, r_max=4)
            named = {}
            for module_key, atoms in atoms_by_module.items():
                for atom in atoms:
                    named[atom.atom_id] = (module_key, torch.outer(atom.u.float(), atom.v.float()))
            res_start = time.perf_counter()
            atom_signatures = named_atom_signatures(
                engine,
                named,
                signature_dir / f"seed{args.seed}" / f"residual_{scene}_eta{eta}.npz",
                tag=f"{scene}_eta{eta}_residual_atoms",
                model_name=args.model_name,
            )
            residual_signature_seconds += time.perf_counter() - res_start
            attach_signatures(atoms_by_module, atom_signatures)
            full_bytes = full_lora_bytes(target_deltas)
            module_keys = list(target_deltas)

            # Fixed-rank: top-2 per module, refit coefficients.
            fixed_atoms = fixed_rank_candidates(atoms_by_module, per_module=2)
            fixed_phi = reduced_target_signatures(phi, fixed_atoms, module_keys)
            fixed_fit = dictionary.fit_eta(fixed_phi, eta)
            fixed_coefficients = {key: value["coefficients"] for key, value in fixed_fit["modules"].items()}
            fixed_deltas = state_deltas(dictionary, fixed_coefficients, fixed_atoms)
            fixed_metrics, _ = evaluate_cached(
                composed,
                f"fixed_{scene}",
                fixed_deltas,
                dev[scene],
                types[scene],
                payload["max_new"][scene],
                args.artifact_dir / "fixed" / f"{scene}_dev.jsonl",
                split="dev",
                cache=metric_cache,
                batch_size=args.batch_size,
            )
            states["fixed_rank"][scene] = {
                "coefficients": fixed_coefficients,
                "residual_atoms": fixed_atoms,
                "dev_f1": float(fixed_metrics["span_multiset"]["f1"]),
                "test_f1": None,
                "target_reached": bool(float(fixed_metrics["span_multiset"]["f1"]) >= target_new),
                "fallback": False,
                "eta": eta,
                "coefficient_count": int(sum((value["coefficients"].abs() > 1e-12).sum().item() for value in fixed_fit["modules"].values())),
                "residual_bytes": sum(atom.component_bytes() for atom in fixed_atoms),
                "residual_rank": len(fixed_atoms),
                "coverage": aggregate_coverage(dictionary, fixed_phi, fixed_fit),
                "dev_span": fixed_metrics["span_multiset"],
            }

            # Adaptive residual with frozen acceptance rules.
            adaptive_coefficients = {key: value.clone() for key, value in coefficients.items()}
            adaptive_atoms: list = []
            adaptive_f1 = coefficient_f1
            adaptive_metrics = coefficient_metrics
            adaptive_fit = fit
            accepted_counts: dict[str, int] = {}
            decisions = []
            fell_back = False
            if coefficient_f1 >= target_new:
                reached = True
            else:
                reached = False
                for candidate in global_candidate_order(atoms_by_module):
                    if accepted_counts.get(candidate.module_key, 0) >= 4:
                        continue
                    trial_atoms = adaptive_atoms + [candidate]
                    trial_phi = reduced_target_signatures(phi, trial_atoms, module_keys)
                    trial_fit = dictionary.fit_eta(trial_phi, eta)
                    trial_coefficients = {key: value["coefficients"] for key, value in trial_fit["modules"].items()}
                    trial_deltas = state_deltas(dictionary, trial_coefficients, trial_atoms)
                    trial_metrics, _ = evaluate_cached(
                        composed,
                        f"adaptive_{scene}_{candidate.atom_id}".replace("|", "_").replace(".", "_"),
                        trial_deltas,
                        dev[scene],
                        types[scene],
                        payload["max_new"][scene],
                        args.artifact_dir / "adaptive" / f"{scene}_{candidate.atom_id.replace('|', '_')}.jsonl",
                        split="dev",
                        cache=metric_cache,
                        batch_size=args.batch_size,
                    )
                    trial_f1 = float(trial_metrics["span_multiset"]["f1"])
                    decision = acceptance_decision(
                        trial_f1,
                        adaptive_f1,
                        target_new,
                        candidate.component_bytes(),
                        full_bytes,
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
                            "reached_target": decision.reached_target,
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
                    full_coefficients = {key: torch.zeros_like(value) for key, value in coefficients.items()}
                    _zero, full_atoms = full_residual_state(target_deltas)
                    adaptive_coefficients = full_coefficients
                    adaptive_atoms = full_atoms
                    adaptive_f1 = references[scene]["dev_f1"]
                    adaptive_metrics = {"span_multiset": references[scene]["dev"]}
            states["adaptive"][scene] = {
                "coefficients": adaptive_coefficients,
                "residual_atoms": adaptive_atoms,
                "dev_f1": float(adaptive_f1),
                "test_f1": None,
                "target_reached": bool(adaptive_f1 >= target_new),
                "fallback": bool(fell_back),
                "eta": eta,
                "coefficient_count": int(sum((value.abs() > 1e-12).sum().item() for value in adaptive_coefficients.values())),
                "residual_bytes": sum(atom.component_bytes() for atom in adaptive_atoms),
                "residual_rank": len(adaptive_atoms),
                "target_new": target_new,
                "decisions": decisions,
                "dev_span": adaptive_metrics["span_multiset"],
                "coverage": (
                    aggregate_coverage(
                        dictionary,
                        reduced_target_signatures(phi, adaptive_atoms, module_keys),
                        adaptive_fit,
                    )
                    if adaptive_atoms and not fell_back
                    else (0.0 if fell_back else coefficient_coverage)
                ),
            }

            _zero_full, full_atoms_state = full_residual_state(target_deltas)
            states["full_residual"][scene] = {
                "coefficients": {key: torch.zeros_like(value) for key, value in coefficients.items()},
                "residual_atoms": full_atoms_state,
                "dev_f1": references[scene]["dev_f1"],
                "test_f1": references[scene]["test_f1"],
                "target_reached": True,
                "fallback": False,
                "eta": None,
                "coefficient_count": 0,
                "residual_bytes": full_bytes,
                "residual_rank": len(full_atoms_state),
                "coverage": 0.0,
                "dev_span": references[scene]["dev"],
            }
            scene_logs.append(
                {
                    "scene": scene,
                    "eta_grid": eta_rows,
                    "chosen_eta": eta,
                    "coefficient_only_f1": coefficient_f1,
                    "target_new": target_new,
                    "full_residual_f1": references[scene]["dev_f1"],
                    "fixed_rank": {
                        "dev_f1": states["fixed_rank"][scene]["dev_f1"],
                        "residual_rank": states["fixed_rank"][scene]["residual_rank"],
                        "residual_bytes": states["fixed_rank"][scene]["residual_bytes"],
                    },
                    "adaptive": {
                        "dev_f1": states["adaptive"][scene]["dev_f1"],
                        "residual_rank": states["adaptive"][scene]["residual_rank"],
                        "residual_bytes": states["adaptive"][scene]["residual_bytes"],
                        "fallback": states["adaptive"][scene]["fallback"],
                        "decisions": decisions,
                    },
                    "full_bytes": full_bytes,
                }
            )
            print(json.dumps({"scene": scene, "eta": eta, "coeff_f1": coefficient_f1, "adaptive_f1": states["adaptive"][scene]["dev_f1"], "fallback": states["adaptive"][scene]["fallback"]}), flush=True)
            # Persist incremental state so a long run is auditable while running.
            write_json(args.artifact_dir / "scene_logs.partial.json", scene_logs)

        # Test evaluation for coefficient-only, fixed and adaptive states.
        test_seconds = 0.0
        for variant in ("coefficient_only", "fixed_rank", "adaptive"):
            for scene in scenes:
                state = states[variant][scene]
                deltas = state_deltas(dictionary, state["coefficients"], state["residual_atoms"])
                metrics, reused = evaluate_cached(
                    composed,
                    f"test_{variant}_{scene}",
                    deltas,
                    test[scene],
                    types[scene],
                    payload["max_new"][scene],
                    args.artifact_dir / "test" / f"{variant}_{scene}.jsonl",
                    split="test",
                    cache=metric_cache,
                    batch_size=args.batch_size,
                )
                state["test_f1"] = float(metrics["span_multiset"]["f1"])
                state["test_span"] = metrics["span_multiset"]
                state["test_reused"] = reused

        # Persist all tensors needed by Stage 6 consolidation and audits.
        torch.save(
            {
                "version": dictionary.version,
                "atoms": {
                    key: {
                        "u": torch.stack([atom.u.cpu() for atom in module.atoms]),
                        "v": torch.stack([atom.v.cpu() for atom in module.atoms]),
                        "sigma": torch.tensor([1.0] * len(module.atoms)),
                        "atom_ids": [atom.atom_id for atom in module.atoms],
                    }
                    for key, module in dictionary.modules.items()
                },
            },
            args.artifact_dir / "dictionary_D0_tensors.pt",
        )
        for variant in variant_names:
            (args.artifact_dir / "state_tensors" / variant).mkdir(parents=True, exist_ok=True)
            for scene in scenes:
                state = states[variant][scene]
                torch.save(
                    {
                        "scene": scene,
                        "variant": variant,
                        "eta": state.get("eta"),
                        "fallback": bool(state.get("fallback", False)),
                        "coefficients": {key: value.detach().cpu() for key, value in state["coefficients"].items()},
                        "residual_atoms": [
                            {
                                "atom_id": atom.atom_id,
                                "module_key": atom.module_key,
                                "u": atom.u.detach().cpu(),
                                "v": atom.v.detach().cpu(),
                                "sigma": atom.sigma,
                                "signature_norm": atom.signature_norm,
                            }
                            for atom in state["residual_atoms"]
                        ],
                    },
                    args.artifact_dir / "state_tensors" / variant / f"{scene}.pt",
                )
        summary = {
            "status": "validation" if args.validation else "complete",
            "run_id": run_id,
            "scene_order": scenes,
            "seed": args.seed,
            "dictionary": {
                "version": dictionary.version,
                "atom_count": dictionary.atom_count(),
                "deployment_bytes": dictionary.deployment_bytes(),
            },
            "scene_logs": scene_logs,
            "variants": {
                variant: {
                    scene: {
                        key: (value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value)
                        for key, value in state.items()
                        if key not in {"residual_atoms"}
                    }
                    for scene, state in states[variant].items()
                }
                for variant in variant_names
            },
            "residual_atom_manifest": {
                variant: {
                    scene: [
                        {
                            "atom_id": atom.atom_id,
                            "module_key": atom.module_key,
                            "sigma": atom.sigma,
                            "component_bytes": atom.component_bytes(),
                            "signature_norm": atom.signature_norm,
                        }
                        for atom in state["residual_atoms"]
                    ]
                    for scene, state in states[variant].items()
                }
                for variant in variant_names
            },
            "fallback_count": fallback_count,
            "costs": {
                "signature_seconds": signature_seconds,
                "residual_signature_seconds": residual_signature_seconds,
                "fista_seconds": fista_seconds,
                "total_elapsed_seconds": time.perf_counter() - start_all,
                "temporary_lora_bytes": sum(
                    sum(4 * (delta.shape[0] + delta.shape[1]) * 8 for delta in adapter_delta_map[scene].values())
                    for scene in scenes
                ),
                "adaption_note": "deployment bytes per state = dictionary share + scene coefficients + scene residual atoms",
            },
            "dependency_closure": DEPENDENCY_CLOSURE,
            "data_version": DATA_VERSION,
            "prompt_version": PROMPT_VERSION,
            "protocol_notes": [
                "first scene: full SVD initialization, sigma coefficients, eta=0, no residual search or fallback",
                "later scenes: eta grid selected on the new scene dev F1, then residual subtraction/refit",
                "adaptive acceptance: rule A (target and positive gain) or rule B (cost-adjusted gain >= 0.001)",
                "if no candidate reaches target_new after all candidates, C=0 and R=T (full temporary LoRA cost)",
                "coefficient-only never falls back; fixed-rank takes top-2 residual components per module",
            ],
        }
        write_json(args.artifact_dir / "residual_ablation.json", summary)
        write_json(args.artifact_dir / "scene_logs.json", scene_logs)
        if not args.validation:
            append_event(run_id, "completed", output_dir=str(args.artifact_dir), fallback_count=fallback_count)
            progress_update("5", run_id=run_id, artifact_dir=str(args.artifact_dir), status="completed", fallback_count=fallback_count)
        print(json.dumps({"run_id": run_id, "fallback_count": fallback_count, "variants": variant_names}))
    except Exception as exc:  # noqa: BLE001
        record_failure("5", run_id, str(args.artifact_dir), f"{type(exc).__name__}: {exc}")
        if not args.validation:
            append_event(run_id, "failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
