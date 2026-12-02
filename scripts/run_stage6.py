#!/usr/bin/env python3
"""Stage-6 dictionary consolidation (Order A, seed 13).

Trigger is natural only: at least two accepted scenes must have residual atoms
in the same adapted module with |cosine signature| >= 0.95.  If the trigger
does not occur, the report says so explicitly and the dictionary remains D0.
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
    evaluate_state_dev,
    install_state_slot,
    state_deltas,
    write_json,
)
from scfc_lora.dictionary_consolidation import (
    ConsolidationCandidate,
    ResidualRef,
    candidate_utility,
    find_consolidation_candidates,
    joint_rank1_fit,
    rollback,
    select_candidate,
)
from scfc_lora.function_signature import SignatureEngine
from scfc_lora.independent_lora import DATA_VERSION, PROMPT_VERSION
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.scfc_projection import DictionaryAtom, ModuleDictionary, SCFCDictionary
from scfc_lora.scfc_residual import ResidualAtom, full_lora_bytes, reduced_target_signatures
from scfc_lora.shared_baseline import ORDER_A, adapter_deltas
from signature_cache import adapter_signatures, named_atom_signatures
from stage_utils import data_split, ensure_empty, load_all_scenes, types_by_scene

MODEL = "/home/kanghouyu/models/Llama-3.2-1B"
STAGE2_ROOT = Path("artifacts/final_scfc_lora_experiments/stage2_independent")
STAGE5_ROOT = Path("artifacts/final_scfc_lora_experiments/stage5_residual_ablation/seed13")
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
    "dictionary_consolidation": "1.0.0",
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


def load_dictionary(artifact_dir: Path, engine: SignatureEngine, seed: int, model_name: str, cache_root: Path):
    payload = torch.load(artifact_dir / "dictionary_D0_tensors.pt", map_location="cpu", weights_only=False)
    named = {}
    raw = {}
    for module_key, record in payload["atoms"].items():
        for index, atom_id in enumerate(record["atom_ids"]):
            named[atom_id] = (module_key, torch.outer(record["u"][index].float(), record["v"][index].float()))
            raw[atom_id] = (module_key, record["u"][index].float(), record["v"][index].float())
    signatures = named_atom_signatures(
        engine,
        named,
        cache_root / "signatures" / f"seed{seed}" / f"stage6_d0_atoms.npz",
        tag=f"stage6_d0_atoms_seed{seed}",
        model_name=model_name,
    )
    dictionary = SCFCDictionary(version=payload["version"])
    for atom_id, (module_key, u, v) in raw.items():
        dictionary.modules.setdefault(module_key, ModuleDictionary(module_key))
        dictionary.modules[module_key].atoms = list(dictionary.modules[module_key].atoms) + [
            DictionaryAtom(atom_id, module_key, 0, u, v, signatures[atom_id], origin="first_scene_svd")
        ]
    for module_key in list(dictionary.modules):
        atoms = dictionary.modules[module_key].atoms
        dictionary.modules[module_key] = ModuleDictionary(module_key, atoms)
    return dictionary


def load_states(artifact_dir: Path, variant: str, scenes: Sequence[str]):
    states = {}
    for scene in scenes:
        payload = torch.load(artifact_dir / "state_tensors" / variant / f"{scene}.pt", map_location="cpu", weights_only=False)
        states[scene] = payload
    return states


def metrics_f1(metrics: Mapping[str, Any]) -> float:
    return float(metrics["span_multiset"]["f1"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/final_scfc_lora_experiments/stage6_dictionary_consolidation/seed13"))
    parser.add_argument("--stage5-dir", type=Path, default=STAGE5_ROOT)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model-name", default=MODEL)
    parser.add_argument("--stage2-root", type=Path, default=STAGE2_ROOT)
    parser.add_argument("--cache-root", type=Path, default=Path("artifacts/final_scfc_lora_experiments/shared_assets"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    ensure_empty(args.artifact_dir)
    scenes = list(ORDER_A)
    run_id = f"stage6_consolidation_seed{args.seed}"
    if not args.validation:
            append_run(
            {
                "run_id": run_id,
                "method": "scfc_dictionary_consolidation",
                "scene_order": scenes,
                "seed": args.seed,
                "data_version": DATA_VERSION,
                "prompt_version": PROMPT_VERSION,
                "algorithm_version": "0A.1",
                "dependency_closure": DEPENDENCY_CLOSURE,
                "new_or_reuse": "reuses_stage5_states",
                "upstream_run_ids": [f"stage5_residual_ablation_seed{args.seed}"],
                "output_dir": str(args.artifact_dir),
                "mode": "analysis",
                "enters_main_table": True,
                "status": "started",
            }
        )
    try:
        composed = ComposedLM.from_pretrained(args.model_name, device="cuda", torch_dtype="bfloat16", local_files_only=True)
        payload = load_all_scenes(scenes, composed.tokenizer, limit=args.limit)
        types = types_by_scene(payload, scenes)
        dev = data_split(payload, scenes, "dev")
        test = data_split(payload, scenes, "test")
        engine = SignatureEngine(composed)
        cache_root = args.cache_root
        dictionary = load_dictionary(args.stage5_dir, engine, args.seed, MODEL, cache_root)
        adaptive = load_states(args.stage5_dir, "adaptive", scenes)
        coefficient_only = load_states(args.stage5_dir, "coefficient_only", scenes)
        stage5_summary = json.loads((args.stage5_dir / "residual_ablation.json").read_text(encoding="utf-8"))
        coefficient_only_metrics = stage5_summary["variants"]["coefficient_only"]
        adapter_sigs = {
            scene: adapter_signatures(
                engine,
                adapter_path(scene, args.seed, args.stage2_root),
                cache_root / "signatures",
                seed=args.seed,
                scene=scene,
                model_name=args.model_name,
            )
            for scene in scenes
        }
        reference_dev_f1 = {}
        for scene in scenes:
            deltas = adapter_deltas(adapter_path(scene, args.seed, args.stage2_root))
            install_state_slot(composed, f"ref_{scene}", deltas)
            metrics = evaluate_state_dev(
                composed,
                f"ref_{scene}",
                deltas,
                dev[scene],
                types[scene],
                payload["max_new"][scene],
                args.artifact_dir / "reference" / f"dev_{scene}.jsonl",
                batch_size=args.batch_size,
            )
            reference_dev_f1[scene] = metrics_f1(metrics)

        def build_residual_atoms(state_payload) -> list[ResidualAtom]:
            atoms = []
            for record in state_payload["residual_atoms"]:
                atoms.append(
                    ResidualAtom(
                        atom_id=record["atom_id"],
                        module_key=record["module_key"],
                        u=record["u"],
                        v=record["v"],
                        sigma=float(record["sigma"]),
                        signature_norm=float(record.get("signature_norm", 0.0)),
                        origin_scene=state_payload["scene"],
                    )
                )
            return atoms

        def build_state_deltas(state_payload) -> dict[str, torch.Tensor]:
            return state_deltas(
                dictionary,
                {key: value.float() for key, value in state_payload["coefficients"].items()},
                build_residual_atoms(state_payload),
            )

        # Fresh evaluation of the current adaptive states.
        current_dev: dict[str, float] = {}
        current_test: dict[str, float] = {}
        current_deltas: dict[str, dict[str, torch.Tensor]] = {}
        for scene in scenes:
            deltas = build_state_deltas(adaptive[scene])
            current_deltas[scene] = deltas
            install_state_slot(composed, f"cur_{scene}", deltas)
            dev_metrics = evaluate_state_dev(
                composed, f"cur_{scene}", deltas, dev[scene], types[scene], payload["max_new"][scene],
                args.artifact_dir / "current" / f"dev_{scene}.jsonl", batch_size=args.batch_size,
            )
            test_metrics = evaluate_state_dev(
                composed, f"cur_{scene}", deltas, test[scene], types[scene], payload["max_new"][scene],
                args.artifact_dir / "current" / f"test_{scene}.jsonl", split="test", batch_size=args.batch_size,
            )
            current_dev[scene] = metrics_f1(dev_metrics)
            current_test[scene] = metrics_f1(test_metrics)

        # Collect residual references with signatures, excluding fallback states.
        residuals: list[ResidualRef] = []
        atom_signature_cache: dict[str, np.ndarray] = {}
        named = {}
        for scene in scenes:
            if adaptive[scene].get("fallback"):
                continue
            for record in adaptive[scene]["residual_atoms"]:
                if not record["atom_id"].startswith(f"{scene}|"):
                    continue
                named[record["atom_id"]] = (record["module_key"], torch.outer(record["u"].float(), record["v"].float()))
        if named:
            atom_signature_cache = named_atom_signatures(
                engine, named, cache_root / "signatures" / f"seed{args.seed}" / "stage6_residual_atoms.npz",
                tag=f"stage6_residual_atoms_seed{args.seed}", model_name=args.model_name,
            )
        for scene in scenes:
            if adaptive[scene].get("fallback"):
                continue
            for record in adaptive[scene]["residual_atoms"]:
                if record["atom_id"] not in atom_signature_cache:
                    continue
                residuals.append(
                    ResidualRef(
                        scene_id=scene,
                        module_key=record["module_key"],
                        atom_id=record["atom_id"],
                        u=record["u"].float(),
                        v=record["v"].float(),
                        sigma=float(record["sigma"]),
                        signature=atom_signature_cache[record["atom_id"]],
                    )
                )
        candidates = find_consolidation_candidates(residuals, threshold=0.95, min_scenes=2)
        initial_candidate_count = len(candidates)
        trigger = len(candidates) > 0
        rounds: list[dict[str, Any]] = []
        consolidated_dev = dict(current_dev)
        consolidated_test = dict(current_test)
        version = dictionary.version
        total_rollbacks = 0
        if trigger:
            for round_index in range(1, 5):
                round_candidates = []
                for group in candidates:
                    fit = joint_rank1_fit(group["atoms"])
                    new_atom = DictionaryAtom(
                        atom_id=f"consolidated|{version}|{group['candidate_id']}",
                        module_key=group["module_key"],
                        layer=0,
                        u=fit["u"],
                        v=fit["v"],
                        signature=None,
                        origin="consolidation",
                    )
                    named_new = {new_atom.atom_id: (group["module_key"], torch.outer(fit["u"], fit["v"]))}
                    sig = named_atom_signatures(
                        engine, named_new,
                        cache_root / "signatures" / f"seed{args.seed}" / f"stage6_new_atom_r{round_index}_{hashlib.sha256(group['candidate_id'].encode()).hexdigest()[:8]}.npz",
                        tag=new_atom.atom_id, model_name=args.model_name,
                    )[new_atom.atom_id]
                    new_atom.signature = sig
                    # Evaluate affected scenes with the new atom and removed residuals.
                    affected = group["scenes"]
                    candidate_dev = dict(consolidated_dev)
                    candidate_states = {}
                    for scene in affected:
                        state_payload = adaptive[scene]
                        kept_atoms = [
                            atom for atom in build_residual_atoms(state_payload)
                            if atom.atom_id not in {ref.atom_id for ref in group["atoms"] if ref.scene_id == scene}
                        ]
                        for atom in kept_atoms:
                            if atom.signature is None and atom.atom_id in atom_signature_cache:
                                atom.signature = atom_signature_cache[atom.atom_id]
                                atom.signature_norm = float(np.linalg.norm(atom.signature))
                        reduced_phi = reduced_target_signatures(adapter_sigs[scene], kept_atoms, list(dictionary.modules))
                        eta = float(state_payload.get("eta") or ETA_GRID[0])
                        # Candidate dictionary is current + new atom.
                        candidate_dictionary = SCFCDictionary(version=f"{version}_cand", modules=dict(dictionary.modules))
                        candidate_dictionary.modules[group["module_key"]] = ModuleDictionary(
                            group["module_key"],
                            dictionary.modules[group["module_key"]].atoms + [new_atom],
                        )
                        refit = candidate_dictionary.fit_eta(reduced_phi, eta)
                        coefficients = {key: value["coefficients"] for key, value in refit["modules"].items()}
                        deltas = state_deltas(candidate_dictionary, coefficients, kept_atoms)
                        install_state_slot(composed, f"cand_{scene}", deltas)
                        metrics = evaluate_state_dev(
                            composed, f"cand_{scene}", deltas, dev[scene], types[scene], payload["max_new"][scene],
                            args.artifact_dir / f"round{round_index}" / f"{scene}_{group['candidate_id'].replace('|','_')}.jsonl",
                            batch_size=args.batch_size,
                        )
                        candidate_dev[scene] = metrics_f1(metrics)
                        candidate_states[scene] = {"coefficients": coefficients, "residual_atoms": kept_atoms, "deltas": deltas, "eta": eta}
                    newest = scenes[-1]
                    candidate_new_f1 = candidate_dev[newest]
                    old_drops = [consolidated_dev[scene] - candidate_dev[scene] for scene in scenes if scene != newest]
                    current_cost = dictionary.deployment_bytes() + sum(
                        sum(value.numel() * 4 for value in adaptive[scene]["coefficients"].values())
                        + sum(atom.component_bytes() for atom in build_residual_atoms(adaptive[scene]))
                        for scene in scenes
                    )
                    candidate_cost = current_cost + fit["net_byte_change"]
                    candidate = ConsolidationCandidate(
                        candidate_id=group["candidate_id"],
                        new_f1=candidate_new_f1,
                        old_f1_drops=old_drops,
                        current_cost=current_cost,
                        candidate_cost=candidate_cost,
                        version_change=(1, len(affected)),
                    )
                    round_candidates.append((candidate, group, fit, new_atom, candidate_states, candidate_dev))
                chosen = select_candidate(
                    [item[0] for item in round_candidates],
                    consolidated_dev[scenes[-1]],
                    target_new=reference_dev_f1[scenes[-1]] - 0.01,
                    temporary_lora_bytes=full_lora_bytes(adapter_deltas(adapter_path(scenes[-1], args.seed))),
                )
                if chosen is None:
                    total_rollbacks += len(round_candidates)
                    rounds.append({"round": round_index, "candidates": len(round_candidates), "decision": "rollback_all"})
                    break
                selected = next(item for item in round_candidates if item[0].candidate_id == chosen.candidate_id)
                _, group, fit, new_atom, candidate_states, candidate_dev = selected
                dictionary.modules[group["module_key"]].add_atom(new_atom)
                version = f"D{round_index}"
                dictionary.version = version
                for scene, state in candidate_states.items():
                    adaptive[scene]["coefficients"] = state["coefficients"]
                    adaptive[scene]["residual_atoms"] = [
                        {"atom_id": atom.atom_id, "module_key": atom.module_key, "u": atom.u, "v": atom.v,
                         "sigma": atom.sigma, "signature_norm": atom.signature_norm}
                        for atom in state["residual_atoms"]
                    ]
                    consolidated_dev[scene] = candidate_dev[scene]
                utility, old_loss, cost_delta = candidate_utility(
                    chosen,
                    consolidated_dev[scenes[-1]],
                    temporary_lora_bytes=full_lora_bytes(adapter_deltas(adapter_path(scenes[-1], args.seed))),
                )
                rounds.append(
                    {
                        "round": round_index,
                        "candidates": len(round_candidates),
                        "selected": chosen.candidate_id,
                        "new_atom": new_atom.atom_id,
                        "affected_scenes": group["scenes"],
                        "sign_flips": fit["sign_flips"],
                        "net_byte_change": fit["net_byte_change"],
                        "utility": utility,
                        "old_loss": old_loss,
                        "cost_delta": cost_delta,
                        "version": version,
                    }
                )
                # Recompute trigger with updated residuals.
                residuals = [
                    ref for ref in residuals
                    if not any(ref.scene_id == atom.scene_id and ref.atom_id == atom.atom_id for atom in group["atoms"])
                ]
                candidates = find_consolidation_candidates(residuals, threshold=0.95, min_scenes=2)
                if not candidates:
                    break
        # Final consolidated test only if a version was committed.
        if trigger and dictionary.version != "D0":
            for scene in scenes:
                deltas = state_deltas(
                    dictionary,
                    {key: value.float() for key, value in adaptive[scene]["coefficients"].items()},
                    build_residual_atoms(adaptive[scene]),
                )
                install_state_slot(composed, f"final_{scene}", deltas)
                metrics = evaluate_state_dev(
                    composed, f"final_{scene}", deltas, test[scene], types[scene], payload["max_new"][scene],
                    args.artifact_dir / "final" / f"test_{scene}.jsonl", split="test", batch_size=args.batch_size,
                )
                consolidated_test[scene] = metrics_f1(metrics)
        # Cost table.
        dictionary_bytes = dictionary.deployment_bytes()
        coefficient_bytes = sum(
            sum(value.numel() * 4 for value in adaptive[scene]["coefficients"].values()) for scene in scenes
        )
        residual_bytes = sum(sum(atom.component_bytes() for atom in build_residual_atoms(adaptive[scene])) for scene in scenes)
        coefficient_only_bytes = load_states(args.stage5_dir, "coefficient_only", scenes)
        report = {
            "status": "complete",
            "run_id": run_id,
            "scene_order": scenes,
            "seed": args.seed,
            "triggered": bool(trigger),
            "trigger_threshold_abs_cosine": 0.95,
            "candidate_groups_initial": initial_candidate_count,
            "rounds": rounds,
            "rollback_count": total_rollbacks,
            "dictionary_version": dictionary.version,
            "dictionary_atoms": dictionary.atom_count(),
            "current": {
                "dev": current_dev,
                "test": current_test,
                "deployment_bytes": dictionary.deployment_bytes()
                + sum(
                    sum(value.numel() * 4 for value in adaptive[scene]["coefficients"].values())
                    + sum(atom.component_bytes() for atom in build_residual_atoms(adaptive[scene]))
                    for scene in scenes
                ),
            },
            "consolidated": {
                "dev": consolidated_dev,
                "test": consolidated_test,
                "deployment_bytes": dictionary_bytes + coefficient_bytes + residual_bytes,
            },
            "comparison": {
                "fixed_dictionary_coefficient_only": {
                    scene: {
                        "dev_f1": coefficient_only_metrics[scene].get("dev_f1"),
                        "test_f1": coefficient_only_metrics[scene].get("test_f1"),
                        "reused_from": "stage5_coefficient_only",
                    }
                    for scene in scenes
                },
                "independent_residual_adaptive": {
                    scene: {"dev_f1": current_dev[scene], "test_f1": current_test[scene]} for scene in scenes
                },
                "scfc_consolidation": {
                    scene: {"dev_f1": consolidated_dev[scene], "test_f1": consolidated_test[scene]} for scene in scenes
                },
            },
            "costs": {
                "dictionary_bytes": dictionary_bytes,
                "coefficient_bytes": coefficient_bytes,
                "residual_bytes": residual_bytes,
                "deployment_bytes": dictionary_bytes + coefficient_bytes + residual_bytes,
                "parent_versions_retained": ["D0"] + ([dictionary.version] if dictionary.version != "D0" else []),
            },
            "dependency_closure": DEPENDENCY_CLOSURE,
            "notes": [
                "no artificial trigger was created" if not trigger else "trigger occurred naturally",
                "fixed dictionary and independent residual columns are the Stage-5 coefficient-only and adaptive states",
            ],
        }
        write_json(args.artifact_dir / "dictionary_consolidation.json", report)
        torch.save(
            {
                "version": dictionary.version,
                "atoms": {
                    key: {
                        "atom_ids": [atom.atom_id for atom in module.atoms],
                        "u": torch.stack([atom.u.cpu() for atom in module.atoms]),
                        "v": torch.stack([atom.v.cpu() for atom in module.atoms]),
                        "signatures": np.stack([atom.signature for atom in module.atoms]) if module.atoms else np.zeros((0, 65536), dtype=np.float32),
                    }
                    for key, module in dictionary.modules.items()
                },
                "adaptive_states": adaptive,
            },
            args.artifact_dir / "consolidated_state.pt",
        )
        if not args.validation:
            append_event(run_id, "completed", triggered=bool(trigger), version=dictionary.version)
            progress_update("6", run_id=run_id, artifact_dir=str(args.artifact_dir), status="completed", triggered=bool(trigger))
        print(json.dumps({"run_id": run_id, "triggered": bool(trigger), "version": dictionary.version}))
    except Exception as exc:  # noqa: BLE001
        record_failure("6", run_id, str(args.artifact_dir), f"{type(exc).__name__}: {exc}")
        if not args.validation:
            append_event(run_id, "failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
