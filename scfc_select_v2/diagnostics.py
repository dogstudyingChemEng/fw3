"""Phase-4 residual diagnostics: greedy rank-1 vs joint rank-r vs block sparse."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .candidates import (
    Candidate,
    ensure_group_signatures,
    fit_coefficients,
    make_candidates,
    materialize_candidate,
)
from .evaluate import Evaluator, load_scene_examples, schema_bytes, router_bytes
from .lora_io import adapter_deltas, full_temporary_lora_bytes
from .paths import CACHE_DIR, ORDER, append_run_event, ensure_empty, write_json
from .signatures import SignatureBank
from .state import LowRankResidual, build_group_from_seed, coefficient_deployment_bytes


def _f1(metrics: Mapping[str, Any]) -> float:
    return float(metrics.get("span_multiset", {}).get("f1", 0.0))


def _best(candidates, screening):
    return max(
        candidates,
        key=lambda candidate: (_f1(screening[candidate.candidate_id]), -candidate.added_bytes, candidate.candidate_id),
    )


def _rank1_atoms(error_by_module: Mapping[str, torch.Tensor], bank: SignatureBank) -> list[dict[str, Any]]:
    atoms = []
    for module_key, error in sorted(error_by_module.items()):
        u, s, vh = torch.linalg.svd(error.float(), full_matrices=False)
        if s.numel() == 0:
            continue
        unit = torch.outer(u[:, 0], vh[0, :])
        signature = bank.signature_for_delta(module_key, unit)
        atoms.append({
            "module_key": module_key,
            "u": u[:, 0].contiguous(),
            "v": vh[0, :].contiguous(),
            "sigma": float(s[0].item()),
            "signature_norm": float(signature.norm().item()) * abs(float(s[0].item())),
        })
    atoms.sort(key=lambda item: (-item["signature_norm"], item["module_key"]))
    return atoms


def _greedy_rank1(
    group,
    temporary_deltas,
    phi_temporary,
    bank,
    eta,
    evaluator,
    scene,
    *,
    max_atoms: int = 4,
):
    coefficients = fit_coefficients(group, phi_temporary, eta)
    selected: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    best_f1 = None
    best_state = (coefficients, None)
    for step in range(max_atoms):
        current = materialize_candidate(group, coefficients, best_state[1])
        error = {key: temporary_deltas[key].float() - current[key].float() for key in current}
        atoms = _rank1_atoms(error, bank)
        if not atoms:
            break
        atom = atoms[0]
        selected.append(atom)
        residual = LowRankResidual({
            key: (
                torch.stack([item["u"] for item in selected if item["module_key"] == key], dim=1).to(torch.bfloat16)
                if any(item["module_key"] == key for item in selected)
                else torch.zeros(group.modules[key].u.shape[0], 0, dtype=torch.bfloat16),
                torch.tensor([item["sigma"] for item in selected if item["module_key"] == key], dtype=torch.bfloat16)
                if any(item["module_key"] == key for item in selected) else torch.zeros(0, dtype=torch.bfloat16),
                torch.stack([item["v"] for item in selected if item["module_key"] == key], dim=0).to(torch.bfloat16)
                if any(item["module_key"] == key for item in selected)
                else torch.zeros(0, group.modules[key].vh.shape[1], dtype=torch.bfloat16),
            )
            for key in group.modules
        })
        reduced = {
            key: phi_temporary[key].float() - bank.signature_for_delta(key, residual.delta(key)).float()
            for key in group.modules
        }
        coefficients = fit_coefficients(group, reduced, eta)
        materialized = materialize_candidate(group, coefficients, residual)
        metrics = evaluator.evaluate_deltas(
            scene, materialized, subset=True,
            cache_key=f"{scene}|diag_greedy|{group.group_id}|gv{group.version}|step{step}",
            tag=f"greedy{step}",
        )
        f1 = _f1(metrics)
        history.append({"step": step + 1, "module": atom["module_key"], "subset_f1": f1,
                        "added_bytes": coefficient_deployment_bytes(coefficients) + residual.deployment_bytes()})
        if best_f1 is None or f1 > best_f1:
            best_f1 = f1
            best_state = (coefficients, residual)
    return best_state, history


def run_diagnostics(
    *,
    seed: int,
    order: str,
    temp_bank: Mapping[str, str],
    output_dir: str | Path,
    run_id: str,
    scenes_subset: Sequence[str] | None = None,
    device: str = "cuda",
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    ensure_empty(output_dir)
    started = time.time()
    evaluator = Evaluator(output_dir, device=device, dtype=dtype)
    bank = SignatureBank(evaluator.composed, CACHE_DIR / "signatures")
    first_scene = ORDER[order][0]
    group = build_group_from_seed("g0", first_scene, temp_bank[first_scene])
    ensure_group_signatures(group, bank)
    records: dict[str, Any] = {}
    selected_scenes = list(scenes_subset) if scenes_subset else ORDER[order]
    try:
        for scene in selected_scenes:
            temporary = adapter_deltas(temp_bank[scene])
            phi = bank.delta_signatures(temporary)
            full_t = full_temporary_lora_bytes(temp_bank[scene])
            a_candidates = make_candidates(group, temporary, phi, bank, include_families=("A",))
            a_screen = {
                candidate.candidate_id: evaluator.evaluate_deltas(
                    scene, candidate.materialized, subset=True,
                    cache_key=f"{scene}|diagA|{candidate.candidate_id}|gv{group.version}", tag="diagA",
                )
                for candidate in a_candidates
            }
            best_a = _best(a_candidates, a_screen)
            eta = best_a.eta
            bc = make_candidates(
                group, temporary, phi, bank,
                include_families=("B", "C"), selected_eta=eta,
            )
            screen = {
                candidate.candidate_id: evaluator.evaluate_deltas(
                    scene, candidate.materialized, subset=True,
                    cache_key=f"{scene}|diagBC|{candidate.candidate_id}|gv{group.version}", tag="diagBC",
                )
                for candidate in bc
            }
            joint = [candidate for candidate in bc if candidate.family == "B"]
            blocks = [candidate for candidate in bc if candidate.family == "C"]
            best_joint = _best(joint, screen) if joint else None
            best_block = _best(blocks, screen) if blocks else None
            greedy_coeff, greedy_history = _greedy_rank1(group, temporary, phi, bank, eta, evaluator, scene)
            greedy_residual = greedy_coeff[1]
            greedy_deltas = materialize_candidate(group, greedy_coeff[0], greedy_residual)

            def full(candidate: Candidate | None, deltas, tag: str) -> dict[str, Any]:
                return evaluator.evaluate_deltas(
                    scene, deltas, subset=True, subset_size=2048,
                    cache_key=f"{scene}|diag2048|{tag}|gv{group.version}", tag=tag,
                )

            isolation_metrics = evaluator.evaluate_adapter(
                scene, temp_bank[scene], subset=True, subset_size=2048,
                cache_key=f"{scene}|diag2048|isolation|{temp_bank[scene]}", tag="diag_iso",
            )
            record = {
                "scene": scene,
                "full_temporary_lora_bytes": full_t,
                "coefficient_only": {
                    "eta": eta,
                    "added_bytes": best_a.added_bytes,
                    "subset_f1": _f1(a_screen[best_a.candidate_id]),
                    "dev_f1_2048": _f1(full(best_a, best_a.materialized, "diagA_full")),
                },
                "greedy_rank1": {
                    "added_bytes": coefficient_deployment_bytes(greedy_coeff[0]) + (greedy_residual.deployment_bytes() if greedy_residual else 0),
                    "history": greedy_history,
                    "dev_f1_2048": _f1(full(None, greedy_deltas, "diag_greedy_full")),
                },
                "joint_rank_r": {
                    "best_rank": best_joint.parameters.get("rank") if best_joint else None,
                    "added_bytes": best_joint.added_bytes if best_joint else None,
                    "subset_f1": _f1(screen[best_joint.candidate_id]) if best_joint else None,
                    "dev_f1_2048": _f1(full(best_joint, best_joint.materialized, "diagB_full")) if best_joint else None,
                    "all_ranks": [
                        {"rank": candidate.parameters["rank"], "added_bytes": candidate.added_bytes,
                         "subset_f1": _f1(screen[candidate.candidate_id])}
                        for candidate in joint
                    ],
                },
                "block_sparse": {
                    "best_budget": best_block.parameters.get("budget") if best_block else None,
                    "added_bytes": best_block.added_bytes if best_block else None,
                    "subset_f1": _f1(screen[best_block.candidate_id]) if best_block else None,
                    "dev_f1_2048": _f1(full(best_block, best_block.materialized, "diagC_full")) if best_block else None,
                    "all_budgets": [
                        {"budget": candidate.parameters["budget"], "added_bytes": candidate.added_bytes,
                         "subset_f1": _f1(screen[candidate.candidate_id])}
                        for candidate in blocks
                    ],
                },
                "isolation": {"added_bytes": full_t, "dev_f1_2048": _f1(isolation_metrics)},
            "diagnostic_subset_size": 2048,
            }
            greedy_f1 = record["greedy_rank1"]["dev_f1_2048"]
            joint_f1 = record["joint_rank_r"]["dev_f1_2048"]
            record["greedy_missed_joint_solution"] = bool(
                joint_f1 is not None and joint_f1 > greedy_f1 + 1e-6
            )
            records[scene] = record
            write_json(output_dir / f"diagnostics_{scene}.json", record)
    finally:
        evaluator.close()
    summary = {
        "run_id": run_id,
        "phase": 4,
        "seed": seed,
        "order": order,
        "seed_order": ORDER[order],
        "status": "complete_dev_only",
        "scenes": records,
        "notes": [
            "diagnostics use a deterministic 2048-example dev subset; test is deferred",
            "greedy rank-1 adds one residual atom at a time; joint rank-r is one-shot",
            "block-sparse budgets are global 16x16 block fractions",
            "isolation is the full temporary LoRA",
        ],
        "elapsed_seconds": time.time() - started,
    }
    write_json(output_dir / "residual_diagnostics.json", summary)
    append_run_event("run_finished", run_id=run_id, phase=4, status="complete_dev_only",
                     output_dir=str(output_dir))
    return summary
