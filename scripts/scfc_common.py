"""Shared SCFC dictionary/projection/state helpers used by Stages 4-10."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from scfc_lora.evaluation_engine import evaluate_examples
from scfc_lora.function_signature import SignatureEngine
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.scfc_projection import (
    DictionaryAtom,
    ModuleDictionary,
    SCFCDictionary,
    coefficient_nnz,
)
from scfc_lora.scfc_residual import ResidualAtom, full_lora_bytes
from scfc_lora.shared_baseline import adapter_deltas
from signature_cache import named_atom_signatures, sha256_file

ETA_GRID = (1e-6, 1e-5, 1e-4, 1e-3)


def svd_atoms_for_adapter(
    adapter_dir: str | Path,
    *,
    max_rank: int = 8,
    threshold: float = 1e-8,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    atoms: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for module_key, delta in adapter_deltas(adapter_dir).items():
        u, s, vh = torch.linalg.svd(delta.float().to(device), full_matrices=False)
        keep = min(max_rank, int((s > threshold).sum().item()))
        atoms[module_key] = (
            u[:, :keep].cpu().contiguous(),
            vh[:keep, :].cpu().contiguous(),
            s[:keep].cpu().contiguous(),
        )
    return atoms


def atom_named_deltas(
    atoms: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], tag: str
) -> dict[str, tuple[str, torch.Tensor]]:
    output: dict[str, tuple[str, torch.Tensor]] = {}
    for module_key, (u, vh, sigma) in atoms.items():
        for index in range(sigma.numel()):
            name = f"{tag}|{module_key}|{index}"
            output[name] = (module_key, torch.outer(u[:, index].float(), vh[index, :].float()))
    return output


def dictionary_from_adapter(
    adapter_dir: str | Path,
    engine: SignatureEngine,
    cache_path: Path,
    *,
    scene_id: str,
    model_name: str,
    max_rank: int = 8,
    threshold: float = 1e-8,
    version: str = "D0",
) -> tuple[SCFCDictionary, dict[str, torch.Tensor]]:
    """Build a dictionary from one temporary adapter's full per-module SVD."""
    atoms = svd_atoms_for_adapter(adapter_dir, max_rank=max_rank, threshold=threshold)
    named = atom_named_deltas(atoms, scene_id)
    signatures = named_atom_signatures(engine, named, cache_path, tag=f"{scene_id}_d0", model_name=model_name)
    dictionary = SCFCDictionary(version=version)
    coefficients: dict[str, torch.Tensor] = {}
    for module_key, (u, vh, sigma) in atoms.items():
        module_atoms = []
        for index in range(sigma.numel()):
            name = f"{scene_id}|{module_key}|{index}"
            module_atoms.append(
                DictionaryAtom(
                    atom_id=name,
                    module_key=module_key,
                    layer=_layer(module_key),
                    u=u[:, index].float().contiguous(),
                    v=vh[index, :].float().contiguous(),
                    signature=signatures[f"{scene_id}|{module_key}|{index}"],
                    origin="first_scene_svd",
                )
            )
        dictionary.modules[module_key] = ModuleDictionary(module_key, module_atoms)
        coefficients[module_key] = sigma.float().clone()
    return dictionary, coefficients


def _layer(module_key: str) -> int:
    parts = module_key.split(".")
    for index, part in enumerate(parts):
        if part == "layers" and index + 1 < len(parts):
            return int(parts[index + 1])
    return -1


def state_deltas(
    dictionary: SCFCDictionary,
    coefficients: Mapping[str, torch.Tensor],
    residual_atoms: Sequence[ResidualAtom] = (),
) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for module_key, module in dictionary.modules.items():
        delta = None
        coefficient = coefficients.get(module_key)
        if coefficient is not None and coefficient.numel():
            stacked = torch.stack(
                [atom.weight_delta for atom in module.atoms], dim=0
            )  # [n, out, in]
            delta = torch.einsum("n,nij->ij", coefficient.float(), stacked)
        for atom in residual_atoms:
            if atom.module_key != module_key:
                continue
            delta = atom.delta() if delta is None else delta + atom.delta()
        if delta is None:
            delta = torch.zeros_like(module.atoms[0].weight_delta) if module.atoms else None
        if delta is not None:
            output[module_key] = delta
    return output


def install_state_slot(
    composed: ComposedLM,
    slot_name: str,
    deltas: Mapping[str, torch.Tensor],
    *,
    max_rank: int = 64,
) -> None:
    composed.remove_slot(slot_name)
    complete = {key: deltas[key] for key in composed.module_keys() if key in deltas}
    if len(complete) != len(composed.modules):
        raise KeyError("state deltas must cover every adapted module")
    composed.add_exact_delta(slot_name, complete, max_rank=max_rank)


def evaluate_state_dev(
    composed: ComposedLM,
    slot_name: str,
    deltas: Mapping[str, torch.Tensor],
    examples: Sequence[Any],
    schema_types: Sequence[str],
    max_new_tokens: int,
    output_path: Path,
    *,
    batch_size: int = 32,
    split: str = "dev",
) -> dict[str, Any]:
    install_state_slot(composed, slot_name, deltas)
    return evaluate_examples(
        composed,
        list(examples),
        [slot_name],
        list(schema_types),
        max_new_tokens,
        batch_size,
        output_path,
        split,
        group_id=slot_name,
    )


def aggregate_coverage(dictionary: SCFCDictionary, phi: Mapping[str, np.ndarray], fit: Mapping[str, Any]) -> float:
    numerator = 0.0
    denominator = 0.0
    for module_key, module in dictionary.modules.items():
        target = np.asarray(phi[module_key], dtype=np.float32)
        denominator += float(np.dot(target, target))
        normalized = fit["modules"][module_key]["normalized_coefficients"].detach().cpu().numpy()
        residual = module.psi @ normalized - target
        numerator += float(np.dot(residual, residual))
    if denominator <= 1e-20:
        return 1.0
    return 1.0 - numerator / denominator


def aggregate_parameter_error(dictionary: SCFCDictionary, deltas: Mapping[str, torch.Tensor]) -> float:
    numerator = 0.0
    denominator = 0.0
    for module_key, module in dictionary.modules.items():
        target = deltas[module_key].float()
        design = np.stack(
            [atom.weight_delta.detach().cpu().numpy().reshape(-1).astype(np.float64) for atom in module.atoms], axis=1
        )
        flat = target.detach().cpu().numpy().reshape(-1).astype(np.float64)
        coefficients, *_ = np.linalg.lstsq(design, flat, rcond=None)
        residual = design @ coefficients - flat
        numerator += float(np.dot(residual, residual))
        denominator += float(np.dot(flat, flat))
    if denominator <= 1e-20:
        return 0.0
    return float((numerator / denominator) ** 0.5)


def module_norm(deltas: Mapping[str, torch.Tensor]) -> float:
    return float(sum(torch.linalg.norm(delta.float()).item() ** 2 for delta in deltas.values()) ** 0.5)


def total_full_lora_bytes(deltas: Mapping[str, torch.Tensor]) -> int:
    return full_lora_bytes(deltas)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fit_summary(fit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "eta": fit["eta"],
        "coefficient_count": fit["coefficient_count"],
        "iterations_max": fit["iterations_max"],
        "converged_all": fit["converged_all"],
        "objective_sum": fit["objective_sum"],
        "modules": {
            key: {
                "iterations": value["iterations"],
                "converged": value["converged"],
                "relative_change": value["relative_change"],
                "nnz": value["nnz"],
                "objective": value["objective"],
                "coefficients": value["coefficients"].detach().cpu().tolist(),
            }
            for key, value in fit["modules"].items()
        },
    }
