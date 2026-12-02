"""Simplified and offline-merge baselines for the four-scene protocol.

Implemented here:

* D002  shared LoRA + scene LoRA (static joint and streaming)
* D003  frozen shared rank-8 basis + gradient-trained scene coefficients
* Sequential Shared LoRA (static joint and streaming)
* K-Merge-inspired K=2 (static offline hierarchical and online streaming)
* Share-inspired rank-8 basis with least-squares / pseudo-inverse coefficients
  (static one-shot SVD and streaming re-projection)

None of these are claimed to reproduce the named official methods exactly;
they follow the frozen inspired variants in ``specs/algorithm_spec.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from .lora_composition import ComposedLM
from .parameter_ops import load_lora_components


ORDER_A = ["conll2003", "scierc", "wnut17", "fewnerd"]
ORDER_B = list(reversed(ORDER_A))
SCENE_ORDER = {"A": ORDER_A, "B": ORDER_B}


@dataclass
class MethodState:
    name: str
    scene_slots: dict[str, list[str]]
    group_slots: dict[str, list[str]]
    scene_to_group: dict[str, str]
    deployment_bytes: int
    deployment_components: dict[str, int]
    metadata: dict[str, Any]


def _normalize_module_key(key: str) -> str:
    prefix = "base_model.model."
    return key[len(prefix) :] if key.startswith(prefix) else key


def adapter_deltas(adapter_dir: str | Path) -> dict[str, torch.Tensor]:
    components = load_lora_components(adapter_dir)
    return {_normalize_module_key(key): component.delta.float() for key, component in components.items()}


def adapter_delta_bytes(adapter_dir: str | Path) -> int:
    return sum(component.a.numel() + component.b.numel() for component in load_lora_components(adapter_dir).values()) * 4


def shared_svd_atoms(
    adapter_dir: str | Path, *, max_rank: int = 8, threshold: float = 1e-8
) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    atoms: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for key, delta in adapter_deltas(adapter_dir).items():
        u, s, vh = torch.linalg.svd(delta.float().to(device), full_matrices=False)
        keep = min(max_rank, int((s > threshold).sum().item()))
        atoms[key] = (u[:, :keep].cpu().contiguous(), vh[:keep, :].cpu().contiguous(), s[:keep].cpu().contiguous())
    return atoms


def atom_storage_bytes(atoms: Mapping[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], include_coefficients: bool = False) -> int:
    total = 0
    for u, vh, c in atoms.values():
        total += 4 * (u.numel() + vh.numel())
        if include_coefficients:
            total += 4 * c.numel()
    return total


# ---------------------------------------------------------------------------
# D002: shared LoRA + scene LoRA
# ---------------------------------------------------------------------------
def build_d002(composed: ComposedLM, scenes: Sequence[str], *, r: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
    composed.add_lora("d002_shared", r=r, alpha=alpha, dropout=dropout)
    for scene in scenes:
        composed.add_lora(f"d002_scene_{scene}", r=r, alpha=alpha, dropout=dropout)


def d002_gate_builder(scenes: Sequence[str]):
    def build(batch_scenes: Sequence[str], size: int, device: torch.device):
        gates: dict[str, torch.Tensor | float] = {"d002_shared": 1.0}
        for scene in scenes:
            mask = torch.tensor([1.0 if item == scene else 0.0 for item in batch_scenes], device=device)
            gates[f"d002_scene_{scene}"] = mask
        return gates

    return build


def d002_state(composed: ComposedLM, scenes: Sequence[str]) -> MethodState:
    slots = {}
    for scene in scenes:
        slots[scene] = ["d002_shared", f"d002_scene_{scene}"]
    shared_bytes = composed.slot_parameter_bytes(["d002_shared"])
    scene_bytes = {scene: composed.slot_parameter_bytes([f"d002_scene_{scene}"]) for scene in scenes}
    return MethodState(
        name="D002_shared_plus_scene",
        scene_slots=slots,
        group_slots={scene: slots[scene] for scene in scenes},
        scene_to_group={scene: scene for scene in scenes},
        deployment_bytes=shared_bytes + sum(scene_bytes.values()),
        deployment_components={"shared_lora_bytes": shared_bytes, "scene_lora_bytes": scene_bytes},
        metadata={"parameterization": "delta = shared LoRA + scene LoRA; rank 8 / alpha 16 each"},
    )


# ---------------------------------------------------------------------------
# D003: fixed shared basis + gradient-trained scene coefficients
# ---------------------------------------------------------------------------
def build_d003(
    composed: ComposedLM,
    scenes: Sequence[str],
    first_adapter_dir: str | Path,
) -> dict[str, Any]:
    atoms = shared_svd_atoms(first_adapter_dir)
    for index, scene in enumerate(scenes):
        scene_atoms = {}
        for key, (u, vh, sigma) in atoms.items():
            coefficients = sigma.clone() if index == 0 else torch.zeros_like(sigma)
            scene_atoms[key] = (u, vh, coefficients)
        composed.add_basis(f"d003_coeff_{scene}", scene_atoms, trainable_coefficients=(index != 0))
    return {
        "first_scene": scenes[0],
        "atoms_rank": {key: int(value[2].numel()) for key, value in atoms.items()},
        "shared_atom_bytes": atom_storage_bytes(atoms),
        "basis": "full SVD of first temporary LoRA, sigma threshold 1e-8, max rank 8",
    }


def d003_gate_builder(scenes: Sequence[str]):
    def build(batch_scenes: Sequence[str], size: int, device: torch.device):
        gates: dict[str, torch.Tensor | float] = {}
        for scene in scenes:
            gates[f"d003_coeff_{scene}"] = torch.tensor(
                [1.0 if item == scene else 0.0 for item in batch_scenes], device=device
            )
        return gates

    return build


def d003_state(composed: ComposedLM, scenes: Sequence[str], shared_atom_bytes: int) -> MethodState:
    slots = {scene: [f"d003_coeff_{scene}"] for scene in scenes}
    coefficient_bytes = {}
    for scene in scenes:
        total = 0
        for key in composed.module_keys():
            total += 4 * composed.modules[key].slots[f"d003_coeff_{scene}"].c.numel()
        coefficient_bytes[scene] = total
    return MethodState(
        name="D003_fixed_basis_scene_coefficients",
        scene_slots=slots,
        group_slots={scene: slots[scene] for scene in scenes},
        scene_to_group={scene: scene for scene in scenes},
        deployment_bytes=shared_atom_bytes + sum(coefficient_bytes.values()),
        deployment_components={"shared_basis_bytes": shared_atom_bytes, "scene_coefficient_bytes": coefficient_bytes},
        metadata={"parameterization": "frozen rank-8 shared atoms with gradient-trained scene coefficients"},
    )


# ---------------------------------------------------------------------------
# Sequential Shared LoRA
# ---------------------------------------------------------------------------
def build_sequential(composed: ComposedLM, *, r: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
    composed.add_lora("seq_shared", r=r, alpha=alpha, dropout=dropout)


def sequential_state(composed: ComposedLM, scenes: Sequence[str]) -> MethodState:
    slots = {scene: ["seq_shared"] for scene in scenes}
    return MethodState(
        name="Sequential_Shared_LoRA",
        scene_slots=slots,
        group_slots={scene: ["seq_shared"] for scene in scenes},
        scene_to_group={scene: scene for scene in scenes},
        deployment_bytes=composed.slot_parameter_bytes(["seq_shared"]),
        deployment_components={"shared_lora_bytes": composed.slot_parameter_bytes(["seq_shared"])},
        metadata={"parameterization": "one shared LoRA for every scene; no routing at inference"},
    )


# ---------------------------------------------------------------------------
# K-Merge-inspired K=2
# ---------------------------------------------------------------------------
@dataclass
class Expert:
    members: list[str]
    history_count: int
    weights: dict[str, float]  # adapter scene -> effective weight in the expert delta


def expert_prototype(expert: Expert, scene_prototypes: Mapping[str, torch.Tensor], sample_counts: Mapping[str, int]) -> torch.Tensor:
    total = sum(sample_counts[scene] for scene in expert.members)
    vector = sum(
        scene_prototypes[scene] * (sample_counts[scene] / max(total, 1)) for scene in expert.members
    )
    return torch.nn.functional.normalize(vector.float(), dim=0)


def prototype_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(torch.nn.functional.normalize(a.float(), dim=0), torch.nn.functional.normalize(b.float(), dim=0)))


def kmerge_offline_experts(
    scenes: Sequence[str],
    scene_prototypes: Mapping[str, torch.Tensor],
    sample_counts: Mapping[str, int],
    *,
    k: int = 2,
    log: list[dict[str, Any]] | None = None,
) -> list[Expert]:
    experts = [Expert([scene], 1, {scene: 1.0}) for scene in scenes]
    while len(experts) > k:
        best = None
        for i in range(len(experts)):
            for j in range(i + 1, len(experts)):
                pi = expert_prototype(experts[i], scene_prototypes, sample_counts)
                pj = expert_prototype(experts[j], scene_prototypes, sample_counts)
                score = prototype_cosine(pi, pj)
                key = tuple(sorted(experts[i].members + experts[j].members))
                candidate = (score, key, i, j)
                if best is None or candidate[0] > best[0] + 1e-12 or (
                    abs(candidate[0] - best[0]) <= 1e-12 and candidate[1] < best[1]
                ):
                    best = candidate
        assert best is not None
        _, _, i, j = best
        a, b = experts[i], experts[j]
        n = a.history_count + b.history_count
        wa, wb = a.history_count / n, b.history_count / n
        weights = {scene: weight * wa for scene, weight in a.weights.items()}
        for scene, weight in b.weights.items():
            weights[scene] = weights.get(scene, 0.0) + weight * wb
        merged = Expert(sorted(a.members + b.members), n, weights)
        if log is not None:
            log.append(
                {
                    "merged_members": merged.members,
                    "left_members": a.members,
                    "right_members": b.members,
                    "history_counts": [a.history_count, b.history_count],
                    "weights": [wa, wb],
                    "prototype_cosine": best[0],
                }
            )
        experts = [expert for index, expert in enumerate(experts) if index not in (i, j)] + [merged]
        experts = sorted(experts, key=lambda expert: expert.members)
    return experts


def kmerge_stream_experts(
    scenes: Sequence[str],
    scene_prototypes: Mapping[str, torch.Tensor],
    sample_counts: Mapping[str, int],
    *,
    k: int = 2,
    log: list[dict[str, Any]] | None = None,
) -> list[Expert]:
    experts: list[Expert] = []
    for scene in scenes:
        if len(experts) < k:
            experts.append(Expert([scene], 1, {scene: 1.0}))
            if log is not None:
                log.append({"event": "add_slot", "scene": scene, "slots": len(experts)})
            continue
        target = scene_prototypes[scene]
        similarities = [
            prototype_cosine(expert_prototype(expert, scene_prototypes, sample_counts), target)
            for expert in experts
        ]
        best_index = max(range(len(experts)), key=lambda index: (similarities[index], -index))
        chosen = experts[best_index]
        if log is not None:
            log.append(
                {
                    "event": "merge_into_slot",
                    "scene": scene,
                    "slot": best_index,
                    "slot_members": chosen.members,
                    "similarity": similarities[best_index],
                    "slot_history_count": chosen.history_count,
                }
            )
        n = chosen.history_count + 1
        w_old = chosen.history_count / n
        w_new = 1.0 / n
        weights = {member: weight * w_old for member, weight in chosen.weights.items()}
        weights[scene] = weights.get(scene, 0.0) + w_new
        merged = Expert(sorted(chosen.members + [scene]), n, weights)
        experts[best_index] = merged
    return experts


def build_expert_slots(
    composed: ComposedLM,
    experts: Sequence[Expert],
    adapter_dirs: Mapping[str, str | Path],
    *,
    prefix: str,
) -> dict[str, list[str]]:
    """Materialise each expert's exact weighted delta as fixed rank-1 atoms."""
    deltas_by_scene = {scene: adapter_deltas(path) for scene, path in adapter_dirs.items()}
    group_slots: dict[str, list[str]] = {}
    for index, expert in enumerate(experts):
        slot = f"{prefix}_expert_{index}"
        per_module: dict[str, torch.Tensor] = {}
        for key in composed.module_keys():
            total = torch.zeros_like(deltas_by_scene[expert.members[0]][key])
            for scene, weight in expert.weights.items():
                total += float(weight) * deltas_by_scene[scene][key]
            per_module[key] = total
        composed.add_exact_delta(slot, per_module, max_rank=64)
        group_slots[f"expert_{index}"] = [slot]
    return group_slots


def kmerge_state(
    composed: ComposedLM,
    experts: Sequence[Expert],
    group_slots: Mapping[str, list[str]],
    *,
    name: str = "K-Merge_inspired_K2",
) -> MethodState:
    scene_to_group: dict[str, str] = {}
    for index, expert in enumerate(experts):
        for scene in expert.members:
            scene_to_group[scene] = f"expert_{index}"
    component_bytes = {
        group: composed.slot_parameter_bytes(slots) for group, slots in group_slots.items()
    }
    return MethodState(
        name=name,
        scene_slots={scene: group_slots[scene_to_group[scene]] for scene in scene_to_group},
        group_slots=dict(group_slots),
        scene_to_group=scene_to_group,
        deployment_bytes=sum(component_bytes.values()),
        deployment_components={"expert_bytes": component_bytes},
        metadata={
            "experts": [
                {"members": expert.members, "history_count": expert.history_count, "weights": expert.weights}
                for expert in experts
            ],
            "parameterization": "weighted expert deltas stored exactly as unit rank-1 atoms",
        },
    )


# ---------------------------------------------------------------------------
# Share-inspired
# ---------------------------------------------------------------------------
def build_share_static(
    composed: ComposedLM,
    scenes: Sequence[str],
    adapter_dirs: Mapping[str, str | Path],
    *,
    rank: int = 8,
    prefix: str = "share",
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    deltas = {scene: adapter_deltas(path) for scene, path in adapter_dirs.items()}
    per_scene_atoms: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
        scene: {} for scene in scenes
    }
    shared_bytes = 0
    coefficient_bytes = 0
    refit_cost = 0.0
    for key in composed.module_keys():
        stacked = torch.cat([deltas[scene][key] for scene in scenes], dim=0)
        u, s, vh = torch.linalg.svd(stacked.double().to(composed.device), full_matrices=False)
        keep = min(rank, int((s > 1e-12).sum().item()))
        u = u[:, :keep]
        vh = vh[:keep, :]
        out = composed.modules[key].out_features
        shared_bytes += 4 * (u.numel() + vh.numel())
        for index, scene in enumerate(scenes):
            u_i = u[index * out : (index + 1) * out]
            delta_i = deltas[scene][key].double().to(composed.device)
            c = u_i.T @ delta_i @ vh.T
            coefficient_bytes += 4 * c.numel()
            per_scene_atoms[scene][key] = (
                u_i.float().to(composed.device),
                vh.float().to(composed.device),
                c.float().to(composed.device),
            )
            refit_cost += 2 * (u_i.numel() * out + keep * deltas[scene][key].shape[1] * keep)
    scene_slots: dict[str, list[str]] = {}
    for scene in scenes:
        composed.add_matrix_basis(f"{prefix}_share_{scene}", per_scene_atoms[scene])
        scene_slots[scene] = [f"{prefix}_share_{scene}"]
    return scene_slots, {
        "shared_basis_bytes": shared_bytes,
        "scene_coefficient_bytes": coefficient_bytes,
        "rank": rank,
        "pseudo_inverse_dtype": "float64",
        "refit_flop_estimate": refit_cost,
    }


def share_state(
    composed: ComposedLM,
    scenes: Sequence[str],
    scene_slots: Mapping[str, list[str]],
    components: Mapping[str, Any],
) -> MethodState:
    return MethodState(
        name="Share_inspired_rank8",
        scene_slots={scene: list(scene_slots[scene]) for scene in scenes},
        group_slots={scene: list(scene_slots[scene]) for scene in scenes},
        scene_to_group={scene: scene for scene in scenes},
        deployment_bytes=int(components["shared_basis_bytes"]) + int(components["scene_coefficient_bytes"]),
        deployment_components={
            "shared_basis_bytes": int(components["shared_basis_bytes"]),
            "scene_coefficient_bytes": int(components["scene_coefficient_bytes"]),
        },
        metadata={"parameterization": "rank-8 shared basis + per-scene 8x8 coefficients", **dict(components)},
    )


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------
def attach_scene(features: Sequence[Mapping[str, Any]], scene: str) -> list[dict[str, Any]]:
    output = []
    for feature in features:
        row = dict(feature)
        row["scene_id"] = scene
        output.append(row)
    return output
