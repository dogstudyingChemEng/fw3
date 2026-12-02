"""Versioned multi-group state and frozen deployment-byte accounting."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from .lora_io import adapter_deltas, adapter_weight_bytes

BF16_BYTES = 2


def _bf16(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().float().to(torch.bfloat16).contiguous()


@dataclass
class AtomDictionary:
    """Fixed per-module atoms ``u_j v_j^T`` plus their update-time signatures."""

    module_key: str
    u: torch.Tensor  # [out, k] bf16
    vh: torch.Tensor  # [k, in] bf16
    signatures: torch.Tensor | None = None  # [k, 65536] float32, update-time only

    @property
    def k(self) -> int:
        return int(self.u.shape[1])

    def delta(self, coefficients: torch.Tensor) -> torch.Tensor:
        c = coefficients.float()
        return (self.u.float() * c.unsqueeze(0)) @ self.vh.float()

    def deployment_bytes(self) -> int:
        return BF16_BYTES * (self.u.numel() + self.vh.numel()) + 4

    def signature_matrix(self) -> torch.Tensor:
        if self.signatures is None:
            raise ValueError(f"missing signatures for {self.module_key}")
        return self.signatures


@dataclass
class GroupState:
    group_id: str
    seed_scene: str
    seed_adapter: str
    modules: dict[str, AtomDictionary]
    seed_adapter_bytes: int
    merged_atom_bytes: int = 0
    version: int = 1

    def dictionary_bytes(self) -> int:
        # The seed full adapter is the dictionary; merged atoms are extra.
        return int(self.seed_adapter_bytes) + int(self.merged_atom_bytes)

    def add_merged_atoms(self, atoms: Sequence[tuple[str, torch.Tensor, torch.Tensor]]) -> None:
        for module_key, u, v in atoms:
            module = self.modules[module_key]
            module.u = torch.cat([module.u, _bf16(u).reshape(-1, 1)], dim=1)
            module.vh = torch.cat([module.vh, _bf16(v).reshape(1, -1)], dim=0)
            module.signatures = None
            self.merged_atom_bytes += BF16_BYTES * (u.numel() + v.numel()) + 4

    def signatures_available(self) -> bool:
        return all(module.signatures is not None for module in self.modules.values())


@dataclass
class LowRankResidual:
    modules: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]  # U,S,Vh bf16

    def delta(self, module_key: str) -> torch.Tensor:
        u, s, vh = self.modules[module_key]
        return (u.float() * s.float().unsqueeze(0)) @ vh.float()

    def deployment_bytes(self) -> int:
        total = 0
        for u, s, vh in self.modules.values():
            total += BF16_BYTES * (u.numel() + s.numel() + vh.numel()) + 4
        return total

    def ranks(self) -> dict[str, int]:
        return {key: int(value[1].numel()) for key, value in self.modules.items()}


@dataclass
class BlockSparseResidual:
    # module -> {"shape": (out,in), "indices": LongTensor[n], "values": bf16[n,16,16]}
    modules: dict[str, dict[str, Any]]
    block_size: int = 16

    def delta(self, module_key: str) -> torch.Tensor:
        entry = self.modules[module_key]
        out_features, in_features = entry["shape"]
        matrix = torch.zeros(out_features, in_features, dtype=torch.float32)
        n_cols = in_features // self.block_size
        values = entry["values"].float()
        for position, flat_index in enumerate(entry["indices"].tolist()):
            row = (flat_index // n_cols) * self.block_size
            col = (flat_index % n_cols) * self.block_size
            matrix[row : row + self.block_size, col : col + self.block_size] = values[position]
        return matrix

    def deployment_bytes(self) -> int:
        total = 0
        for entry in self.modules.values():
            n = int(entry["indices"].numel())
            total += 4 * n + BF16_BYTES * n * self.block_size * self.block_size + 4
        return total

    def block_counts(self) -> dict[str, int]:
        return {key: int(entry["indices"].numel()) for key, entry in self.modules.items()}


@dataclass
class SceneState:
    scene_id: str
    group_id: str
    kind: str  # "shared" | "seed" | "isolated"
    dev_f1: float
    added_bytes: int = 0
    coefficients: dict[str, torch.Tensor] | None = None
    residual: LowRankResidual | BlockSparseResidual | None = None
    full_adapter: str | None = None
    eta: float | None = None
    residual_meta: dict[str, Any] = field(default_factory=dict)

    def coefficient_bytes(self) -> int:
        if not self.coefficients:
            return 0
        total = 0
        for value in self.coefficients.values():
            nnz = int((value.abs() > 0).sum().item())
            total += 4 * nnz + 4
        return total

    def residual_bytes(self) -> int:
        return 0 if self.residual is None else int(self.residual.deployment_bytes())


def coefficient_deployment_bytes(coefficients: Mapping[str, torch.Tensor]) -> int:
    total = 0
    for value in coefficients.values():
        nnz = int((value.abs() > 0).sum().item())
        total += 4 * nnz + 4
    return total


@dataclass
class SystemState:
    method: str
    order: str
    seed: int
    version: int = 0
    history_mode: str = "full"
    groups: dict[str, GroupState] = field(default_factory=dict)
    scenes: dict[str, SceneState] = field(default_factory=dict)
    rollback_bytes: int = 0
    commits: list[dict[str, Any]] = field(default_factory=list)

    def method_bytes(self) -> int:
        return sum(group.dictionary_bytes() for group in self.groups.values()) + sum(
            scene.added_bytes for scene in self.scenes.values()
        )

    def total_bytes(self, *, router_bytes: int = 0, schema_bytes: int = 0) -> int:
        return self.method_bytes() + int(router_bytes) + int(schema_bytes) + int(self.rollback_bytes)

    def clone(self) -> "SystemState":
        return copy.deepcopy(self)

    def materialize_scene(self, scene_id: str) -> dict[str, torch.Tensor]:
        scene = self.scenes[scene_id]
        if scene.kind in {"seed", "isolated"}:
            if not scene.full_adapter:
                raise ValueError(f"seed/isolated scene {scene_id} has no full adapter")
            return adapter_deltas(scene.full_adapter)
        if scene.kind != "shared":
            raise ValueError(f"unknown scene kind {scene.kind}")
        if scene.coefficients is None:
            raise ValueError(f"shared scene {scene_id} has no coefficients")
        group = self.groups[scene.group_id]
        deltas: dict[str, torch.Tensor] = {}
        for module_key, dictionary in group.modules.items():
            deltas[module_key] = dictionary.delta(scene.coefficients[module_key])
            if scene.residual is not None:
                deltas[module_key] = deltas[module_key] + scene.residual.delta(module_key)
        return deltas

    def materialize_shared(
        self,
        group_id: str,
        coefficients: Mapping[str, torch.Tensor],
        residual: LowRankResidual | BlockSparseResidual | None,
    ) -> dict[str, torch.Tensor]:
        group = self.groups[group_id]
        deltas: dict[str, torch.Tensor] = {}
        for module_key, dictionary in group.modules.items():
            deltas[module_key] = dictionary.delta(coefficients[module_key])
            if residual is not None:
                deltas[module_key] = deltas[module_key] + residual.delta(module_key)
        return deltas

    def commit(self, record: dict[str, Any], *, parent_bytes: int | None = None) -> None:
        parent_bytes = self.method_bytes() if parent_bytes is None else int(parent_bytes)
        self.rollback_bytes = parent_bytes
        self.version += 1
        self.commits.append({**record, "version": self.version, "rollback_bytes": self.rollback_bytes,
                             "method_bytes": self.method_bytes()})

    def save(self, output_dir: str | Path) -> None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        metadata = {
            "method": self.method,
            "order": self.order,
            "seed": self.seed,
            "version": self.version,
            "history_mode": self.history_mode,
            "rollback_bytes": self.rollback_bytes,
            "method_bytes": self.method_bytes(),
            "groups": {},
            "scenes": {},
            "commits": self.commits,
        }
        for group_id, group in self.groups.items():
            metadata["groups"][group_id] = {
                "seed_scene": group.seed_scene,
                "seed_adapter": group.seed_adapter,
                "seed_adapter_bytes": group.seed_adapter_bytes,
                "merged_atom_bytes": group.merged_atom_bytes,
                "version": group.version,
                "modules": {key: {"k": module.k, "bytes": module.deployment_bytes()} for key, module in group.modules.items()},
            }
            for key, module in group.modules.items():
                tensors[f"group|{group_id}|{key}|u"] = module.u
                tensors[f"group|{group_id}|{key}|vh"] = module.vh
        for scene_id, scene in self.scenes.items():
            residual_type = None
            residual_modules: dict[str, Any] = {}
            if isinstance(scene.residual, LowRankResidual):
                residual_type = "low_rank"
                residual_modules = {
                    key: {"u": list(value[0].shape), "s": list(value[1].shape), "vh": list(value[2].shape)}
                    for key, value in scene.residual.modules.items()
                }
            elif isinstance(scene.residual, BlockSparseResidual):
                residual_type = "block_sparse"
                residual_modules = {
                    key: {"shape": list(entry["shape"]), "n_blocks": int(entry["indices"].numel()),
                          "block_size": int(scene.residual.block_size)}
                    for key, entry in scene.residual.modules.items()
                }
            metadata["scenes"][scene_id] = {
                "group_id": scene.group_id,
                "kind": scene.kind,
                "dev_f1": scene.dev_f1,
                "added_bytes": scene.added_bytes,
                "full_adapter": scene.full_adapter,
                "eta": scene.eta,
                "residual_meta": scene.residual_meta,
                "residual_type": residual_type,
                "residual_modules": residual_modules,
                "residual_bytes": scene.residual_bytes(),
                "coefficient_bytes": scene.coefficient_bytes(),
            }
            if scene.coefficients:
                for key, value in scene.coefficients.items():
                    tensors[f"scene|{scene_id}|{key}|c"] = value
            if isinstance(scene.residual, LowRankResidual):
                for key, (u, s, vh) in scene.residual.modules.items():
                    tensors[f"scene|{scene_id}|{key}|ru"] = u
                    tensors[f"scene|{scene_id}|{key}|rs"] = s
                    tensors[f"scene|{scene_id}|{key}|rvh"] = vh
            elif isinstance(scene.residual, BlockSparseResidual):
                for key, entry in scene.residual.modules.items():
                    tensors[f"scene|{scene_id}|{key}|bidx"] = entry["indices"]
                    tensors[f"scene|{scene_id}|{key}|bval"] = entry["values"]
        torch.save(tensors, output / "state_tensors.pt")
        (output / "state.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_system_state(state_dir: str | Path) -> SystemState:
    """Reconstruct a saved SystemState for post-freeze routing/audit."""
    state_dir = Path(state_dir)
    metadata = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    tensors = torch.load(state_dir / "state_tensors.pt", map_location="cpu", weights_only=True)
    groups: dict[str, GroupState] = {}
    for group_id, group_meta in metadata["groups"].items():
        modules = {}
        for module_key, module_meta in group_meta["modules"].items():
            modules[module_key] = AtomDictionary(
                module_key=module_key,
                u=tensors[f"group|{group_id}|{module_key}|u"],
                vh=tensors[f"group|{group_id}|{module_key}|vh"],
                signatures=None,
            )
        groups[group_id] = GroupState(
            group_id=group_id,
            seed_scene=group_meta["seed_scene"],
            seed_adapter=group_meta["seed_adapter"],
            modules=modules,
            seed_adapter_bytes=int(group_meta["seed_adapter_bytes"]),
            merged_atom_bytes=int(group_meta.get("merged_atom_bytes", 0)),
            version=int(group_meta.get("version", 1)),
        )
    scenes: dict[str, SceneState] = {}
    for scene_id, scene_meta in metadata["scenes"].items():
        coefficients = {
            key.split("|")[2]: value
            for key, value in tensors.items()
            if key.startswith(f"scene|{scene_id}|") and key.endswith("|c")
        }
        residual = None
        if scene_meta.get("residual_type") == "low_rank":
            modules = {}
            for module_key in scene_meta["residual_modules"]:
                modules[module_key] = (
                    tensors[f"scene|{scene_id}|{module_key}|ru"],
                    tensors[f"scene|{scene_id}|{module_key}|rs"],
                    tensors[f"scene|{scene_id}|{module_key}|rvh"],
                )
            residual = LowRankResidual(modules)
        elif scene_meta.get("residual_type") == "block_sparse":
            modules = {}
            for module_key, info in scene_meta["residual_modules"].items():
                modules[module_key] = {
                    "shape": tuple(info["shape"]),
                    "indices": tensors[f"scene|{scene_id}|{module_key}|bidx"],
                    "values": tensors[f"scene|{scene_id}|{module_key}|bval"],
                }
            residual = BlockSparseResidual(modules, block_size=int(scene_meta["residual_modules"][next(iter(scene_meta["residual_modules"]))]["block_size"]))
        scenes[scene_id] = SceneState(
            scene_id=scene_id,
            group_id=scene_meta["group_id"],
            kind=scene_meta["kind"],
            dev_f1=float(scene_meta["dev_f1"]),
            added_bytes=int(scene_meta["added_bytes"]),
            coefficients=coefficients or None,
            residual=residual,
            full_adapter=scene_meta.get("full_adapter"),
            eta=scene_meta.get("eta"),
            residual_meta=scene_meta.get("residual_meta", {}),
        )
    return SystemState(
        method=metadata["method"],
        order=metadata["order"],
        seed=int(metadata["seed"]),
        version=int(metadata["version"]),
        history_mode=metadata.get("history_mode", "full"),
        groups=groups,
        scenes=scenes,
        rollback_bytes=int(metadata.get("rollback_bytes", 0)),
        commits=metadata.get("commits", []),
    )


def build_group_from_seed(
    group_id: str,
    seed_scene: str,
    seed_adapter: str | Path,
    *,
    max_rank: int = 8,
    singular_threshold: float = 1e-8,
) -> GroupState:
    deltas = adapter_deltas(seed_adapter)
    modules: dict[str, AtomDictionary] = {}
    for module_key, delta in sorted(deltas.items()):
        u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
        keep = min(max_rank, int((s > singular_threshold).sum().item()))
        if keep <= 0:
            keep = 1
            u = torch.zeros(delta.shape[0], 1)
            vh = torch.zeros(1, delta.shape[1])
            s = torch.zeros(1)
        modules[module_key] = AtomDictionary(
            module_key=module_key,
            u=_bf16(u[:, :keep]),
            vh=_bf16(vh[:keep, :]),
        )
    return GroupState(
        group_id=group_id,
        seed_scene=seed_scene,
        seed_adapter=str(seed_adapter),
        modules=modules,
        seed_adapter_bytes=adapter_weight_bytes(seed_adapter),
    )


def seed_coefficients(group: GroupState) -> dict[str, torch.Tensor]:
    """Singular values of the seed adapter expressed against its unit atoms."""
    deltas = adapter_deltas(group.seed_adapter)
    output: dict[str, torch.Tensor] = {}
    for module_key, dictionary in group.modules.items():
        delta = deltas[module_key].float()
        # Projection onto the stored (BF16) atoms; the seed reconstruction is exact
        # up to BF16 quantization of the dictionary.
        coefficients = torch.empty(dictionary.k, dtype=torch.bfloat16)
        for index in range(dictionary.k):
            atom = torch.outer(dictionary.u[:, index].float(), dictionary.vh[index].float())
            coefficients[index] = torch.sum(delta * atom).to(torch.bfloat16)
        output[module_key] = coefficients
    return output
