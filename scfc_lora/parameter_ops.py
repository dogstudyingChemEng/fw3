"""Small, deterministic LoRA parameter operations used by sharing baselines."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import torch


@dataclass
class LoRAComponent:
    layer: str
    a: torch.Tensor
    b: torch.Tensor
    scale: float

    @property
    def delta(self) -> torch.Tensor:
        return self.b.float() @ self.a.float() * self.scale


def load_lora_components(adapter_dir: str | Path) -> dict[str, LoRAComponent]:
    from safetensors.torch import load_file

    adapter_dir = Path(adapter_dir)
    state = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(config.get("lora_alpha", 16)) / float(config.get("r", 8))
    components: dict[str, LoRAComponent] = {}
    for key, value in state.items():
        if not key.endswith(".lora_A.weight"):
            continue
        prefix = key[: -len(".lora_A.weight")]
        b_key = prefix + ".lora_B.weight"
        if b_key not in state:
            raise ValueError(f"missing LoRA B matrix for {prefix}")
        components[prefix] = LoRAComponent(prefix, state[key].float(), state[b_key].float(), scale)
    if not components:
        raise ValueError(f"no LoRA matrices found in {adapter_dir}")
    return components


def merge_deltas(component_sets: Iterable[Mapping[str, LoRAComponent]], weights: Iterable[float] | None = None) -> dict[str, torch.Tensor]:
    sets = list(component_sets)
    if not sets:
        return {}
    weights = list(weights) if weights is not None else [1.0] * len(sets)
    if len(weights) != len(sets):
        raise ValueError("weights and component_sets length mismatch")
    layers = set().union(*(set(s) for s in sets))
    result: dict[str, torch.Tensor] = {}
    for layer in sorted(layers):
        result[layer] = sum((float(w) * s[layer].delta for w, s in zip(weights, sets) if layer in s), torch.zeros_like(next(s[layer].delta for s in sets if layer in s)))
    return result


def truncated_svd(matrix: torch.Tensor, rank: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u, s, vh = torch.linalg.svd(matrix.float(), full_matrices=False)
    rank = min(rank, int((s > 1e-8).sum().item()), s.numel())
    return u[:, :rank], s[:rank], vh[:rank, :]


def factorize_deltas(deltas: Mapping[str, torch.Tensor], rank: int = 8) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for layer, delta in deltas.items():
        u, s, vh = truncated_svd(delta, rank)
        factors[layer] = (u @ torch.diag(s), vh)
    return factors


def write_factorized_adapter(template_adapter: str | Path, output_dir: str | Path, deltas: Mapping[str, torch.Tensor], rank: int = 8) -> Path:
    """Write a PEFT-compatible rank-r adapter reconstructed from merged deltas."""
    from safetensors.torch import save_file

    template = Path(template_adapter)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((template / "adapter_config.json").read_text(encoding="utf-8"))
    config["r"] = rank
    config["lora_alpha"] = rank
    config["inference_mode"] = True
    (output / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    factors = factorize_deltas(deltas, rank)
    state: dict[str, torch.Tensor] = {}
    for layer, (b, a) in factors.items():
        state[layer + ".lora_A.weight"] = a.contiguous().half()
        state[layer + ".lora_B.weight"] = b.contiguous().half()
    save_file(state, str(output / "adapter_model.safetensors"))
    for name in ("README.md", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        source = template / name
        if source.exists():
            (output / name).write_bytes(source.read_bytes())
    return output


def adapter_bytes(adapter_dir: str | Path) -> int:
    return sum(p.stat().st_size for p in Path(adapter_dir).rglob("*") if p.is_file())
