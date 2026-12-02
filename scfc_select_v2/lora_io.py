"""LoRA delta I/O, exact PEFT adapter writing, and byte accounting helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import torch

from scfc_lora.shared_baseline import adapter_deltas as _adapter_deltas


def adapter_deltas(adapter_dir: str | Path) -> dict[str, torch.Tensor]:
    return {key: value.float().cpu().contiguous() for key, value in _adapter_deltas(adapter_dir).items()}


def adapter_weight_bytes(adapter_dir: str | Path) -> int:
    """Deployment bytes of one PEFT adapter: weights + config, excluding README."""
    adapter_dir = Path(adapter_dir)
    total = 0
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        candidate = adapter_dir / name
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        total += candidate.stat().st_size
    return total


def full_temporary_lora_bytes(adapter_dir: str | Path, rank: int = 8) -> int:
    """Frozen full-T byte definition: actual saved PEFT weights + adapter config.

    PEFT stores the LoRA tensors in their parameter dtype (float32 in this
    codebase), so the actual file size is used instead of a BF16 formula.  This
    keeps the 1% saving rule conservative.
    """
    return adapter_weight_bytes(adapter_dir)


def copy_adapter(source: str | Path, destination: str | Path) -> Path:
    """Copy a PEFT adapter without touching the source; metadata is left alone."""
    import shutil

    source = Path(source)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_model.safetensors", "adapter_config.json", "README.md", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json"):
        item = source / name
        if item.exists():
            shutil.copyfile(item, destination / name)
    return destination


def write_delta_adapter(
    deltas: Mapping[str, torch.Tensor],
    template_adapter: str | Path,
    output_dir: str | Path,
    *,
    max_rank: int = 64,
) -> Path:
    """Write an exact BF16 PEFT adapter for arbitrary per-module deltas.

    All modules share a padded rank so the adapter is valid PEFT.  The stored
    rank is the actual maximum retained rank.
    """
    from safetensors.torch import save_file

    template = json.loads((Path(template_adapter) / "adapter_config.json").read_text(encoding="utf-8"))
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    observed_rank = 1
    for module_key, delta in sorted(deltas.items()):
        u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
        keep = int((s > 1e-8).sum().item())
        keep = max(1, min(keep, max_rank))
        factors[module_key] = ((u[:, :keep] * s[:keep].unsqueeze(0)), vh[:keep, :])
        observed_rank = max(observed_rank, keep)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    state: dict[str, torch.Tensor] = {}
    for module_key, (b, a) in factors.items():
        pad_a = torch.zeros(observed_rank, a.shape[1], dtype=torch.bfloat16)
        pad_b = torch.zeros(b.shape[0], observed_rank, dtype=torch.bfloat16)
        pad_a[: a.shape[0]] = a.to(torch.bfloat16)
        pad_b[:, : b.shape[1]] = b.to(torch.bfloat16)
        prefix = module_key if module_key.startswith("base_model.model.") else f"base_model.model.{module_key}"
        state[f"{prefix}.lora_A.weight"] = pad_a.contiguous()
        state[f"{prefix}.lora_B.weight"] = pad_b.contiguous()
    save_file(state, str(output / "adapter_model.safetensors"))
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": int(observed_rank),
        "lora_alpha": int(observed_rank),
        "lora_dropout": 0.0,
        "target_modules": ["q_proj", "v_proj"],
        "bias": "none",
        "inference_mode": True,
        "base_model_name_or_path": template.get("base_model_name_or_path", "/home/kanghouyu/models/Llama-3.2-1B"),
    }
    (output / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return output


def tensor_set_hash(deltas: Mapping[str, torch.Tensor]) -> str:
    import hashlib

    digest = hashlib.sha256()
    for key in sorted(deltas):
        digest.update(key.encode())
        digest.update(deltas[key].detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
