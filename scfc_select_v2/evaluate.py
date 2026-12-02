"""Dev/test evaluation of v2 scene states through the frozen span pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from scfc_lora.evaluation_engine import evaluate_examples
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.schema import SchemaRegistry
from scfc_lora.span_data import SpanExample, load_span_examples

from .lora_io import adapter_deltas
from .paths import BASE_MODEL, SCENES, SCHEMA_PATH, write_json


class DenseDeltaSlot(nn.Module):
    """Exact dense per-module delta; avoids an SVD round-trip for evaluation."""

    def __init__(self, delta: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("delta", delta.float().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), self.delta).to(x.dtype)


def install_deltas(composed: ComposedLM, slot_name: str, deltas: Mapping[str, torch.Tensor]) -> None:
    for module_key, module in composed.modules.items():
        if module_key not in deltas:
            raise KeyError(f"missing delta for {module_key}")
        module.slots[slot_name] = DenseDeltaSlot(deltas[module_key]).to(composed.device)
    composed.clear_gates()
    composed.set_gate(slot_name, 1.0)


def install_adapter_exact(composed: ComposedLM, slot_name: str, adapter_dir: str | Path) -> None:
    """Install a saved PEFT adapter without rescaling alpha/r.

    The historical loader reconstructs alpha as scale*8, which is wrong for
    adapters written with alpha == r.  v2 deployment adapters use alpha == r.
    """
    import json
    from scfc_lora.lora_composition import LoRASlot

    adapter_dir = Path(adapter_dir)
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(config.get("r", 8))
    alpha = float(config.get("lora_alpha", r))
    tensors = ComposedLM.load_peft_tensors(adapter_dir)
    for module_key, module in composed.modules.items():
        if module_key not in tensors:
            raise KeyError(f"adapter does not contain {module_key}")
        a, b, _scale = tensors[module_key]
        module.slots[slot_name] = LoRASlot(
            module.in_features, module.out_features, r, alpha, 0.0,
            a=a, b=b, trainable=False,
        ).to(composed.device)
    composed.clear_gates()
    composed.set_gate(slot_name, 1.0)


def load_scene_examples(scene_id: str, split: str) -> list[SpanExample]:
    path = SCENES[scene_id][split]
    return load_span_examples(path, scene_id)


def scene_types(scene_id: str) -> list[str]:
    return SchemaRegistry.load(str(SCHEMA_PATH)).require(scene_id).entity_types


def dev_acceptance_subset(examples: Sequence[SpanExample], size: int = 2048) -> list[SpanExample]:
    """Deterministic evenly-spaced dev acceptance subset (frozen compute policy)."""
    return dev_screening_subset(examples, size)


def dev_screening_subset(examples: Sequence[SpanExample], size: int = 512) -> list[SpanExample]:
    """Deterministic evenly-spaced dev subset; includes all examples when small."""
    ordered = sorted(examples, key=lambda example: str(example.example_id))
    if len(ordered) <= size:
        return list(ordered)
    indices = [int(index * len(ordered) / size) for index in range(size)]
    indices = sorted(set(min(index, len(ordered) - 1) for index in indices))
    return [ordered[index] for index in indices]


class Evaluator:
    def __init__(
        self,
        output_root: Path,
        *,
        device: str = "cuda",
        dtype: str = "bfloat16",
        batch_size: int = 32,
        allow_test: bool = False,
    ) -> None:
        self.output_root = Path(output_root)
        self.composed = ComposedLM.from_pretrained(
            BASE_MODEL, device=device, torch_dtype=dtype, local_files_only=True
        )
        self.batch_size = int(batch_size)
        self.allow_test = bool(allow_test)
        self._cache: dict[str, dict[str, Any]] = {}

    # ----- caching ------------------------------------------------------
    def _cache_file(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode()).hexdigest()
        return self.output_root / "eval_cache" / f"{digest}.json"

    def _cached(self, key: str) -> dict[str, Any] | None:
        if key in self._cache:
            return self._cache[key]
        path = self._cache_file(key)
        if path.exists():
            metrics = json.loads(path.read_text(encoding="utf-8"))
            self._cache[key] = metrics
            return metrics
        return None

    def _store(self, key: str, metrics: dict[str, Any]) -> dict[str, Any]:
        self._cache[key] = metrics
        path = self._cache_file(key)
        write_json(path, metrics)
        return metrics

    # ----- evaluation ---------------------------------------------------
    def evaluate_adapter(
        self,
        scene_id: str,
        adapter_dir: str | Path,
        *,
        split: str = "dev",
        subset: bool = False,
        subset_size: int | None = None,
        cache_key: str | None = None,
        tag: str = "adapter",
    ) -> dict[str, Any]:
        key = cache_key or f"{scene_id}|{split}|{subset_size or ('subset' if subset else 'full')}|adapter|{adapter_dir}|{tag}"
        cached = self._cached(key)
        if cached is not None:
            return cached
        install_adapter_exact(self.composed, "__eval_seed__", adapter_dir)
        try:
            metrics = self._evaluate_slot(scene_id, "__eval_seed__", split=split, subset=subset, subset_size=subset_size, tag=tag)
        finally:
            self.composed.remove_slot("__eval_seed__")
        return self._store(key, metrics)

    def evaluate_deltas(
        self,
        scene_id: str,
        deltas: Mapping[str, torch.Tensor],
        *,
        split: str = "dev",
        subset: bool = False,
        subset_size: int | None = None,
        cache_key: str,
        tag: str = "candidate",
    ) -> dict[str, Any]:
        cached = self._cached(cache_key)
        if cached is not None:
            return cached
        slot = "__eval_delta__"
        install_deltas(self.composed, slot, deltas)
        try:
            metrics = self._evaluate_slot(scene_id, slot, split=split, subset=subset, subset_size=subset_size, tag=tag)
        finally:
            self.composed.remove_slot(slot)
        return self._store(cache_key, metrics)

    def _evaluate_slot(self, scene_id: str, slot: str, *, split: str, subset: bool,
                       subset_size: int | None = None, tag: str) -> dict[str, Any]:
        if split == "test" and not self.allow_test:
            raise RuntimeError("test evaluation is disabled until parameters are frozen")
        examples = load_scene_examples(scene_id, split)
        if subset_size is not None:
            examples = dev_screening_subset(examples, subset_size)
        elif subset:
            examples = dev_screening_subset(examples)
        types = scene_types(scene_id)
        subset_label = f"subset{subset_size}_" if subset_size is not None else ("subset_" if subset else "")
        output = self.output_root / "predictions" / f"{split}_{subset_label}{scene_id}_{tag}.jsonl"
        metrics = evaluate_examples(
            self.composed,
            examples,
            [slot],
            types,
            SCENES[scene_id]["max_new_tokens"],
            self.batch_size,
            output,
            split,
            group_id=scene_id,
            progress_every_batches=0,
        )
        metrics["subset"] = bool(subset or subset_size is not None)
        metrics["subset_size"] = subset_size
        metrics["scene_id"] = scene_id
        return metrics

    def close(self) -> None:
        try:
            self.composed.model.to("cpu")
        except Exception:
            pass
        del self.composed
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def router_bytes(prototypes: Mapping[str, torch.Tensor]) -> int:
    total = 0
    for value in prototypes.values():
        total += 2 * int(value.numel()) + 32
    return total + 64


def schema_bytes() -> int:
    return SCHEMA_PATH.stat().st_size
