"""Batched v3 extraction using the unchanged v2 prompt and scoring pipeline.

Only execution and provenance are changed here: larger batches, ordered OOM
retry, content-addressed caches, and actual evaluation of committed bindings.
"""
from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from scfc_lora.evaluation_engine import evaluate_examples
from scfc_select_v2.evaluate import (
    Evaluator,
    dev_screening_subset,
    install_adapter_exact,
    install_deltas,
    load_scene_examples,
    scene_types,
)
from scfc_select_v2.paths import BASE_MODEL, SCENES, SCHEMA_PATH


def content_digest(value: Any) -> str:
    """Hash tensor values and structure, independently of pickle storage IDs."""
    digest = hashlib.sha256()

    def add(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(f"tensor:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif is_dataclass(item) and not isinstance(item, type):
            add({field.name: getattr(item, field.name) for field in fields(item)})
        elif isinstance(item, Mapping):
            digest.update(b"mapping{")
            for key in sorted(item, key=str):
                add(str(key))
                add(item[key])
            digest.update(b"}")
        elif isinstance(item, (tuple, list)):
            digest.update(b"sequence[")
            for child in item:
                add(child)
            digest.update(b"]")
        else:
            digest.update(json.dumps(item, sort_keys=True, ensure_ascii=False, default=str).encode())
            digest.update(b"\0")

    add(value)
    return digest.hexdigest()


def recommended_batch_size(device: str | torch.device) -> int:
    """Use larger batches where available; OOM retry handles long sequences."""
    device = torch.device(device)
    if device.type != "cuda":
        return 32
    memory = torch.cuda.get_device_properties(device).total_memory
    return 256 if memory >= 70 * 1024**3 else 128


def _is_oom(error: RuntimeError) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or "cuda out of memory" in str(error).lower()


class AdaptiveComposed:
    """Delegate to ComposedLM, splitting only failed generation batches.

    The surrounding v2 evaluator writes a batch only after all its generations
    succeed. Retrying a chunk therefore cannot duplicate or drop output rows.
    """

    def __init__(self, composed: Any, batch_size: int, min_batch_size: int = 1) -> None:
        if batch_size < 1 or not 1 <= min_batch_size <= batch_size:
            raise ValueError("batch sizes must satisfy 1 <= min_batch_size <= batch_size")
        self.composed = composed
        self.effective_batch_size = int(batch_size)
        self.min_batch_size = int(min_batch_size)
        self.oom_retries: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.composed, name)

    def generate_batch(self, prompts: Sequence[str], *, batch_size: int = 32, **kwargs: Any) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        begin = 0
        while begin < len(prompts):
            count = min(int(batch_size), self.effective_batch_size, len(prompts) - begin)
            chunk = list(prompts[begin : begin + count])
            oom = None
            try:
                self.composed.model.eval()
                generated = self.composed.generate_batch(chunk, batch_size=count, **kwargs)
                if len(generated) != count:
                    raise RuntimeError("generation did not return one result per example")
            except RuntimeError as error:
                if not _is_oom(error) or count <= self.min_batch_size:
                    raise
                # Leave the exception scope before collecting, so traceback
                # references to failed CUDA tensors have been released.
                oom = str(error)
            if oom is not None:
                reduced = max(self.min_batch_size, count // 2)
                self.effective_batch_size = reduced
                self.oom_retries.append({"from_batch_size": count, "to_batch_size": reduced})
                gc.collect()
                if torch.device(self.composed.device).type == "cuda":
                    torch.cuda.empty_cache()
                continue
            output.extend(generated)
            begin += count
        return output


class GPUEvaluator(Evaluator):
    """V2-compatible evaluator with explicit GPU batch and binding policies."""

    CACHE_VERSION = "v3-content-batched-1"

    def __init__(
        self, output_root: str | Path, *, device: str = "cuda", dtype: str = "bfloat16",
        batch_size: int | None = None, min_batch_size: int = 1, allow_test: bool = False,
        composed: Any | None = None, progress_every_batches: int = 10,
    ) -> None:
        resolved_batch = recommended_batch_size(device) if batch_size is None else int(batch_size)
        if not 1 <= min_batch_size <= resolved_batch:
            raise ValueError("batch sizes must satisfy 1 <= min_batch_size <= batch_size")
        if composed is None:
            super().__init__(Path(output_root), device=device, dtype=dtype,
                             batch_size=resolved_batch, allow_test=allow_test)
        else:
            self.output_root = Path(output_root)
            self.composed = composed
            self.batch_size = resolved_batch
            self.allow_test = bool(allow_test)
            self._cache: dict[str, dict[str, Any]] = {}
        self.composed.model.eval()
        self.min_batch_size = int(min_batch_size)
        self.progress_every_batches = int(progress_every_batches)
        self.dtype = dtype
        self.binding_resolver: Callable[[str], Any] | None = None
        self.binding_materializer: Callable[[str, Any], Mapping[str, torch.Tensor]] | None = None
        self._file_hashes: dict[tuple[str, int, int], str] = {}
        self._source_identity = self._implementation_digest()
        self._active_identity: dict[str, Any] | None = None

    @staticmethod
    def _implementation_digest() -> str:
        root = Path(__file__).resolve().parents[1]
        files = [Path(__file__), root / "scfc_select_v2/evaluate.py",
                 root / "scfc_lora/evaluation_engine.py", root / "scfc_lora/lora_composition.py",
                 root / "scfc_lora/span_prompt.py", root / "scfc_lora/span_metrics.py"]
        return content_digest({str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files})

    def _file_digest(self, path: str | Path) -> str:
        path = Path(path).resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._file_hashes:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            self._file_hashes[key] = digest.hexdigest()
        return self._file_hashes[key]

    def _identity(self, scene_id: str, payload_digest: str, *, split: str, subset: bool,
                  subset_size: int | None, representation: str) -> dict[str, Any]:
        if split == "test" and not self.allow_test:
            raise RuntimeError("test evaluation is disabled until parameters are frozen")
        return {
            "version": self.CACHE_VERSION, "implementation": self._source_identity,
            "base_model": BASE_MODEL, "dtype": self.dtype,
            "scene_id": scene_id, "split": split, "subset": bool(subset or subset_size is not None),
            "subset_size": (subset_size if subset_size is not None else 512) if subset or subset_size is not None else None,
            "payload_sha256": payload_digest, "representation": representation,
            "data_sha256": self._file_digest(SCENES[scene_id][split]),
            "schema_sha256": self._file_digest(SCHEMA_PATH),
            "max_new_tokens": SCENES[scene_id]["max_new_tokens"],
            "requested_batch_size": self.batch_size, "min_batch_size": self.min_batch_size,
            "generation": {"do_sample": False, "num_beams": 1},
        }

    def _evaluate_payload(self, scene_id: str, payload: Any, *, representation: str, payload_digest: str,
                          split: str, subset: bool, subset_size: int | None,
                          cache_key: str | None, tag: str) -> dict[str, Any]:
        identity = self._identity(scene_id, payload_digest, split=split, subset=subset,
                                  subset_size=subset_size, representation=representation)
        canonical_key = content_digest(identity)
        cached = self._cached(canonical_key)
        if cached is not None:
            return {**cached, "cache_hit": True, "requested_cache_key": cache_key, "requested_tag": tag}
        slot = "__eval_seed__" if representation == "adapter" else "__eval_delta__"
        self._active_identity = identity
        try:
            if representation == "adapter":
                install_adapter_exact(self.composed, slot, payload)
            else:
                install_deltas(self.composed, slot, payload)
            self.composed.model.eval()
            metrics = self._evaluate_slot(scene_id, slot, split=split, subset=subset,
                                          subset_size=subset_size, tag=canonical_key)
        finally:
            self.composed.remove_slot(slot)
            self._active_identity = None
        metrics["cache_identity"] = identity
        metrics["canonical_cache_key"] = canonical_key
        self._store(canonical_key, metrics)
        return {**metrics, "cache_hit": False, "requested_cache_key": cache_key, "requested_tag": tag}

    def evaluate_adapter(self, scene_id: str, adapter_dir: str | Path, *, split: str = "dev",
                         subset: bool = False, subset_size: int | None = None,
                         cache_key: str | None = None, tag: str = "adapter") -> dict[str, Any]:
        path = Path(adapter_dir)
        payload_digest = content_digest({name: self._file_digest(path / name) for name in
                                         ("adapter_model.safetensors", "adapter_config.json")})
        return self._evaluate_payload(scene_id, adapter_dir, representation="adapter", payload_digest=payload_digest,
                                      split=split, subset=subset, subset_size=subset_size, cache_key=cache_key, tag=tag)

    def evaluate_deltas(self, scene_id: str, deltas: Mapping[str, torch.Tensor], *, split: str = "dev",
                        subset: bool = False, subset_size: int | None = None,
                        cache_key: str | None = None, tag: str = "candidate") -> dict[str, Any]:
        return self._evaluate_payload(scene_id, deltas, representation="dense_delta", payload_digest=content_digest(deltas),
                                      split=split, subset=subset, subset_size=subset_size, cache_key=cache_key, tag=tag)

    def _evaluate_slot(self, scene_id: str, slot: str, *, split: str, subset: bool,
                       subset_size: int | None = None, tag: str) -> dict[str, Any]:
        if split == "test" and not self.allow_test:
            raise RuntimeError("test evaluation is disabled until parameters are frozen")
        examples = load_scene_examples(scene_id, split)
        effective_subset = subset_size if subset_size is not None else (512 if subset else None)
        if effective_subset is not None:
            examples = dev_screening_subset(examples, effective_subset)
        types = scene_types(scene_id)
        output = self.output_root / "predictions" / f"{split}_{scene_id}_{tag}.jsonl"
        partial = output.with_suffix(".partial.jsonl")
        adaptive = AdaptiveComposed(self.composed, self.batch_size, self.min_batch_size)
        device = torch.device(self.composed.device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        metrics = evaluate_examples(
            adaptive, examples, [slot], types, SCENES[scene_id]["max_new_tokens"],
            self.batch_size, partial, split, group_id=scene_id,
            progress_every_batches=self.progress_every_batches,
        )
        partial.replace(output)
        metrics.update({
            "prediction_path": str(output), "prediction_sha256": self._file_digest(output),
            "subset": effective_subset is not None, "subset_size": effective_subset, "scene_id": scene_id,
            "requested_batch_size": self.batch_size, "effective_batch_size": adaptive.effective_batch_size,
            "oom_retries": adaptive.oom_retries,
            "batch_numerics_note": "Greedy BF16 inference can differ near argmax ties when batch shape changes; batch policy is part of cache identity.",
        })
        if device.type == "cuda":
            metrics["gpu_memory"] = {
                "device": str(device), "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            }
        return metrics

    def bind_state(self, state: Any) -> None:
        """Resolve old scenes from their actual committed v3 bindings."""
        self.binding_resolver = state.binding_for

        def materialize(scene_id: str, binding: Any) -> dict[str, torch.Tensor]:
            group = state.groups[binding.group_id]
            result = {}
            for key, module in sorted(group.modules.items()):
                result[key] = module.delta(binding.coefficients[key])
                if binding.residual is not None:
                    result[key] = result[key] + binding.residual.delta(key)
            return result

        self.binding_materializer = materialize

    def set_binding_resolver(self, resolve: Callable[[str], Any],
                             materialize: Callable[[str, Any], Mapping[str, torch.Tensor]]) -> None:
        self.binding_resolver = resolve
        self.binding_materializer = materialize

    def evaluate_old(self, scene_id: str, *, candidate: Any = None, split: str = "dev",
                     subset: bool = True, subset_size: int | None = 2048,
                     cache_key: str | None = None, tag: str = "old") -> dict[str, Any]:
        """Evaluate old parameters under the requested screen/full policy.

        A supplied candidate-specific materialization takes precedence. Otherwise
        admission leaves the committed old binding unchanged, and matching
        content-addressed cached extraction is safe to reuse.
        """
        scene_materialized = getattr(candidate, "scene_materialized", None) or {}
        if scene_id in scene_materialized:
            return self.evaluate_deltas(scene_id, scene_materialized[scene_id], split=split,
                                        subset=subset, subset_size=subset_size, cache_key=cache_key, tag=tag)
        if self.binding_resolver is None:
            raise ValueError("bind_state or set_binding_resolver is required for old-scene evaluation")
        binding = self.binding_resolver(scene_id)
        get = binding.get if isinstance(binding, Mapping) else lambda key, default=None: getattr(binding, key, default)
        if get("family") == "D":
            if not get("full_adapter"):
                raise ValueError(f"isolated scene {scene_id} has no adapter")
            return self.evaluate_adapter(scene_id, get("full_adapter"), split=split, subset=subset,
                                         subset_size=subset_size, cache_key=cache_key, tag=tag)
        if self.binding_materializer is None:
            raise ValueError("shared old-scene evaluation requires a materializer")
        return self.evaluate_deltas(scene_id, self.binding_materializer(scene_id, binding), split=split,
                                    subset=subset, subset_size=subset_size, cache_key=cache_key, tag=tag)
