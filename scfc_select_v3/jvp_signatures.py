"""Exact AD JVPs of frozen-base, per-module local attention responses.

For module m and calibration text x, this module computes
``d/dt Attention_m(h_x; W_m + t U)|t=0``. Incoming attention inputs are
captured from the common frozen base with every adapter gate disabled. The
response is the local attention output before its residual addition, as in
the historical response space; it is NOT an end-to-end logits Jacobian or a
whole-model cross-layer response.

The local attention functional runs in explicitly recorded float32 (default)
or float64 arithmetic, using mathematical SDPA rather than a fused kernel.
Its incoming inputs retain the values produced by the frozen base model.
This avoids defining a signature by quantized BF16 tangents. Derivatives are
automatic differentiation JVPs, never finite differences or perturbed outputs.
The existing 256 texts, four positions and sparse projection are unchanged;
the default signature has 65,536 coordinates.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import inspect
import importlib.metadata
import importlib.util
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from scfc_lora.function_signature import (
    CALIBRATION_PATH, SignatureConfig, calibration_positions, load_calibration,
    projection_entries, sparse_project,
)
from scfc_lora.lora_composition import ComposedLinear


def _digest_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def _tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(f"{value.dtype}:{tuple(value.shape)}:".encode())
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _layer_id(module_key: str) -> int:
    parts = module_key.split(".")
    for index, part in enumerate(parts[:-1]):
        if part == "layers":
            return int(parts[index + 1])
    raise ValueError(f"cannot parse attention layer from {module_key}")


def _tree_map(value: Any, transform) -> Any:
    if isinstance(value, torch.Tensor):
        return transform(value)
    if isinstance(value, tuple):
        return tuple(_tree_map(item, transform) for item in value)
    if isinstance(value, list):
        return [_tree_map(item, transform) for item in value]
    if isinstance(value, Mapping):
        return {key: _tree_map(item, transform) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"unsupported attention input {type(value).__name__}; cached key/value state is not allowed")


@dataclass
class AttentionContext:
    text_ids: tuple[int, ...]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


@contextmanager
def _math_attention():
    # Math SDPA supports higher order derivatives, unlike fused flash kernels.
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.MATH):
        yield


class JVPSignatureBank:
    """Drop-in signature API with a distinct, provenance-checked cache.

    ``calibration_limit`` is only for explicitly labeled validation runs. Its
    default is None (all 256 texts); limited runs have limit*output_dim entries
    and a different cache identity. The base model must remain frozen for the
    lifetime of this bank. Methods are serialized because hooks temporarily
    affect the shared model during common-input capture.
    """

    ALGORITHM = "local-attention-ad-jvp-v1"

    def __init__(self, composed: Any, cache_dir: str | Path, *,
                 config: SignatureConfig = SignatureConfig(),
                 calibration_path: str | Path = CALIBRATION_PATH, max_length: int = 512,
                 max_probe_bytes: int = 300_000_000, text_batch_size: int = 16,
                 direction_batch_size: int = 8, linearization_dtype: torch.dtype = torch.float32,
                 calibration_limit: int | None = None) -> None:
        if linearization_dtype not in (torch.float32, torch.float64):
            raise ValueError("strict local JVP linearization requires float32 or float64")
        if text_batch_size < 1 or direction_batch_size < 1 or max_probe_bytes < 1:
            raise ValueError("batch sizes and max_probe_bytes must be positive")
        if calibration_limit is not None and not 1 <= calibration_limit <= 256:
            raise ValueError("calibration_limit must be in [1,256]")
        self.composed = composed
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.max_probe_bytes = int(max_probe_bytes)
        self.text_batch_size = int(text_batch_size)
        self.direction_batch_size = int(direction_batch_size)
        self.linearization_dtype = linearization_dtype
        rows = load_calibration(calibration_path)
        rows = rows if calibration_limit is None else rows[:calibration_limit]
        self.texts = [str(row["text"]) for row in rows]
        self.token_ids: list[list[int]] = []
        self.positions: list[list[int]] = []
        tokenizer = composed.tokenizer
        for text in self.texts:
            ids = tokenizer(text, add_special_tokens=True)["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            ids = [int(item) for item in ids]
            if ids and ids[-1] == tokenizer.eos_token_id:
                ids = ids[:-1]
            if len(ids) > max_length:
                raise ValueError("calibration text exceeds max_length")
            self.token_ids.append(ids)
            self.positions.append(calibration_positions(len(ids), config))
        self.signature_dim = len(self.texts) * self.config.output_dim
        self._lock = threading.RLock()
        self._entries: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._contexts: dict[int, list[AttentionContext]] = {}
        self._attention_clones: dict[int, nn.Module] = {}
        self._base_versions = self._version_snapshot()
        self._metadata_identity = _digest_json(self._model_metadata())
        self._provenance = self._make_provenance(calibration_path, calibration_limit)
        self._identity = _digest_json(self._provenance)

    def provenance(self) -> dict[str, Any]:
        return copy.deepcopy(self._provenance)

    def _base_tensors(self):
        for name, tensor in self.composed.model.state_dict().items():
            if ".slots." not in f".{name}.":
                yield name, tensor

    def _version_snapshot(self) -> tuple[Any, ...]:
        return tuple((name, tensor.data_ptr(), tensor._version, str(tensor.dtype), tuple(tensor.shape))
                     for name, tensor in self._base_tensors())

    def _assert_frozen(self) -> None:
        if self._version_snapshot() != self._base_versions:
            raise RuntimeError("frozen base weights changed; create a new JVPSignatureBank and cache identity")
        if _digest_json(self._model_metadata()) != self._metadata_identity:
            raise RuntimeError("frozen model configuration or tokenizer special IDs changed; create a new JVPSignatureBank")
        if torch.is_inference_mode_enabled():
            raise RuntimeError("exact JVP requires autograd; use no_grad rather than inference_mode around this call")

    def _model_metadata(self) -> dict[str, Any]:
        def configuration(module):
            config = getattr(module, "config", None)
            return {"values": config.to_dict() if hasattr(config, "to_dict") else vars(config) if config is not None else None,
                    "attention_implementation": getattr(config, "_attn_implementation", None)}
        return {"model_config": configuration(self.composed.model),
                "attention_configs": [configuration(layer.self_attn) for layer in self.composed.model.model.layers],
                "tokenizer_special_ids": {name: getattr(self.composed.tokenizer, name, None)
                                           for name in ("pad_token_id", "eos_token_id", "bos_token_id")},
                "numeric_policy": {"float32_matmul_precision": torch.get_float32_matmul_precision(),
                                   "cuda_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                                   "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                                   "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                                   "allow_bf16_reduced_precision_reduction": getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", None)}}

    def _make_provenance(self, calibration_path: str | Path, calibration_limit: int | None) -> dict[str, Any]:
        base = hashlib.sha256()
        dtypes = set()
        for name, tensor in self._base_tensors():
            base.update(name.encode())
            base.update(_tensor_digest(tensor).encode())
            dtypes.add(str(tensor.dtype))
        attention_sources = {}
        attention_source_files = {}
        for layer in self.composed.model.model.layers:
            cls = type(layer.self_attn)
            name = f"{cls.__module__}.{cls.__qualname__}"
            if name not in attention_sources:
                try:
                    source = inspect.getsource(cls)
                except (OSError, TypeError):
                    raise ValueError(f"attention class {name} has no inspectable source for cache provenance") from None
                attention_sources[name] = hashlib.sha256(source.encode()).hexdigest()
                source_path = Path(inspect.getfile(cls))
                attention_source_files[name] = {"file": source_path.name, "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest()}
            backend = getattr(getattr(layer.self_attn, "config", None), "_attn_implementation", None)
            if backend not in (None, "sdpa", "eager"):
                raise ValueError(f"unsupported attention backend {backend}; use sdpa or eager for strict JVP")
        source_file = Path(__file__)
        support_sources = {}
        for name in ("transformers.integrations.sdpa_attention", "transformers.masking_utils",
                     "transformers.modeling_attn_mask_utils"):
            spec = importlib.util.find_spec(name)
            if spec is not None and spec.origin and Path(spec.origin).is_file():
                support_sources[name] = hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
        device = torch.device(self.composed.device)
        return {
            "backend": "jvp", "semantics": "strict_jvp", "algorithm": self.ALGORITHM,
            "response_scope": "per_module_local_attention_before_residual_with_frozen_base_inputs",
            "not_end_to_end_logits": True, "derivative_method": "torch.autograd.functional.jvp",
            "derivative_point": 0.0, "attention_kernel": "math_sdpa_or_eager",
            "local_linearization_dtype": str(self.linearization_dtype), "base_tensor_dtypes": sorted(dtypes),
            "base_state_sha256": base.hexdigest(), "attention_sources": attention_sources,
            "attention_source_files": attention_source_files, "model_metadata": self._model_metadata(),
            "attention_support_sources": support_sources,
            "source_file": source_file.name, "source_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest(),
            "projection_source_sha256": hashlib.sha256(Path(inspect.getfile(sparse_project)).read_bytes()).hexdigest(),
            "torch_version": str(torch.__version__),
            "device_type": device.type,
            "cuda_compute_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
            "transformers_version": importlib.metadata.version("transformers"),
            "calibration_sha256": hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest(),
            "calibration_limit": calibration_limit, "calibration_text_count": len(self.texts),
            "token_ids_sha256": _digest_json(self.token_ids), "positions_sha256": _digest_json(self.positions),
            "projection_config": asdict(self.config), "signature_dim": self.signature_dim,
            "text_batch_size": self.text_batch_size, "direction_batch_size": self.direction_batch_size,
            "max_probe_bytes": self.max_probe_bytes,
        }

    def _normalise(self, module_key: str, deltas: torch.Tensor) -> torch.Tensor:
        if module_key not in self.composed.modules:
            raise KeyError(module_key)
        if module_key.rsplit(".", 1)[-1] not in {"q_proj", "v_proj"}:
            raise ValueError("only the existing q_proj/v_proj response space is supported")
        deltas = deltas.detach().to(device="cpu", dtype=self.linearization_dtype).contiguous()
        if deltas.ndim == 2:
            deltas = deltas.unsqueeze(0)
        module = self.composed.modules[module_key]
        if deltas.ndim != 3 or tuple(deltas.shape[1:]) != (module.out_features, module.in_features):
            raise ValueError(f"deltas must be [k,{module.out_features},{module.in_features}]")
        if not torch.isfinite(deltas).all():
            raise ValueError("non-finite JVP direction")
        return deltas

    def _cache_path(self, module_key: str, deltas: torch.Tensor) -> Path:
        normalized = self._normalise(module_key, deltas)
        key = _digest_json({"bank": self._identity, "module": module_key, "directions": _tensor_digest(normalized)})
        return self.cache_dir / f"jvp_{key}.pt"

    def _capture_contexts(self) -> None:
        if self._contexts:
            return
        model = self.composed.model
        original_training = [(module, module.training) for module in model.modules()]
        original_gates = {key: dict(module.gates) for key, module in self.composed.modules.items()}
        captured: dict[int, list[AttentionContext]] = {index: [] for index in range(len(model.model.layers))}
        current_text_ids: tuple[int, ...] = ()
        handles = []

        def hook_for(layer_id: int):
            def capture(module, args, kwargs):
                for key in ("past_key_values", "past_key_value"):
                    if kwargs.get(key) is not None:
                        raise ValueError("JVP calibration cannot use mutable key/value caches")
                def detach(tensor):
                    return tensor.detach().cpu().clone()
                captured[layer_id].append(AttentionContext(current_text_ids, _tree_map(args, detach), _tree_map(kwargs, detach)))
            return capture

        try:
            model.eval()
            self.composed.clear_gates()
            for index, layer in enumerate(model.model.layers):
                handles.append(layer.self_attn.register_forward_pre_hook(hook_for(index), with_kwargs=True))
            for begin in range(0, len(self.token_ids), self.text_batch_size):
                current_text_ids = tuple(range(begin, min(begin + self.text_batch_size, len(self.token_ids))))
                width = max(len(self.token_ids[index]) for index in current_text_ids)
                pad = int(self.composed.tokenizer.pad_token_id)
                ids = [self.token_ids[index] + [pad] * (width - len(self.token_ids[index])) for index in current_text_ids]
                masks = [[1] * len(self.token_ids[index]) + [0] * (width - len(self.token_ids[index])) for index in current_text_ids]
                with torch.no_grad():
                    model.model(input_ids=torch.tensor(ids, device=self.composed.device),
                                attention_mask=torch.tensor(masks, device=self.composed.device), use_cache=False)
            if any(len(value) != (len(self.texts) + self.text_batch_size - 1) // self.text_batch_size for value in captured.values()):
                raise RuntimeError("not every calibration batch reached each attention layer")
            self._contexts = captured
        finally:
            for handle in handles:
                handle.remove()
            for key, gates in original_gates.items():
                self.composed.modules[key].gates = gates
            for module, training in original_training:
                module.training = training

    def _attention(self, layer_id: int) -> nn.Module:
        if layer_id not in self._attention_clones:
            original = self.composed.model.model.layers[layer_id].self_attn
            # Replace wrappers while deep-copying so live adapter slots are
            # neither copied nor evaluated in the common base functional.
            memo = {id(module): copy.deepcopy(module.base) for module in original.modules()
                    if isinstance(module, ComposedLinear)}
            local = copy.deepcopy(original, memo).to(device=self.composed.device, dtype=self.linearization_dtype).eval()
            for parameter in local.parameters():
                parameter.requires_grad_(False)
            self._attention_clones[layer_id] = local
        return self._attention_clones[layer_id]

    def _local_function(self, module_key: str, directions: torch.Tensor, context: AttentionContext):
        layer_id = _layer_id(module_key)
        attention = self._attention(layer_id)
        target = attention.get_submodule(module_key.split("self_attn.", 1)[-1])
        if not isinstance(target, nn.Linear):
            raise TypeError("strict JVP target must be a base nn.Linear after wrapper removal")
        n_directions = int(directions.shape[0])
        n_texts = len(context.text_ids)
        directions = directions.to(self.composed.device, dtype=self.linearization_dtype)

        def replicate(tensor: torch.Tensor) -> torch.Tensor:
            tensor = tensor.to(self.composed.device)
            if tensor.is_floating_point():
                tensor = tensor.to(self.linearization_dtype)
            if tensor.ndim >= 2 and tensor.shape[0] == n_texts:
                tensor = tensor.repeat((n_directions,) + (1,) * (tensor.ndim - 1))
            return tensor

        args = _tree_map(context.args, replicate)
        kwargs = _tree_map(context.kwargs, replicate)

        def function(epsilon: torch.Tensor) -> torch.Tensor:
            def inject(module, inputs, output):
                hidden = inputs[0]
                if hidden.ndim != 3 or hidden.shape[0] != n_directions * n_texts:
                    raise ValueError("attention projection input must be [directions*texts, tokens, hidden]")
                length = hidden.shape[1]
                tangent = torch.bmm(hidden.reshape(n_directions, n_texts * length, hidden.shape[-1]),
                                    directions.transpose(1, 2)).reshape(n_directions * n_texts, length, -1)
                return output + epsilon * tangent

            handle = target.register_forward_hook(inject)
            try:
                with _math_attention():
                    output = attention(*args, **kwargs)
                return output[0] if isinstance(output, tuple) else output
            finally:
                handle.remove()
        return function

    def _compute(self, module_key: str, deltas: torch.Tensor) -> torch.Tensor:
        output = torch.zeros(len(deltas), len(self.texts), self.config.output_dim, dtype=torch.float32)
        nonzero = [index for index in range(len(deltas)) if bool(torch.count_nonzero(deltas[index]))]
        if not nonzero:
            return output.reshape(len(deltas), self.signature_dim)
        self._capture_contexts()
        layer_id = _layer_id(module_key)
        bytes_per_direction = max(1, deltas[0].numel() * deltas.element_size())
        direction_batch = max(1, min(self.direction_batch_size, self.max_probe_bytes // bytes_per_direction))
        for begin in range(0, len(nonzero), direction_batch):
            indices = nonzero[begin : begin + direction_batch]
            for context in self._contexts[layer_id]:
                function = self._local_function(module_key, deltas[indices], context)
                zero = torch.zeros((), dtype=self.linearization_dtype, device=self.composed.device)
                with torch.enable_grad():
                    _, tangent = torch.autograd.functional.jvp(function, zero, torch.ones_like(zero), create_graph=False, strict=False)
                tangent = tangent.reshape(len(indices), len(context.text_ids), tangent.shape[1], tangent.shape[2])
                for row, text_id in enumerate(context.text_ids):
                    values = tangent[:, row, self.positions[text_id]].detach().float().cpu().numpy().reshape(len(indices), -1)
                    key = (layer_id, values.shape[1], text_id)
                    if key not in self._entries:
                        self._entries[key] = projection_entries(values.shape[1], layer_id, text_id, self.config)
                    columns, signs = self._entries[key]
                    projected = (values[:, columns] * signs.astype(np.float32)).sum(axis=2) * self.config.scale
                    output[indices, text_id] = torch.from_numpy(projected.astype(np.float32))
                del tangent
        return output.reshape(len(deltas), self.signature_dim).contiguous()

    def signatures_for_deltas(self, module_key: str, deltas: torch.Tensor, *, use_cache: bool = True) -> torch.Tensor:
        with self._lock:
            self._assert_frozen()
            deltas = self._normalise(module_key, deltas)
            path = self._cache_path(module_key, deltas)
            if not use_cache:
                return self._compute(module_key, deltas)
            with Path(str(path) + ".lock").open("a+") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                try:
                    if path.exists():
                        payload = torch.load(path, map_location="cpu", weights_only=True)
                        return self._read_payload(payload, module_key, deltas)
                    result = self._compute(module_key, deltas)
                    temporary = Path(str(path) + f".tmp.{os.getpid()}")
                    torch.save({"identity": self._identity, "provenance": self._provenance,
                                "module_key": module_key, "directions_sha256": _tensor_digest(deltas),
                                "signatures": result}, temporary)
                    os.replace(temporary, path)
                    return result
                finally:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _read_payload(self, payload: Any, module_key: str, deltas: torch.Tensor) -> torch.Tensor:
        if not isinstance(payload, dict) or payload.get("identity") != self._identity or _digest_json(payload.get("provenance")) != self._identity or payload.get("module_key") != module_key or payload.get("directions_sha256") != _tensor_digest(deltas):
            raise ValueError("JVP cache provenance mismatch; legacy response caches are not compatible")
        result = payload.get("signatures")
        if not isinstance(result, torch.Tensor) or result.shape != (len(deltas), self.signature_dim) or not torch.isfinite(result).all():
            raise ValueError("invalid cached JVP tensor")
        return result.float()

    def cached_signature_for_delta(self, module_key: str, delta: torch.Tensor) -> torch.Tensor | None:
        """Read and validate a single-direction cache without inference or writes."""
        with self._lock:
            self._assert_frozen()
            deltas = self._normalise(module_key, delta)
            if len(deltas) != 1:
                raise ValueError("cached_signature_for_delta expects one direction")
            path = self._cache_path(module_key, deltas)
            if not path.exists():
                return None
            return self._read_payload(torch.load(path, map_location="cpu", weights_only=True), module_key, deltas)[0]

    def signature_for_delta(self, module_key: str, delta: torch.Tensor) -> torch.Tensor:
        return self.signatures_for_deltas(module_key, delta)[0]

    def atom_signatures(self, module_key: str, u: torch.Tensor, vh: torch.Tensor) -> torch.Tensor:
        if u.ndim != 2 or vh.ndim != 2 or u.shape[1] != vh.shape[0]:
            raise ValueError("atoms must be U[out,k] and Vh[k,in]")
        directions = torch.einsum("ok,ki->koi", u.to(self.linearization_dtype), vh.to(self.linearization_dtype))
        return self.signatures_for_deltas(module_key, directions)

    def delta_signatures(self, deltas: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: self.signature_for_delta(key, value) for key, value in sorted(deltas.items())}

    def response_for_delta(self, module_key: str, delta: torch.Tensor, *, scale: float, text_id: int = 0) -> torch.Tensor:
        """Diagnostic nonlinear response for a finite-difference test oracle.

        This is deliberately separate from all signature APIs and never cached
        as a signature. It returns the four sampled attention-output positions.
        """
        with self._lock:
            self._assert_frozen()
            directions = self._normalise(module_key, delta)
            if len(directions) != 1 or not 0 <= text_id < len(self.texts):
                raise ValueError("diagnostic requires one direction and a valid text_id")
            self._capture_contexts()
            context = next(item for item in self._contexts[_layer_id(module_key)] if text_id in item.text_ids)
            function = self._local_function(module_key, directions, context)
            with torch.no_grad():
                response = function(torch.tensor(scale, device=self.composed.device, dtype=self.linearization_dtype))
            row = context.text_ids.index(text_id)
            return response[row, self.positions[text_id]].detach().cpu()
