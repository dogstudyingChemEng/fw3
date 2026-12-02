"""Function signatures for v2, with batched per-sample probes.

The frozen signature definition is the v1 one (``scfc_lora.function_signature``):
256 calibration texts, 4 positions per text, 256-dim structured-sparse projection
per position, 65,536-dim signature per module.  v2 computes the same linear
functional, but evaluates several atoms/texts per forward by applying a different
probe delta to each batch row.  A dedicated equivalence test compares it with the
v1 single-probe engine on a small subset.
"""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from scfc_lora.function_signature import (
    CALIBRATION_PATH,
    SignatureConfig,
    calibration_positions,
    load_calibration,
    projection_entries,
    sparse_project,
)
from scfc_lora.lora_composition import ComposedLM

SIGNATURE_DIM = 65536


class PerSampleDeltaSlot(nn.Module):
    """Adds ``delta_i @ x_i`` for each batch row i."""

    def __init__(self, deltas: torch.Tensor) -> None:
        super().__init__()
        # [B, out, in], float32 for signature precision
        self.register_buffer("deltas", deltas.float().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        out = torch.bmm(x.float(), self.deltas.transpose(1, 2))
        return out.to(dtype)


def _module_layer(module_key: str) -> int:
    parts = module_key.split(".")
    for index, part in enumerate(parts):
        if part == "layers" and index + 1 < len(parts):
            return int(parts[index + 1])
    raise ValueError(f"cannot parse layer index from {module_key}")


def _attention_outputs_batch(
    composed: ComposedLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    layers = composed.model.model.layers
    captured: dict[int, torch.Tensor] = {}

    def hook(_module, _inputs, output):
        captured[layer_id] = (output[0] if isinstance(output, tuple) else output).detach()

    handle = layers[layer_id].self_attn.register_forward_hook(hook)
    try:
        with torch.no_grad():
            composed.model.model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        handle.remove()
    return captured[layer_id]


class SignatureBank:
    """Batched signature computation with an on-disk cache."""

    def __init__(
        self,
        composed: ComposedLM,
        cache_dir: str | Path,
        *,
        config: SignatureConfig = SignatureConfig(),
        calibration_path: str | Path = CALIBRATION_PATH,
        max_length: int = 512,
        max_probe_bytes: int = 300_000_000,
    ) -> None:
        self.composed = composed
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.max_probe_bytes = int(max_probe_bytes)
        self.texts = [row["text"] for row in load_calibration(calibration_path)]
        self.token_ids: list[list[int]] = []
        self.positions: list[list[int]] = []
        tokenizer = composed.tokenizer
        for text in self.texts:
            ids = tokenizer(text, add_special_tokens=True)["input_ids"]
            if isinstance(ids[0], list):
                ids = ids[0]
            ids = [int(value) for value in ids]
            if ids and ids[-1] == tokenizer.eos_token_id:
                ids = ids[:-1]
            if len(ids) > max_length:
                raise ValueError("calibration text exceeds max_length")
            self.token_ids.append(ids)
            self.positions.append(calibration_positions(len(ids), config))
        self._entries: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    # ----- cache --------------------------------------------------------
    def _cache_path(self, module_key: str, deltas: torch.Tensor) -> Path:
        digest = hashlib.sha256()
        digest.update(module_key.encode())
        digest.update(str(self.config).encode())
        digest.update(deltas.detach().float().cpu().contiguous().numpy().tobytes())
        return self.cache_dir / f"{digest.hexdigest()}.pt"

    # ----- core ---------------------------------------------------------
    def _entries_for(self, layer_id: int, input_dim: int, text_id: int) -> tuple[np.ndarray, np.ndarray]:
        key = (layer_id, text_id)
        if key not in self._entries:
            self._entries[key] = projection_entries(input_dim, layer_id, text_id, self.config)
        return self._entries[key]

    @torch.no_grad()
    def signatures_for_deltas(
        self,
        module_key: str,
        deltas: torch.Tensor,
        *,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Return ``[num_deltas, 65536]`` signatures for per-module deltas."""
        deltas = deltas.float().cpu().contiguous()
        if deltas.ndim == 2:
            deltas = deltas.unsqueeze(0)
        if deltas.ndim != 3:
            raise ValueError("deltas must be [k,out,in]")
        cache_path = self._cache_path(module_key, deltas) if use_cache else None
        lock_handle = None
        if cache_path is not None:
            lock_path = Path(str(cache_path) + ".lock")
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock_handle = lock_path.open("a+")
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            if cache_path.exists():
                result = torch.load(cache_path, map_location="cpu", weights_only=True).float()
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                lock_handle.close()
                return result
        module = self.composed.modules[module_key]
        out_features, in_features = module.out_features, module.in_features
        if deltas.shape[1:] != (out_features, in_features):
            raise ValueError(f"delta shape {tuple(deltas.shape[1:])} does not match {module_key}")
        layer_id = _module_layer(module_key)
        k = int(deltas.shape[0])
        # [atom, text, projection-dim], flattened per atom at the end (v1 layout).
        signatures = torch.zeros(k, 256, self.config.output_dim, dtype=torch.float32)
        # Bound the per-sample weight batch by memory; a batch row is one atom for one text.
        bytes_per_sample = 4 * out_features * in_features
        samples_per_batch = max(1, min(256, self.max_probe_bytes // max(bytes_per_sample, 1)))
        pairs = [(atom_index, text_index) for atom_index in range(k) for text_index in range(256)]
        pad_id = int(self.composed.tokenizer.pad_token_id)
        for begin in range(0, len(pairs), samples_per_batch):
            chunk = pairs[begin : begin + samples_per_batch]
            width = max(len(self.token_ids[text_index]) for _, text_index in chunk)
            input_rows = []
            masks = []
            probe_rows = []
            for atom_index, text_index in chunk:
                ids = self.token_ids[text_index]
                input_rows.append(ids + [pad_id] * (width - len(ids)))
                masks.append([1] * len(ids) + [0] * (width - len(ids)))
                probe_rows.append(deltas[atom_index])
            input_ids = torch.tensor(input_rows, dtype=torch.long, device=self.composed.device)
            attention_mask = torch.tensor(masks, dtype=torch.long, device=self.composed.device)
            probe = torch.stack(probe_rows, dim=0).float()
            module.slots["__signature_probe__"] = PerSampleDeltaSlot(probe).to(self.composed.device)
            self.composed.clear_gates()
            self.composed.set_module_gate(module_key, "__signature_probe__", 1.0)
            try:
                responses = _attention_outputs_batch(self.composed, input_ids, attention_mask, layer_id)
            finally:
                del module.slots["__signature_probe__"]
                module.gates.pop("__signature_probe__", None)
            hidden = responses.shape[-1]
            for row_index, (atom_index, text_index) in enumerate(chunk):
                positions = self.positions[text_index]
                vector = responses[row_index, positions].float().cpu().numpy().reshape(-1)
                entries = self._entries_for(layer_id, 4 * hidden, text_index)
                signatures[atom_index, text_index] = torch.from_numpy(
                    sparse_project(vector, layer_id, text_index, self.config, entries=entries)
                )
            del responses, input_ids, attention_mask, probe
        signatures = signatures.reshape(k, SIGNATURE_DIM).contiguous()
        if cache_path is not None:
            temp = Path(str(cache_path) + f".tmp.{os.getpid()}")
            torch.save(signatures, temp)
            os.replace(temp, cache_path)
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            lock_handle.close()
        return signatures

    def signature_for_delta(self, module_key: str, delta: torch.Tensor) -> torch.Tensor:
        return self.signatures_for_deltas(module_key, delta.unsqueeze(0))[0]

    def atom_signatures(self, module_key: str, u: torch.Tensor, vh: torch.Tensor) -> torch.Tensor:
        """Signatures of unit atoms ``u_j v_j^T`` for every column j."""
        k = int(u.shape[1])
        deltas = torch.stack(
            [torch.outer(u[:, index].float(), vh[index].float()) for index in range(k)], dim=0
        )
        return self.signatures_for_deltas(module_key, deltas)

    def delta_signatures(self, deltas: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: self.signature_for_delta(key, value) for key, value in sorted(deltas.items())}
