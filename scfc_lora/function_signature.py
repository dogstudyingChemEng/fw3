"""Deterministic structured-sparse function signatures for SCFC.

Definition used by this implementation (fixed before any Stage-4 run):

* calibration set: ``specs/calibration_c_star.jsonl`` (256 hand-written,
  task-independent English sentences; same file for every order and seed).
* for one adapted weight module (q_proj or v_proj of a transformer layer), a
  probe delta is activated on that module alone; the response is the attention
  block output before the residual add.
* tokenizer: ``add_special_tokens=True`` (BOS, no EOS), one text per forward,
  no cross-text padding.
* positions: ``1 + floor(p * (L - 2))`` for p in {0.25, 0.5, 0.75}, plus
  ``L - 1``; L includes BOS and all positions avoid BOS.
* response shape per text: ``[4, hidden]``; flatten to ``4 * hidden``.
* structured sparse symbol projection: output dimension 256, exact density
  1/16, entries in {-1, +1} with equal probability, scale
  ``sqrt(16 / 256)``, seed 20261104.  Entries are generated on demand from
  (seed, layer_id, text_id, row_index, column_index); no dense projection
  matrix is materialised.
* signature per module: ``[256 texts, 256]`` -> flattened 65,536; float32.

The projection is linear by construction, which is verified by the JVP-style
linearity test.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from .lora_composition import ComposedLM
from .shared_baseline import adapter_deltas

CALIBRATION_PATH = Path("specs/calibration_c_star.jsonl")


@dataclass(frozen=True)
class SignatureConfig:
    output_dim: int = 256
    density_denominator: int = 16
    seed: int = 20261104
    positions: tuple[float, float, float] = (0.25, 0.5, 0.75)

    @property
    def scale(self) -> float:
        return float((self.density_denominator / self.output_dim) ** 0.5)


def load_calibration(path: str | Path = CALIBRATION_PATH) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 256:
        raise ValueError(f"calibration set must contain exactly 256 texts, found {len(rows)}")
    word_lengths = [len(str(row["text"]).split()) for row in rows]
    if min(word_lengths) < 8 or max(word_lengths) > 48:
        raise ValueError("calibration texts must contain 8-48 raw tokens")
    if [row["id"] for row in rows] != list(range(256)):
        raise ValueError("calibration ids must be fixed and ordered 0..255")
    return rows


def _row_seed(seed: int, layer_id: int, text_id: int, row: int) -> int:
    raw = f"{seed}:{layer_id}:{text_id}:{row}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


def projection_entries(
    input_dim: int,
    layer_id: int,
    text_id: int,
    config: SignatureConfig = SignatureConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Sparse (columns, signs) for one [output_dim, input_dim] projection.

    Exactly ``input_dim // density_denominator`` columns are non-zero per output
    row; signs are drawn with equal probability.  Only the sparse entries are
    returned, so the full dense matrix is never materialised.
    """
    k = input_dim // config.density_denominator
    if k < 1:
        raise ValueError("input dimension is too small for the fixed density")
    columns = np.empty((config.output_dim, k), dtype=np.int32)
    signs = np.empty((config.output_dim, k), dtype=np.int8)
    for row in range(config.output_dim):
        rng = random.Random(_row_seed(config.seed, layer_id, text_id, row))
        columns[row] = rng.sample(range(input_dim), k)
        signs[row] = np.array([1 if rng.getrandbits(1) else -1 for _ in range(k)], dtype=np.int8)
    return columns, signs


def projection_material_dimensions(input_dim: int, config: SignatureConfig = SignatureConfig()) -> int:
    """Number of explicit non-zero entries; used to prove no dense matrix exists."""
    return config.output_dim * (input_dim // config.density_denominator)


def sparse_project(
    response: torch.Tensor | np.ndarray,
    layer_id: int,
    text_id: int,
    config: SignatureConfig = SignatureConfig(),
    *,
    entries: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    values = response.detach().float().cpu().numpy() if isinstance(response, torch.Tensor) else np.asarray(response)
    x = np.asarray(values, dtype=np.float32).reshape(-1)
    columns, signs = entries if entries is not None else projection_entries(x.size, layer_id, text_id, config)
    values = x[columns] * signs.astype(np.float32)
    return (values.sum(axis=1) * config.scale).astype(np.float32)


def build_signatures(
    responses: Sequence[torch.Tensor | np.ndarray],
    layer_id: int,
    config: SignatureConfig = SignatureConfig(),
) -> np.ndarray:
    if len(responses) != 256:
        raise ValueError("signature calibration requires exactly 256 texts")
    output = np.empty((256, config.output_dim), dtype=np.float32)
    for text_id, response in enumerate(responses):
        output[text_id] = sparse_project(response, layer_id, text_id, config)
    return output


def _module_layer(module_key: str) -> int:
    parts = module_key.split(".")
    for index, part in enumerate(parts):
        if part == "layers" and index + 1 < len(parts):
            return int(parts[index + 1])
    raise ValueError(f"cannot parse layer index from {module_key}")


def calibration_positions(length: int, config: SignatureConfig = SignatureConfig()) -> list[int]:
    if length < 2:
        raise ValueError("calibration text must contain BOS plus at least one token")
    positions = [1 + int(p * (length - 2)) for p in config.positions]
    positions.append(length - 1)
    if any(position <= 0 or position >= length for position in positions):
        raise ValueError("calibration position outside the valid non-BOS range")
    return positions


class SignatureEngine:
    """Computes per-module 65,536-dimensional signatures with cached projections."""

    def __init__(
        self,
        composed: ComposedLM,
        config: SignatureConfig = SignatureConfig(),
        calibration_path: str | Path = CALIBRATION_PATH,
        *,
        max_length: int = 512,
    ) -> None:
        self.composed = composed
        self.config = config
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
                ids = ids[:-1]  # add_eos=False
            if len(ids) > max_length:
                raise ValueError("calibration text exceeds max_length; set is fixed and expected <=48 raw tokens")
            self.token_ids.append(ids)
            self.positions.append(calibration_positions(len(ids), config))
        self._layer_cache: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    def _entries_for_layer(self, layer_id: int, input_dim: int) -> list[tuple[np.ndarray, np.ndarray]]:
        if layer_id not in self._layer_cache:
            self._layer_cache[layer_id] = [
                projection_entries(input_dim, layer_id, text_id, self.config)
                for text_id in range(256)
            ]
        return self._layer_cache[layer_id]

    def release_layer(self, layer_id: int) -> None:
        self._layer_cache.pop(layer_id, None)

    def release_all(self) -> None:
        self._layer_cache.clear()

    def _responses_for_module(self, module_key: str, delta: torch.Tensor) -> np.ndarray:
        layer_id = _module_layer(module_key)
        hidden = self.composed.modules[module_key].in_features  # attention output width equals in_features for q/v
        responses = np.empty((256, 4, hidden), dtype=np.float32)
        self.composed.set_probe(module_key, delta)
        try:
            for text_id, ids in enumerate(self.token_ids):
                input_ids = torch.tensor([ids], dtype=torch.long, device=self.composed.device)
                captured = self.composed.attention_output_for_calibration(input_ids, layer_indices=[layer_id])
                output = captured[layer_id][0]
                positions = self.positions[text_id]
                responses[text_id] = output[positions].detach().float().cpu().numpy()
                del captured, output
        finally:
            self.composed.clear_probe()
        return responses

    def signature_for_delta(self, module_key: str, delta: torch.Tensor) -> np.ndarray:
        delta = delta.float()
        if float(delta.detach().abs().max()) <= 1e-12:
            return np.zeros(65536, dtype=np.float32)
        layer_id = _module_layer(module_key)
        responses = self._responses_for_module(module_key, delta)
        entries = self._entries_for_layer(layer_id, responses.shape[1] * responses.shape[2])
        output = np.empty((256, self.config.output_dim), dtype=np.float32)
        for text_id in range(256):
            output[text_id] = sparse_project(
                responses[text_id], layer_id, text_id, self.config, entries=entries[text_id]
            )
        self.release_layer(layer_id)
        return output.reshape(-1).astype(np.float32)

    def signatures(
        self,
        deltas: Mapping[str, torch.Tensor],
        *,
        modules: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute signatures for every module in ``deltas`` (grouped by layer)."""
        keys = [key for key in (modules if modules is not None else deltas) if key in deltas]
        by_layer: dict[int, list[str]] = {}
        for key in keys:
            by_layer.setdefault(_module_layer(key), []).append(key)
        output: dict[str, np.ndarray] = {}
        hidden_dim = None
        for layer_id in sorted(by_layer):
            keys_here = sorted(by_layer[layer_id])
            for key in keys_here:
                delta = deltas[key].float()
                if float(delta.detach().abs().max()) <= 1e-12:
                    output[key] = np.zeros(65536, dtype=np.float32)
                    continue
                responses = self._responses_for_module(key, delta)
                if hidden_dim is None:
                    hidden_dim = responses.shape[1] * responses.shape[2]
                entries = self._entries_for_layer(layer_id, hidden_dim)
                signature = np.empty((256, self.config.output_dim), dtype=np.float32)
                for text_id in range(256):
                    signature[text_id] = sparse_project(
                        responses[text_id], layer_id, text_id, self.config, entries=entries[text_id]
                    )
                output[key] = signature.reshape(-1).astype(np.float32)
            self.release_layer(layer_id)
        return output

    def signatures_named(
        self, named_deltas: Mapping[str, tuple[str, torch.Tensor]]
    ) -> dict[str, np.ndarray]:
        """Signatures for independently named deltas, grouped by target module."""
        by_layer: dict[int, list[str]] = {}
        for name, (module_key, _delta) in named_deltas.items():
            by_layer.setdefault(_module_layer(module_key), []).append(name)
        output: dict[str, np.ndarray] = {}
        hidden_dim = None
        for layer_id in sorted(by_layer):
            names_here = sorted(by_layer[layer_id])
            for name in names_here:
                module_key, delta = named_deltas[name]
                delta = delta.float()
                if float(delta.detach().abs().max()) <= 1e-12:
                    output[name] = np.zeros(65536, dtype=np.float32)
                    continue
                responses = self._responses_for_module(module_key, delta)
                if hidden_dim is None:
                    hidden_dim = responses.shape[1] * responses.shape[2]
                entries = self._entries_for_layer(layer_id, hidden_dim)
                signature = np.empty((256, self.config.output_dim), dtype=np.float32)
                for text_id in range(256):
                    signature[text_id] = sparse_project(
                        responses[text_id], layer_id, text_id, self.config, entries=entries[text_id]
                    )
                output[name] = signature.reshape(-1).astype(np.float32)
            self.release_layer(layer_id)
        return output

    def signature_for_adapter(self, adapter_dir: str | Path) -> dict[str, np.ndarray]:
        return self.signatures(adapter_deltas(adapter_dir))

    def signature_for_delta_set(
        self, deltas: Mapping[str, torch.Tensor]
    ) -> dict[str, np.ndarray]:
        return self.signatures(deltas)


def signature_matrix(signatures: Mapping[str, np.ndarray], module_key: str) -> np.ndarray:
    if module_key not in signatures:
        raise KeyError(module_key)
    vector = np.asarray(signatures[module_key], dtype=np.float32).reshape(-1)
    if vector.size != 65536:
        raise ValueError(f"signature must have 65536 entries, got {vector.size}")
    return vector


def flatten_signature(signature: np.ndarray) -> np.ndarray:
    return np.asarray(signature, dtype=np.float32).reshape(-1)
