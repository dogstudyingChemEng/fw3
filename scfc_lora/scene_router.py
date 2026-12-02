"""Prompt-free scene router.

Representation: frozen decoder-only last hidden state, tokenizer adds BOS but
no EOS, leftmost max_length=512 tokens are kept, BOS and padding are removed,
and the remaining positions are masked-mean pooled.  A scene prototype is the
L2-normalised mean of its train representations.  Routing uses cosine
similarity and ``softmax(cosine / tau)`` with tau = 0.07.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from .lora_composition import ComposedLM


def masked_mean(hidden: torch.Tensor, attention_mask: torch.Tensor, drop_bos: bool = True) -> torch.Tensor:
    if hidden.ndim != 3 or attention_mask.ndim != 2:
        raise ValueError("hidden must be [batch,length,hidden] and mask [batch,length]")
    mask = attention_mask.bool().clone()
    if drop_bos and mask.shape[1]:
        mask[:, 0] = False
    weights = mask.to(hidden.dtype).unsqueeze(-1)
    denom = weights.sum(dim=1).clamp_min(1)
    return (hidden * weights).sum(dim=1) / denom


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1, eps=1e-12)


@dataclass
class ScenePrototype:
    scene_id: str
    vector: list[float]
    sample_count: int

    @property
    def tensor(self) -> torch.Tensor:
        return torch.tensor(self.vector, dtype=torch.float32)


class SceneRouter:
    def __init__(self, temperature: float = 0.07) -> None:
        self.temperature = float(temperature)
        self.prototypes: dict[str, ScenePrototype] = {}

    def register(self, scene_id: str, representations: torch.Tensor) -> ScenePrototype:
        x = torch.as_tensor(representations, dtype=torch.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("representations must be a non-empty [n,hidden] matrix")
        proto = l2_normalize(x.mean(dim=0, keepdim=True))[0]
        item = ScenePrototype(str(scene_id), proto.tolist(), int(x.shape[0]))
        self.prototypes[item.scene_id] = item
        return item

    def register_prototype(self, scene_id: str, vector: Sequence[float], sample_count: int) -> ScenePrototype:
        proto = l2_normalize(torch.as_tensor(vector, dtype=torch.float32).reshape(1, -1))[0]
        item = ScenePrototype(str(scene_id), proto.tolist(), int(sample_count))
        self.prototypes[item.scene_id] = item
        return item

    def cosine(self, representation: torch.Tensor) -> dict[str, float]:
        if not self.prototypes:
            raise ValueError("no scene prototypes registered")
        x = l2_normalize(torch.as_tensor(representation, dtype=torch.float32).reshape(1, -1))[0]
        return {sid: float(torch.dot(x, p.tensor)) for sid, p in self.prototypes.items()}

    def probabilities(self, representation: torch.Tensor) -> dict[str, float]:
        sims = self.cosine(representation)
        ids = list(sims)
        values = torch.tensor([sims[i] for i in ids], dtype=torch.float32) / self.temperature
        probs = torch.softmax(values, dim=0).tolist()
        return dict(zip(ids, map(float, probs)))

    def log_probabilities(self, representation: torch.Tensor) -> dict[str, float]:
        return {
            sid: float(torch.log(torch.tensor(p).clamp_min(1e-12)))
            for sid, p in self.probabilities(representation).items()
        }

    def route(self, representation: torch.Tensor, k: int = 1) -> list[tuple[str, float]]:
        if k < 1:
            raise ValueError("k must be positive")
        return sorted(self.cosine(representation).items(), key=lambda kv: (-kv[1], kv[0]))[:k]

    def topk_probabilities(self, representation: torch.Tensor, k: int = 1) -> list[tuple[str, float, float]]:
        """Return (scene_id, probability, log_probability) for the Top-k scenes."""
        probs = self.probabilities(representation)
        ordered = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(sid, float(p), float(torch.log(torch.tensor(p).clamp_min(1e-12)))) for sid, p in ordered]

    def save(self, path: str | Path) -> None:
        payload = {
            "temperature": self.temperature,
            "representation": {
                "source": "frozen_last_hidden",
                "add_bos": True,
                "add_eos": False,
                "max_length": 512,
                "truncation": "leftmost",
                "pooling": "masked_mean_without_bos_and_padding",
                "prototype": "l2_normalize(mean(train_representations))",
                "projection": "identity",
            },
            "prototypes": {k: asdict(v) for k, v in self.prototypes.items()},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SceneRouter":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        router = cls(float(obj["temperature"]))
        router.prototypes = {k: ScenePrototype(**v) for k, v in obj["prototypes"].items()}
        return router


def representations_for_texts(
    composed: ComposedLM,
    texts: Sequence[str],
    *,
    max_length: int = 512,
    batch_size: int = 16,
) -> tuple[torch.Tensor, list[int]]:
    composed.clear_gates()
    return composed.extract_hidden_mean(texts, max_length=max_length, batch_size=batch_size)


def build_router(
    composed: ComposedLM,
    scene_texts: Mapping[str, Sequence[str]],
    *,
    max_length: int = 512,
    batch_size: int = 16,
    temperature: float = 0.07,
) -> tuple[SceneRouter, dict[str, Any]]:
    """Register each scene from its train texts and record truncation rates."""
    router = SceneRouter(temperature)
    stats: dict[str, Any] = {"scenes": {}, "max_length": max_length}
    for scene_id, texts in scene_texts.items():
        reps, truncated = representations_for_texts(
            composed, list(texts), max_length=max_length, batch_size=batch_size
        )
        proto = router.register(scene_id, reps)
        stats["scenes"][scene_id] = {
            "train_samples": len(texts),
            "truncated": int(sum(truncated)),
            "truncation_rate": (sum(truncated) / len(texts)) if texts else 0.0,
            "prototype_dim": len(proto.vector),
        }
    return router, stats


def truncation_stats(composed: ComposedLM, texts: Sequence[str], *, max_length: int = 512) -> dict[str, Any]:
    lengths = [len(composed.tokenizer(text, add_special_tokens=True)["input_ids"]) for text in texts]
    truncated = sum(int(length > max_length) for length in lengths)
    return {
        "samples": len(texts),
        "truncated": truncated,
        "truncation_rate": truncated / len(texts) if texts else 0.0,
        "max_tokens": max(lengths) if lengths else 0,
    }


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    ta = l2_normalize(torch.tensor([a], dtype=torch.float32))[0]
    tb = l2_normalize(torch.tensor([b], dtype=torch.float32))[0]
    return float(torch.dot(ta, tb))
