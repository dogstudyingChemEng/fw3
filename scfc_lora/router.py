"""Prompt-free scene routing over frozen raw-text representations."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .model import IndependentSceneModel, SceneArtifact


class PromptFreeRouter:
    def __init__(self, model: IndependentSceneModel, temperature: float = 0.07):
        self.model = model
        self.temperature = temperature
        self.artifacts: Dict[str, SceneArtifact] = {}

    def add(self, artifact: SceneArtifact) -> None:
        if not artifact.prototype:
            raise ValueError(f"scene has no route prototype: {artifact.scene_id}")
        self.artifacts[artifact.scene_id] = artifact

    def route(self, text: str, top_k: int = 1) -> List[Tuple[str, float]]:
        if not self.artifacts:
            raise RuntimeError("router has no registered scene artifacts")
        query = F.normalize(self.model.route_embedding([text]).to(self.model.device), dim=-1)[0]
        scored = []
        for scene_id, artifact in self.artifacts.items():
            key = torch.tensor(artifact.prototype, device=self.model.device, dtype=query.dtype)
            score = float(F.cosine_similarity(query, F.normalize(key, dim=-1), dim=0))
            scored.append((scene_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, min(top_k, len(scored)))]

    def route_batch(self, texts: Sequence[str], top_k: int = 1) -> List[List[Tuple[str, float]]]:
        if not self.artifacts:
            raise RuntimeError("router has no registered scene artifacts")
        queries = F.normalize(self.model.route_embedding(texts).to(self.model.device), dim=-1)
        scene_ids = list(self.artifacts)
        keys = torch.stack([
            F.normalize(torch.tensor(self.artifacts[sid].prototype, device=self.model.device, dtype=queries.dtype), dim=0)
            for sid in scene_ids
        ])
        scores = queries @ keys.T
        results = []
        for row in scores:
            order = row.argsort(descending=True).tolist()[: max(1, min(top_k, len(scene_ids)))]
            results.append([(scene_ids[i], float(row[i])) for i in order])
        return results

    def save(self, path: str | Path) -> None:
        payload = {"temperature": self.temperature, "scenes": {sid: asdict(a) for sid, a in self.artifacts.items()}}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, model: IndependentSceneModel) -> "PromptFreeRouter":
        from .schema import SceneSchema

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        router = cls(model, payload.get("temperature", 0.07))
        for sid, raw in payload["scenes"].items():
            raw["schema"] = SceneSchema(**raw["schema"])
            router.add(SceneArtifact(**raw))
        return router

    def infer(self, text: str, top_k: int = 1) -> Dict[str, object]:
        candidates = self.route(text, top_k=top_k)
        outputs = []
        for scene_id, route_score in candidates:
            artifact = self.artifacts[scene_id]
            tags, offsets = self.model.predict(text, artifact)
            entities = self.model.decode_entities(text, tags, offsets)
            outputs.append({"scene_id": scene_id, "route_score": route_score, "result": artifact.schema.format_entities(entities)})
        best = outputs[0]
        return {"scene_id": best["scene_id"], "route_score": best["route_score"], "result": best["result"], "candidates": outputs}
