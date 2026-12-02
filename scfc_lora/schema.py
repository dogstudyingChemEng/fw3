"""External scene schemas and deterministic output formatting.

Schemas are configuration.  They are never concatenated to the text passed to
the encoder.  A schema only defines the output entity types and validation
rules used after a scene has been selected.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional


@dataclass
class SceneSchema:
    scene_id: str
    entity_types: List[str]
    output_key: str = "entities"
    description: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def labels(self) -> List[str]:
        return ["O"] + [prefix + "-" + kind for kind in self.entity_types for prefix in ("B", "I")]

    def validate_type(self, entity_type: str) -> bool:
        return entity_type in set(self.entity_types)

    def format_entities(self, entities: Iterable[Mapping[str, object]]) -> Dict[str, object]:
        """Return a stable JSON-serialisable response for this schema."""
        result = []
        for item in entities:
            typ = str(item.get("type", ""))
            if not self.validate_type(typ):
                continue
            result.append({"text": str(item.get("text", "")), "type": typ})
        return {self.output_key: result}


class SchemaRegistry:
    """Persistent external registry mapping scene IDs to schemas."""

    def __init__(self, schemas: Optional[Mapping[str, SceneSchema]] = None):
        self.schemas: Dict[str, SceneSchema] = dict(schemas or {})

    @classmethod
    def load(cls, path: str | Path) -> "SchemaRegistry":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(payload, list):
            payload = {item["scene_id"]: item for item in payload}
        schemas = {
            scene_id: SceneSchema(
                scene_id=scene_id,
                entity_types=list(spec.get("entity_types", [])),
                output_key=spec.get("output_key", "entities"),
                description=spec.get("description", ""),
                metadata=dict(spec.get("metadata", {})),
            )
            for scene_id, spec in payload.get("scenes", payload).items()
        }
        return cls(schemas)

    def save(self, path: str | Path) -> None:
        payload = {"scenes": {sid: asdict(schema) for sid, schema in sorted(self.schemas.items())}}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, schema: SceneSchema, overwrite: bool = False) -> None:
        if schema.scene_id in self.schemas and not overwrite:
            raise ValueError(f"scene already registered: {schema.scene_id}")
        if not schema.entity_types:
            raise ValueError(f"schema has no entity types: {schema.scene_id}")
        self.schemas[schema.scene_id] = schema

    def require(self, scene_id: str) -> SceneSchema:
        if scene_id not in self.schemas:
            raise KeyError(f"no external schema registered for scene {scene_id!r}")
        return self.schemas[scene_id]

    def __contains__(self, scene_id: str) -> bool:
        return scene_id in self.schemas

    def __iter__(self):
        return iter(self.schemas)
