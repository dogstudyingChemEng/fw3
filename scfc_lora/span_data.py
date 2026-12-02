"""Span-preserving readers for the repaired normalized datasets.

The legacy ``scfc_lora.data`` loader resolves text mentions greedily and can
drop nested or overlapping entities.  This module reads the normalized JSONL
format directly and keeps every annotated occurrence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class SpanEntity:
    text: str
    type: str
    start_token: int
    end_token: int
    start_char: int = -1
    end_char: int = -1


@dataclass(frozen=True)
class SpanExample:
    example_id: str
    tokens: tuple[str, ...]
    text: str
    entities: tuple[SpanEntity, ...]
    scene_id: str


def _entity(raw: dict[str, Any]) -> SpanEntity:
    return SpanEntity(
        text=str(raw["text"]),
        type=str(raw["type"]),
        start_token=int(raw["start_token"]),
        end_token=int(raw["end_token"]),
        start_char=int(raw.get("start_char", -1)),
        end_char=int(raw.get("end_char", -1)),
    )


def load_span_examples(path: str | Path, scene_id: str | None = None, limit: int | None = None) -> list[SpanExample]:
    path = Path(path)
    examples: list[SpanExample] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            if not line.strip():
                continue
            if limit is not None and len(examples) >= limit:
                break
            item = json.loads(line)
            tokens = tuple(str(token) for token in item["tokens"])
            text = str(item.get("text", " ".join(tokens)))
            if text != " ".join(tokens):
                raise ValueError(f"text/tokens mismatch at {path}:{line_no}")
            examples.append(
                SpanExample(
                    example_id=str(item.get("id", line_no)),
                    tokens=tokens,
                    text=text,
                    entities=tuple(_entity(raw) for raw in item.get("entities", [])),
                    scene_id=scene_id or str(item.get("domain", path.parent.name)),
                )
            )
    return examples


def entity_dict(entity: SpanEntity) -> dict[str, Any]:
    return {
        "text": entity.text,
        "type": entity.type,
        "start_token": entity.start_token,
        "end_token": entity.end_token,
    }


def gold_entities(example: SpanExample) -> list[dict[str, Any]]:
    return [entity_dict(entity) for entity in example.entities]


def has_overlap(example: SpanExample) -> bool:
    spans = [(entity.start_token, entity.end_token) for entity in example.entities]
    return any(a0 < b1 and b0 < a1 for i, (a0, a1) in enumerate(spans) for b0, b1 in spans[i + 1 :])


def entity_types(examples: Iterable[SpanExample]) -> list[str]:
    out: list[str] = []
    for example in examples:
        for entity in example.entities:
            if entity.type not in out:
                out.append(entity.type)
    return out
