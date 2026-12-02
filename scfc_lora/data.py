"""Dataset adapters for the Level-0 scene model.

The canonical internal representation is raw text plus character spans.  The
legacy ``prompt`` and ``target`` fields in the repository JSONL files are
intentionally ignored.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class Entity:
    text: str
    type: str
    start: int = -1
    end: int = -1


@dataclass
class Example:
    text: str
    entities: List[Entity]
    scene_id: str
    example_id: str = ""


def _find_spans(text: str, entities: Iterable[dict]) -> List[Entity]:
    """Resolve text-only entity annotations into non-overlapping spans.

    When a surface form occurs more than once, occurrences are assigned in
    annotation order.  The first unused occurrence is selected.
    """
    result: List[Entity] = []
    used: List[Tuple[int, int]] = []
    for raw in entities:
        value = str(raw.get("text", ""))
        typ = str(raw.get("type", ""))
        if not value or not typ:
            continue
        explicit_start = raw.get("start", raw.get("start_char"))
        explicit_end = raw.get("end", raw.get("end_char"))
        candidates = []
        if explicit_start is not None and explicit_end is not None:
            candidates = [(int(explicit_start), int(explicit_end))]
        else:
            candidates = [(m.start(), m.end()) for m in re.finditer(re.escape(value), text)]
        chosen = None
        for start, end in candidates:
            if not any(start < b and end > a for a, b in used):
                chosen = (start, end)
                break
        if chosen is None:
            continue
        start, end = chosen
        used.append(chosen)
        result.append(Entity(value, typ, start, end))
    return sorted(result, key=lambda x: (x.start, x.end))


def _bio_entities(tokens: Sequence[str], tags: Sequence[str], scene_id: str) -> Example:
    text_parts: List[str] = []
    offsets: List[Tuple[int, int]] = []
    for i, token in enumerate(tokens):
        if i:
            text_parts.append(" ")
        start = sum(len(part) for part in text_parts)
        text_parts.append(str(token))
        offsets.append((start, start + len(str(token))))
    text = "".join(text_parts)
    entities: List[Entity] = []
    current = None
    for idx, raw_tag in enumerate(tags):
        tag = str(raw_tag)
        if tag == "O" or tag == "" or "-" not in tag:
            if current:
                entities.append(current)
                current = None
            continue
        prefix, typ = tag.split("-", 1)
        start, end = offsets[idx]
        if prefix == "B" or current is None or current.type != typ:
            if current:
                entities.append(current)
            current = Entity(text[start:end], typ, start, end)
        else:
            current.text = text[current.start:end]
            current.end = end
    if current:
        entities.append(current)
    return Example(text=text, entities=entities, scene_id=scene_id)


def _load_jsonl(path: Path, scene_id: str, limit: Optional[int]) -> List[Example]:
    examples = []
    with path.open(encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if limit is not None and len(examples) >= limit:
                break
            if not line.strip():
                continue
            item = json.loads(line)
            # ``prompt`` and ``target`` are deliberately not read here.
            examples.append(
                Example(
                    text=str(item["text"]),
                    entities=_find_spans(str(item["text"]), item.get("entities", [])),
                    scene_id=scene_id,
                    example_id=str(item.get("id", idx)),
                )
            )
    return examples


def _load_json(path: Path, scene_id: str, limit: Optional[int]) -> List[Example]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("data", payload.get("examples", [payload]))
    examples: List[Example] = []
    for idx, item in enumerate(payload):
        if limit is not None and len(examples) >= limit:
            break
        tokens = item.get("tokens")
        if tokens is not None and "ner_tags" in item:
            example = _bio_entities(tokens, item["ner_tags"], scene_id)
        elif tokens is not None and isinstance(item.get("gold"), dict):
            text = " ".join(tokens)
            raw_entities = []
            for typ, values in item["gold"].items():
                for value in values or []:
                    raw_entities.append({"text": value, "type": typ})
            example = Example(text=text, entities=_find_spans(text, raw_entities), scene_id=scene_id)
        else:
            text = str(item.get("text", ""))
            example = Example(text=text, entities=_find_spans(text, item.get("entities", [])), scene_id=scene_id)
        example.example_id = str(item.get("id", idx))
        examples.append(example)
    return examples


def load_examples(path: str | Path, scene_id: Optional[str] = None, limit: Optional[int] = None) -> List[Example]:
    path = Path(path)
    scene_id = scene_id or path.stem
    if path.suffix == ".jsonl":
        return _load_jsonl(path, scene_id, limit)
    if path.suffix == ".json":
        return _load_json(path, scene_id, limit)
    raise ValueError(f"unsupported dataset format: {path}")


def infer_entity_types(examples: Iterable[Example]) -> List[str]:
    return sorted({entity.type for example in examples for entity in example.entities})
