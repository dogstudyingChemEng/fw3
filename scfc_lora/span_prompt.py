"""Prompt-free span extraction prompt and deterministic JSON targets."""

from __future__ import annotations

import json
from typing import Any, Sequence

from .span_data import SpanExample


PROMPT_TEMPLATE = (
    "You are an expert in named entity recognition.\n"
    "The text is formed by joining the original tokens with a single space.\n"
    "Extract every entity mention, including nested, overlapping, and repeated entities.\n"
    "Use zero-based token spans with end_token exclusive.\n"
    "Copy each entity mention exactly as it appears in the text.\n"
    "Return only one valid JSON object in this format:\n"
    "{{\"entities\":[{{\"text\":\"...\",\"type\":\"...\",\"start_token\":0,\"end_token\":1}}]}}\n"
    "If no entities are found, return {{\"entities\":[]}}.\n\n"
    "Text:\n{text}\n\n"
    "Answer:\n"
)


def build_span_prompt(text: str) -> str:
    return PROMPT_TEMPLATE.format(text=text)


def build_span_target(example: SpanExample) -> str:
    entities = [
        {"text": e.text, "type": e.type, "start_token": e.start_token, "end_token": e.end_token}
        for e in sorted(example.entities, key=lambda e: (e.start_token, e.end_token, e.type))
    ]
    return json.dumps({"entities": entities}, ensure_ascii=False, separators=(",", ":"))


def parse_span_json(raw: str) -> list[dict[str, Any]]:
    try:
        payload = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid span JSON: {exc.msg}") from exc
    if not isinstance(payload, dict) or set(payload) != {"entities"} or not isinstance(payload["entities"], list):
        raise ValueError("invalid span JSON: expected an object with only 'entities' list")
    parsed: list[dict[str, Any]] = []
    for index, item in enumerate(payload["entities"]):
        if not isinstance(item, dict) or set(item) != {"text", "type", "start_token", "end_token"}:
            raise ValueError(f"invalid span JSON: entity {index} has wrong fields")
        if not isinstance(item["text"], str) or not isinstance(item["type"], str):
            raise ValueError(f"invalid span JSON: entity {index} text/type must be strings")
        if isinstance(item["start_token"], bool) or not isinstance(item["start_token"], int):
            raise ValueError(f"invalid span JSON: entity {index} start_token must be an integer")
        if isinstance(item["end_token"], bool) or not isinstance(item["end_token"], int):
            raise ValueError(f"invalid span JSON: entity {index} end_token must be an integer")
        parsed.append(dict(item))
    return parsed
