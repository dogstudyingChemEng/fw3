"""Independent metric audit for v2 runs (reads saved predictions only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scfc_lora.span_metrics import compute_span_metrics

from .evaluate import scene_types
from .paths import write_json


METRIC_KEYS = (
    "span_multiset",
    "entity_set",
    "per_type",
    "invalid_entity_count",
    "json_syntax_valid_rate",
    "json_structure_valid_rate",
    "schema_type_legal_rate",
    "grounding_rate",
    "empty_prediction_rate",
)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _compare(recorded: dict[str, Any], recomputed: dict[str, Any]) -> dict[str, Any]:
    differences = []
    for key in METRIC_KEYS:
        if key not in recorded or key not in recomputed:
            continue
        if recorded[key] != recomputed[key]:
            differences.append({"field": key, "recorded": recorded[key], "recomputed": recomputed[key]})
    return {"matches": not differences, "differences": differences}


def audit_independent_run(
    run_dir: str | Path,
    audit_dir: str | Path,
    *,
    allow_test: bool = False,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    evaluation = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    scene_id = config["scene_id"]
    types = scene_types(scene_id)
    splits: dict[str, Any] = {}
    for split in ("dev", "test"):
        prediction_path = run_dir / f"{split}_predictions.jsonl"
        if not prediction_path.exists():
            splits[split] = {"status": "absent", "reason": "deferred or not run"}
            continue
        if split == "test" and not allow_test:
            splits[split] = {"status": "skipped", "reason": "test audit disabled until freeze"}
            continue
        rows = _load_rows(prediction_path)
        recomputed = compute_span_metrics(rows, types)
        recorded = evaluation.get(split) or {}
        comparison = _compare(recorded, recomputed)
        split_info = {
            "status": "audited",
            "samples": len(rows),
            "recorded_samples": recorded.get("evaluated_samples"),
            "sample_count_matches": int(recorded.get("evaluated_samples", -1)) == len(rows),
            "matches": comparison["matches"],
            "differences": comparison["differences"],
            "recomputed": recomputed,
        }
        splits[split] = split_info
    train_ok = int(evaluation.get("train_skipped", -1)) == 0 and int(config.get("train_skipped", -1)) == 0
    prompt_ok = config.get("schema_in_prompt") is False
    result = {
        "run_id": config.get("run_id"),
        "scene_id": scene_id,
        "seed": config.get("seed"),
        "audit_version": "v2-audit-1.0.0",
        "train_no_skip": train_ok,
        "schema_not_in_prompt": bool(prompt_ok),
        "prompt_sha256": config.get("prompt_sha256"),
        "splits": splits,
        "status": "valid" if train_ok and prompt_ok and all(
            split.get("matches", True) and split.get("sample_count_matches", True)
            for split in splits.values()
            if split.get("status") == "audited"
        ) else "invalid",
    }
    write_json(audit_dir / "audit.json", result)
    lines = [
        "# SCFC-Select v2 independent audit",
        "",
        f"- run_id: `{result['run_id']}`",
        f"- scene: `{scene_id}`",
        f"- train no-skip: `{train_ok}`",
        f"- schema not in prompt: `{prompt_ok}`",
        f"- status: `{result['status']}`",
        "",
    ]
    for split, info in splits.items():
        lines.append(f"## {split}")
        lines.append("")
        if info.get("status") != "audited":
            lines.append(f"- {info.get('status')}: {info.get('reason', '')}")
        else:
            lines.append(f"- samples: `{info['samples']}` (recorded `{info['recorded_samples']}`)")
            lines.append(f"- sample count matches: `{info['sample_count_matches']}`")
            lines.append(f"- metric matches: `{info['matches']}`")
            if info["differences"]:
                lines.append(f"- differences: `{json.dumps(info['differences'])[:2000]}`")
        lines.append("")
    (audit_dir / "AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    return result
