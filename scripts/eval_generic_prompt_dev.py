#!/usr/bin/env python3
"""Re-evaluate the historical generic-prompt CoNLL2003 adapter on dev only.

The prompt in this file is reproduced from the pre-Schema-conditioned
``scfc_lora/generative.py`` implementation recorded in the Codex session
history.  This script never trains or writes to the historical adapter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from scfc_lora.data import Example, load_examples
from scfc_lora.entity_set_metrics import compute_entity_set_metrics
from scfc_lora.generative import GenerativeLoRAExtractor, parse_entity_json


MODEL_PATH = "/home/kanghouyu/models/Llama-3.2-1B"
HISTORICAL_ARTIFACT = Path("artifacts/generative_conll2003_full_epoch1_seed13")
SCHEMA_ARTIFACT = Path("artifacts/generative_conll2003_schema_prompt_full_epoch3_seed13")
DEFAULT_OUTPUT = Path("artifacts/generative_conll2003_generic_prompt_corrected_dev_seed13")
DEV_PATH = Path("data/conll2003/val.jsonl")
SCHEMA_TYPES = ["loc", "misc", "org", "per"]
MAX_NEW_TOKENS = 219
EVAL_BATCH_SIZE = 8

# Exact text recovered from the old implementation patch.  The JSON braces
# are literal in the rendered prompt; only ``{text}`` is substituted.
GENERIC_INSTRUCTION = (
    "Extract entities from the text below. Return only valid JSON in exactly "
    "the form {\"entities\":[{\"text\":\"...\",\"type\":\"...\"}]}. "
    "Keep entities in their order of appearance. If there are no entities, "
    "return {\"entities\":[]}."
)
GENERIC_PROMPT_TEMPLATE = GENERIC_INSTRUCTION + "\n\nText:\n{text}\n\nJSON:\n"
RECOVERY_EVIDENCE = Path(
    "/home/kanghouyu/.codex/sessions/2026/11/01/"
    "rollout-2026-11-01T14-56-06-01a195e4-dca4-76e1-80d4-fedf16138931.jsonl"
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def build_generic_prompt(text: str) -> str:
    # The recovered template contains literal JSON braces, so substitution is
    # deliberately limited to the one `{text}` placeholder.
    return GENERIC_PROMPT_TEMPLATE.replace("{text}", text, 1)


def ensure_empty_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"output directory is non-empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _pairs(entities: Iterable[Mapping[str, str]]) -> set[tuple[str, str]]:
    return {(str(item["text"]), str(item["type"])) for item in entities}


def _prf(tp: int, fp: int, fn: int) -> dict[str, int | float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "entity_set_precision": precision,
        "entity_set_recall": recall,
        "entity_set_f1": f1,
    }


def _validate_historical_run() -> dict[str, Any]:
    run_path = HISTORICAL_ARTIFACT / "run_config.json"
    metrics_path = HISTORICAL_ARTIFACT / "train_metrics.json"
    log_path = HISTORICAL_ARTIFACT / "train.log"
    adapter_path = HISTORICAL_ARTIFACT / "adapter"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    checks = {
        "scene_id_is_conll2003": run.get("scene_id") == "conll2003",
        "train_samples_is_14041": run.get("loaded_train_samples") == 14041,
        "train_features_is_14041": run.get("train_features") == 14041,
        "train_skipped_is_zero": run.get("train_skipped") == 0,
        "epochs_is_three": run.get("epochs") == 3 and metrics.get("epochs") == 3,
        "seed_is_13": run.get("seed") == 13 and metrics.get("seed") == 13,
        "adapter_model_exists": (adapter_path / "adapter_model.safetensors").is_file(),
        "adapter_config_exists": (adapter_path / "adapter_config.json").is_file(),
        "tokenizer_exists": (adapter_path / "tokenizer.json").is_file(),
        "train_log_exists": log_path.is_file(),
        "train_log_has_5268_steps": sum(1 for line in log_path.open(encoding="utf-8") if line.strip()) == 5268,
    }
    if not all(checks.values()):
        raise RuntimeError(f"historical generic adapter checks failed: {checks}")
    return {
        "run_config_path": str(run_path),
        "train_metrics_path": str(metrics_path),
        "train_log_path": str(log_path),
        "adapter_dir": str(adapter_path),
        "checks": checks,
        "run_config": run,
        "train_metrics": metrics,
    }


def _generate_batch(
    extractor: GenerativeLoRAExtractor,
    model: Any,
    texts: Sequence[str],
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    """Generate using the same deterministic batch settings as the B run."""

    if not texts:
        return []
    old_padding_side = extractor.tokenizer.padding_side
    extractor.tokenizer.padding_side = "left"
    prompts = [build_generic_prompt(text) for text in texts]
    try:
        encoded = extractor.tokenizer(
            prompts,
            add_special_tokens=False,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        inputs = {key: value.to(extractor.device) for key, value in encoded.items()}
        model.eval()
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=extractor.tokenizer.pad_token_id,
                eos_token_id=extractor.tokenizer.eos_token_id,
            )
        prompt_width = inputs["input_ids"].shape[1]
        result = []
        for row in generated[:, prompt_width:]:
            token_ids = row.detach().cpu().tolist()
            end = len(token_ids)
            if extractor.tokenizer.eos_token_id in token_ids:
                end = token_ids.index(extractor.tokenizer.eos_token_id) + 1
            used = token_ids[:end]
            result.append(
                {
                    "raw_text": extractor.tokenizer.decode(used, skip_special_tokens=True),
                    "generated_tokens": len(used),
                    "hit_max_new_tokens": len(used) >= max_new_tokens,
                }
            )
        return result
    finally:
        extractor.tokenizer.padding_side = old_padding_side


def _generate_single(
    extractor: GenerativeLoRAExtractor,
    model: Any,
    text: str,
    max_new_tokens: int,
) -> str:
    """Single-example counterpart using the same recovered generic Prompt."""

    prompt = build_generic_prompt(text)
    encoded = extractor.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    inputs = {key: value.to(extractor.device) for key, value in encoded.items()}
    model.eval()
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            pad_token_id=extractor.tokenizer.pad_token_id,
            eos_token_id=extractor.tokenizer.eos_token_id,
        )[0]
    used = generated[inputs["input_ids"].shape[1] :]
    return extractor.tokenizer.decode(used, skip_special_tokens=True)


def _evaluate_rows(
    extractor: GenerativeLoRAExtractor,
    model: Any,
    examples: Sequence[Example],
    output_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    syntax_valid = structure_valid = 0
    legal_count = predicted_count = grounded_count = 0
    empty_count = raw_empty_count = max_hit_count = 0
    invalid_schema_type_count = ungrounded_count = 0
    start = time.perf_counter()
    with output_path.open("w", encoding="utf-8") as handle:
        for begin in range(0, len(examples), EVAL_BATCH_SIZE):
            batch_examples = examples[begin : begin + EVAL_BATCH_SIZE]
            generations = _generate_batch(
                extractor, model, [example.text for example in batch_examples], MAX_NEW_TOKENS
            )
            for example, generation in zip(batch_examples, generations):
                prompt = build_generic_prompt(example.text)
                raw = generation["raw_text"]
                json_is_valid = False
                try:
                    json.loads(raw.strip())
                    json_is_valid = True
                    syntax_valid += 1
                except json.JSONDecodeError:
                    pass
                parsed = None
                parse_error = None
                try:
                    parsed = parse_entity_json(raw)
                    structure_valid += 1
                except ValueError as exc:
                    parse_error = str(exc)
                gold = [{"text": entity.text, "type": entity.type} for entity in example.entities]
                predicted = parsed or []
                predicted_count += len(predicted)
                legal_count += sum(entity["type"] in SCHEMA_TYPES for entity in predicted)
                invalid_schema_type_count += sum(entity["type"] not in SCHEMA_TYPES for entity in predicted)
                grounded_count += sum(entity["text"] in example.text for entity in predicted)
                ungrounded_count += sum(entity["text"] not in example.text for entity in predicted)
                empty_count += int(not predicted)
                raw_empty_count += int(raw == "")
                max_hit_count += int(generation["hit_max_new_tokens"])
                row = {
                    "split": "dev",
                    "example_id": example.example_id,
                    "text": example.text,
                    "gold_entities": gold,
                    "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
                    "prompt_length_chars": len(prompt),
                    "raw_generation": raw,
                    "parsed_prediction": parsed,
                    "parse_error": parse_error,
                    "json_syntax_valid": json_is_valid,
                    "json_structure_valid": parsed is not None,
                    "schema_types": SCHEMA_TYPES,
                    "schema_type_legal_count": sum(entity["type"] in SCHEMA_TYPES for entity in predicted),
                    "schema_type_invalid_count": sum(entity["type"] not in SCHEMA_TYPES for entity in predicted),
                    "grounded_prediction_count": sum(entity["text"] in example.text for entity in predicted),
                    "generated_tokens": generation["generated_tokens"],
                    "hit_max_new_tokens": generation["hit_max_new_tokens"],
                }
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps({"processed": min(begin + len(batch_examples), len(examples))}), flush=True)
    elapsed = time.perf_counter() - start
    metric = compute_entity_set_metrics(rows, schema_types=SCHEMA_TYPES)
    per_type = {}
    for entity_type, counts in metric["per_type"].items():
        gold_support = sum(1 for row in rows for pair in _pairs(row["gold_entities"]) if pair[1] == entity_type)
        pred_support = sum(1 for row in rows for pair in _pairs(row["parsed_prediction"] or []) if pair[1] == entity_type)
        per_type[entity_type] = {**counts, "gold_support": gold_support, "predicted_support": pred_support}
    stats = {
        "samples": len(rows),
        "evaluated_samples": len(rows),
        "metric_name": "entity_set_f1",
        "entity_set": metric["entity_set"],
        "per_type": per_type,
        "json_syntax_valid_rate": syntax_valid / len(rows),
        "json_syntax_valid_count": syntax_valid,
        "json_parse_rate": structure_valid / len(rows),
        "json_structure_valid_rate": structure_valid / len(rows),
        "json_structure_valid_count": structure_valid,
        "schema_type_legal_rate": legal_count / predicted_count if predicted_count else 0.0,
        "schema_legal_prediction_count": legal_count,
        "predicted_entity_count": predicted_count,
        "invalid_schema_type_count": invalid_schema_type_count,
        "grounding_rate": grounded_count / predicted_count if predicted_count else 0.0,
        "grounded_prediction_count": grounded_count,
        "ungrounded_prediction_count": ungrounded_count,
        "empty_prediction_rate": empty_count / len(rows),
        "empty_prediction_count": empty_count,
        "raw_generation_empty_rate": raw_empty_count / len(rows),
        "raw_generation_empty_count": raw_empty_count,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_length_hit_rate": max_hit_count / len(rows),
        "max_length_hit_count": max_hit_count,
        "invalid_json_count": len(rows) - syntax_valid,
        "invalid_structure_count": syntax_valid - structure_valid,
        "eval_elapsed_seconds": elapsed,
        "prediction_path": str(output_path),
    }
    return rows, stats


def _load_schema_metrics() -> dict[str, Any]:
    evaluation = json.loads((SCHEMA_ARTIFACT / "evaluation.json").read_text(encoding="utf-8"))
    dev = evaluation["dev"]
    schema_predictions = [
        json.loads(line)
        for line in (SCHEMA_ARTIFACT / "dev_predictions.jsonl").open(encoding="utf-8")
        if line.strip()
    ]
    # The historical B file uses generic names; normalize only in this new
    # comparison artifact and leave B's file untouched.
    source = dev.get("entity_set") or dev.get("micro") or {}
    entity_set = {
        "tp": source["tp"],
        "fp": source["fp"],
        "fn": source["fn"],
        "entity_set_precision": source.get("entity_set_precision", source.get("precision")),
        "entity_set_recall": source.get("entity_set_recall", source.get("recall")),
        "entity_set_f1": source.get("entity_set_f1", source.get("f1")),
    }
    return {
        "source_artifact": str(SCHEMA_ARTIFACT),
        "samples": dev["samples"],
        "entity_set": entity_set,
        "per_type": dev["per_type"],
        "json_syntax_valid_rate": dev["json_syntax_valid_rate"],
        "json_structure_valid_rate": dev["json_structure_valid_rate"],
        "schema_type_legal_rate": dev["schema_type_legal_rate"],
        "grounding_rate": dev["grounding_rate"],
        "empty_prediction_rate": dev["empty_prediction_rate"],
        "raw_generation_empty_rate": sum(row.get("raw_generation", "") == "" for row in schema_predictions) / len(schema_predictions),
        "raw_generation_empty_count": sum(row.get("raw_generation", "") == "" for row in schema_predictions),
        "invalid_json_count": sum(not row.get("json_syntax_valid", False) for row in schema_predictions),
        "invalid_structure_count": sum(not row.get("json_structure_valid", False) for row in schema_predictions),
        "max_length_hit_rate": dev["max_length_hit_rate"],
        "max_length_hit_count": dev.get("max_length_hit_count", sum(row.get("hit_max_new_tokens", False) for row in schema_predictions)),
    }


def _write_report(path: Path, result: Mapping[str, Any]) -> None:
    a = result["A_generic_prompt"]
    b = result["B_schema_conditioned_prompt"]
    am = a["entity_set"]
    bm = b["entity_set"]
    lines = [
        "# Corrected generic Prompt versus Schema-conditioned Prompt on CoNLL2003 dev",
        "",
        "The metric is `entity_set_f1`: per-sample deduplicated `(entity text, entity type)` sets. It is not official CoNLL occurrence/span F1.",
        "",
        "## Conditions",
        "",
        "- A uses the historical generic-prompt adapter and a restored training-time generic Prompt.",
        "- B reuses the saved Schema-conditioned dev predictions and evaluation; no B generation was rerun.",
        "- A and B adapters were trained at different code revisions, so this is a diagnostic comparison rather than a controlled Prompt ablation.",
        "",
        "## Dev comparison",
        "",
        "| Condition | JSON valid | Empty prediction | Grounding | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| A generic | {a['json_structure_valid_rate']:.6f} | {a['empty_prediction_rate']:.6f} | {a['grounding_rate']:.6f} | {am['entity_set_precision']:.6f} | {am['entity_set_recall']:.6f} | {am['entity_set_f1']:.6f} |",
        f"| B Schema-conditioned | {b['json_structure_valid_rate']:.6f} | {b['empty_prediction_rate']:.6f} | {b['grounding_rate']:.6f} | {bm['entity_set_precision']:.6f} | {bm['entity_set_recall']:.6f} | {bm['entity_set_f1']:.6f} |",
        "",
        "## Interpretation",
        "",
        f"- A is not all-zero after restoring the instruction: dev entity_set_f1 is `{am['entity_set_f1']}`.",
        f"- B minus A entity_set_f1 is `{bm['entity_set_f1'] - am['entity_set_f1']}`.",
        "- The comparison does not isolate Schema conditioning causally because adapter training code/time differs.",
        "",
        "## Per-type F1",
        "",
        "| Type | A generic | B Schema-conditioned | B - A |",
        "|---|---:|---:|---:|",
    ]
    for entity_type in SCHEMA_TYPES:
        af = a["per_type"].get(entity_type, {}).get("entity_set_f1", 0.0)
        bf = b["per_type"].get(entity_type, {}).get("entity_set_f1", b["per_type"].get(entity_type, {}).get("f1", 0.0))
        lines.append(f"| {entity_type} | {af:.6f} | {bf:.6f} | {bf - af:.6f} |")
    lines.extend(
        [
            "",
            "## Independent audit",
            "",
            f"- Audit result matches evaluation.json for A: `{result['independent_audit']['matches']}`.",
            "- The audit reads only `dev_predictions.jsonl` and recomputes per-sample set TP/FP/FN.",
            "",
            "## Main failure counts",
            "",
            f"- A invalid JSON: `{a['invalid_json_count']}`, invalid structure: `{a['invalid_structure_count']}`, max-token hits: `{a['max_length_hit_count']}`, raw-empty generations: `{a['raw_generation_empty_count']}`.",
            f"- B invalid JSON: `{b.get('invalid_json_count')}`, invalid structure: `{b.get('invalid_structure_count')}`, max-token hits: `{b.get('max_length_hit_count')}`; raw-empty rate was not stored in the historical B predictions.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpu", default=None, help="CUDA device string, e.g. cuda")
    args = parser.parse_args()
    output_dir = args.output_dir
    ensure_empty_output_dir(output_dir)
    historical = _validate_historical_run()
    if not torch.cuda.is_available():
        raise RuntimeError("this evaluation requires CUDA")
    if not (HISTORICAL_ARTIFACT / "adapter" / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("historical adapter is incomplete")
    examples = load_examples(DEV_PATH, "conll2003")
    if len(examples) != 3250:
        raise RuntimeError(f"expected 3250 dev examples, got {len(examples)}")

    prompt_example = build_generic_prompt(examples[0].text)
    repo_root = Path(__file__).resolve().parents[1]
    source_files = [Path(__file__), repo_root / "scfc_lora/generative.py", repo_root / "scfc_lora/entity_set_metrics.py"]
    run_config: dict[str, Any] = {
        "status": "running",
        "model_name": MODEL_PATH,
        "adapter_dir": str(HISTORICAL_ARTIFACT / "adapter"),
        "scene_id": "conll2003",
        "dev_path": str(DEV_PATH),
        "dev_samples": len(examples),
        "device": str(args.gpu or "cuda"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_dtype": "bfloat16",
        "eval_batch_size": EVAL_BATCH_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "num_beams": 1,
        "schema_entity_types": SCHEMA_TYPES,
        "prompt_recovery": {
            "status": "recovered",
            "prompt_template": GENERIC_PROMPT_TEMPLATE,
            "prompt_example_id": examples[0].example_id,
            "prompt_example_text": prompt_example,
            "prompt_template_sha256": sha256_bytes(GENERIC_PROMPT_TEMPLATE.encode("utf-8")),
            "prompt_example_sha256": sha256_bytes(prompt_example.encode("utf-8")),
            "recovery_basis": [
                "pre-Schema-conditioned generative.py patch containing GENERIC_INSTRUCTION and build_prompt",
                "historical run_config.json/train_metrics.json/train.log checks recorded below",
            ],
            "recovery_evidence_path": str(RECOVERY_EVIDENCE),
            "recovery_evidence_sha256": sha256_file(RECOVERY_EVIDENCE) if RECOVERY_EVIDENCE.is_file() else None,
        },
        "source_sha256": {str(path.relative_to(repo_root)) if path.is_relative_to(repo_root) else str(path): sha256_file(path) for path in source_files},
        "command": f"{shlex.quote(sys.executable)} -m scripts.eval_generic_prompt_dev " + " ".join(shlex.quote(item) for item in sys.argv[1:]),
        "historical_run_verification": historical["checks"],
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")
    # Keep both the parameterized recovered template and one complete rendered
    # Prompt.  The latter is the exact text hashed for prompt_example_sha256.
    (output_dir / "prompt.txt").write_text(prompt_example, encoding="utf-8")
    (output_dir / "prompt_template.txt").write_text(GENERIC_PROMPT_TEMPLATE, encoding="utf-8")

    extractor = GenerativeLoRAExtractor(
        model_name=MODEL_PATH,
        device=args.gpu or "cuda",
        torch_dtype="bfloat16",
        local_files_only=True,
        lora_r=8,
    )
    model = extractor.load_adapter(HISTORICAL_ARTIFACT / "adapter")
    single_raw = _generate_single(extractor, model, examples[0].text, MAX_NEW_TOKENS)
    rows, a_metrics = _evaluate_rows(extractor, model, examples, output_dir / "dev_predictions.jsonl")
    single_batch_match = single_raw == rows[0]["raw_generation"]
    run_config["single_generation_check"] = {
        "example_id": examples[0].example_id,
        "prompt_sha256": rows[0]["prompt_sha256"],
        "raw_generation": single_raw,
        "matches_first_batch_generation": single_batch_match,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")
    b_metrics = _load_schema_metrics()
    result: dict[str, Any] = {
        "status": "complete",
        "metric_name": "entity_set_f1",
        "A_generic_prompt": a_metrics,
        "B_schema_conditioned_prompt": b_metrics,
        "independent_audit": {"status": "pending", "matches": None},
        "diagnostic_limit": "Adapters were trained at different times/code revisions; this is not a controlled Prompt ablation.",
    }
    (output_dir / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(output_dir / "REPORT.md", result)
    print(json.dumps({"output_dir": str(output_dir), "samples": len(rows), "metrics": a_metrics["entity_set"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
