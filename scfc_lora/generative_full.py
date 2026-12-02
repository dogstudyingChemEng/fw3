"""Full single-scene train/dev/test run for the Schema-conditioned LoRA path."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch

from .data import Example, load_examples
from .generative import (
    GenerativeLoRAExtractor,
    SampleTooLong,
    build_features,
    build_prompt,
    parse_entity_json,
)
from .schema import SchemaRegistry


EXPECTED_COUNTS = {
    "conll2003": {"train": 14041, "dev": 3250, "test": 3453},
    "scierc": {"train": 1861, "dev": 275, "test": 551},
}


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float | int]:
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


def _pair_set(entities: Iterable[Mapping[str, str]]) -> set[Tuple[str, str]]:
    return {(str(entity["text"]), str(entity["type"])) for entity in entities}


def _gold_entities(example: Example) -> List[Dict[str, str]]:
    return [{"text": entity.text, "type": entity.type} for entity in example.entities]


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    scene_id = report.get("scene_id", "single-scene")
    lines = [
        f"# Full {scene_id} generative LoRA train/dev/test run",
        "",
        f"- Status: `{report.get('status')}`",
        f"- Model: `{report.get('model_name')}`",
        f"- Train samples: `{report.get('train_samples')}` (skipped: `{report.get('train_skipped')}`)",
        f"- Train loss: `{report.get('mean_train_loss')}`",
        f"- Train time (s): `{report.get('train_elapsed_seconds')}`",
    ]
    for split_name in ("dev", "test"):
        split = report.get(split_name, {})
        micro = split.get("entity_set", {})
        lines.extend(
            [
                "",
                f"## {split_name} metrics",
                "",
                f"- Samples: `{split.get('samples')}`",
                f"- Evaluation time (s): `{split.get('eval_elapsed_seconds')}`",
                f"- entity_set_precision: `{micro.get('entity_set_precision')}`",
                f"- entity_set_recall: `{micro.get('entity_set_recall')}`",
                f"- entity_set_f1: `{micro.get('entity_set_f1')}`",
                f"- JSON syntax-valid rate: `{split.get('json_syntax_valid_rate')}`",
                f"- JSON parse rate: `{split.get('json_parse_rate')}`",
                f"- JSON structure valid rate: `{split.get('json_structure_valid_rate')}`",
                f"- Schema type legal rate: `{split.get('schema_type_legal_rate')}`",
                f"- Grounding rate: `{split.get('grounding_rate')}`",
                f"- Empty prediction rate: `{split.get('empty_prediction_rate')}`",
                f"- Max-length hit rate: `{split.get('max_length_hit_rate')}`",
                "",
                "Per-type metrics:",
                "```json",
                json.dumps(split.get("per_type", {}), ensure_ascii=False, indent=2),
                "```",
                "",
                f"- Invalid JSON: `{split.get('invalid_json_count')}`",
                f"- Invalid structure: `{split.get('invalid_structure_count')}`",
                f"- Invalid schema-type predictions: `{split.get('invalid_schema_type_count')}`",
                f"- Ungrounded predictions: `{split.get('ungrounded_prediction_count')}`",
                f"- Max-new-token hits: `{split.get('max_length_hit_count')}`",
                f"- Gold non-empty / prediction empty: `{split.get('gold_nonempty_pred_empty_count')}`",
                f"- Gold empty / prediction non-empty: `{split.get('gold_empty_pred_nonempty_count')}`",
                f"- Raw generation empty rate: `{split.get('raw_generation_empty_rate')}`",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_empty_output_dir(output_dir: str | Path) -> Path:
    """Create a new run directory, refusing to overwrite any existing files."""

    path = Path(output_dir)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"run output directory is non-empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _evaluate_split(
    extractor: GenerativeLoRAExtractor,
    model: Any,
    examples: Sequence[Example],
    schema_types: Sequence[str],
    max_new_tokens: int,
    eval_batch_size: int,
    prediction_path: Path,
    split_name: str,
) -> Dict[str, Any]:
    """Evaluate one complete split and preserve every raw generation."""

    per_type_counts = {entity_type: {"tp": 0, "fp": 0, "fn": 0} for entity_type in schema_types}
    total_tp = total_fp = total_fn = 0
    syntax_valid = structure_valid = 0
    legal_count = predicted_count = grounding_count = 0
    empty_count = max_hit_count = invalid_json_count = invalid_structure_count = 0
    gold_nonempty_pred_empty_count = gold_empty_pred_nonempty_count = 0
    raw_generation_empty_count = 0
    invalid_schema_type_count = ungrounded_count = 0
    eval_start = time.perf_counter()
    with prediction_path.open("w", encoding="utf-8") as prediction_file:
        for begin in range(0, len(examples), eval_batch_size):
            batch_examples = examples[begin : begin + eval_batch_size]
            generated = extractor.generate_batch_texts(
                model,
                [example.text for example in batch_examples],
                schema_types,
                max_new_tokens=max_new_tokens,
            )
            for example, generation in zip(batch_examples, generated):
                raw = generation["raw_text"]
                try:
                    json.loads(raw.strip())
                    json_is_valid = True
                    syntax_valid += 1
                except json.JSONDecodeError:
                    json_is_valid = False
                parsed = None
                parse_error = None
                try:
                    parsed = parse_entity_json(raw)
                    structure_is_valid = True
                    structure_valid += 1
                except ValueError as exc:
                    structure_is_valid = False
                    parse_error = str(exc)
                if not json_is_valid:
                    invalid_json_count += 1
                elif not structure_is_valid:
                    invalid_structure_count += 1
                predicted_entities = parsed or []
                gold_entities = _gold_entities(example)
                gold_set = _pair_set(gold_entities)
                pred_set = _pair_set(predicted_entities)
                if gold_set and not pred_set:
                    gold_nonempty_pred_empty_count += 1
                if not gold_set and pred_set:
                    gold_empty_pred_nonempty_count += 1
                if not raw.strip():
                    raw_generation_empty_count += 1
                total_tp += len(gold_set & pred_set)
                total_fp += len(pred_set - gold_set)
                total_fn += len(gold_set - pred_set)
                for entity_type in schema_types:
                    gold_type = {pair for pair in gold_set if pair[1] == entity_type}
                    pred_type = {pair for pair in pred_set if pair[1] == entity_type}
                    per_type_counts[entity_type]["tp"] += len(gold_type & pred_type)
                    per_type_counts[entity_type]["fp"] += len(pred_type - gold_type)
                    per_type_counts[entity_type]["fn"] += len(gold_type - pred_type)
                predicted_count += len(predicted_entities)
                legal_count += sum(entity["type"] in schema_types for entity in predicted_entities)
                invalid_schema_type_count += sum(entity["type"] not in schema_types for entity in predicted_entities)
                grounding_count += sum(entity["text"] in example.text for entity in predicted_entities)
                ungrounded_count += sum(entity["text"] not in example.text for entity in predicted_entities)
                if not predicted_entities:
                    empty_count += 1
                if generation["hit_max_new_tokens"]:
                    max_hit_count += 1
                prediction_file.write(
                    json.dumps(
                        {
                            "split": split_name,
                            "example_id": example.example_id,
                            "text": example.text,
                            "gold_entities": gold_entities,
                            "raw_generation": raw,
                            "parsed_prediction": parsed,
                            "parse_error": parse_error,
                            "json_syntax_valid": json_is_valid,
                            "json_structure_valid": structure_is_valid,
                            "schema_types": list(schema_types),
                            "schema_type_legal_count": sum(entity["type"] in schema_types for entity in predicted_entities),
                            "schema_type_invalid_count": sum(entity["type"] not in schema_types for entity in predicted_entities),
                            "grounded_prediction_count": sum(entity["text"] in example.text for entity in predicted_entities),
                            "generated_tokens": generation["generated_tokens"],
                            "hit_max_new_tokens": generation["hit_max_new_tokens"],
                            "raw_generation_empty": not raw.strip(),
                            "gold_nonempty_prediction_empty": bool(gold_set) and not bool(pred_set),
                            "gold_empty_prediction_nonempty": not bool(gold_set) and bool(pred_set),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if begin % max(eval_batch_size * 10, 1) == 0:
                print(json.dumps({"split": split_name, "processed": min(begin + len(batch_examples), len(examples))}), flush=True)
    elapsed = time.perf_counter() - eval_start
    return {
        "split": split_name,
        "samples": len(examples),
        "evaluated_samples": len(examples),
        "entity_set": _prf(total_tp, total_fp, total_fn),
        "per_type": {
            entity_type: {
                **_prf(**counts),
                "gold_support": counts["tp"] + counts["fn"],
                "predicted_support": counts["tp"] + counts["fp"],
            }
            for entity_type, counts in per_type_counts.items()
        },
        "json_syntax_valid_rate": syntax_valid / len(examples) if examples else 0.0,
        "json_syntax_valid_count": syntax_valid,
        "json_parse_rate": structure_valid / len(examples) if examples else 0.0,
        "json_structure_valid_rate": structure_valid / len(examples) if examples else 0.0,
        "json_structure_valid_count": structure_valid,
        "schema_type_legal_rate": legal_count / predicted_count if predicted_count else 0.0,
        "schema_legal_prediction_count": legal_count,
        "predicted_entity_count": predicted_count,
        "invalid_schema_type_count": invalid_schema_type_count,
        "grounding_rate": grounding_count / predicted_count if predicted_count else 0.0,
        "grounded_prediction_count": grounding_count,
        "ungrounded_prediction_count": ungrounded_count,
        "empty_prediction_rate": empty_count / len(examples) if examples else 0.0,
        "empty_prediction_count": empty_count,
        "gold_nonempty_pred_empty_count": gold_nonempty_pred_empty_count,
        "gold_empty_pred_nonempty_count": gold_empty_pred_nonempty_count,
        "raw_generation_empty_count": raw_generation_empty_count,
        "raw_generation_empty_rate": raw_generation_empty_count / len(examples) if examples else 0.0,
        "max_new_tokens": max_new_tokens,
        "max_length_hit_rate": max_hit_count / len(examples) if examples else 0.0,
        "max_length_hit_count": max_hit_count,
        "invalid_json_count": invalid_json_count,
        "invalid_structure_count": invalid_structure_count,
        "eval_elapsed_seconds": elapsed,
        "prediction_path": str(prediction_path),
    }


def run_full_scene(args) -> Dict[str, Any]:
    """Run exactly one fixed full train/dev/test configuration for one scene."""

    output_dir = ensure_empty_output_dir(args.artifact_dir)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    scene_id = getattr(args, "scene_id", "conll2003")
    if scene_id not in EXPECTED_COUNTS:
        raise ValueError(f"no expected full-split counts registered for scene {scene_id!r}")
    scene = next(item for item in config["scenes"] if item["scene_id"] == scene_id)
    train_path = Path(scene["train_path"])
    dev_path = Path(scene.get("dev_path", train_path.with_name("val.jsonl")))
    test_path = Path(scene.get("test_path", train_path.with_name("test.jsonl")))
    model_name = config.get("model_name", args.model_name)
    dtype = config.get("torch_dtype", args.torch_dtype)
    local_files_only = bool(config.get("local_files_only", args.local_files_only))
    if dtype != "bfloat16":
        raise ValueError(f"full run requires bfloat16, got {dtype!r}")
    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("full run requires a CUDA device and --device cuda")

    run_config: Dict[str, Any] = {
        "source_config_path": str(Path(args.config)),
        "source_config": config,
        "model_name": model_name,
        "scene_id": scene_id,
        "train_path": str(train_path),
        "dev_path": str(dev_path),
        "test_path": str(test_path),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.grad_accum_steps,
        "learning_rate": args.lr,
        "seed": args.seed,
        "max_length": args.max_length,
        "requested_max_new_tokens": args.max_new_tokens,
        "local_files_only": local_files_only,
        "torch_dtype": dtype,
        "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "command": f"{shlex.quote(sys.executable)} -m scfc_lora.cli " + " ".join(shlex.quote(item) for item in sys.argv[1:]),
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")

    train_examples = load_examples(train_path, scene_id)
    dev_examples = load_examples(dev_path, scene_id)
    test_examples = load_examples(test_path, scene_id)
    run_config["loaded_train_samples"] = len(train_examples)
    run_config["loaded_dev_samples"] = len(dev_examples)
    run_config["loaded_test_samples"] = len(test_examples)
    (output_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")

    extractor = GenerativeLoRAExtractor(
        model_name=model_name,
        device=args.device,
        torch_dtype=dtype,
        local_files_only=local_files_only,
        lora_r=config.get("lora_r", 8),
    )
    schema_types = SchemaRegistry.load(config["schema_registry"]).require(scene_id).entity_types
    features = []
    skipped: List[Dict[str, str]] = []
    for example in train_examples:
        try:
            features.append(build_features(example, extractor.tokenizer, schema_types, max_length=args.max_length))
        except SampleTooLong as exc:
            skipped.append({"example_id": example.example_id, "reason": str(exc)})
    max_target_tokens = max((int(row["target_length"]) for row in features), default=0)
    max_new_tokens = max(args.max_new_tokens, max_target_tokens + 8)
    run_config.update(
        {
            "schema_entity_types": schema_types,
            "train_features": len(features),
            "train_skipped": len(skipped),
            "train_skip_reasons": skipped[:20],
            "max_train_target_tokens": max_target_tokens,
            "effective_max_new_tokens": max_new_tokens,
        }
    )
    prompt_text = build_prompt(train_examples[0].text, schema_types) if train_examples else ""
    (output_dir / "prompt_template.txt").write_text(prompt_text, encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    source_files = [repo_root / "scfc_lora/generative.py", repo_root / "scfc_lora/generative_full.py"]
    run_config.update(
        {
            "prompt_text": prompt_text,
            "prompt_example_id": train_examples[0].example_id if train_examples else None,
            "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest() if prompt_text else None,
            "source_sha256": {
                str(source_file.relative_to(repo_root)): hashlib.sha256(source_file.read_bytes()).hexdigest()
                for source_file in source_files
            },
        }
    )
    (output_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")
    expected = EXPECTED_COUNTS[scene_id]
    if (len(train_examples) != expected["train"] or len(dev_examples) != expected["dev"] or len(test_examples) != expected["test"]):
        report = {
            "status": "incomplete_count_mismatch",
            "model_name": model_name,
            "train_samples": len(train_examples),
            "dev_samples": len(dev_examples),
            "test_samples": len(test_examples),
            "expected_train_samples": expected["train"],
            "expected_dev_samples": expected["dev"],
            "expected_test_samples": expected["test"],
            "train_skipped": len(skipped),
        }
        _write_report(output_dir / "REPORT.md", report)
        raise RuntimeError(json.dumps(report))

    train_metrics = extractor.train_features(
        features,
        output_dir / "adapter",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        grad_accum_steps=args.grad_accum_steps,
        log_path=output_dir / "train.log",
        progress_interval=args.progress_interval,
    )
    (output_dir / "train_metrics.json").write_text(
        json.dumps({**train_metrics, "skipped_samples": len(skipped), "skip_reasons": skipped}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    run_config["train_metrics"] = train_metrics
    (output_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")

    del extractor
    gc.collect()
    torch.cuda.empty_cache()
    reloaded = GenerativeLoRAExtractor(
        model_name=model_name,
        device=args.device,
        torch_dtype=dtype,
        local_files_only=local_files_only,
        lora_r=config.get("lora_r", 8),
    )
    model = reloaded.load_adapter(output_dir / "adapter")

    dev_metrics = _evaluate_split(
        reloaded,
        model,
        dev_examples,
        schema_types,
        max_new_tokens,
        args.eval_batch_size,
        output_dir / "dev_predictions.jsonl",
        "dev",
    )
    test_metrics = _evaluate_split(
        reloaded,
        model,
        test_examples,
        schema_types,
        max_new_tokens,
        args.eval_batch_size,
        output_dir / "test_predictions.jsonl",
        "test",
    )

    evaluation = {
        "status": "complete" if not skipped else "incomplete_skipped_train_samples",
        "model_name": model_name,
        "scene_id": scene_id,
        "train_samples": len(train_examples),
        "train_used_samples": len(features),
        "train_skipped": len(skipped),
        "dev_samples": len(dev_examples),
        "test_samples": len(test_examples),
        "train_elapsed_seconds": train_metrics["elapsed_seconds"],
        "mean_train_loss": train_metrics["mean_train_loss"],
        "trainable_parameter_count": train_metrics["trainable_parameter_count"],
        "total_parameter_count": train_metrics["total_parameter_count"],
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.grad_accum_steps,
        "seed": args.seed,
        "max_new_tokens": max_new_tokens,
        "adapter_dir": str(output_dir / "adapter"),
        "dev": dev_metrics,
        "test": test_metrics,
    }
    (output_dir / "evaluation.json").write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(output_dir / "REPORT.md", evaluation)
    return evaluation


# Backward-compatible entry point used by the historical CoNLL CLI.
run_full_conll = run_full_scene

