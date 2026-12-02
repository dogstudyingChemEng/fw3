"""Stage-2 independent Prompt-free span-LoRA baseline.

This module is the method module used by the official independent runs.  It
builds on the locked Stage-1 public modules (span data, prompt, generative
core, metrics) without changing their behaviour.  The frozen protocol is:

* min_epochs = 3, max_epochs = 8, patience = 2, min_delta = 0.0005
* lr = 2e-4, train batch 8, eval batch 32, grad accumulation 1
* LoRA r=8, alpha=16, dropout=0.05 on q_proj/v_proj, BF16
* completion-only loss, greedy generation
* every epoch saves a checkpoint and evaluates complete dev
* best_raw_score selects the checkpoint; best_significant_score resets
  patience only on a significant improvement
* the best checkpoint is reloaded before final dev/test evaluation
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from .generative import SampleTooLong, collate_features
from .generative_span import SpanGenerativeLoRAExtractor, build_span_features
from .schema import SchemaRegistry
from .span_data import SpanExample, gold_entities, load_span_examples
from .span_metrics import compute_span_metrics
from .span_prompt import PROMPT_TEMPLATE, build_span_prompt, parse_span_json

DATA_VERSION = "data_repaired/normalized@2026-11-03"
PROMPT_VERSION = "promptfree-span-v1"
SCENES = {
    "conll2003": (
        "data_repaired/normalized/conll2003/train.jsonl",
        "data_repaired/normalized/conll2003/val.jsonl",
        "data_repaired/normalized/conll2003/test.jsonl",
    ),
    "scierc": (
        "data_repaired/normalized/scierc/train.jsonl",
        "data_repaired/normalized/scierc/val.jsonl",
        "data_repaired/normalized/scierc/test.jsonl",
    ),
    "wnut17": (
        "data_repaired/normalized/wnut17/train.jsonl",
        "data_repaired/normalized/wnut17/val.jsonl",
        "data_repaired/normalized/wnut17/test.jsonl",
    ),
    "fewnerd": (
        "data_repaired/normalized/fewnerd/train.jsonl",
        "data_repaired/normalized/fewnerd/val.jsonl",
        "data_repaired/normalized/fewnerd/test.jsonl",
    ),
}


@dataclass(frozen=True)
class IndependentConfig:
    seed: int = 13
    min_epochs: int = 3
    max_epochs: int = 8
    patience: int = 2
    min_delta: float = 0.0005
    learning_rate: float = 2e-4
    batch_size: int = 8
    eval_batch_size: int = 32
    gradient_accumulation_steps: int = 1
    max_length: int = 512
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    model_name: str = "/home/kanghouyu/models/Llama-3.2-1B"
    torch_dtype: str = "bfloat16"
    local_files_only: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is present in practice
        pass
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_empty_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"non-empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load_scene(scene_id: str, limit: int | None = None) -> tuple[list[SpanExample], list[SpanExample], list[SpanExample]]:
    train_path, dev_path, test_path = SCENES[scene_id]
    return (
        load_span_examples(train_path, scene_id, limit),
        load_span_examples(dev_path, scene_id, limit),
        load_span_examples(test_path, scene_id, limit),
    )


def schema_types(scene_id: str) -> list[str]:
    return SchemaRegistry.load("configs/schemas/level0_registry.json").require(scene_id).entity_types


def build_training_features(
    examples: Sequence[SpanExample], tokenizer: Any, max_length: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    features: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for example in examples:
        try:
            features.append(build_span_features(example, tokenizer, max_length))
        except SampleTooLong as exc:
            skipped.append({"example_id": example.example_id, "reason": str(exc)})
    return features, skipped


def build_model(extractor: SpanGenerativeLoRAExtractor):
    model = extractor.new_model()
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("no trainable LoRA parameters")
    for name, parameter in model.named_parameters():
        if "lora_" not in name and parameter.requires_grad:
            raise RuntimeError(f"non-LoRA parameter is trainable: {name}")
        if "lm_head" in name and parameter.requires_grad:
            raise RuntimeError(f"lm_head is trainable: {name}")
    base_trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n)
    if base_trainable:
        raise RuntimeError("base model parameters are not frozen")
    return model, trainable


def trainable_parameter_count(model: Any) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _consistency(row: dict[str, Any]) -> bool:
    prediction = row.get("parsed_prediction")
    tokens = row.get("tokens") or []
    if not isinstance(prediction, list):
        return True
    for item in prediction:
        try:
            start, end = int(item["start_token"]), int(item["end_token"])
        except (KeyError, TypeError, ValueError):
            return False
        if not (0 <= start < end <= len(tokens)):
            return False
        if " ".join(tokens[start:end]) != str(item.get("text", "")):
            return False
    return True


def evaluate(
    extractor: SpanGenerativeLoRAExtractor,
    model: Any,
    examples: Sequence[SpanExample],
    types: Sequence[str],
    max_new_tokens: int,
    batch_size: int,
    output: Path,
    split: str,
    *,
    progress_every_batches: int = 50,
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    consistent = 0
    with output.open("w", encoding="utf-8") as handle:
        for begin in range(0, len(examples), batch_size):
            batch = examples[begin : begin + batch_size]
            generated = extractor.generate_batch_texts(
                model, [e.text for e in batch], max_new_tokens=max_new_tokens
            )
            for example, generation in zip(batch, generated):
                raw = generation["raw_text"]
                try:
                    json.loads(raw.strip())
                    syntax = True
                except json.JSONDecodeError:
                    syntax = False
                try:
                    parsed = parse_span_json(raw)
                    structure = True
                    parse_error = None
                except ValueError as exc:
                    parsed = None
                    structure = False
                    parse_error = str(exc)
                row = {
                    "split": split,
                    "scene_id": example.scene_id,
                    "example_id": example.example_id,
                    "text": example.text,
                    "tokens": list(example.tokens),
                    "token_count": len(example.tokens),
                    "gold_entities": gold_entities(example),
                    "raw_generation": raw,
                    "parsed_prediction": parsed,
                    "parse_error": parse_error,
                    "json_syntax_valid": syntax,
                    "json_structure_valid": structure,
                    "schema_types": list(types),
                    "generated_tokens": generation["generated_tokens"],
                    "hit_max_new_tokens": generation["hit_max_new_tokens"],
                }
                row["span_text_consistent"] = _consistency(row)
                consistent += int(row["span_text_consistent"])
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            batch_index = begin // batch_size + 1
            if progress_every_batches and batch_index % progress_every_batches == 0:
                print(
                    json.dumps({"split": split, "processed": min(begin + len(batch), len(examples))}),
                    flush=True,
                )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = compute_span_metrics(rows, list(types))
    metrics.update(
        {
            "split": split,
            "evaluated_samples": len(rows),
            "eval_elapsed_seconds": time.perf_counter() - start,
            "prediction_path": str(output),
            "max_new_tokens": max_new_tokens,
            "span_text_consistency_rate": consistent / len(rows) if rows else 0.0,
        }
    )
    return metrics


def train(
    extractor: SpanGenerativeLoRAExtractor,
    features: Sequence[dict[str, Any]],
    dev_examples: Sequence[SpanExample],
    types: Sequence[str],
    output: Path,
    config: IndependentConfig,
    max_new_tokens: int,
    *,
    progress_every_steps: int = 50,
) -> tuple[dict[str, Any], Path, list[dict[str, Any]]]:
    set_seed(config.seed)
    model, trainable = build_model(extractor)
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=config.learning_rate)
    log = (output / "train.log").open("w", encoding="utf-8")
    epoch_rows: list[dict[str, Any]] = []
    best_raw = float("-inf")
    best_sig = float("-inf")
    patience_left = config.patience
    best_dir = output / "best_adapter"
    start = time.perf_counter()
    step = 0
    last_epoch = 0
    try:
        for epoch in range(1, config.max_epochs + 1):
            last_epoch = epoch
            model.train()
            order = list(range(len(features)))
            random.shuffle(order)
            losses: list[float] = []
            epoch_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            for begin in range(0, len(order), config.batch_size):
                rows = [features[i] for i in order[begin : begin + config.batch_size]]
                batch = {
                    key: value.to(extractor.device)
                    for key, value in collate_features(rows, extractor.tokenizer.pad_token_id).items()
                }
                loss = model(**batch).loss
                losses.append(float(loss.detach().cpu()))
                (loss / config.gradient_accumulation_steps).backward()
                step += 1
                if (
                    (begin // config.batch_size + 1) % config.gradient_accumulation_steps == 0
                    or begin + config.batch_size >= len(order)
                ):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if progress_every_steps and step % progress_every_steps == 0:
                    record = {"epoch": epoch, "step": step, "loss": losses[-1]}
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(json.dumps(record), flush=True)
            checkpoint = output / f"checkpoint-epoch{epoch}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(checkpoint)
            model.eval()
            extractor.model = model
            dev_metrics = evaluate(
                extractor,
                model,
                list(dev_examples),
                types,
                max_new_tokens,
                config.eval_batch_size,
                output / f"dev_epoch{epoch}.jsonl",
                "dev",
            )
            score = float(dev_metrics.get("span_multiset", {}).get("f1", 0.0))
            raw_improved = score > best_raw
            sig_improved = score > best_sig + config.min_delta
            if raw_improved:
                best_raw = score
                if best_dir.exists():
                    shutil.rmtree(best_dir)
                shutil.copytree(checkpoint, best_dir)
            if sig_improved:
                best_sig = score
                patience_left = config.patience
            elif epoch >= config.min_epochs:
                patience_left -= 1
            record = {
                "epoch": epoch,
                "mean_loss": sum(losses) / max(len(losses), 1),
                "dev_f1": score,
                "best_raw_score": best_raw,
                "best_significant_score": best_sig,
                "patience_left": patience_left,
                "epoch_seconds": time.perf_counter() - epoch_start,
                "dev_metrics_path": str(output / f"dev_epoch{epoch}.jsonl"),
            }
            epoch_rows.append(record)
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            if epoch >= config.min_epochs and patience_left <= 0:
                break
    finally:
        log.close()
    if not best_dir.exists():
        shutil.copytree(output / f"checkpoint-epoch{last_epoch}", best_dir)
    metrics = {
        "epochs_run": len(epoch_rows),
        "last_epoch": last_epoch,
        "mean_train_loss": sum(r["mean_loss"] for r in epoch_rows) / max(len(epoch_rows), 1),
        "elapsed_seconds": time.perf_counter() - start,
        "trainable_parameter_count": trainable_parameter_count(model),
        "total_parameter_count": sum(p.numel() for p in model.parameters()),
        "optimizer_steps": step,
        "epoch_rows": epoch_rows,
    }
    return metrics, best_dir, epoch_rows


def _tree_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _deployment_bytes(adapter: Path) -> int:
    total = 0
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        candidate = adapter / name
        if candidate.exists():
            total += candidate.stat().st_size
    return total


def cost_record(artifact_dir: Path, best_dir: Path, audit_dir: Path | None = None) -> dict[str, Any]:
    checkpoints = sum(_tree_bytes(p) for p in artifact_dir.glob("checkpoint-epoch*"))
    predictions = sum(_tree_bytes(p) for p in artifact_dir.glob("*_predictions.jsonl"))
    epoch_preds = sum(_tree_bytes(p) for p in artifact_dir.glob("dev_epoch*.jsonl"))
    logs = sum(_tree_bytes(p) for p in artifact_dir.glob("*.log"))
    configs = sum(
        _tree_bytes(p)
        for p in [artifact_dir / "run_config.json", artifact_dir / "evaluation.json", artifact_dir / "train_metrics.json"]
        if p.exists()
    )
    return {
        "deployment_persistent_bytes": _deployment_bytes(best_dir),
        "deployment_note": "final adapter weights + adapter config; base model and tokenizer are shared infrastructure",
        "update_process_bytes": _deployment_bytes(best_dir),
        "update_note": "temporary LoRA is retained as the final adapter; training snapshots are audit artifacts",
        "audit_bytes": checkpoints + predictions + epoch_preds + logs + configs + _tree_bytes(audit_dir) if audit_dir else checkpoints + predictions + epoch_preds + logs + configs,
        "audit_breakdown_bytes": {
            "epoch_checkpoints": checkpoints,
            "final_split_predictions": predictions,
            "per_epoch_dev_predictions": epoch_preds,
            "logs": logs,
            "configs_and_evaluation": configs,
            "independent_audit": _tree_bytes(audit_dir) if audit_dir else 0,
        },
    }


def run_independent(
    scene_id: str,
    artifact_dir: Path,
    config: IndependentConfig,
    *,
    run_id: str,
    dependency_closure: dict[str, str] | None = None,
    limit: int | None = None,
    no_test: bool = False,
    allow_skipped: bool = True,
    audit_dir: Path | None = None,
) -> dict[str, Any]:
    ensure_empty_dir(artifact_dir)
    set_seed(config.seed)
    train_examples, dev_examples, test_examples = load_scene(scene_id, limit)
    types = schema_types(scene_id)
    extractor = SpanGenerativeLoRAExtractor(
        config.model_name,
        "cuda",
        config.torch_dtype,
        config.local_files_only,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
    )
    features, skipped = build_training_features(train_examples, extractor.tokenizer, config.max_length)
    if not features:
        raise RuntimeError("no usable training features")
    if skipped and not allow_skipped:
        raise RuntimeError(f"{len(skipped)} over-length training samples were skipped")
    max_target = max(int(feature["target_length"]) for feature in features)
    max_new = max_target + 8
    run_config = {
        "run_id": run_id,
        "method": "independent_lora",
        "scene_id": scene_id,
        "seed": config.seed,
        "config": asdict(config),
        "data_version": DATA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "prompt_template": PROMPT_TEMPLATE,
        "prompt_sha256": hashlib.sha256(PROMPT_TEMPLATE.encode()).hexdigest(),
        "prompt_example": build_span_prompt(train_examples[0].text) if train_examples else "",
        "schema_entity_types": types,
        "schema_in_prompt": False,
        "data_paths": dict(zip(("train", "dev", "test"), SCENES[scene_id])),
        "data_sha256": {
            split: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for split, path in zip(("train", "dev", "test"), SCENES[scene_id])
        },
        "train_samples": len(train_examples),
        "dev_samples": len(dev_examples),
        "test_samples": len(test_examples),
        "train_used_samples": len(features),
        "train_skipped": len(skipped),
        "train_skip_reasons": skipped,
        "effective_max_new_tokens": max_new,
        "dependency_closure": dependency_closure or {},
        "model_name": config.model_name,
    }
    (artifact_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")
    (artifact_dir / "prompt_template.txt").write_text(PROMPT_TEMPLATE, encoding="utf-8")
    train_metrics, best_dir, epoch_rows = train(
        extractor, features, dev_examples, types, artifact_dir, config, max_new
    )
    del extractor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    reloaded = SpanGenerativeLoRAExtractor(
        config.model_name,
        "cuda",
        config.torch_dtype,
        config.local_files_only,
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
    )
    model = reloaded.load_adapter(best_dir)
    final_dev = evaluate(
        reloaded,
        model,
        dev_examples,
        types,
        max_new,
        config.eval_batch_size,
        artifact_dir / "dev_predictions.jsonl",
        "dev",
    )
    final_test = None
    if not no_test:
        final_test = evaluate(
            reloaded,
            model,
            test_examples,
            types,
            max_new,
            config.eval_batch_size,
            artifact_dir / "test_predictions.jsonl",
            "test",
        )
    best_epoch = min(
        (row["epoch"] for row in epoch_rows if row["best_raw_score"] == max(r["best_raw_score"] for r in epoch_rows)),
        default=0,
    )
    evaluation = {
        "status": "complete" if not skipped else "complete_with_train_skips",
        "run_id": run_id,
        "method": "independent_lora",
        "scene_id": scene_id,
        "seed": config.seed,
        "train_samples": len(train_examples),
        "train_used_samples": len(features),
        "train_skipped": len(skipped),
        "train_skip_reasons": skipped,
        "dev_samples": len(dev_examples),
        "test_samples": len(test_examples),
        "effective_max_new_tokens": max_new,
        "best_adapter": str(best_dir),
        "best_epoch_by_raw_score": best_epoch,
        "train": train_metrics,
        "dev": final_dev,
        "test": final_test,
        "dependency_closure": dependency_closure or {},
        "data_version": DATA_VERSION,
        "prompt_version": PROMPT_VERSION,
    }
    evaluation["costs"] = cost_record(artifact_dir, best_dir, audit_dir)
    (artifact_dir / "evaluation.json").write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
    (artifact_dir / "train_metrics.json").write_text(json.dumps(train_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return evaluation
