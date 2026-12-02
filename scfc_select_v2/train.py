"""Frozen v2 training: no-skip independent LoRA with chunked completion loss."""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from scfc_lora.generative import SampleTooLong, collate_features
from scfc_lora.generative_span import SpanGenerativeLoRAExtractor, build_span_features
from scfc_lora.independent_lora import (
    DATA_VERSION,
    PROMPT_VERSION,
    IndependentConfig,
    build_model,
    ensure_empty_dir,
    evaluate,
    load_scene,
    schema_types,
    set_seed,
    trainable_parameter_count,
)
from scfc_lora.span_data import SpanExample, has_overlap
from scfc_lora.span_prompt import PROMPT_TEMPLATE

from .lora_io import copy_adapter
from .paths import SCENES, write_json

LOSS_CHUNK = int(os.environ.get("V2_LOSS_CHUNK", "256"))


class _ChunkCrossEntropy(torch.nn.Module):
    def __init__(self, lm_head: torch.nn.Module) -> None:
        super().__init__()
        self.lm_head = lm_head

    def forward(self, hidden: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden).float()
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )


def chunked_completion_loss(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                            labels: torch.Tensor, *, chunk: int = LOSS_CHUNK) -> torch.Tensor:
    """Numerically equivalent to causal-LM completion-only cross entropy."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    criterion = _ChunkCrossEntropy(base.lm_head)
    length = hidden.shape[1]
    total = torch.zeros((), device=hidden.device, dtype=torch.float32)
    count = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for start in range(0, length - 1, chunk):
        end = min(start + chunk, length - 1)
        target = labels[:, start + 1 : end + 1]
        valid = target != -100
        if not bool(valid.any()):
            continue
        total = total + checkpoint(criterion, hidden[:, start:end], target, use_reentrant=False)
        count = count + valid.sum()
    return total / count.clamp_min(1)


def build_features_no_skip(
    examples: Sequence[SpanExample], tokenizer: Any, max_length: int
) -> list[dict[str, Any]]:
    features: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for example in examples:
        try:
            features.append(build_span_features(example, tokenizer, max_length))
        except SampleTooLong as exc:
            skipped.append({"example_id": example.example_id, "reason": str(exc)})
    if skipped:
        raise RuntimeError(f"{len(skipped)} over-length training samples; v2 forbids skips: {skipped[:3]}")
    return features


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
    base = model.get_base_model()
    base.config.use_cache = False
    base.model.gradient_checkpointing_enable()
    # Gradient checkpointing needs an input that requires grad; PEFT supplies the
    # standard embedding hook for this.  Without it the checkpointed loss has no
    # grad_fn even though LoRA parameters are trainable.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:
        base.enable_input_require_grads()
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
                loss = chunked_completion_loss(
                    model, batch["input_ids"], batch["attention_mask"], batch["labels"]
                )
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
            checkpoint_dir = output / f"checkpoint-epoch{epoch}"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(checkpoint_dir)
            model.eval()
            base.config.use_cache = True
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
            base.config.use_cache = False
            score = float(dev_metrics.get("span_multiset", {}).get("f1", 0.0))
            raw_improved = score > best_raw
            sig_improved = score > best_sig + config.min_delta
            if raw_improved:
                best_raw = score
                if best_dir.exists():
                    shutil.rmtree(best_dir)
                shutil.copytree(checkpoint_dir, best_dir)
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
        "loss_implementation": "chunked_lm_head_cross_entropy_256_gradient_checkpointing",
        "epoch_rows": epoch_rows,
    }
    return metrics, best_dir, epoch_rows


def _data_hashes(scene_id: str) -> dict[str, str]:
    import hashlib

    return {
        split: hashlib.sha256(Path(SCENES[scene_id][split]).read_bytes()).hexdigest()
        for split in ("train", "dev", "test")
    }


def run_independent(
    scene_id: str,
    artifact_dir: Path,
    config: IndependentConfig,
    *,
    run_id: str,
    dependency_closure: Mapping[str, str] | None = None,
    reuse_adapter: str | Path | None = None,
    no_test: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    ensure_empty_dir(artifact_dir)
    set_seed(config.seed)
    train_examples, dev_examples, test_examples = load_scene(scene_id, limit)
    types = schema_types(scene_id)
    max_new = int(SCENES[scene_id]["max_new_tokens"])
    run_config = {
        "run_id": run_id,
        "method": "independent_lora",
        "scene_id": scene_id,
        "seed": config.seed,
        "config": asdict(config),
        "data_version": DATA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "prompt_template": PROMPT_TEMPLATE,
        "prompt_sha256": "2c1ae1756f9e45f4c19613db4584558e4a29243109888253a968e9495fed3b7a",
        "schema_entity_types": types,
        "schema_in_prompt": False,
        "data_paths": dict(SCENES[scene_id]),
        "data_sha256": _data_hashes(scene_id),
        "train_samples": len(train_examples),
        "dev_samples": len(dev_examples),
        "test_samples": len(test_examples),
        "train_skipped": 0,
        "no_skip_policy": True,
        "effective_max_new_tokens": max_new,
        "dependency_closure": dict(dependency_closure or {}),
        "model_name": config.model_name,
        "adapter_source": str(reuse_adapter) if reuse_adapter else "trained_in_this_run",
        "reused_adapter_caveat": (
            "Adapter weights were trained under the superseded v1 goal with concurrent jobs; "
            "v2 re-evaluates dev and audits under a new run_id. conll2003/fewnerd v1 adapters "
            "are excluded because of train skips."
        ) if reuse_adapter else None,
        "test_policy": "test deferred until SCFC-Select v2 parameters are frozen",
    }
    if limit is not None:
        run_config["smoke_limit"] = int(limit)
        run_config["smoke_not_for_quality_claims"] = True
    write_json(artifact_dir / "run_config.json", run_config)
    (artifact_dir / "prompt_template.txt").write_text(PROMPT_TEMPLATE, encoding="utf-8")
    if reuse_adapter is not None:
        best_dir = copy_adapter(reuse_adapter, artifact_dir / "best_adapter")
        train_metrics = {"reused": True, "source": str(reuse_adapter), "epochs_run": None}
        write_json(artifact_dir / "train_metrics.json", train_metrics)
    else:
        extractor = SpanGenerativeLoRAExtractor(
            config.model_name, "cuda", config.torch_dtype, config.local_files_only,
            lora_r=config.lora_r, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
        )
        features = build_features_no_skip(train_examples, extractor.tokenizer, SCENES[scene_id]["max_length"])
        run_config["train_used_samples"] = len(features)
        run_config["train_prompt_target_max_tokens"] = max(
            len(feature["input_ids"]) for feature in features
        )
        write_json(artifact_dir / "run_config.json", run_config)
        train_metrics, best_dir, _ = train(
            extractor, features, dev_examples, types, artifact_dir, config, max_new
        )
        del extractor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        write_json(artifact_dir / "train_metrics.json", train_metrics)
    reloaded = SpanGenerativeLoRAExtractor(
        config.model_name, "cuda", config.torch_dtype, config.local_files_only,
        lora_r=config.lora_r, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
    )
    model = reloaded.load_adapter(best_dir)
    dev = evaluate(
        reloaded, model, dev_examples, types, max_new, config.eval_batch_size,
        artifact_dir / "dev_predictions.jsonl", "dev",
    )
    test = None
    if not no_test:
        test = evaluate(
            reloaded, model, test_examples, types, max_new, config.eval_batch_size,
            artifact_dir / "test_predictions.jsonl", "test",
        )
    deployment_bytes = sum(
        path.stat().st_size for path in best_dir.glob("*") if path.is_file() and path.name != "README.md"
    )
    audit_bytes = sum(
        path.stat().st_size for path in artifact_dir.rglob("*") if path.is_file()
    ) - deployment_bytes
    evaluation = {
        "status": "complete_dev_only_no_test" if no_test else "complete",
        "run_id": run_id,
        "method": "independent_lora",
        "scene_id": scene_id,
        "seed": config.seed,
        "train_samples": len(train_examples),
        "train_used_samples": len(train_examples),
        "train_skipped": 0,
        "dev_samples": len(dev_examples),
        "test_samples": len(test_examples),
        "effective_max_new_tokens": max_new,
        "best_adapter": str(best_dir),
        "train": train_metrics,
        "dev": dev,
        "test": test,
        "dependency_closure": dict(dependency_closure or {}),
        "data_version": DATA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "test_deferred": no_test,
        "costs": {
            "deployment_persistent_bytes": deployment_bytes,
            "deployment_note": "BF16 LoRA adapter weights + adapter config; base model and tokenizer shared",
            "audit_bytes": audit_bytes,
            "audit_note": "training checkpoints, dev predictions, logs, configs; excluded from online deployment",
        },
    }
    write_json(artifact_dir / "evaluation.json", evaluation)
    return evaluation
