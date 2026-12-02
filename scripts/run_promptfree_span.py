#!/usr/bin/env python3
"""Train/evaluate one independent Prompt-free span LoRA run."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from scfc_lora.generative import SampleTooLong, collate_features
from scfc_lora.generative_span import SpanGenerativeLoRAExtractor, build_span_features
from scfc_lora.schema import SchemaRegistry
from scfc_lora.span_data import SpanExample, gold_entities, has_overlap, load_span_examples
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.span_prompt import PROMPT_TEMPLATE, build_span_prompt, parse_span_json


SCENES = {
    "conll2003": ("data_repaired/normalized/conll2003/train.jsonl", "data_repaired/normalized/conll2003/val.jsonl", "data_repaired/normalized/conll2003/test.jsonl"),
    "scierc": ("data_repaired/normalized/scierc/train.jsonl", "data_repaired/normalized/scierc/val.jsonl", "data_repaired/normalized/scierc/test.jsonl"),
    "wnut17": ("data_repaired/normalized/wnut17/train.jsonl", "data_repaired/normalized/wnut17/val.jsonl", "data_repaired/normalized/wnut17/test.jsonl"),
    "fewnerd": ("data_repaired/normalized/fewnerd/train.jsonl", "data_repaired/normalized/fewnerd/val.jsonl", "data_repaired/normalized/fewnerd/test.jsonl"),
}


def ensure_empty(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"non-empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _evaluate(extractor: SpanGenerativeLoRAExtractor, model: Any, examples: list[SpanExample], schema_types: list[str], max_new_tokens: int, batch_size: int, output: Path, split: str) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with output.open("w", encoding="utf-8") as handle:
        for begin in range(0, len(examples), batch_size):
            batch = examples[begin : begin + batch_size]
            generated = extractor.generate_batch_texts(model, [e.text for e in batch], max_new_tokens=max_new_tokens)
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
                    "schema_types": schema_types,
                    "generated_tokens": generation["generated_tokens"],
                    "hit_max_new_tokens": generation["hit_max_new_tokens"],
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if begin == 0 or (begin + batch_size) % max(batch_size * 10, 1) == 0:
                print(json.dumps({"split": split, "processed": min(begin + len(batch), len(examples))}), flush=True)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = compute_span_metrics(rows, schema_types)
    metrics.update({
        "split": split,
        "evaluated_samples": len(rows),
        "eval_elapsed_seconds": time.perf_counter() - start,
        "prediction_path": str(output),
        "max_new_tokens": max_new_tokens,
    })
    return metrics


def _train(extractor: SpanGenerativeLoRAExtractor, features: list[dict[str, Any]], dev_examples: list[SpanExample], schema_types: list[str], output: Path, args: argparse.Namespace, max_new_tokens: int) -> tuple[dict[str, Any], Path, list[dict[str, Any]]]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = extractor.new_model()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    log = (output / "train.log").open("w", encoding="utf-8")
    epoch_rows: list[dict[str, Any]] = []
    best_raw = float("-inf")
    best_sig = float("-inf")
    patience_left = args.patience
    best_dir = output / "best_adapter"
    start = time.perf_counter()
    try:
        for epoch in range(1, args.max_epochs + 1):
            model.train()
            order = list(range(len(features)))
            random.shuffle(order)
            losses: list[float] = []
            optimizer.zero_grad(set_to_none=True)
            for begin in range(0, len(order), args.batch_size):
                rows = [features[i] for i in order[begin : begin + args.batch_size]]
                batch = {k: v.to(extractor.device) for k, v in collate_features(rows, extractor.tokenizer.pad_token_id).items()}
                loss = model(**batch).loss
                losses.append(float(loss.detach().cpu()))
                (loss / args.grad_accum_steps).backward()
                if ((begin // args.batch_size + 1) % args.grad_accum_steps == 0) or begin + args.batch_size >= len(order):
                    optimizer.step(); optimizer.zero_grad(set_to_none=True)
                log.write(json.dumps({"epoch": epoch, "batch": begin // args.batch_size, "loss": losses[-1]}) + "\n"); log.flush()
            checkpoint = output / f"checkpoint-epoch{epoch}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(checkpoint); extractor.tokenizer.save_pretrained(checkpoint)
            extractor.model = model.eval()
            dev_metrics = _evaluate(extractor, model, dev_examples, schema_types, max_new_tokens, args.eval_batch_size, output / f"dev_epoch{epoch}.jsonl", "dev") if dev_examples else {"span_multiset": {"f1": 0.0}}
            score = float(dev_metrics.get("span_multiset", {}).get("f1", 0.0))
            raw_improved = score > best_raw
            sig_improved = score > best_sig + args.min_delta
            if raw_improved:
                best_raw = score
                if best_dir.exists(): shutil.rmtree(best_dir)
                shutil.copytree(checkpoint, best_dir)
            if sig_improved:
                best_sig = score; patience_left = args.patience
            elif epoch >= args.min_epochs:
                patience_left -= 1
            record = {"epoch": epoch, "mean_loss": sum(losses) / max(len(losses), 1), "dev_f1": score, "best_raw_score": best_raw, "best_significant_score": best_sig, "patience_left": patience_left}
            epoch_rows.append(record)
            print(json.dumps(record), flush=True)
            if epoch >= args.min_epochs and patience_left <= 0:
                break
    finally:
        log.close()
    if not best_dir.exists():
        shutil.copytree(output / f"checkpoint-epoch{epoch_rows[-1]['epoch']}", best_dir)
    metrics = {"epochs_run": len(epoch_rows), "mean_train_loss": sum(r["mean_loss"] for r in epoch_rows) / len(epoch_rows), "elapsed_seconds": time.perf_counter() - start, "trainable_parameter_count": sum(p.numel() for p in trainable), "total_parameter_count": sum(p.numel() for p in model.parameters()), "epoch_rows": epoch_rows}
    return metrics, best_dir, epoch_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-id", required=True, choices=sorted(SCENES))
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="/home/kanghouyu/models/Llama-3.2-1B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-epochs", type=int, default=3)
    parser.add_argument("--min-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=0.0005)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-overlap", action="store_true", help="for the stage-1 smoke, include a nested/overlapping SciERC example")
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--allow-skipped", action="store_true", help="run with explicitly recorded over-length train skips")
    args = parser.parse_args()
    ensure_empty(args.artifact_dir)
    train_path, dev_path, test_path = SCENES[args.scene_id]
    train = load_span_examples(train_path, args.scene_id, None if args.include_overlap else args.limit)
    dev = load_span_examples(dev_path, args.scene_id, args.limit)
    test = load_span_examples(test_path, args.scene_id, args.limit)
    if args.include_overlap:
        overlap = [example for example in train if has_overlap(example)]
        rest = [example for example in train if not has_overlap(example)]
        train = (overlap + rest)[: args.limit or len(train)]
    registry = SchemaRegistry.load("configs/schemas/level0_registry.json")
    schema_types = registry.require(args.scene_id).entity_types
    extractor = SpanGenerativeLoRAExtractor(args.model_name, args.device, args.torch_dtype, args.local_files_only, lora_r=8, lora_alpha=16, lora_dropout=0.05)
    features, skipped = [], []
    for example in train:
        try: features.append(build_span_features(example, extractor.tokenizer, args.max_length))
        except SampleTooLong as exc: skipped.append({"example_id": example.example_id, "reason": str(exc)})
    max_target = max((x["target_length"] for x in features), default=0)
    max_new = max_target + 8
    prompt_example = build_span_prompt(train[0].text) if train else ""
    run_config = vars(args).copy(); run_config["artifact_dir"] = str(args.artifact_dir); run_config.update({"scene_id": args.scene_id, "train_samples": len(train), "dev_samples": len(dev), "test_samples": len(test), "train_used_samples": len(features), "train_skipped": len(skipped), "effective_max_new_tokens": max_new, "schema_entity_types": schema_types, "prompt_template": PROMPT_TEMPLATE, "prompt_example": prompt_example, "prompt_sha256": hashlib.sha256(PROMPT_TEMPLATE.encode()).hexdigest(), "data_paths": {"train": train_path, "dev": dev_path, "test": test_path}, "overlap_train_examples": sum(has_overlap(e) for e in train)})
    (args.artifact_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.artifact_dir / "prompt_template.txt").write_text(PROMPT_TEMPLATE, encoding="utf-8")
    if skipped and not args.allow_skipped:
        raise RuntimeError(f"training samples skipped: {len(skipped)}")
    train_metrics, best_dir, epoch_rows = _train(extractor, features, dev, schema_types, args.artifact_dir, args, max_new)
    del extractor; torch.cuda.empty_cache()
    reloaded = SpanGenerativeLoRAExtractor(args.model_name, args.device, args.torch_dtype, args.local_files_only, lora_r=8, lora_alpha=16, lora_dropout=0.05)
    model = reloaded.load_adapter(best_dir)
    final_dev = _evaluate(reloaded, model, dev, schema_types, max_new, args.eval_batch_size, args.artifact_dir / "dev_predictions.jsonl", "dev")
    final_test = None if args.no_test else _evaluate(reloaded, model, test, schema_types, max_new, args.eval_batch_size, args.artifact_dir / "test_predictions.jsonl", "test")
    evaluation = {"status": "complete" if not skipped else "complete_with_train_skips", "scene_id": args.scene_id, "train_samples": len(train), "train_used_samples": len(features), "train_skipped": len(skipped), "train_skip_reasons": skipped, "dev_samples": len(dev), "test_samples": len(test), "effective_max_new_tokens": max_new, "best_adapter": str(best_dir), "train": train_metrics, "dev": final_dev, "test": final_test}
    (args.artifact_dir / "evaluation.json").write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.artifact_dir / "train_metrics.json").write_text(json.dumps(train_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(evaluation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
