"""Command line entry points for the Level-0 prototype."""

from __future__ import annotations

import argparse
import hashlib
import json
import gc
import os
import shlex
import sys
from pathlib import Path

from .data import load_examples
from .metrics import aggregate_scores, gold_entities
from .model import IndependentSceneModel
from .router import PromptFreeRouter
from .schema import SchemaRegistry


def generative_smoke(args):
    """Run the isolated single-scene causal-LM LoRA smoke path."""
    from .generative import GenerativeLoRAExtractor, SampleTooLong, build_features, build_prompt, build_target, parse_entity_json

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    scenes = {scene["scene_id"]: scene for scene in config["scenes"]}
    scene_id = args.scene_id or next(iter(scenes))
    if scene_id not in scenes:
        raise KeyError(f"scene {scene_id!r} is not present in {args.config}")
    scene = scenes[scene_id]
    schema_types = SchemaRegistry.load(config["schema_registry"]).require(scene_id).entity_types
    examples = load_examples(scene["train_path"], scene_id, args.limit)
    output_dir = Path(args.artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_name = config.get("model_name", args.model_name)
    local_files_only = bool(config.get("local_files_only", args.local_files_only))
    torch_dtype = config.get("torch_dtype", args.torch_dtype)
    prompt_text = build_prompt(examples[0].text, schema_types) if examples else ""
    repo_root = Path(__file__).resolve().parents[1]
    source_files = [repo_root / "scfc_lora/generative.py", repo_root / "scfc_lora/generative_full.py"]
    run_config = {
        "command": f"{shlex.quote(sys.executable)} -m scfc_lora.cli " + " ".join(shlex.quote(item) for item in sys.argv[1:]),
        "config_path": str(Path(args.config)),
        "model_name": model_name,
        "scene_id": scene_id,
        "schema_entity_types": schema_types,
        "train_path": scene["train_path"],
        "limit": args.limit,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "lora_r": config.get("lora_r", args.lora_r),
        "local_files_only": local_files_only,
        "torch_dtype": torch_dtype,
        "device": args.device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "prompt_text": prompt_text,
        "prompt_example_id": examples[0].example_id if examples else None,
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest() if prompt_text else None,
        "source_sha256": {
            str(source_file.relative_to(repo_root)): hashlib.sha256(source_file.read_bytes()).hexdigest()
            for source_file in source_files
        },
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")

    extractor = GenerativeLoRAExtractor(
        model_name,
        device=args.device,
        local_files_only=local_files_only,
        torch_dtype=torch_dtype,
        lora_r=run_config["lora_r"],
    )
    usable_examples = []
    skipped = 0
    for example in examples:
        try:
            build_features(example, extractor.tokenizer, schema_types, max_length=args.max_length)
        except SampleTooLong:
            skipped += 1
        else:
            usable_examples.append(example)
    if not usable_examples:
        report = {"status": "no_records_after_length_filter", "loaded_samples": len(examples), "skipped_samples": skipped, **run_config}
        (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise RuntimeError("all smoke samples were skipped because the complete sequence exceeded max_length")

    artifact = extractor.train(
        usable_examples,
        output_dir / "adapter",
        schema_types,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        seed=args.seed,
    )
    sample_text = usable_examples[0].text
    before = extractor.generate_text(extractor.model, sample_text, schema_types, args.max_new_tokens)
    adapter_dir = output_dir / "adapter"
    del extractor
    gc.collect()
    if __import__("torch").cuda.is_available():
        __import__("torch").cuda.empty_cache()
    reloaded = GenerativeLoRAExtractor(
        model_name,
        device=args.device,
        local_files_only=local_files_only,
        torch_dtype=torch_dtype,
        lora_r=run_config["lora_r"],
    )
    reloaded_model = reloaded.load_adapter(adapter_dir)
    after = reloaded.generate_text(reloaded_model, sample_text, schema_types, args.max_new_tokens)
    parsed = {}
    for label, raw in (("before_reload", before), ("after_reload", after)):
        try:
            parsed[label] = {"ok": True, "entities": parse_entity_json(raw)}
        except ValueError as exc:
            parsed[label] = {"ok": False, "error": str(exc)}
    generations = {
        "input_text": sample_text,
        "target_json": build_target(usable_examples[0]),
        "before_reload_raw": before,
        "after_reload_raw": after,
        "deterministic_match": before == after,
        "parsed": parsed,
    }
    (output_dir / "raw_generations.json").write_text(json.dumps(generations, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {
        "status": "ok",
        "loaded_samples": len(examples),
        "trainable_samples": len(usable_examples),
        "skipped_samples": skipped,
        "training": {"epochs": artifact.epochs, "seed": artifact.seed},
        "adapter_dir": str(adapter_dir),
        "save_success": Path(adapter_dir, "adapter_model.safetensors").exists() or Path(adapter_dir, "adapter_model.bin").exists(),
        "reload_success": True,
        "deterministic_match": before == after,
        **run_config,
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(output_dir / "report.json"), "raw_generations": str(output_dir / "raw_generations.json"), **report}, ensure_ascii=False, indent=2))


def generative_conll_full(args):
    """Run the historical full CoNLL2003 Schema-conditioned experiment."""
    from .generative_full import run_full_scene

    try:
        result = run_full_scene(args)
    except FileExistsError:
        raise
    except Exception as exc:
        output_dir = Path(args.artifact_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "REPORT.md"
        report_path.write_text(
            "# Full CoNLL2003 Schema-conditioned train/dev/test run\n\n"
            "- Status: `incomplete`\n"
            f"- Error: `{type(exc).__name__}: {exc}`\n",
            encoding="utf-8",
        )
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2))


def generative_scene_full(args):
    """Run one registered scene with the frozen generative configuration."""
    from .generative_full import run_full_scene

    try:
        result = run_full_scene(args)
    except FileExistsError:
        raise
    except Exception as exc:
        output_dir = Path(args.artifact_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "REPORT.md").write_text(
            f"# Full {args.scene_id} Schema-conditioned train/dev/test run\n\n"
            "- Status: `incomplete`\n"
            f"- Error: `{type(exc).__name__}: {exc}`\n",
            encoding="utf-8",
        )
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _make_model(args):
    return IndependentSceneModel(
        model_name=args.model_name,
        backend=args.backend,
        device=args.device,
        max_length=args.max_length,
        lora_r=args.lora_r,
        local_files_only=args.local_files_only,
        torch_dtype=args.torch_dtype,
    )


def train_suite(args):
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    registry = SchemaRegistry.load(config["schema_registry"])
    model = IndependentSceneModel(
        model_name=config.get("model_name", args.model_name),
        backend=config.get("backend", args.backend),
        device=config.get("device", args.device),
        max_length=config.get("max_length", args.max_length),
        lora_r=config.get("lora_r", args.lora_r),
        local_files_only=config.get("local_files_only", args.local_files_only),
        torch_dtype=config.get("torch_dtype", args.torch_dtype),
    )
    router = PromptFreeRouter(model)
    for scene in config["scenes"]:
        schema = registry.require(scene["scene_id"])
        examples = load_examples(scene["train_path"], scene["scene_id"], scene.get("limit"))
        artifact = model.train_scene(
            scene["scene_id"],
            schema,
            examples,
            args.artifact_dir,
            epochs=scene.get("epochs", args.epochs),
            batch_size=scene.get("batch_size", args.batch_size),
            lr=scene.get("lr", args.lr),
            seed=scene.get("seed", args.seed),
        )
        router.add(artifact)
    router.save(Path(args.artifact_dir) / "router.json")
    if args.eval:
        evaluate_suite(config, model, router, args)
    print(json.dumps({"router": str(Path(args.artifact_dir) / "router.json"), "scenes": sorted(router.artifacts)}, ensure_ascii=False, indent=2))


def evaluate_suite(config, model, router, args):
    """Evaluate full test splits with oracle and prompt-free routing."""
    import time

    per_scene = {}
    oracle_rows = []
    routed_rows = []
    route_correct = 0
    route_total = 0
    start_time = time.time()
    for scene in config["scenes"]:
        scene_id = scene["scene_id"]
        artifact = router.artifacts[scene_id]
        test_path = scene.get("test_path")
        if not test_path:
            continue
        examples = load_examples(test_path, scene_id, scene.get("test_limit"))
        scene_model = model._load_model(artifact)
        oracle_pairs = []
        routed_pairs = []
        model_cache = {scene_id: scene_model}
        for begin in range(0, len(examples), args.eval_batch_size):
            batch_examples = examples[begin : begin + args.eval_batch_size]
            texts = [example.text for example in batch_examples]
            oracle_predictions = model.predict_entities_batch(texts, artifact, scene_model)
            route_candidates = router.route_batch(texts, top_k=1)
            routed_groups = {}
            for index, candidates in enumerate(route_candidates):
                chosen = candidates[0][0]
                routed_groups.setdefault(chosen, []).append(index)
                route_total += 1
                route_correct += int(chosen == scene_id)
            routed_predictions = [None] * len(batch_examples)
            for chosen, indices in routed_groups.items():
                routed_artifact = router.artifacts[chosen]
                routed_model = model_cache.get(chosen)
                if routed_model is None:
                    routed_model = model._load_model(routed_artifact)
                    model_cache[chosen] = routed_model
                group_preds = model.predict_entities_batch([texts[i] for i in indices], routed_artifact, routed_model)
                for index, prediction in zip(indices, group_preds):
                    routed_predictions[index] = prediction
            for example, prediction, routed_prediction in zip(batch_examples, oracle_predictions, routed_predictions):
                gold = gold_entities(example)
                oracle_pairs.append((gold, prediction))
                oracle_rows.append((gold, prediction))
                routed_pairs.append((gold, routed_prediction))
                routed_rows.append((gold, routed_prediction))
        per_scene[scene_id] = {
            "test_examples": len(examples),
            "oracle_f1": aggregate_scores(oracle_pairs),
            "prompt_free_routed_f1": aggregate_scores(routed_pairs),
        }
    report = {
        "setting": "Level 0 independent scene LoRA, full train split, test split evaluation",
        "formal_comparison": False,
        "route_accuracy": route_correct / route_total if route_total else 0.0,
        "route_correct": route_correct,
        "route_total": route_total,
        "oracle_macro_f1": sum(v["oracle_f1"]["f1"] for v in per_scene.values()) / max(1, len(per_scene)),
        "prompt_free_macro_f1": sum(v["prompt_free_routed_f1"]["f1"] for v in per_scene.values()) / max(1, len(per_scene)),
        "oracle_micro": aggregate_scores(oracle_rows),
        "prompt_free_micro": aggregate_scores(routed_rows),
        "per_scene": per_scene,
        "elapsed_seconds": time.time() - start_time,
    }
    output = Path(args.artifact_dir) / "evaluation.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def infer(args):
    model = _make_model(args)
    router = PromptFreeRouter.load(args.router, model)
    result = router.infer(args.text, top_k=args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description="Level-0 independent-scene LoRA pipeline")
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--backend", choices=["hf", "hash"], default="hf")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--torch-dtype", choices=["float32", "float16", "bfloat16", "auto"], default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train-suite", help="train independent adapters and save a router")
    train.add_argument("--config", required=True)
    train.add_argument("--artifact-dir", default="artifacts/level0")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--lr", type=float, default=2e-4)
    train.add_argument("--seed", type=int, default=13)
    train.add_argument("--eval", action="store_true", help="evaluate configured test splits after training")
    train.add_argument("--eval-batch-size", type=int, default=32)
    train.set_defaults(func=train_suite)
    run = sub.add_parser("infer", help="route raw text and run external-schema extraction")
    run.add_argument("--router", required=True)
    run.add_argument("--text", required=True)
    run.add_argument("--top-k", type=int, default=1)
    run.set_defaults(func=infer)
    generative = sub.add_parser("generative-smoke", help="train and reload a minimal generative LoRA adapter")
    generative.add_argument("--config", required=True)
    generative.add_argument("--scene-id", default=None)
    generative.add_argument("--artifact-dir", default="artifacts/generative_smoke")
    generative.add_argument("--limit", type=int, default=16)
    generative.add_argument("--epochs", type=int, default=1)
    generative.add_argument("--batch-size", type=int, default=1)
    generative.add_argument("--lr", type=float, default=2e-4)
    generative.add_argument("--seed", type=int, default=13)
    generative.add_argument("--max-length", type=int, default=512)
    generative.add_argument("--max-new-tokens", type=int, default=128)
    generative.set_defaults(func=generative_smoke)
    full = sub.add_parser("generative-conll-full", help="full CoNLL2003 Schema-conditioned train/dev/test run")
    full.add_argument("--config", default="configs/level0_llama3_3epoch_bf16.json")
    full.add_argument("--artifact-dir", default="artifacts/generative_conll2003_full_epoch1_seed13")
    full.add_argument("--epochs", type=int, default=3)
    full.add_argument("--batch-size", type=int, default=8)
    full.add_argument("--eval-batch-size", type=int, default=8)
    full.add_argument("--grad-accum-steps", type=int, default=1)
    full.add_argument("--lr", type=float, default=2e-4)
    full.add_argument("--seed", type=int, default=13)
    full.add_argument("--max-length", type=int, default=512)
    full.add_argument("--max-new-tokens", type=int, default=128)
    full.add_argument("--progress-interval", type=int, default=100)
    full.set_defaults(func=generative_conll_full)
    scene_full = sub.add_parser("generative-scene-full", help="full registered-scene Schema-conditioned train/dev/test run")
    scene_full.add_argument("--config", default="configs/level0_llama3_3epoch_bf16.json")
    scene_full.add_argument("--scene-id", required=True)
    scene_full.add_argument("--artifact-dir", required=True)
    scene_full.add_argument("--epochs", type=int, default=3)
    scene_full.add_argument("--batch-size", type=int, default=8)
    scene_full.add_argument("--eval-batch-size", type=int, default=32)
    scene_full.add_argument("--grad-accum-steps", type=int, default=1)
    scene_full.add_argument("--lr", type=float, default=2e-4)
    scene_full.add_argument("--seed", type=int, default=13)
    scene_full.add_argument("--max-length", type=int, default=512)
    scene_full.add_argument("--max-new-tokens", type=int, default=128)
    scene_full.add_argument("--progress-interval", type=int, default=100)
    scene_full.set_defaults(func=generative_scene_full)
    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
