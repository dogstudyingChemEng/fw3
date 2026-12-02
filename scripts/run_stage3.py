#!/usr/bin/env python3
"""Stage-3 static joint / static offline simplified baselines (seed 13)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registry_util import append_event, append_run, progress_update, record_failure
from scfc_lora.composed_training import TrainConfig, train_composed
from scfc_lora.independent_lora import DATA_VERSION, PROMPT_VERSION
from scfc_lora.lora_composition import ComposedLM
from scfc_lora.shared_baseline import (
    SCENE_ORDER,
    adapter_delta_bytes,
    build_d002,
    build_d003,
    build_expert_slots,
    build_sequential,
    build_share_static,
    d002_gate_builder,
    d002_state,
    d003_gate_builder,
    d003_state,
    expert_prototype,
    kmerge_offline_experts,
    kmerge_state,
    prototype_cosine,
    sequential_state,
    share_state,
)
from scfc_lora.evaluation_engine import oracle_dev_scores, route_representations
from stage_utils import (
    all_representations,
    combined_features,
    cost_record,
    data_split,
    ensure_empty,
    evaluate_state,
    expert_router_from_prototypes,
    group_max_new,
    load_all_scenes,
    scene_router_from_reps,
    state_manifest,
    tree_bytes,
    types_by_scene,
    write_deployment_adapters,
    write_json,
)

MODEL = "/home/kanghouyu/models/Llama-3.2-1B"
STAGE2_ROOT = Path("artifacts/final_scfc_lora_experiments/stage2_independent")
DEPENDENCY_CLOSURE = {
    "span_data": "1.0.0",
    "prompt": "1.0.0",
    "generative_core": "1.0.0",
    "span_metrics": "1.0.0",
    "independent_lora": "1.0.0",
    "scene_router": "1.0.0",
    "shared_baseline": "1.0.1",
    "lora_composition": "1.0.1",
    "composed_training": "1.0.1",
    "evaluation_engine": "1.0.1",
    "evaluation_audit": "1.0.0",
}
METHODS = ["sequential_static", "d002_static", "d003_static", "kmerge_static", "share_static"]


def adapter_path(scene: str, seed: int, root: Path = STAGE2_ROOT) -> Path:
    return root / f"seed{seed}" / scene / "best_adapter"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--scenes", default=None, help="comma separated subset for validation")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument("--stage2-root", type=Path, default=STAGE2_ROOT)
    args = parser.parse_args()

    scenes = [item.strip() for item in args.scenes.split(",")] if args.scenes else list(SCENE_ORDER["A"])
    if args.validation and args.limit is None:
        args.limit = 24
    ensure_empty(args.artifact_dir)
    run_id = args.run_id or f"stage3_{args.method}_seed{args.seed}"
    if not args.validation:
        record = {
            "run_id": run_id,
            "method": args.method,
            "scene_order": scenes,
            "seed": args.seed,
            "data_version": DATA_VERSION,
            "prompt_version": PROMPT_VERSION,
            "algorithm_version": "0A.1",
            "dependency_closure": DEPENDENCY_CLOSURE,
            "new_or_reuse": "reuses_stage2_adapters" if args.method in {"kmerge_static", "share_static"} else "new",
            "upstream_run_ids": [
                f"stage2_independent_seed{args.seed}_{scene}" for scene in scenes
            ],
            "output_dir": str(args.artifact_dir),
            "mode": "static_joint" if args.method in {"sequential_static", "d002_static", "d003_static"} else "static_offline",
            "enters_main_table": True,
            "status": "started",
        }
        append_run(record)
    start_all = time.perf_counter()
    update_seconds = 0.0
    temporary_bytes = 0
    try:
        composed = ComposedLM.from_pretrained(MODEL, device=args.device, torch_dtype=args.torch_dtype, local_files_only=True)
        payload = load_all_scenes(scenes, composed.tokenizer, limit=args.limit, max_length=512)
        cache_root = Path("artifacts/final_scfc_lora_experiments/shared_assets") if not args.validation else None
        reps = all_representations(composed, payload, scenes, cache_root=cache_root, seed=args.seed)
        scene_router = scene_router_from_reps(reps["train"], scenes)
        scene_router.save(args.artifact_dir / "router.json")
        scene_prototypes = {scene: scene_router.prototypes[scene].tensor for scene in scenes}
        sample_counts = {scene: len(payload["data"][scene]["train"]) for scene in scenes}
        max_new = {scene: payload["max_new"][scene] for scene in scenes}
        types = types_by_scene(payload, scenes)
        dev = data_split(payload, scenes, "dev")
        training_metrics = None
        group_router = scene_router
        shared_atom_bytes = 0

        if args.method == "sequential_static":
            build_sequential(composed)
            state = sequential_state(composed, scenes)
            trainable = ["seq_shared"]

            def gate_builder(batch_scenes, size, device):
                return {"seq_shared": 1.0}

            config = TrainConfig(
                min_epochs=1 if args.validation else 3,
                max_epochs=1 if args.validation else 8,
                patience=2,
                min_delta=0.0005,
                batch_size=args.batch_size,
                seed=args.seed,
            )

            def eval_fn(epoch):
                return oracle_dev_scores(
                    composed, dev, state.scene_slots, types, max_new, args.eval_batch_size,
                    args.artifact_dir / "epoch_dev", epoch, scenes=scenes,
                )

            training_metrics = train_composed(
                composed, combined_features(payload, scenes), trainable, gate_builder, eval_fn,
                config, args.artifact_dir, phase_name="static",
            )
            state = sequential_state(composed, scenes)
        elif args.method == "d002_static":
            build_d002(composed, scenes)
            state = d002_state(composed, scenes)
            trainable = ["d002_shared"] + [f"d002_scene_{scene}" for scene in scenes]
            gate = d002_gate_builder(scenes)
            config = TrainConfig(
                min_epochs=1 if args.validation else 3,
                max_epochs=1 if args.validation else 8,
                batch_size=args.batch_size,
                seed=args.seed,
            )

            def eval_fn(epoch):
                return oracle_dev_scores(
                    composed, dev, state.scene_slots, types, max_new, args.eval_batch_size,
                    args.artifact_dir / "epoch_dev", epoch, scenes=scenes,
                )

            training_metrics = train_composed(
                composed, combined_features(payload, scenes), trainable, gate, eval_fn,
                config, args.artifact_dir, phase_name="static",
            )
            state = d002_state(composed, scenes)
        elif args.method == "d003_static":
            first_adapter = adapter_path(scenes[0], args.seed, args.stage2_root)
            if not first_adapter.exists():
                raise FileNotFoundError(f"missing first-scene adapter: {first_adapter}")
            temporary_bytes += adapter_delta_bytes(first_adapter)
            info = build_d003(composed, scenes, first_adapter)
            shared_atom_bytes = int(info["shared_atom_bytes"])
            state = d003_state(composed, scenes, shared_atom_bytes)
            trainable = [f"d003_coeff_{scene}" for scene in scenes[1:]]
            gate = d003_gate_builder(scenes)
            config = TrainConfig(
                min_epochs=1 if args.validation else 3,
                max_epochs=1 if args.validation else 8,
                batch_size=args.batch_size,
                seed=args.seed,
            )
            cache: dict[str, dict] = {}

            def eval_fn(epoch):
                summary = oracle_dev_scores(
                    composed, dev, state.scene_slots, types, max_new, args.eval_batch_size,
                    args.artifact_dir / "epoch_dev", epoch, scenes=scenes, cached=cache,
                )
                if len(scenes) > 1:
                    cache[scenes[0]] = summary["scenes"][scenes[0]]
                return summary

            training_metrics = train_composed(
                composed, combined_features(payload, scenes), trainable, gate, eval_fn,
                config, args.artifact_dir, phase_name="static",
            )
            state = d003_state(composed, scenes, shared_atom_bytes)
            state.metadata["basis_info"] = info
        elif args.method == "kmerge_static":
            adapters = {scene: adapter_path(scene, args.seed, args.stage2_root) for scene in scenes}
            for scene, path in adapters.items():
                if not path.exists():
                    raise FileNotFoundError(f"missing stage-2 adapter for {scene}: {path}")
                temporary_bytes += adapter_delta_bytes(path)
            merge_log: list[dict] = []
            construction_start = time.perf_counter()
            experts = kmerge_offline_experts(
                scenes, scene_prototypes, sample_counts, k=2, log=merge_log
            )
            group_slots = build_expert_slots(composed, experts, adapters, prefix="km")
            update_seconds += time.perf_counter() - construction_start
            state = kmerge_state(composed, experts, group_slots)
            state.metadata["merge_log"] = merge_log
            group_router = expert_router_from_prototypes(experts, scene_prototypes, sample_counts)
        elif args.method == "share_static":
            adapters = {scene: adapter_path(scene, args.seed, args.stage2_root) for scene in scenes}
            for scene, path in adapters.items():
                if not path.exists():
                    raise FileNotFoundError(f"missing stage-2 adapter for {scene}: {path}")
                temporary_bytes += adapter_delta_bytes(path)
            construction_start = time.perf_counter()
            scene_slots, components = build_share_static(composed, scenes, adapters)
            update_seconds += time.perf_counter() - construction_start
            state = share_state(composed, scenes, scene_slots, components)
            components["refit_matrix_multiply_count"] = len(composed.module_keys()) * len(scenes) * 2
            components.pop("refit_flop_estimate", None)
        else:  # pragma: no cover
            raise ValueError(args.method)

        group_router.save(args.artifact_dir / "group_router.json")
        if group_router is not scene_router:
            # expert router file is the group router; keep the scene router too
            group_router.save(args.artifact_dir / "expert_router.json")
        final_dev = evaluate_state(
            composed, payload, state, args.artifact_dir / "final_dev", split="dev",
            group_router=group_router, scene_router=scene_router,
            representations_by_scene=reps["dev"], scenes=scenes, batch_size=args.eval_batch_size,
        )
        final_test = evaluate_state(
            composed, payload, state, args.artifact_dir / "final_test", split="test",
            group_router=group_router, scene_router=scene_router,
            representations_by_scene=reps["test"], scenes=scenes, batch_size=args.eval_batch_size,
        )
        deployment_sizes = write_deployment_adapters(composed, state, args.artifact_dir, MODEL)
        if training_metrics is not None:
            update_seconds += float(training_metrics["elapsed_seconds"])
        costs = cost_record(
            args.artifact_dir,
            state=state,
            router_path=args.artifact_dir / "group_router.json",
            schema_path=Path("configs/schemas/level0_registry.json"),
            update_seconds=update_seconds,
            temporary_bytes=temporary_bytes,
            validation=args.validation,
        )
        evaluation = {
            "status": "validation" if args.validation else "complete",
            "run_id": run_id,
            "method": args.method,
            "mode": "static_joint" if args.method in {"sequential_static", "d002_static", "d003_static"} else "static_offline",
            "scene_order": scenes,
            "seed": args.seed,
            "samples": {scene: {split: len(payload["data"][scene][split]) for split in ("train", "dev", "test")} for scene in scenes},
            "skipped_train": {scene: payload["skipped"][scene] for scene in scenes},
            "max_new_tokens": max_new,
            "dev": final_dev,
            "test": final_test,
            "training": training_metrics,
            "state": state_manifest(state),
            "deployment_adapters_written": deployment_sizes,
            "costs": costs,
            "router": {
                "scene": json.loads((args.artifact_dir / "router.json").read_text()),
                "group": json.loads((args.artifact_dir / "group_router.json").read_text()),
            },
            "router_truncation": {
                split: {
                    scene: {"truncated": reps[split][scene]["truncated"], "rate": reps[split][scene]["truncation_rate"], "samples": reps[split][scene]["samples"]}
                    for scene in scenes
                }
                for split in ("train", "dev", "test")
            },
            "dependency_closure": DEPENDENCY_CLOSURE,
            "data_version": DATA_VERSION,
            "prompt_version": PROMPT_VERSION,
            "protocol_notes": [
                "static joint training concatenates scenes at natural sample frequency and shuffles with the run seed",
                "static offline K-Merge/Share construction uses the Stage-2 adapters in one offline pass",
                "test is evaluated once after dev-based checkpoint selection and configuration freeze",
            ],
        }
        write_json(args.artifact_dir / "method_state.json", state_manifest(state))
        write_json(args.artifact_dir / "evaluation.json", evaluation)
        if training_metrics is not None:
            write_json(args.artifact_dir / "train_metrics.json", training_metrics)
        write_json(
            args.artifact_dir / "run_config.json",
            {
                "run_id": run_id,
                "method": args.method,
                "scenes": scenes,
                "seed": args.seed,
                "limit": args.limit,
                "validation": args.validation,
                "batch_size": args.batch_size,
                "eval_batch_size": args.eval_batch_size,
                "model": MODEL,
                "dependency_closure": DEPENDENCY_CLOSURE,
            },
        )
        if not args.validation:
            append_event(
                run_id,
                "completed",
                output_dir=str(args.artifact_dir),
                dev_macro=final_dev["oracle"]["macro_span_f1"],
                dev_micro=final_dev["oracle"]["micro_span"]["f1"],
                test_macro=final_test["oracle"]["macro_span_f1"],
                test_micro=final_test["oracle"]["micro_span"]["f1"],
                deployment_bytes=costs["deployment_persistent"]["total_bytes"],
            )
            progress_update("3", run_id=run_id, artifact_dir=str(args.artifact_dir), status="in_progress", last_method=args.method)
        print(json.dumps({"run_id": run_id, "status": evaluation["status"], "dev_macro": final_dev["oracle"]["macro_span_f1"], "test_micro": final_test["oracle"]["micro_span"]["f1"]}))
    except Exception as exc:  # noqa: BLE001
        record_failure("3", run_id, str(args.artifact_dir), f"{type(exc).__name__}: {exc}")
        if not args.validation:
            append_event(run_id, "failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
