"""Post-freeze test evaluation (never used for selection)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from scfc_lora.independent_lora import evaluate as independent_evaluate
from scfc_lora.generative_span import SpanGenerativeLoRAExtractor

from .evaluate import Evaluator, load_scene_examples
from .lora_io import adapter_deltas
from .paths import append_run_event, ensure_empty, write_json


def evaluate_independent_test(
    *, run_dir: str | Path, output_dir: str | Path, run_id: str
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    output_dir = Path(output_dir)
    ensure_empty(output_dir)
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    scene = config["scene_id"]
    seed = int(config["seed"])
    lora = config["config"]
    extractor = SpanGenerativeLoRAExtractor(
        config["model_name"], "cuda", lora["torch_dtype"], lora["local_files_only"],
        lora_r=lora["lora_r"], lora_alpha=lora["lora_alpha"], lora_dropout=lora["lora_dropout"],
    )
    model = extractor.load_adapter(run_dir / "best_adapter")
    examples = load_scene_examples(scene, "test")
    from scfc_lora.independent_lora import schema_types
    types = schema_types(scene)
    metrics = independent_evaluate(
        extractor, model, examples, types, SCENES_MAX_NEW[scene], lora["eval_batch_size"],
        output_dir / "test_predictions.jsonl", "test",
    )
    summary = {
        "run_id": run_id,
        "source_run_id": config.get("run_id"),
        "method": "independent_lora",
        "scene_id": scene,
        "seed": seed,
        "status": "complete_test_after_freeze",
        "test": metrics,
        "test_samples": len(examples),
        "selection_policy": "no test metric was used for selection; evaluation after parameter freeze",
    }
    write_json(output_dir / "test_evaluation.json", summary)
    (output_dir / "run_config.json").write_text((run_dir / "run_config.json").read_text(), encoding="utf-8")
    append_run_event("run_finished", run_id=run_id, phase=8, method="independent_test",
                     scene=scene, seed=seed, status=summary["status"], output_dir=str(output_dir))
    return summary


def evaluate_state_test(
    *, state_dir: str | Path, source_run_id: str, output_dir: str | Path, run_id: str
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    ensure_empty(output_dir)
    from .state import load_system_state
    state = load_system_state(state_dir)
    evaluator = Evaluator(output_dir, allow_test=True)
    started = time.time()
    results = {}
    try:
        for scene in state.scenes:
            deltas = state.materialize_scene(scene)
            metrics = evaluator.evaluate_deltas(
                scene, deltas, split="test", subset=False,
                cache_key=f"{scene}|test|{source_run_id}", tag="test",
            )
            results[scene] = metrics
        summary = {
            "run_id": run_id,
            "source_run_id": source_run_id,
            "method": state.method,
            "order": state.order,
            "seed": state.seed,
            "status": "complete_test_after_freeze",
            "test": results,
            "selection_policy": "parameters were frozen before this test evaluation; no test metric used for selection",
            "elapsed_seconds": time.time() - started,
        }
        write_json(output_dir / "test_evaluation.json", summary)
        write_json(output_dir / "state_source.json", {"state_dir": str(state_dir)})
        append_run_event("run_finished", run_id=run_id, phase=8, method="state_test",
                         source_run_id=source_run_id, status=summary["status"], output_dir=str(output_dir))
        return summary
    finally:
        evaluator.close()


SCENES_MAX_NEW = {
    "conll2003": 418,
    "scierc": 304,
    "wnut17": 147,
    "fewnerd": 1758,
}
