"""Measured prompt-free routing, separate from v3 parameter organization.

The fixed Top-2 policy chooses the completion with the larger mean generated
log probability under its own active binding.  Ties prefer the higher router
rank.  Gold entities and true scene labels are used only after selection for
scoring.  Both methods use exactly the same routes and evaluation examples.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from scfc_lora.evaluation_engine import aggregate_metrics, parse_generation
from scfc_lora.span_data import SpanExample, gold_entities
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.span_prompt import build_span_prompt
from scfc_select_v2.evaluate import (
    dev_screening_subset, install_adapter_exact, install_deltas,
    load_scene_examples,
)
from scfc_select_v2.paths import BASE_MODEL, ROOT, SCENES, SCHEMA_PATH
from .audit import write_json

TOP2_POLICY = {
    "name": "mean_self_logprob",
    "score": "mean log probability of generated tokens, including EOS, under the candidate's own active binding",
    "tie_break": "higher router rank, then scene id",
    "fitted_on": None,
    "uses_gold_for_selection": False,
    "uses_true_scene_for_selection": False,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _data_path(scene: str, split: str) -> Path:
    path = Path(SCENES[scene][split])
    return path if path.is_absolute() else ROOT / path


def _prototype_manifest(scene: str) -> dict[str, Any]:
    model_config = Path(BASE_MODEL) / "config.json"
    return {"scene_id": scene, "base_model": BASE_MODEL,
            "base_config_sha256": _sha256(model_config),
            "train_sha256": _sha256(_data_path(scene, "train")),
            "representation": "raw_text_frozen_last_hidden_masked_mean_without_bos",
            "max_length": 512, "prototype": "normalize(mean(train_representations))",
            "stored_dtype": "float32"}


def _representations(composed: Any, texts: Sequence[str], batch_size: int) -> torch.Tensor:
    composed.clear_gates()
    composed.model.eval()
    size = max(1, int(batch_size))
    while True:
        try:
            return composed.extract_hidden_mean(texts, max_length=512, batch_size=size)[0].float().cpu()
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            size = max(1, size // 2)
            torch.cuda.empty_cache()


def prepare_routing_assets(evaluator: Any, scenes: Sequence[str], output_dir: str | Path,
                           *, prototype_source: str | Path | None = None,
                           embedding_batch_size: int | None = None) -> dict[str, Any]:
    """Build train-only prototypes or reuse a cache with matching provenance.

    A v2 .pt cache without its matching manifest is intentionally not reused.
    The returned router_state and schema_registry can be serialized directly
    into the deployment-cost ledger.  This function never writes to source.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "prototype_cache"
    cache.mkdir(exist_ok=True)
    prototypes: dict[str, torch.Tensor] = {}
    manifests: dict[str, Any] = {}
    batch = embedding_batch_size or int(getattr(evaluator, "batch_size", 32))
    for scene in sorted(set(scenes)):
        expected = _prototype_manifest(scene)
        target = cache / f"{scene}.pt"
        target_meta = cache / f"{scene}.json"
        source_dirs = [cache]
        if prototype_source is not None:
            source_dirs.append(Path(prototype_source))
        reused = False
        for directory in source_dirs:
            path, metadata = directory / f"{scene}.pt", directory / f"{scene}.json"
            if not path.exists() or not metadata.exists():
                continue
            manifest = json.loads(metadata.read_text())
            if any(manifest.get(key) != value for key, value in expected.items()):
                continue
            if manifest.get("payload_sha256") != _sha256(path):
                continue
            prototype = torch.load(path, map_location="cpu", weights_only=True).float()
            if directory != cache:
                shutil.copyfile(path, target)
                shutil.copyfile(metadata, target_meta)
            reused = True
            break
        if not reused:
            examples = load_scene_examples(scene, "train")
            reps = _representations(evaluator.composed, [example.text for example in examples], batch)
            prototype = torch.nn.functional.normalize(reps.mean(dim=0), dim=0)
            torch.save(prototype, target)
            manifest = {**expected, "samples": len(examples), "payload_sha256": _sha256(target)}
            write_json(target_meta, manifest)
        prototypes[scene] = prototype
        manifests[scene] = manifest
    schemas = json.loads(Path(SCHEMA_PATH).read_text())["scenes"]
    registry = {"scenes": {scene: schemas[scene] for scene in sorted(set(scenes))}}
    router_state = {"temperature": 0.07, "representation": "raw_text_frozen_last_hidden",
                    "max_length": 512, "prototypes": prototypes}
    torch.save(router_state, output / "router.pt")
    write_json(output / "schema_registry.json", registry)
    write_json(output / "router_provenance.json", manifests)
    return {"prototypes": prototypes, "schema_registry": registry,
            "router_state": router_state, "provenance": manifests}


def routes_from_representations(representations: torch.Tensor,
                                prototypes: Mapping[str, torch.Tensor],
                                *, temperature: float = .07, top_k: int = 2) -> list[list[dict[str, Any]]]:
    ids = sorted(prototypes)
    if not ids:
        raise ValueError("routing needs at least one seen-scene prototype")
    if temperature <= 0 or top_k < 1:
        raise ValueError("temperature and top_k must be positive")
    x = torch.nn.functional.normalize(representations.float(), dim=-1)
    proto = torch.nn.functional.normalize(torch.stack([prototypes[scene].float() for scene in ids]), dim=-1)
    sims = x @ proto.T
    probabilities = torch.softmax(sims / temperature, dim=-1)
    output = []
    for scores, probs in zip(sims.tolist(), probabilities.tolist()):
        ranked = sorted(range(len(ids)), key=lambda index: (-scores[index], ids[index]))[:top_k]
        output.append([{"scene": ids[index], "similarity": scores[index],
                        "probability": probs[index], "logprob": math.log(max(probs[index], 1e-30)),
                        "rank": rank + 1} for rank, index in enumerate(ranked)])
    return output


def select_top2(candidates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Gold-free fixed reranker; only self likelihood and router rank are read."""
    if not candidates:
        raise ValueError("Top-2 needs at least one candidate")
    return min(candidates, key=lambda row: (-float(row["mean_self_logprob"]),
                                           int(row["route_rank"]), str(row["routed_scene"])))


def materialize_binding(state: Any, scene_id: str) -> dict[str, torch.Tensor]:
    binding = state.bindings[scene_id]
    if binding.family == "D":
        raise ValueError("isolated bindings must use install_adapter_exact")
    group = state.groups[binding.group_id]
    result = {}
    for module_key, dictionary in group.modules.items():
        delta = dictionary.delta(binding.coefficients[module_key])
        if binding.residual is not None:
            delta = delta + binding.residual.delta(module_key)
        result[module_key] = delta
    return result


@contextmanager
def _active_binding(composed: Any, state: Any, scene_id: str, independent_adapters: Mapping[str, str] | None):
    slot = "__v3_routing__"
    if independent_adapters is not None:
        install_adapter_exact(composed, slot, independent_adapters[scene_id])
    elif state.bindings[scene_id].family == "D":
        install_adapter_exact(composed, slot, state.bindings[scene_id].full_adapter)
    else:
        install_deltas(composed, slot, materialize_binding(state, scene_id))
    composed.activate([slot])
    composed.model.eval()
    try:
        yield
    finally:
        composed.remove_slot(slot)


@torch.inference_mode()
def mean_generated_logprobs(composed: Any, prompts: Sequence[str], generated_ids: Sequence[Sequence[int]],
                             *, batch_size: int = 8, logit_chunk_size: int = 64) -> list[float]:
    """Teacher-force under the active binding without keeping [B,L,V] logits.

    Only generated-token hidden positions enter the LM head, in bounded
    chunks.  This is the same mean next-token log probability as v2
    score_generated and avoids its full vocabulary tensor for prompt tokens.
    """
    if len(prompts) != len(generated_ids):
        raise ValueError("prompt/completion length mismatch")
    if logit_chunk_size < 1:
        raise ValueError("logit_chunk_size must be positive")
    output: list[float] = []
    size, begin = max(1, int(batch_size)), 0
    while begin < len(prompts):
        chunk_prompts = prompts[begin:begin + size]
        chunk_ids = generated_ids[begin:begin + size]
        prompt_rows = [composed.tokenizer(text, add_special_tokens=False)["input_ids"] for text in chunk_prompts]
        rows = [list(prompt) + list(ids) for prompt, ids in zip(prompt_rows, chunk_ids)]
        width = max(map(len, rows))
        hidden = inputs = mask = logits = None
        try:
            inputs = torch.tensor([row + [composed.tokenizer.pad_token_id] * (width - len(row)) for row in rows],
                                  dtype=torch.long, device=composed.device)
            mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows],
                                dtype=torch.long, device=composed.device)
            hidden = composed.model.model(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state
            scores = []
            for index, (prompt, ids) in enumerate(zip(prompt_rows, chunk_ids)):
                token_total = 0.0
                for offset in range(0, len(ids), logit_chunk_size):
                    count = min(logit_chunk_size, len(ids) - offset)
                    positions = hidden[index, len(prompt) - 1 + offset:len(prompt) - 1 + offset + count]
                    logits = composed.model.lm_head(positions).float()
                    targets = torch.tensor(ids[offset:offset + count], dtype=torch.long, device=logits.device)
                    token_total += float((logits.gather(1, targets.unsqueeze(1)).squeeze(1) - torch.logsumexp(logits, dim=-1)).sum())
                    del logits, targets, positions
                scores.append(token_total / len(ids) if ids else -1e30)
            output.extend(scores)
            begin += len(chunk_prompts)
            del hidden, inputs, mask
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            hidden = inputs = mask = logits = None
            size = max(1, size // 2)
            torch.cuda.empty_cache()
    return output


def _generate_rows(evaluator: Any, examples: Sequence[SpanExample], routed_scene: str,
                   schema_types: Sequence[str], batch_size: int) -> list[dict[str, Any]]:
    composed = evaluator.composed
    rows: list[dict[str, Any]] = []
    size, begin = max(1, int(batch_size)), 0
    while begin < len(examples):
        batch = examples[begin:begin + size]
        prompts = [build_span_prompt(example.text) for example in batch]
        try:
            generations = composed.generate_batch(prompts, max_new_tokens=int(SCENES[routed_scene]["max_new_tokens"]),
                                                   batch_size=len(batch))
            confidence = mean_generated_logprobs(composed, prompts,
                                                 [generation["generated_token_ids"] for generation in generations],
                                                 batch_size=min(size, 8))
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            size = max(1, size // 2)
            torch.cuda.empty_cache()
            continue
        for example, generation, score in zip(batch, generations, confidence):
            parsed, syntax, structure, error = parse_generation(generation["raw_text"])
            rows.append({"scene_id": example.scene_id, "example_id": example.example_id,
                         "uid": f"{example.scene_id}:{example.example_id}",
                         "routed_scene": routed_scene, "text": example.text,
                         "tokens": list(example.tokens), "token_count": len(example.tokens),
                         "gold_entities": gold_entities(example),
                         "raw_generation": generation["raw_text"], "parsed_prediction": parsed,
                         "json_syntax_valid": syntax, "json_structure_valid": structure,
                         "parse_error": error, "schema_types": list(schema_types),
                         "generated_tokens": generation["generated_tokens"],
                         "hit_max_new_tokens": generation["hit_max_new_tokens"],
                         "mean_self_logprob": score})
        begin += len(batch)
    return rows


def _aggregate(rows: Sequence[Mapping[str, Any]], schemas: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    per_scene = {scene: compute_span_metrics([row for row in rows if row["scene_id"] == scene], types)
                 for scene, types in schemas.items()}
    result = aggregate_metrics(per_scene)
    result["samples"] = len(rows)
    result["worst_span_f1"] = min((float(value["span_multiset"]["f1"]) for value in per_scene.values()), default=0.0)
    result["scene_routing_accuracy"] = sum(row["scene_id"] == row["routed_scene"] for row in rows) / len(rows) if rows else 0.0
    return result


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def evaluate_routing_comparison(*, evaluator: Any, state: Any, independent_adapters: Mapping[str, str],
                                output_dir: str | Path, split: str = "dev", subset_size: int | None = 2048,
                                assets: Mapping[str, Any] | None = None,
                                prototype_source: str | Path | None = None,
                                batch_size: int | None = None) -> dict[str, Any]:
    """Run actual Oracle, Top-1 and fixed Top-2 for both parameter systems.

    This is a post-freeze analysis; no returned metric feeds candidate selection.
    The output directory must be new/empty. All methods/modes score the same
    deterministic subset per true scene. Pass subset_size=None for full split.
    """
    if split == "test" and not getattr(evaluator, "allow_test", False):
        raise RuntimeError("test routing requires an explicitly frozen evaluator")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"routing output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    scenes = sorted(state.bindings)
    if any(scene not in independent_adapters for scene in scenes):
        raise ValueError("missing Independent adapter for a seen scene")
    batch = int(batch_size or getattr(evaluator, "batch_size", 32))
    assets = assets or prepare_routing_assets(evaluator, scenes, output / "assets",
                                               prototype_source=prototype_source, embedding_batch_size=batch)
    prototypes = {scene: assets["prototypes"][scene] for scene in scenes}
    schemas = {scene: assets["schema_registry"]["scenes"][scene]["entity_types"] for scene in scenes}
    examples = []
    for scene in scenes:
        scene_examples = load_scene_examples(scene, split)
        examples.extend(dev_screening_subset(scene_examples, subset_size) if subset_size is not None else scene_examples)
    reps = _representations(evaluator.composed, [example.text for example in examples], batch)
    routes = routes_from_representations(reps, prototypes)
    route_records = [{"uid": f"{example.scene_id}:{example.example_id}", "top": route} for example, route in zip(examples, routes)]
    _write_rows(output / "routes.jsonl", route_records)
    # Generate the union of oracle and top-2 requests once for each system.
    requests: dict[str, dict[str, SpanExample]] = defaultdict(dict)
    for example, route in zip(examples, routes):
        uid = f"{example.scene_id}:{example.example_id}"
        for scene in {example.scene_id, *(entry["scene"] for entry in route)}:
            requests[scene][uid] = example
    summary = {"status": "complete", "split": split, "subset_size": subset_size,
               "samples": len(examples), "scenes": scenes, "top2_policy": TOP2_POLICY,
               "conditions": {"prompt_free": True, "same_router": True, "same_schema_registry": True,
                              "same_examples": True, "parameter_binding_separate": True},
               "schema_registry_sha256": _sha256(Path(SCHEMA_PATH)), "methods": {}}
    identical_adapter_rows: dict[str, list[dict[str, Any]]] = {}
    reused_scenes: list[str] = []
    for method, adapters in (("selected", None), ("independent", independent_adapters)):
        generated: dict[tuple[str, str], dict[str, Any]] = {}
        for scene in sorted(requests):
            if method == "independent" and scene in identical_adapter_rows:
                rows = identical_adapter_rows[scene]
                reused_scenes.append(scene)
            else:
                with _active_binding(evaluator.composed, state, scene, adapters):
                    rows = _generate_rows(evaluator, list(requests[scene].values()), scene, schemas[scene], batch)
                binding = state.bindings[scene]
                if (method == "selected" and getattr(binding, "family", None) == "D"
                        and Path(binding.full_adapter).resolve() == Path(independent_adapters[scene]).resolve()):
                    identical_adapter_rows[scene] = rows
            for row in rows:
                generated[(row["uid"], scene)] = row
        mode_rows: dict[str, list[Mapping[str, Any]]] = {"oracle": [], "routed_top1": [], "routed_top2": []}
        for example, route in zip(examples, routes):
            uid = f"{example.scene_id}:{example.example_id}"
            mode_rows["oracle"].append(generated[(uid, example.scene_id)])
            options = [{**generated[(uid, entry["scene"])], "route_rank": entry["rank"],
                        "route_probability": entry["probability"]} for entry in route]
            mode_rows["routed_top1"].append(options[0])
            mode_rows["routed_top2"].append(select_top2(options))
        summary["methods"][method] = {}
        for mode, rows in mode_rows.items():
            path = output / f"{split}_{method}_{mode}.jsonl"
            _write_rows(path, rows)
            summary["methods"][method][mode] = {**_aggregate(rows, schemas), "prediction_path": str(path)}
    summary["identical_adapter_prediction_reuse"] = {
        "scenes": reused_scenes,
        "basis": "same isolated adapter path, frozen base model, routes, and example set",
    }
    summary["elapsed_seconds"] = time.perf_counter() - started
    summary["routes_path"] = str(output / "routes.jsonl")
    write_json(output / "routing_results.json", summary)
    return summary
