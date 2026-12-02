"""Real v3 streaming driver; all heavy model work is delegated to v2 Evaluator."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from scfc_select_v2.lora_io import adapter_deltas
from scfc_select_v2.signatures import SignatureBank
import torch
from .compute import build_group_from_seed
from .gpu_evaluate import GPUEvaluator
from .route_eval import prepare_routing_assets, evaluate_routing_comparison
from .compatibility import function_response_similarity, parameter_similarity, schema_similarity, text_prototype_similarity

from .audit import write_json
from .pipeline import V3Config, V3Selector


@dataclass
class RunConfig:
    order: Sequence[str]
    seed: int
    temp_adapters: Mapping[str, str]
    output_root: str | Path
    device: str = "cuda"
    dtype: str = "bfloat16"
    deployment_policy: str | None = None
    batch_size: int | None = None
    cpu_threads: int = 8
    memory_fraction: float | None = None
    signature_cache_root: str | Path | None = None
    signature_probe_bytes: int = 600_000_000
    signature_text_batch_size: int = 16
    signature_direction_batch_size: int = 8
    signature_backend: str = "jvp"
    signature_validation_path: str | Path | None = None
    independent_cache_sources: Sequence[str | Path] = ()
    dense_cache_sources: Sequence[str | Path] = ()
    evaluate_routing: bool = True
    prototype_source: str | Path | None = None


def _make_signature_bank(config: RunConfig, evaluator: Any, root: Path) -> Any:
    cache = config.signature_cache_root or root / "signature_cache"
    if config.signature_backend == "jvp":
        from .jvp_signatures import JVPSignatureBank
        bank = JVPSignatureBank(evaluator.composed, cache, max_probe_bytes=config.signature_probe_bytes,
                               text_batch_size=config.signature_text_batch_size,
                               direction_batch_size=config.signature_direction_batch_size)
        projection_root = Path(cache) / "projections"
        manifest = projection_root / "manifest.json"
        if manifest.is_file():
            from .projection_cache import load_projection_cache
            positions = {len(row) for row in bank.positions}
            if len(positions) != 1:
                raise ValueError("precomputed projections require uniform sampled-position counts")
            input_dim = positions.pop() * evaluator.composed.model.config.hidden_size
            entries = load_projection_cache(projection_root, input_dim=input_dim,
                                            layer_ids=range(len(evaluator.composed.model.model.layers)),
                                            text_count=len(bank.texts), config=bank.config)
            bank._entries.update(entries)
            bank._projection_cache_info = {
                "path": str(projection_root.resolve()), "entries_loaded": len(entries),
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "actual_serialized_bytes": sum(path.stat().st_size for path in projection_root.rglob("*") if path.is_file()),
                "semantics": "exact existing projection entries; read-only mapped files",
                "storage_scope": "optional shared updater analysis cache; separate from inference deployment and deployment-lifecycle peak",
            }
        return bank
    if config.signature_backend == "legacy_response":
        return SignatureBank(evaluator.composed, cache, max_probe_bytes=config.signature_probe_bytes)
    raise ValueError(f"unknown signature backend: {config.signature_backend}")


def _signature_provenance(config: RunConfig, bank: Any, source_hashes: Mapping[str, str]) -> dict[str, Any]:
    """Bind numerical validation to the implementation used in this run."""
    if config.signature_backend == "legacy_response":
        return {"backend": "legacy_response", "semantics": "absolute_attention_response",
                "strict_jvp": False, "source": "scfc_select_v2/signatures.py"}
    if config.signature_backend != "jvp":
        raise ValueError(f"unknown signature backend: {config.signature_backend}")
    metadata = getattr(bank, "provenance", None)
    provenance = dict(metadata() if callable(metadata) else metadata or {})
    if provenance.get("backend") != "jvp" or provenance.get("semantics") != "strict_jvp":
        raise ValueError("supplied bank does not declare strict JVP semantics")
    if provenance.get("source_sha256") != source_hashes["jvp_signatures.py"]:
        raise ValueError("JVP bank implementation differs from the frozen source snapshot")
    if hasattr(bank, "_projection_cache_info"):
        provenance["projection_precomputation"] = dict(bank._projection_cache_info)
    provenance.update({"backend": "jvp", "semantics": "strict_jvp",
                       "scope": "frozen-base local-attention response for each adapted module; not end-to-end logits",
                       "source_file": "jvp_signatures.py", "source_sha256": source_hashes["jvp_signatures.py"]})
    if config.signature_validation_path is not None:
        path = Path(config.signature_validation_path).resolve()
        data = path.read_bytes()
        evidence = json.loads(data)
        if evidence.get("status") != "passed":
            raise ValueError("JVP numerical validation has not passed")
        if evidence.get("source_sha256", {}).get("jvp_signatures.py") != source_hashes["jvp_signatures.py"]:
            raise ValueError("JVP validation belongs to a different implementation")
        for key in ("base_state_sha256", "local_linearization_dtype"):
            if not provenance.get(key) or evidence.get("provenance", {}).get(key) != provenance[key]:
                raise ValueError(f"JVP validation does not match production {key}")
        provenance["validation_evidence"] = {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}
    return provenance


def run_stream(config: RunConfig, *, evaluator: Any | None = None, bank: Any | None = None) -> dict[str, Any]:
    """Run each scene admission without touching historical v1/v2 directories."""
    root = Path(config.output_root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"non-empty v3 output directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    for scene in config.order:
        if scene not in config.temp_adapters:
            raise ValueError(f"missing independent adapter for {scene}")
        for filename in ("adapter_model.safetensors", "adapter_config.json"):
            if not (Path(config.temp_adapters[scene]) / filename).is_file():
                raise FileNotFoundError(Path(config.temp_adapters[scene]) / filename)
    torch.set_num_threads(config.cpu_threads)
    torch.manual_seed(config.seed)
    if config.memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(config.memory_fraction)
    source = Path(__file__).parent
    source_hashes = {str(p.name): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.glob("*.py"))}
    for p in source.glob("*.py"):
        dest = root / "source_snapshot" / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    owns_evaluator = evaluator is None
    evaluator = evaluator or GPUEvaluator(root, device=config.device, dtype=config.dtype, batch_size=config.batch_size)
    try:
        bank = bank or _make_signature_bank(config, evaluator, root)
        provenance = _signature_provenance(config, bank, source_hashes)
        if config.independent_cache_sources:
            from .cache_import import import_independent_cache
            imported = import_independent_cache(evaluator, config.independent_cache_sources, config.temp_adapters)
            write_json(root / "independent_cache_import.json", imported)
        if config.dense_cache_sources:
            from .dense_cache_import import import_dense_cache
            imported = import_dense_cache(evaluator, config.dense_cache_sources, provenance)
            write_json(root / "dense_cache_import.json", imported)
        write_json(root / "run_config.json", {**asdict(config), "source_sha256": source_hashes,
                                             "signature_provenance": provenance,
                                             "python": platform.python_version(), "torch": torch.__version__,
                                             "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None})
    except BaseException:
        if owns_evaluator:
            evaluator.close()
        raise
    selector = V3Selector(V3Config(deployment_policy=config.deployment_policy))
    old_metrics: dict[str, Mapping[str, Any]] = {}
    old_full_metrics: dict[str, Mapping[str, Any]] = {}
    isolated_adapters: dict[str, str] = {}
    seed_group_cache: dict[str, Any] = {}
    scene_deltas = {}
    scene_signatures = {}
    decisions: list[dict[str, Any]] = []
    started = time.monotonic()
    try:
        for index, scene_id in enumerate(config.order):
            print(json.dumps({"event": "admission_start", "scene": scene_id, "index": index,
                              "elapsed_seconds": time.monotonic() - started}), flush=True)
            adapter = config.temp_adapters[scene_id]
            temporary = adapter_deltas(adapter)
            scene_deltas[scene_id] = temporary
            groups = dict(selector.state.groups)
            # A first arrival has no reusable group.  Once an earlier scene
            # was intentionally isolated, its adapter can be proposed as a
            # newly paid-for shared dictionary on the next arrival.
            # Every previously isolated adapter remains a valid reusable-group
            # seed, even after a shared group has been committed.  This keeps
            # the comparison set complete instead of silently dropping an
            # older D candidate once the first A/B/C group exists.
            for prior_scene, prior_adapter in sorted(isolated_adapters.items()):
                group_id = f"candidate_{prior_scene}"
                if group_id not in groups:
                    if group_id not in seed_group_cache:
                        seed_group_cache[group_id] = build_group_from_seed(group_id, prior_scene, prior_adapter, device=config.device)
                    groups[group_id] = seed_group_cache[group_id]
            phi = bank.delta_signatures(temporary) if groups else {}
            if phi:
                scene_signatures[scene_id] = phi
            assets = prepare_routing_assets(evaluator, list(config.order[:index + 1]), root / "routing_assets",
                                            prototype_source=config.prototype_source)
            compatibility = {}
            for group_id, group in groups.items():
                seed = group.seed_scene
                if seed not in scene_signatures:
                    scene_signatures[seed] = bank.delta_signatures(scene_deltas[seed])
                schemas = assets["schema_registry"]["scenes"]
                compatibility[group_id] = {
                    "seed_scene": seed,
                    "function_response_similarity": function_response_similarity(phi, scene_signatures[seed]),
                    "parameter_space_similarity": parameter_similarity(temporary, scene_deltas[seed]),
                    "text_prototype_similarity": text_prototype_similarity(assets["prototypes"][scene_id], assets["prototypes"][seed]),
                    "schema_similarity": schema_similarity(schemas[scene_id]["entity_types"], schemas[seed]["entity_types"]),
                }
            scene_output = root / f"step{index}_{scene_id}"
            routing_results = {
                "status": "pending_selected_state_routing",
                "oracle": {"scene_identification": "oracle"},
                "routed_top1": {"scene_identification": "prompt_free_top1"},
                "routed_top2": {"scene_identification": "prompt_free_top2"},
                "conditions": {"same_router": True, "same_schema_registry": True,
                                "parameter_binding_separate": True},
            }
            if hasattr(evaluator, "bind_state"):
                evaluator.bind_state(selector.state)
            record = selector.admit_scene(scene_id=scene_id, groups=groups, temporary_deltas=temporary,
                                           phi_temporary=phi, bank=bank, isolation_adapter=adapter,
                                           old_scenes=tuple(old_metrics), old_scene_metrics=old_metrics,
                                           evaluator=evaluator, output_dir=scene_output,
                                           router_results=routing_results, old_full_scene_metrics=old_full_metrics,
                                           schema_registry=assets["schema_registry"], router_parameters=assets["router_state"],
                                           compatibility=compatibility)
            # Full new-scene metrics are available in every candidate result;
            # retain the selected/frontier-independent best for future baselines.
            selected = record.get("selected")
            if selected is not None:
                selected_eval = selected.get("full_dev_evaluation", selected["evaluation"])
                old_metrics = dict(selected["evaluation"]["metrics"])
                old_full_metrics = dict(selected_eval["metrics"])
            else:
                # No state is committed without an explicit business policy;
                # return the complete frontier for the caller to choose.
                decisions.append({"scene_id": scene_id, "frontier_size": len(record["frontier"]), "selected": None})
                summary = {"status": "frontier_pending", "version": 3, "order": list(config.order), "seed": config.seed,
                           "decisions": decisions, "output_root": str(root), "dictionary_consolidation": "not_run"}
                write_json(root / "run_summary.json", summary)
                return summary
            if selected.get("family") == "D":
                isolated_adapters[scene_id] = adapter
            if config.evaluate_routing:
                routing_results = evaluate_routing_comparison(
                    evaluator=evaluator, state=selector.state,
                    independent_adapters={scene: config.temp_adapters[scene] for scene in old_metrics},
                    output_dir=scene_output / "routing_evaluation", subset_size=2048, assets=assets)
                write_json(scene_output / "routing_results.json", routing_results)
            write_json(root / "progress.json", {"status": "running", "completed_scene": scene_id,
                                                "elapsed_seconds": time.monotonic() - started})
            decisions.append({"scene_id": scene_id, "frontier_size": len(record["frontier"]), "selected": selected})
        summary = {"status": "complete", "version": 3, "order": list(config.order), "seed": config.seed,
                   "decisions": decisions, "output_root": str(root), "dictionary_consolidation": "not_run",
                   "elapsed_seconds": time.monotonic() - started, "policy": config.deployment_policy,
                   "routing": "dev_subset2048" if config.evaluate_routing else "not_run"}
        write_json(root / "run_summary.json", summary)
        return summary
    except BaseException as error:
        write_json(root / "failure.json", {"error": type(error).__name__, "message": str(error),
                                            "completed_scenes": [row["scene_id"] for row in decisions],
                                            "elapsed_seconds": time.monotonic() - started})
        raise
    finally:
        if owns_evaluator:
            evaluator.close()


def compare_scene_orders(config: RunConfig, alternate_order: Sequence[str]) -> dict[str, Any]:
    """Run both orders into separate directories and expose order sensitivity."""
    first = run_stream(config)
    second_config = RunConfig(order=alternate_order, seed=config.seed, temp_adapters=config.temp_adapters,
                              output_root=Path(config.output_root).with_name(Path(config.output_root).name + "_alternate"),
                              device=config.device, dtype=config.dtype, deployment_policy=config.deployment_policy,
                              batch_size=config.batch_size, cpu_threads=config.cpu_threads,
                              memory_fraction=config.memory_fraction, signature_cache_root=config.signature_cache_root,
                              signature_probe_bytes=config.signature_probe_bytes,
                              signature_text_batch_size=config.signature_text_batch_size,
                              signature_direction_batch_size=config.signature_direction_batch_size,
                              signature_backend=config.signature_backend,
                              signature_validation_path=config.signature_validation_path,
                              independent_cache_sources=config.independent_cache_sources,
                              dense_cache_sources=config.dense_cache_sources,
                              evaluate_routing=config.evaluate_routing,
                              prototype_source=config.prototype_source)
    second = run_stream(second_config)
    return {"order_a": first, "order_b": second,
            "different_order": list(config.order) != list(alternate_order),
            "comparison": "compare frontiers, steady/peak/incremental costs and bindings from both summaries"}
