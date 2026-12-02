"""Global dev freeze followed by separately authorized, fixed-list holdout tests.

Freeze uses CPU file checks only and does not open holdout data. Test evaluates
the frozen list without changing selections, using one shared new independent
reference per scene and uniform dense-delta inference for the main table.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from .controls_train import ALLOWED_SCENES, ROOT, configure_control_precision, guard_single_gpu, sha256

SCENES = tuple(sorted(ALLOWED_SCENES))
SIMILARITIES = {"function": "function_response_similarity", "parameter": "parameter_space_similarity",
                "text": "text_prototype_similarity"}


def _read(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    else:
        pending = path.with_suffix(path.suffix + ".pending")
        pending.write_text(payload, encoding="utf-8")
        pending.replace(path)


def _event(event: str, **fields: Any) -> None:
    print(json.dumps({"event": event, "utc": datetime.now(timezone.utc).isoformat(), **fields}), flush=True)


def _new_output(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output must be a new directory: {path}")
    path.mkdir(parents=True, exist_ok=False)


def reject_previous_test(campaign: Path) -> None:
    """A started attempt permanently closes the pre-test freeze phase."""
    for marker in ("test_start.json", "test_results.json"):
        if next(campaign.rglob(marker), None) is not None:
            raise RuntimeError("test has already started; global freeze cannot be recreated")
    for directory in ("test_executions", "test_reference_cache"):
        path = campaign / directory
        if path.exists() and any(path.iterdir()):
            raise RuntimeError("test execution artifacts exist; freeze is permanently closed")


def _assert_sha(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"frozen SHA256 mismatch: {path}")


def _pin(files: dict[str, Any], path: str | Path, role: str, *, expected: str | None = None,
         deferred: bool = False) -> None:
    path = Path(path).resolve()
    key = str(path)
    if key in files:
        if expected is not None and files[key]["sha256"] != expected:
            raise ValueError(f"conflicting frozen identities: {path}")
        if role not in files[key]["roles"]:
            files[key]["roles"].append(role)
        return
    actual = expected if deferred else sha256(path)
    if expected is not None and actual != expected:
        raise ValueError(f"source evidence SHA256 mismatch: {path}")
    if actual is None or len(actual) != 64:
        raise ValueError(f"missing SHA256: {path}")
    files[key] = {"sha256": actual, "bytes": path.stat().st_size, "roles": [role],
                  "freeze_validation": "manifest-bound; contents deferred until test" if deferred else "verified"}


def _bundle_files(row: Mapping[str, Any], files: dict[str, Any]) -> None:
    bundle = Path(row["bundle_path"]).resolve()
    expected = row["bundle_files"]
    actual = {str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.is_file()}
    if actual != set(expected):
        raise ValueError(f"bundle file inventory differs from dev: {bundle}")
    total = 0
    for relative, record in expected.items():
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle) or path.stat().st_size != record["bytes"]:
            raise ValueError("invalid bundle path or measured byte count")
        _pin(files, path, "candidate_deployment", expected=record["sha256"])
        total += record["bytes"]
    if total != row["vector"]["deployment_bytes"]:
        raise ValueError("bundle bytes differ from dev vector")


def select_frozen_candidates(dev: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select by dev/compatibility only; never accepts holdout metrics."""
    from .pareto import pareto_frontier

    rows = dev["records"]
    by_id = {row["candidate_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate dev candidate IDs")
    references = [row for row in rows if row["metric"] in {"independent", "direct_rank"}]
    if (sum(row["metric"] == "independent" for row in references) != 1
            or sorted(row["parameters"].get("rank") for row in references if row["metric"] == "direct_rank") != [1, 2, 4]):
        raise ValueError("independent and direct-rank 1/2/4 references are required")
    reasons: dict[str, list[str]] = defaultdict(list)

    def add(row: Mapping[str, Any], reason: str) -> None:
        cid = row["candidate_id"]
        if cid not in by_id or row != by_id[cid]:
            raise ValueError("frontier entry differs from its canonical dev record")
        if reason not in reasons[cid]:
            reasons[cid].append(reason)

    def check_frontier(reported: Sequence[Mapping[str, Any]], pool: Sequence[Mapping[str, Any]]) -> None:
        expected = {row["candidate_id"] for row in pareto_frontier(pool)}
        got = [row["candidate_id"] for row in reported]
        if len(set(got)) != len(got) or set(got) != expected:
            raise ValueError("reported dev frontier is incomplete or invalid")

    for row in references:
        add(row, "prespecified_independent_or_direct_rank_reference")
    groups = sorted(dev["compatibility"])
    for metric in ("jvp", "parameter"):
        metric_rows = [row for row in rows if row["metric"] == metric]
        frontier = dev["metric_frontiers"][metric]
        check_frontier(frontier, [*references, *metric_rows])
        for row in frontier:
            add(row, f"all_groups_{metric}_dev_frontier")
        for group in groups:
            group_rows = [row for row in metric_rows if row["source_group"] == group]
            check_frontier(dev["group_frontiers"][metric][group], [*references, *group_rows])
            rank4 = [row for row in group_rows if row["family"] == "B" and row["parameters"].get("rank") == 4]
            if len(rank4) != 1:
                raise ValueError(f"expected one fixed B rank4 point for {metric}/{group}")
            add(rank4[0], f"prespecified_source_target_{metric}_B_rank4")
    selectors = {}
    for name, field in SIMILARITIES.items():
        scores = {group: float(dev["compatibility"][group][field]) for group in groups}
        if not scores or not all(math.isfinite(value) for value in scores.values()):
            raise ValueError("compatibility scores must be finite and nonempty")
        chosen = min(groups, key=lambda group: (-scores[group], group))
        selected = dev["group_frontiers"]["jvp"][chosen]
        selectors[name] = {"score_field": field, "scores": scores, "selected_group": chosen,
                           "source_scene": dev["compatibility"][chosen]["seed_scene"],
                           "tie_rule": "highest similarity, then lexicographically smallest group ID",
                           "candidate_pool": "same 12-candidate JVP group plus same four references",
                           "frontier_candidate_ids": [row["candidate_id"] for row in selected],
                           "uses_dev_to_select_group": False, "uses_test": False}
        for row in selected:
            add(row, f"{name}_similarity_top1_group_jvp_dev_frontier")
    selected = [{**by_id[cid], "freeze_reasons": reasons[cid]} for cid in sorted(reasons)]
    return selected, selectors


def _runtime_spec() -> dict[str, Any]:
    return {"python": sys.version.split()[0], "python_executable": str(Path(sys.executable).resolve()),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("torch", "transformers", "peft", "accelerate", "safetensors", "numpy")},
            "batch_size": 32, "min_batch_size": 1, "base_dtype": "bfloat16",
            "main_representation": "dense_delta", "tf32_matmul": False, "tf32_cudnn": False,
            "float32_matmul_precision": "highest", "split": "test", "subset": False, "subset_size": None}


def _pin_source_closure(files: dict[str, Any]) -> None:
    paths = ["scfc_select_v3/controls_test.py", "scripts/v3/test_controls.py",
             "scfc_select_v3/controls_report.py", "scripts/v3/report_controls.py",
             "scripts/v3/prepare_controls_assets.py", "scripts/v3/prepare_controls_adapters.py",
             "scfc_select_v3/controls_train.py", "scfc_select_v3/controls_data.py",
             "scfc_select_v3/controls_dev.py", "scfc_select_v3/controls_candidates.py",
             "scfc_select_v3/deployment.py", "scfc_select_v3/storage.py", "scfc_select_v3/state.py",
             "scfc_select_v3/gpu_evaluate.py", "scfc_select_v3/compute.py", "scfc_select_v3/fitting.py",
             "scfc_select_v3/pareto.py", "scfc_select_v2/evaluate.py", "scfc_select_v2/lora_io.py",
             "scfc_select_v2/state.py", "scfc_select_v2/paths.py", "scfc_lora/evaluation_engine.py",
             "scfc_lora/lora_composition.py", "scfc_lora/shared_baseline.py",
             "scfc_lora/parameter_ops.py", "scfc_lora/function_signature.py",
             "scfc_lora/span_prompt.py", "scfc_lora/span_metrics.py", "scfc_lora/span_data.py",
             "scfc_lora/schema.py"]
    for relative in paths:
        _pin(files, ROOT / relative, "source_prompt_metrics_closure")


def _training_proof(adapters: Mapping[str, str], manifest: Mapping[str, Any], manifest_sha: str,
                    files: dict[str, Any]) -> dict[str, Any]:
    proofs, base_identity = {}, None
    fixed = {"seed": 13, "min_epochs": 3, "max_epochs": 8, "patience": 2, "min_delta": .0005,
             "learning_rate": .0002, "batch_size": 8, "gradient_accumulation_steps": 1,
             "lora_r": 8, "lora_alpha": 16, "lora_dropout": .05}
    for scene, adapter in sorted(adapters.items()):
        directory = Path(adapter).resolve()
        if directory.name != "best_adapter_bf16":
            raise ValueError("controls require the fresh direct-cast best_adapter_bf16")
        root = directory.parent
        documents = {name: _read(root / name) for name in
                     ("run_config.json", "evaluation.json", "bf16_conversion_audit.json")}
        config, evaluation, conversion = (documents[name] for name in
                                          ("run_config.json", "evaluation.json", "bf16_conversion_audit.json"))
        if (evaluation.get("status") != "complete_fresh_control_train_dev_only"
                or config.get("status") != evaluation["status"] or evaluation.get("test_read") is not False
                or evaluation.get("test_evaluated") is not False or evaluation.get("scene_id") != scene
                or config.get("manifest_sha256") != manifest_sha or evaluation.get("manifest_sha256") != manifest_sha):
            raise ValueError(f"fresh train/dev-only completion proof missing: {scene}")
        if any(config["config"].get(key) != value for key, value in fixed.items()):
            raise ValueError(f"training hyperparameters differ from protocol: {scene}")
        if config.get("tf32_matmul") is not False or config.get("tf32_cudnn") is not False or config.get("float32_matmul_precision") != "highest":
            raise ValueError("training numerical precision differs from protocol")
        for split in ("train", "dev"):
            if config["input_data"][split]["sha256"] != manifest["scenes"][scene]["sha256"][split]:
                raise ValueError("adapter training data differ from the new split")
        if Path(evaluation["best_adapter_bf16"]).resolve() != directory or Path(conversion["destination"]).resolve() != directory:
            raise ValueError("BF16 conversion destination does not match the registered adapter")
        if any(conversion.get(key) is not True for key in
               ("all_stored_tensors_bf16", "exact_direct_cast_verified", "config_bytes_unchanged", "source_files_unchanged")):
            raise ValueError("BF16 direct-factor conversion audit did not pass")
        for name in documents:
            _pin(files, root / name, "fresh_training_proof")
        for name in ("train_metrics.json", "epoch_metrics.json", "final_dev.json", "train.log", "dev_predictions.jsonl"):
            _pin(files, root / name, "fresh_training_proof")
        for name, expected in conversion["output_sha256"].items():
            _pin(files, directory / name, "bf16_independent_adapter", expected=expected)
        for name, expected in conversion["source_sha256"].items():
            _pin(files, Path(conversion["source"]) / name, "original_training_adapter", expected=expected)
        for relative, expected in config["source_sha256"].items():
            _pin(files, ROOT / relative, "training_source", expected=expected)
        _pin(files, config["schema_path"], "external_schema_used_by_evaluator", expected=config["schema_sha256"])
        if base_identity is not None and config["base_model_identity"] != base_identity:
            raise ValueError("the four fresh adapters were not trained against one identical base")
        base_identity = config["base_model_identity"]
        for name, record in base_identity["files"].items():
            _pin(files, Path(base_identity["path"]) / name, "frozen_base_and_tokenizer", expected=record["sha256"])
        proofs[scene] = {"training_directory": str(root), "best_adapter_bf16": str(directory),
                         "run_config_sha256": sha256(root / "run_config.json"),
                         "evaluation_sha256": sha256(root / "evaluation.json"),
                         "conversion_sha256": sha256(root / "bf16_conversion_audit.json")}
    return proofs


def build_joint_systems(targets: Mapping[str, Any], output: Path, files: dict[str, Any]) -> dict[str, Any]:
    """Serialize prespecified static systems from already frozen scene bindings.

Each combined scene delta must be bit-identical to the source point. This
prevents a dictionary generated on another GPU from silently changing a
scene while the report reuses its old prediction.
"""
    import copy
    from .deployment import deployment_files, load_bundle, materialize_binding, write_bundle
    from .gpu_evaluate import content_digest
    from .state import ParameterOrganizationState

    def find(scene: str, metric: str, *, rank: int | None = None, source: str | None = None) -> dict[str, Any]:
        matching = [row for row in targets[scene]["records"] if row["metric"] == metric
                    and (rank is None or row["parameters"].get("rank") == rank)
                    and (source is None or row["source_scene"] == source)
                    and (source is None or row["family"] == "B")]
        if len(matching) != 1:
            raise ValueError(f"joint system source point is missing or ambiguous: {scene}/{metric}/{rank}/{source}")
        return matching[0]

    specifications = [("all_independent", "independent", None, None)]
    specifications.extend((f"all_direct_rank{rank}", "direct_rank", rank, None) for rank in (1, 2, 4))
    specifications.extend((f"star_{source}_{metric}", metric, 4, source)
                          for source in SCENES for metric in ("jvp", "parameter"))
    result = {}
    for system_id, metric, rank, source in specifications:
        source_rows = {scene: (find(scene, "independent") if scene == source
                               else find(scene, metric, rank=rank, source=source)) for scene in SCENES}
        combined = ParameterOrganizationState(version=1)
        router = None
        expected_deltas, prediction_sources = {}, {}
        for scene, row in source_rows.items():
            state, candidate_router = load_bundle(row["bundle_path"])
            if router is None:
                router = candidate_router
                combined.schema_registry = copy.deepcopy(state.schema_registry)
            elif (content_digest(router) != content_digest(candidate_router)
                  or combined.schema_registry != state.schema_registry):
                raise ValueError("joint system source points do not share router/Schema assets")
            binding = copy.deepcopy(state.bindings[scene])
            if binding.family != "D":
                combined.groups.setdefault(binding.group_id, copy.deepcopy(state.groups[binding.group_id]))
            combined.bind(binding)
            expected_deltas[scene] = row["scene_delta_sha256"][scene]
            original_delta = materialize_binding(state, scene)
            if content_digest(original_delta) != expected_deltas[scene]:
                raise ValueError("joint source point no longer matches its dev parameter identity")
            del original_delta
            prediction_sources[scene] = {"target_scene": scene, "candidate_id": row["candidate_id"],
                                         "source_bundle_path": row["bundle_path"],
                                         "scene_delta_sha256": expected_deltas[scene]}
        if len(combined.groups) != (1 if source is not None else 0):
            raise ValueError("joint system must have exactly one shared group, or none for a reference")
        bundle = output / "joint_deployments" / system_id
        measured = write_bundle(bundle, deployment_files(combined, router=router))
        reloaded, _router = load_bundle(bundle)
        for scene in SCENES:
            delta = materialize_binding(reloaded, scene)
            if content_digest(delta) != expected_deltas[scene]:
                raise ValueError(f"joint dictionary changes source parameters: {system_id}/{scene}; cannot reuse predictions")
            del delta
        record = {"system_id": system_id, "kind": "shared_star" if source is not None else metric,
                  "metric": metric, "source_scene": source, "rank": rank, "bundle_path": str(bundle),
                  "measured_bytes": sum(measured.values()),
                  "bundle_files": {name: {"bytes": size, "sha256": sha256(bundle / name)} for name, size in measured.items()},
                  "prediction_sources": prediction_sources, "scene_delta_sha256": expected_deltas,
                  "exact_source_delta_identity_verified": True, "additional_inference_required": False,
                  "shared_group_count": len(combined.groups),
                  "scope": "prespecified static four-scene deployment; not an optimized stream or global Pareto optimum"}
        _bundle_files({**record, "vector": {"deployment_bytes": record["measured_bytes"]}}, files)
        result[system_id] = record
    return result


def pin_seed_group_evidence(dev: Mapping[str, Any], dev_directory: Path, files: dict[str, Any],
                            canonical: dict[str, Any]) -> None:
    """Lock the small shared atom artifacts, not the full JVP/projection cache."""
    import torch
    from .gpu_evaluate import content_digest

    records = dev["seed_group_cache"]
    if set(records) != set(dev["compatibility"]):
        raise ValueError("seed cache evidence does not cover all reusable source groups")
    evidence_path = dev_directory / "seed_group_cache.json"
    if _read(evidence_path) != records:
        raise ValueError("dev seed-group evidence differs from its saved manifest")
    _pin(files, evidence_path, "seed_dictionary_audit_evidence")
    for group, record in records.items():
        identity = record["identity"]
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if key != record["cache_key"] or identity["group_id"] != group:
            raise ValueError("seed dictionary cache identity is inconsistent")
        source = identity["seed_scene"]
        entry = Path(record["entry_path"])
        _pin(files, entry / "atoms.pt", "seed_dictionary_audit_only_not_deployment", expected=record["payload_sha256"])
        _pin(files, entry / "provenance.json", "seed_dictionary_audit_evidence", expected=record["provenance_sha256"])
        provenance = _read(entry / "provenance.json")
        if (provenance["identity"] != identity or provenance["payload_sha256"] != record["payload_sha256"]
                or provenance["dictionary_sha256"] != record["dictionary_sha256"]):
            raise ValueError("seed dictionary provenance is inconsistent")
        payload = torch.load(entry / "atoms.pt", map_location="cpu", weights_only=True)
        if content_digest(payload["modules"]) != record["dictionary_sha256"]:
            raise ValueError("seed dictionary tensor content differs from its identity")
        stable = {name: record[name] for name in
                  ("cache_key", "dictionary_sha256", "payload_sha256", "provenance_sha256", "entry_path", "identity")}
        if source in canonical and canonical[source] != stable:
            raise ValueError("different targets did not reuse the same exact source dictionary")
        canonical[source] = stable


def freeze_controls(campaign: str | Path, output: str | Path) -> dict[str, Any]:
    """Complete all four dev checks and publish one immutable global test list."""
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    reject_previous_test(campaign)
    reference = campaign / "freeze_ref.json"
    if reference.exists():
        raise FileExistsError("global freeze reference already exists; refusing refreeze")
    files: dict[str, Any] = {}
    data_ref = _read(campaign / "data_manifest_ref.json")
    manifest_path = Path(data_ref["manifest_path"]).resolve()
    _assert_sha(manifest_path, data_ref["manifest_sha256"])
    manifest = _read(manifest_path)
    if tuple(sorted(manifest["scenes"])) != SCENES:
        raise ValueError("freeze requires exactly the four registered scenes")
    _pin(files, campaign / "data_manifest_ref.json", "data_reference")
    _pin(files, manifest_path, "split_manifest", expected=data_ref["manifest_sha256"])
    for scene, info in manifest["scenes"].items():
        for split in ("train", "dev", "test"):
            _pin(files, info[split], f"{split}_data", expected=info["sha256"][split], deferred=split == "test")
    for key in ("calibration", "components"):
        _pin(files, manifest[f"{key}_path"], key, expected=manifest[f"{key}_sha256"])
    adapters_path = campaign / "adapters.json"
    adapters = _read(adapters_path)
    if tuple(sorted(adapters)) != SCENES or any(not isinstance(value, str) for value in adapters.values()):
        raise ValueError("adapters.json must be a pure mapping for all four scenes")
    _pin(files, adapters_path, "adapter_mapping")
    training = _training_proof(adapters, manifest, data_ref["manifest_sha256"], files)
    targets, seed_group_evidence = {}, {}
    for scene in SCENES:
        dev_path = campaign / "dev" / scene / "dev_results.json"
        dev = _read(dev_path)
        if (dev.get("status") != "complete_dev_controls" or dev.get("target_scene") != scene
                or dev.get("test_opened") is not False or dev.get("test_selection_performed") is not False
                or dev.get("candidate_count") != 76 or len(dev.get("records", [])) != 76):
            raise ValueError(f"all four complete, dev-only 76-candidate grids are required: {scene}")
        run_path = Path(dev["run_config_path"])
        _pin(files, run_path, "dev_configuration", expected=dev["run_config_sha256"])
        run = _read(run_path)
        if (run.get("manifest_sha256") != data_ref["manifest_sha256"]
                or run.get("adapters_json_sha256") != sha256(adapters_path)
                or run.get("batch_size") != 32 or run.get("inference_representation") != "dense_delta_for_every_family"
                or run.get("test_opened") is not False or run.get("execution_kind") != "real_gpu_controls"):
            raise ValueError("dev data/precision/batch/representation differs from the fixed test protocol")
        precision = run.get("numeric_precision", {})
        if precision != {"tf32_matmul": False, "tf32_cudnn": False, "float32_matmul_precision": "highest"}:
            raise ValueError("dev numerical precision was not fixed to the control protocol")
        for relative, expected in run["source_sha256"].items():
            _pin(files, ROOT / relative, "dev_source", expected=expected)
            _pin(files, dev_path.parent / "source_snapshot" / relative, "dev_source_snapshot", expected=expected)
        for record in run["assets"].values():
            _pin(files, record["path"], "train_only_router_assets", expected=record["sha256"])
        for adapter_scene, record in run["adapters"].items():
            if Path(record["path"]).resolve() != Path(adapters[adapter_scene]).resolve():
                raise ValueError("dev adapter path differs from the fresh registered adapter")
            if not record["tensor_dtypes"] or set(record["tensor_dtypes"].values()) != {"torch.bfloat16"}:
                raise ValueError("dev did not use BF16 independent adapter persistence")
            for name, identity in record["files"].items():
                _pin(files, Path(record["path"]) / name, "dev_independent_adapter", expected=identity["sha256"])
        _pin(files, dev_path, "dev_results")
        _pin(files, dev["signature_provenance_path"], "signature_provenance")
        _pin(files, dev_path.parent / "candidate_results.jsonl", "dev_candidate_log", expected=dev["candidate_results_sha256"])
        expected_groups = {f"candidate_{source}" for source in SCENES if source != scene}
        if set(dev["compatibility"]) != expected_groups:
            raise ValueError("dev source-group set differs from the fixed parent")
        pin_seed_group_evidence(dev, dev_path.parent, files, seed_group_evidence)
        for group in expected_groups:
            for metric in ("jvp", "parameter"):
                group_rows = [r for r in dev["records"] if r["metric"] == metric and r["source_group"] == group]
                if sorted(r["family"] for r in group_rows) != sorted("AAAABBBCCCCC"):
                    raise ValueError("dev grid is not four A, three B and five C per group/metric")
        for row in dev["records"]:
            _bundle_files(row, files)
            for dev_scene, metrics in row["scene_metrics"].items():
                identity = metrics.get("cache_identity", {})
                if (identity.get("split") != "dev" or identity.get("representation") != "dense_delta"
                        or identity.get("data_sha256") != manifest["scenes"][dev_scene]["sha256"]["dev"]):
                    raise ValueError("dev predictions have a different split or numerical representation")
                _pin(files, metrics["prediction_path"], "dev_raw_predictions", expected=metrics["prediction_sha256"])
        selected, selectors = select_frozen_candidates(dev)
        targets[scene] = {"target_scene": scene, "dev_results_path": str(dev_path),
                          "dev_results_sha256": sha256(dev_path), "records": selected,
                          "selectors": selectors, "frozen_candidate_count": len(selected),
                          "independent_candidate_id": next(r["candidate_id"] for r in selected if r["metric"] == "independent")}
        _event("control_target_frozen", target_scene=scene, candidate_count=len(selected))
    for name in ("PROTOCOL.md", "environment_spec.json", "resource_policy.json", "queue_manifest.json"):
        _pin(files, campaign / name, "registered_protocol_and_runtime")
    _pin_source_closure(files)
    runtime = _runtime_spec()
    environment = _read(campaign / "environment_spec.json")
    if runtime["python"] != environment["python"] or runtime["packages"] != environment["packages"]:
        raise ValueError("current runtime versions differ from the registered environment")
    reject_previous_test(campaign)
    _new_output(output)
    joint_systems = build_joint_systems(targets, output, files)
    for scene, target in targets.items():
        _write(output / f"test_list_{scene}.json", target, exclusive=True)
        _pin(files, output / f"test_list_{scene}.json", "frozen_target_test_list")
    frozen = {"format_version": "scfc-controls-freeze-v1", "status": "complete_controls_freeze",
              "created_utc": datetime.now(timezone.utc).isoformat(), "campaign": str(campaign),
              "data_manifest_path": str(manifest_path), "data_manifest_sha256": data_ref["manifest_sha256"],
              "adapters": adapters, "training_proof": training, "targets": targets, "files": files,
              "joint_systems": joint_systems,
              "seed_group_cache": seed_group_evidence,
              "runtime": runtime, "test_contents_read_during_freeze": False,
              "selection_policy": "dev frontiers + prespecified rank4 pairs + train-similarity-selected JVP group frontiers; no test selection",
              "analysis_protocol": {"bootstrap_replicates": 2000, "bootstrap_seed": 20261113,
                                    "confidence_level": .95, "interval": "paired cluster percentile",
                                    "cluster_key": "_control_group_id", "multiplicity": "exploratory; no correction",
                                    "joint_resampling": "paired clusters stratified by scene-membership set",
                                    "joint_metrics": ["macro_f1", "micro_f1", "worst_f1"],
                                    "joint_references": ["all_independent", "all_direct_rank4"],
                                    "joint_pareto_dimensions": ["deployment_bytes", "macro_f1", "micro_f1", "worst_f1", "scene_f1"]},
              "test_protocol": {"batch_size": 32, "subset": False, "subset_size": None,
                                "main_inference": "dense_delta for all families",
                                "native_independent_adapter": "separate sensitivity; paired with dense execution on the same worker/GPU",
                                "old_scenes": "same fixed BF16 independent adapters; reuse one new test reference per scene"}}
    frozen_path = output / "freeze_manifest.json"
    _write(frozen_path, frozen, exclusive=True)
    _write(reference, {"path": str(frozen_path), "sha256": sha256(frozen_path),
                       "status": frozen["status"], "created_utc": frozen["created_utc"]}, exclusive=True)
    return frozen


def verify_frozen_campaign(campaign: Path) -> tuple[dict[str, Any], str]:
    reference = _read(campaign / "freeze_ref.json")
    frozen_path = Path(reference["path"])
    _assert_sha(frozen_path, reference["sha256"])
    frozen = _read(frozen_path)
    if frozen.get("status") != "complete_controls_freeze" or Path(frozen["campaign"]).resolve() != campaign.resolve():
        raise ValueError("test requires the complete global freeze for this campaign")
    if tuple(sorted(frozen["targets"])) != SCENES or _runtime_spec() != frozen["runtime"]:
        raise ValueError("global target list or runtime differs from the freeze")
    for index, (name, record) in enumerate(frozen["files"].items(), 1):
        path = Path(name)
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"frozen byte count mismatch: {path}")
        _assert_sha(path, record["sha256"])
        if index % 128 == 0:
            _event("verify_frozen_files", checked=index, total=len(frozen["files"]))
    for target in frozen["targets"].values():
        for row in target["records"]:
            bundle = Path(row["bundle_path"])
            if {str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.is_file()} != set(row["bundle_files"]):
                raise ValueError("frozen deployment inventory changed")
    for system in frozen.get("joint_systems", {}).values():
        bundle = Path(system["bundle_path"])
        if {str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.is_file()} != set(system["bundle_files"]):
            raise ValueError("frozen joint deployment inventory changed")
    return frozen, reference["sha256"]


def aggregate_test_vector(scene_metrics: Mapping[str, Any], target: str, measured_bytes: int) -> dict[str, Any]:
    if tuple(sorted(scene_metrics)) != SCENES:
        raise ValueError("test vector requires exactly four scenes")
    scores, counts = {}, {key: 0 for key in ("tp", "fp", "fn")}
    for scene, metrics in scene_metrics.items():
        span = metrics["span_multiset"]
        score = float(span["f1"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("invalid held-out F1")
        scores[scene] = score
        for key in counts:
            count = span[key]
            if isinstance(count, bool) or int(count) != count or count < 0:
                raise ValueError("invalid held-out extraction count")
            counts[key] += int(count)
    denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
    old = {scene: score for scene, score in scores.items() if scene != target}
    return {"deployment_bytes": measured_bytes, "macro_f1": sum(scores[scene] for scene in SCENES) / 4,
            "micro_f1": 2 * counts["tp"] / denominator if denominator else 0.0,
            "worst_f1": min(scores.values()), "scene_f1": scores,
            "old_scene_f1": old, "old_scene_delta": {scene: 0.0 for scene in old},
            "pooled_span_counts": counts}


def _group_map(manifest: Mapping[str, Any], scene: str) -> dict[str, str]:
    mapping = {}
    with Path(manifest["scenes"][scene]["test"]).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            row = json.loads(line)
            identifier = str(row.get("id", index))
            if identifier in mapping or not row.get("_control_group_id"):
                raise ValueError("test IDs must be unique and have fixed resampling-group IDs")
            mapping[identifier] = str(row["_control_group_id"])
    return mapping


def attach_prediction_groups(metrics: Mapping[str, Any], groups: Mapping[str, str], output: Path) -> dict[str, Any]:
    """Preserve raw predictions and save a separately hashed, group-annotated copy."""
    source = Path(metrics["prediction_path"])
    if metrics.get("prediction_sha256"):
        _assert_sha(source, metrics["prediction_sha256"])
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with source.open(encoding="utf-8") as reader, output.open("x", encoding="utf-8") as writer:
        for line in reader:
            row = json.loads(line)
            identifier = str(row["example_id"])
            if identifier not in groups or identifier in seen:
                raise ValueError("prediction ID is missing from holdout or duplicated")
            seen.add(identifier)
            row["_control_group_id"] = groups[identifier]
            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
    if seen != set(groups):
        raise ValueError("predictions do not cover the complete frozen holdout")
    return {**metrics, "original_prediction_path": str(source), "original_prediction_sha256": sha256(source),
            "prediction_path": str(output), "prediction_sha256": sha256(output),
            "control_group_count": len(set(groups.values())), "full_holdout_id_coverage": True}


def _check_test_metrics(metrics: Mapping[str, Any], scene: str, count: int, representation: str) -> None:
    identity = metrics.get("cache_identity", {})
    if (metrics.get("split") != "test" or metrics.get("scene_id") != scene or metrics.get("subset") is not False
            or metrics.get("subset_size") is not None or metrics.get("requested_batch_size") != 32
            or metrics.get("evaluated_samples") != count or identity.get("representation") != representation):
        raise ValueError("test metrics do not follow the frozen full-holdout evaluation protocol")


def _baseline(scene: str, *, evaluator: Any, frozen: Mapping[str, Any], frozen_sha: str,
              manifest: Mapping[str, Any], output: Path, campaign: Path, groups: Mapping[str, str],
              gpu: Mapping[str, Any]) -> dict[str, Any]:
    from scfc_select_v2.lora_io import adapter_deltas
    from .gpu_evaluate import content_digest

    cache = campaign / "test_reference_cache"
    cache.mkdir(exist_ok=True)
    record_path, lock_path = cache / f"{scene}.json", cache / f"{scene}.lock"
    _event("independent_reference_wait", scene=scene)
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if record_path.exists():
            record = _read(record_path)
            if record.get("freeze_manifest_sha256") != frozen_sha or record.get("scene_id") != scene:
                raise ValueError("independent test cache belongs to another freeze")
            metrics = record["metrics"]
            _check_test_metrics(metrics, scene, manifest["scenes"][scene]["counts"]["test"], "dense_delta")
            if (metrics["cache_identity"].get("payload_sha256") != record["dense_payload_sha256"]
                    or metrics["cache_identity"].get("data_sha256") != manifest["scenes"][scene]["sha256"]["test"]):
                raise ValueError("independent reference payload or test-data identity differs")
            _assert_sha(Path(metrics["prediction_path"]), metrics["prediction_sha256"])
            _assert_sha(Path(metrics["original_prediction_path"]), metrics["original_prediction_sha256"])
            _event("independent_reference_reuse", scene=scene)
            return metrics
        deltas = adapter_deltas(frozen["adapters"][scene])
        signature = content_digest(deltas)
        metrics = evaluator.evaluate_deltas(scene, deltas, split="test", subset=False, subset_size=None,
                                             tag="frozen_independent_dense")
        del deltas
        _check_test_metrics(metrics, scene, manifest["scenes"][scene]["counts"]["test"], "dense_delta")
        metrics = attach_prediction_groups(metrics, groups, output / "predictions_with_groups" / f"independent_dense_{scene}.jsonl")
        metrics["independent_reference_execution"] = {"gpu": dict(gpu), "output_root": str(output),
                                                       "freeze_manifest_sha256": frozen_sha}
        _write(record_path, {"freeze_manifest_sha256": frozen_sha, "scene_id": scene,
                             "dense_payload_sha256": signature, "metrics": metrics}, exclusive=True)
        return metrics


def test_controls(campaign: str | Path, output: str | Path, scene: str) -> dict[str, Any]:
    """Evaluate only globally frozen candidates; never launch from dev directly."""
    if scene not in SCENES:
        raise ValueError("unknown controlled target scene")
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError("test output must be new")
    # Record test access before reading holdout bytes during SHA verification.
    reference = _read(campaign / "freeze_ref.json")
    _assert_sha(Path(reference["path"]), reference["sha256"])
    if _read(reference["path"]).get("status") != "complete_controls_freeze":
        raise ValueError("global freeze is incomplete")
    gpu = guard_single_gpu()
    _new_output(output)
    marker = {"status": "started", "target_scene": scene, "output": str(output),
              "freeze_manifest_sha256": reference["sha256"], "gpu": gpu,
              "created_utc": datetime.now(timezone.utc).isoformat()}
    _write(output / "test_start.json", marker, exclusive=True)
    attempt_id = hashlib.sha256(str(output).encode()).hexdigest()[:24]
    _write(campaign / "test_executions" / f"{scene}_{attempt_id}.json", marker, exclusive=True)
    evaluator = None
    try:
        frozen, frozen_sha = verify_frozen_campaign(campaign)
        import torch
        from .controls_data import activate_control_splits
        from .deployment import load_bundle, materialize_binding
        from .gpu_evaluate import GPUEvaluator, content_digest

        torch.set_num_threads(8)
        torch.manual_seed(13)
        precision = configure_control_precision()
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("test requires one permitted visible GPU")
        props = torch.cuda.get_device_properties(0)
        if str(props.uuid).removeprefix("GPU-").lower() != gpu["uuid"].removeprefix("GPU-").lower():
            raise RuntimeError("test CUDA UUID differs from permitted physical GPU")
        manifest = activate_control_splits(frozen["data_manifest_path"], validate_splits=("train", "dev", "test"))
        grouping = {name: _group_map(manifest, name) for name in SCENES}
        evaluator = GPUEvaluator(output / "evaluation", device="cuda:0", dtype="bfloat16",
                                 batch_size=32, min_batch_size=1, allow_test=True)
        # Each worker starts with its own scene, allowing independent references
        # to be computed in parallel. Locks are released after each scene.
        baseline = {name: _baseline(name, evaluator=evaluator, frozen=frozen, frozen_sha=frozen_sha,
                                    manifest=manifest, output=output, campaign=campaign, groups=grouping[name], gpu=gpu)
                    for name in [scene, *(name for name in SCENES if name != scene)]}
        expected_hashes = {name: value["cache_identity"]["payload_sha256"] for name, value in baseline.items()}
        records = []
        for row in frozen["targets"][scene]["records"]:
            _event("control_test_candidate_start", scene=scene, candidate_id=row["candidate_id"])
            bundle = Path(row["bundle_path"])
            state, _router = load_bundle(bundle)
            if tuple(sorted(state.bindings)) != SCENES:
                raise ValueError("frozen test bundle does not cover four scenes")
            for old_scene in SCENES:
                if old_scene == scene:
                    continue
                if state.bindings[old_scene].family != "D":
                    raise ValueError("old scene in controlled test is not independent")
                delta = materialize_binding(state, old_scene)
                if content_digest(delta) != expected_hashes[old_scene]:
                    raise ValueError("old-scene binding differs from the fixed BF16 reference")
                del delta
            target_delta = materialize_binding(state, scene)
            if row["metric"] == "independent":
                if content_digest(target_delta) != expected_hashes[scene]:
                    raise ValueError("independent candidate differs from the frozen baseline")
                target_metrics = baseline[scene]
            else:
                metrics = evaluator.evaluate_deltas(scene, target_delta, split="test", subset=False, subset_size=None,
                                                    tag="frozen_candidate")
                _check_test_metrics(metrics, scene, manifest["scenes"][scene]["counts"]["test"], "dense_delta")
                name = hashlib.sha256(row["candidate_id"].encode()).hexdigest()[:24]
                target_metrics = attach_prediction_groups(metrics, grouping[scene], output / "predictions_with_groups" / f"{name}.jsonl")
            del target_delta
            measured = sum((bundle / name).stat().st_size for name in row["bundle_files"])
            if measured != row["vector"]["deployment_bytes"]:
                raise ValueError("frozen bundle bytes changed before inference")
            metrics_by_scene = {**baseline, scene: target_metrics}
            record = {key: row[key] for key in ("candidate_id", "metric", "source_group", "source_scene", "family",
                                                "parameters", "bundle_path", "freeze_reasons")}
            record.update({"measured_bytes": measured, "target_metrics": target_metrics,
                           "scene_metrics": metrics_by_scene,
                           "vector": aggregate_test_vector(metrics_by_scene, scene, measured)})
            records.append(record)
            with (output / "test_records.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        from scfc_select_v2.lora_io import adapter_deltas

        # A shared independent reference may have been generated by another
        # worker/GPU. Pair native loading with this worker's own dense execution
        # (a cache hit when this worker computed its target reference itself).
        sensitivity_delta = adapter_deltas(frozen["adapters"][scene])
        sensitivity_dense = evaluator.evaluate_deltas(scene, sensitivity_delta, split="test", subset=False,
                                                       subset_size=None, tag="native_sensitivity_dense_reference")
        del sensitivity_delta
        _check_test_metrics(sensitivity_dense, scene, manifest["scenes"][scene]["counts"]["test"], "dense_delta")
        sensitivity_dense = attach_prediction_groups(sensitivity_dense, grouping[scene],
                                                       output / "predictions_with_groups" / "native_sensitivity_dense_reference.jsonl")
        native = evaluator.evaluate_adapter(scene, frozen["adapters"][scene], split="test", subset=False, subset_size=None,
                                             tag="native_bf16_independent_sensitivity")
        _check_test_metrics(native, scene, manifest["scenes"][scene]["counts"]["test"], "adapter")
        native = attach_prediction_groups(native, grouping[scene], output / "predictions_with_groups" / "native_independent.jsonl")
        # Close off accidental list changes: every and only frozen ID is emitted.
        if {r["candidate_id"] for r in records} != {r["candidate_id"] for r in frozen["targets"][scene]["records"]}:
            raise RuntimeError("test output does not exactly cover the frozen candidate set")
        result = {"format_version": "scfc-controls-test-v1", "status": "complete_controls_test",
                  "target_scene": scene, "freeze_manifest_sha256": frozen_sha,
                  "data_manifest_sha256": frozen["data_manifest_sha256"], "gpu": gpu,
                  "numeric_precision": precision, "runtime": frozen["runtime"],
                  "records": records, "candidate_count": len(records), "independent_dense": baseline,
                  "independent_native_adapter": {scene: native},
                  "native_sensitivity_dense_reference": {scene: sensitivity_dense},
                  "native_adapter_scope": "separate factor-vs-dense floating-point sensitivity; excluded from main vectors",
                  "selectors": frozen["targets"][scene]["selectors"],
                  "selection_after_test": False, "new_candidates_after_test": False,
                  "batch_scope": "requested 32; each metric preserves effective_batch_size and oom_retries",
                  "old_scene_scope": "fixed independent bindings, not consolidation or routed-forgetting evidence"}
        _write(output / "test_results.json", result, exclusive=True)
        return result
    except BaseException as error:
        _write(output / "failure.json", {"status": "failed", "error_type": type(error).__name__, "error": str(error),
                                          "freeze_manifest_sha256": reference["sha256"],
                                          "test_started_marker_retained": True})
        raise
    finally:
        if evaluator is not None:
            evaluator.close()


# Do not let pytest treat this public workflow entry point as a unit test.
test_controls.__test__ = False
