"""Resume dev computation by importing only verified complete evaluations.

The frozen dev driver still creates every candidate and deployment bundle.
This module adds a checked cache source to its real evaluator, never supplies
an injected evaluator or changes the candidate grid. Partial generations are
not checkpoints and are never imported.
"""
from __future__ import annotations

import copy
import hashlib
import json
import platform
import shutil
import threading
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import torch

from scfc_lora.span_data import gold_entities
from scfc_lora.span_metrics import compute_span_metrics
from scfc_select_v2.evaluate import dev_screening_subset, load_scene_examples, scene_types
from scfc_select_v2.paths import BASE_MODEL, SCHEMA_PATH
from . import controls_dev as dev
from .controls_data import activate_control_splits
from .controls_train import configure_control_precision
from .deployment import load_bundle, materialize_binding
from .gpu_evaluate import GPUEvaluator, content_digest

ROOT = Path(__file__).resolve().parents[1]
RESUME_SOURCES = ("scfc_select_v3/controls_resume.py", "scripts/v3/resume_controls_dev.py")
PRECISION = {"tf32_matmul": False, "tf32_cudnn": False, "float32_matmul_precision": "highest"}
TRANSIENT_METRIC_KEYS = {"cache_hit", "requested_cache_key", "requested_tag"}
_DRIVER_LOCK = threading.RLock()


@dataclass(frozen=True)
class ResumeDevControlConfig(dev.DevControlConfig):
    reuse_from: str = ""
    reuse_run_config_sha256: str = ""
    reuse_candidate_results_sha256: str = ""
    reuse_audit_path: str = ""
    reuse_audit_content_sha256: str = ""
    recovery_mode: str = "verified_complete_evaluation_cache_only"


@dataclass(frozen=True)
class VerifiedDevReuse:
    entries: dict[str, dict[str, Any]]
    audit: dict[str, Any]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _precision() -> dict[str, Any]:
    return {"tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def _stable_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if key not in TRANSIENT_METRIC_KEYS}


def _inside(path: str | Path, parent: Path, description: str) -> Path:
    result = Path(path).resolve()
    if not result.is_relative_to(parent.resolve()):
        raise ValueError(f"{description} must belong to the validated source directory")
    return result


def validate_reuse_source(config: dev.DevControlConfig, reuse_from: str | Path) -> VerifiedDevReuse:
    """Read/check train and dev artifacts only; no CUDA or test file access."""
    source, output = Path(reuse_from).resolve(), Path(config.output_dir).resolve()
    if not source.is_dir() or output.exists() or output.is_symlink():
        raise ValueError("resume requires an existing source and a new output directory")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("resume source and output directories must be disjoint")
    run_path, rows_path = source / "run_config.json", source / "candidate_results.jsonl"
    run = _read(run_path)
    verified_files: dict[str, dict[str, Any]] = {}

    def verify(path: str | Path, expected: str | None = None, size: int | None = None) -> str:
        path = Path(path).resolve()
        key = str(path)
        if key not in verified_files:
            verified_files[key] = {"sha256": dev.file_sha256(path), "bytes": path.stat().st_size}
        record = verified_files[key]
        if (expected is not None and record["sha256"] != expected) or (size is not None and record["bytes"] != size):
            raise ValueError(f"reuse artifact checksum/size mismatch: {path}")
        return record["sha256"]

    if (run.get("execution_kind") != "real_gpu_controls" or run.get("test_opened") is not False
            or run.get("evaluation_split") != "dev" or run.get("subset_size") != dev.DEV_SCREEN_SIZE
            or run.get("numeric_precision") != PRECISION or run.get("storage_dtype") != "bfloat16"
            or run.get("inference_representation") != "dense_delta_for_every_family"
            or Path(run.get("output_dir", "")).resolve() != source):
        raise ValueError("reuse source is not a real dev-only run with the fixed precision policy")
    fixed_fields = ("target_scene", "batch_size", "cpu_threads", "seed", "signature_text_batch_size",
                    "signature_direction_batch_size", "signature_probe_bytes")
    if any(run.get(key) != getattr(config, key) for key in fixed_fields) or config.batch_size != 32:
        raise ValueError("recovery settings differ from the source control protocol")
    grid = {"etas": list(dev.ETA_GRID), "ranks": list(dev.RANK_GRID), "block_budgets": list(dev.BLOCK_BUDGETS)}
    if run.get("grid") != grid or run.get("python") != platform.python_version() or run.get("torch") != str(torch.__version__):
        raise ValueError("recovery grid or Python/Torch runtime differs from the source")
    manifest_sha = verify(config.manifest, run["manifest_sha256"])
    verify(run["manifest"], manifest_sha)
    manifest = activate_control_splits(config.manifest, validate_splits=("train", "dev"))
    verify(manifest["calibration_path"], manifest["calibration_sha256"])
    for scene, info in manifest["scenes"].items():
        for split in ("train", "dev"):
            verify(info[split], info["sha256"][split])
    verify(config.adapters_json, run["adapters_json_sha256"])
    verify(run["adapters_json"], run["adapters_json_sha256"])
    adapters, provenance = dev._read_adapters(Path(config.adapters_json), set(manifest["scenes"]))
    if provenance != run["adapters"]:
        raise ValueError("recovery adapters differ from the source BF16 adapters")
    _, _, assets = dev._read_assets(Path(config.assets_dir), manifest)
    if set(assets) != set(run["assets"]):
        raise ValueError("recovery routing asset inventory differs")
    for name, asset in assets.items():
        original = run["assets"][name]
        verify(asset["path"], original["sha256"])
        verify(original["path"], original["sha256"])

    for relative, expected in run["source_sha256"].items():
        verify(_inside(ROOT / relative, ROOT, "implementation source"), expected)
        verify(_inside(source / "source_snapshot" / relative, source / "source_snapshot", "source snapshot"), expected)

    # Canonical evaluation identities contain the base path, not weight hashes.
    # Fresh-training proofs also bind loader/schema dependencies outside the
    # evaluator's own implementation digest, so verify that closure as well.
    base_identity = None
    for scene, adapter in adapters.items():
        for name, record in provenance[scene]["files"].items():
            verify(Path(adapter) / name, record["sha256"], record["bytes"])
        proof_path = Path(adapter).parent / "run_config.json"
        proof = _read(proof_path)
        verify(proof_path)
        if (proof.get("status") != "complete_fresh_control_train_dev_only"
                or proof.get("manifest_sha256") != manifest_sha):
            raise ValueError("recovery requires the same completed fresh training proofs")
        for split in ("train", "dev"):
            if proof["input_data"][split]["sha256"] != manifest["scenes"][scene]["sha256"][split]:
                raise ValueError("fresh training proof uses different control data")
        for relative, expected in proof["source_sha256"].items():
            verify(_inside(ROOT / relative, ROOT, "training implementation source"), expected)
        verify(proof["schema_path"], proof["schema_sha256"])
        identity = proof["base_model_identity"]
        if (Path(identity["path"]).resolve() != Path(BASE_MODEL).resolve()
                or base_identity is not None and identity != base_identity):
            raise ValueError("recovery base model differs from fresh training")
        base_identity = identity
        for name, record in identity["files"].items():
            verify(_inside(Path(identity["path"]) / name, Path(identity["path"]), "base file"),
                   record["sha256"], record["bytes"])

    schema_sha = verify(SCHEMA_PATH)
    implementation = GPUEvaluator._implementation_digest()
    examples = {scene: dev_screening_subset(load_scene_examples(scene, "dev"), dev.DEV_SCREEN_SIZE)
                for scene in manifest["scenes"]}
    expected_types = {scene: scene_types(scene) for scene in manifest["scenes"]}
    for scene, values in examples.items():
        if len(values) != min(dev.DEV_SCREEN_SIZE, manifest["scenes"][scene]["counts"]["dev"]):
            raise ValueError("dev sample counts differ from the source manifest")

    rows = []
    with rows_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                raise ValueError("candidate log contains an incomplete/empty row")
            rows.append(json.loads(line))
    if not rows or len({row["candidate_id"] for row in rows}) != len(rows) or len(rows) > 76:
        raise ValueError("reuse needs unique complete candidate records from the registered grid")
    if rows[0]["candidate_id"] != f"independent|{config.target_scene}|D|bf16":
        raise ValueError("reuse candidate log must begin with the independent BF16 reference")
    entries: dict[str, dict[str, Any]] = {}
    entry_proofs: dict[str, Any] = {}
    checked_predictions: set[tuple[str, str]] = set()
    materialized: dict[str, str] = {}
    baseline = rows[0]["scene_metrics"]
    for row in rows:
        if set(row["scene_metrics"]) != set(manifest["scenes"]) or row["target_metrics"] != row["scene_metrics"][config.target_scene]:
            raise ValueError("candidate performance does not cover the fixed four-scene state")
        bundle = _inside(row["bundle_path"], source / "candidate_deployments", "candidate bundle")
        inventory = {str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.is_file()}
        if inventory != set(row["bundle_files"]):
            raise ValueError("candidate deployment inventory differs from its completed record")
        total = 0
        for name, record in row["bundle_files"].items():
            path = _inside(bundle / name, bundle, "bundle component")
            verify(path, record["sha256"], record["bytes"])
            total += record["bytes"]
        expected_vector = dev._vector(row["scene_metrics"], target_scene=config.target_scene,
                                     baseline=baseline, steady_bytes=total).to_record()
        if row["vector"] != expected_vector or row["evaluation_protocol"] != {
                "split": "dev", "subset_size": dev.DEV_SCREEN_SIZE, "representation": "dense_delta",
                "from_reloaded_bundle": True}:
            raise ValueError("completed candidate vector/cost/protocol is inconsistent")
        state, _ = load_bundle(bundle)
        if set(state.bindings) != set(manifest["scenes"]):
            raise ValueError("candidate bundle omits a controlled scene")
        for scene, metrics in row["scene_metrics"].items():
            binding = state.bindings[scene]
            if scene != config.target_scene and binding.family != "D":
                raise ValueError("old-scene binding differs from the independent fixed parent")
            if binding.family == "D":
                signature = content_digest({name: verify(Path(binding.full_adapter) / name)
                                            for name in ("adapter_model.safetensors", "adapter_config.json")})
            else:
                signature = content_digest({"binding": binding, "group": state.groups[binding.group_id]})
            if signature not in materialized:
                delta = materialize_binding(state, scene)
                materialized[signature] = content_digest(delta)
                del delta
            payload_sha = materialized[signature]
            if payload_sha != row["scene_delta_sha256"][scene]:
                raise ValueError("candidate materialization differs from its recorded parameter hash")
            if scene != config.target_scene and payload_sha != rows[0]["scene_delta_sha256"][scene]:
                raise ValueError("completed candidate changed an old-scene parameter")
            identity = metrics["cache_identity"]
            expected_identity = {
                "version": GPUEvaluator.CACHE_VERSION, "implementation": implementation,
                "base_model": BASE_MODEL, "dtype": "bfloat16", "scene_id": scene,
                "split": "dev", "subset": True, "subset_size": dev.DEV_SCREEN_SIZE,
                "payload_sha256": payload_sha, "representation": "dense_delta",
                "data_sha256": manifest["scenes"][scene]["sha256"]["dev"], "schema_sha256": schema_sha,
                "max_new_tokens": manifest["scenes"][scene]["max_new_tokens"],
                "requested_batch_size": 32, "min_batch_size": 1,
                "generation": {"do_sample": False, "num_beams": 1}}
            if identity != expected_identity:
                raise ValueError("completed evaluation has a different canonical cache identity")
            key = content_digest(identity)
            if metrics.get("canonical_cache_key") != key:
                raise ValueError("completed evaluation canonical cache key is invalid")
            cache_file = source / "evaluation/eval_cache" / (hashlib.sha256(key.encode()).hexdigest() + ".json")
            saved = _read(cache_file)
            if _stable_metrics(metrics) != saved:
                raise ValueError("candidate metrics differ from their complete evaluation cache")
            count = len(examples[scene])
            if (metrics.get("scene_id") != scene or metrics.get("split") != "dev"
                    or metrics.get("subset") is not True or metrics.get("subset_size") != dev.DEV_SCREEN_SIZE
                    or metrics.get("requested_batch_size") != 32 or metrics.get("evaluated_samples") != count
                    or metrics.get("samples") != count):
                raise ValueError("completed metrics do not cover the registered dev subset")
            prediction = _inside(metrics["prediction_path"], source / "evaluation/predictions", "complete prediction")
            if ".partial" in prediction.name or ".tmp" in prediction.name:
                raise ValueError("partial prediction files cannot be reused")
            verify(prediction, metrics["prediction_sha256"])
            prediction_key = (str(prediction), metrics["prediction_sha256"])
            if prediction_key not in checked_predictions:
                prediction_rows = [json.loads(line) for line in prediction.open(encoding="utf-8")]
                if len(prediction_rows) != count:
                    raise ValueError("complete prediction row count differs from the dev subset")
                for observed, example in zip(prediction_rows, examples[scene]):
                    if (str(observed["example_id"]) != str(example.example_id) or observed["scene_id"] != scene
                            or observed["split"] != "dev" or observed["text"] != example.text
                            or observed["tokens"] != list(example.tokens) or observed["gold_entities"] != gold_entities(example)
                            or observed["schema_types"] != expected_types[scene]):
                        raise ValueError("completed predictions differ from the frozen dev examples/schema")
                recomputed = compute_span_metrics(prediction_rows, expected_types[scene])
                if any(metrics.get(name) != value for name, value in recomputed.items()):
                    raise ValueError("completed prediction re-scoring differs from saved metrics")
                checked_predictions.add(prediction_key)
            if key in entries and entries[key] != saved:
                raise ValueError("contradictory metrics share a canonical evaluation key")
            entries[key] = saved
            if key not in entry_proofs:
                entry_proofs[key] = {"cache_path": str(cache_file), "cache_sha256": verify(cache_file),
                                     "prediction_path": str(prediction), "prediction_sha256": metrics["prediction_sha256"],
                                     "scene_id": scene, "evaluated_samples": count, "candidate_ids": []}
            entry_proofs[key]["candidate_ids"].append(row["candidate_id"])
        del state

    audit = {"format_version": "scfc-controls-dev-reuse-v1", "status": "verified_complete_dev_cache_source",
             "reuse_from": str(source), "source_run_config_sha256": verify(run_path),
             "source_candidate_results_sha256": verify(rows_path), "manifest_sha256": manifest_sha,
             "numeric_precision": PRECISION, "completed_candidate_count": len(rows), "cache_entry_count": len(entries),
             "complete_candidate_ids": [row["candidate_id"] for row in rows], "entries": entry_proofs,
             "verified_files": verified_files,
             "excluded_partial_files": [str(p) for p in sorted((source / "evaluation/predictions").glob("*.partial.jsonl"))],
             "selection_changed": False, "partial_predictions_reused": False, "test_opened": False,
             "reuse_rule": "only complete candidate-referenced metrics; actual new payload/data/implementation identity must match"}
    return VerifiedDevReuse(entries=entries, audit=audit)


def reuse_evaluator_class(plan: VerifiedDevReuse) -> type[GPUEvaluator]:
    """Real evaluator subclass: populate the unchanged canonical cache API."""
    class VerifiedReuseEvaluator(GPUEvaluator):
        def __init__(self, output_root, **kwargs):
            super().__init__(output_root, **kwargs)
            self._reuse_keys: set[str] = set()
            self._reuse_hits = 0
            try:
                if self.allow_test or _precision() != PRECISION:
                    raise ValueError("reuse evaluator must use dev-only fixed numerical precision")
                imported, skipped = [], []
                for key, metrics in plan.entries.items():
                    expected = metrics["cache_identity"]
                    actual = self._identity(metrics["scene_id"], expected["payload_sha256"], split="dev",
                                            subset=True, subset_size=dev.DEV_SCREEN_SIZE, representation="dense_delta")
                    if actual != expected or content_digest(actual) != key:
                        skipped.append(key)
                        continue
                    if dev.file_sha256(metrics["prediction_path"]) != metrics["prediction_sha256"]:
                        raise ValueError("complete prediction changed after recovery validation")
                    self._store(key, copy.deepcopy(metrics))
                    self._reuse_keys.add(key)
                    imported.append(key)
                dev._json(Path(output_root).parent / "reuse_import.json", {
                    "status": "complete_verified_dev_cache_import", "imported_cache_keys": imported,
                    "runtime_identity_mismatch_keys": skipped, "imported_count": len(imported),
                    "partial_predictions_reused": False, "source": plan.audit["reuse_from"]})
            except BaseException:
                self.close()
                raise

        def _cached(self, key):
            if key in self._reuse_keys:
                if _precision() != PRECISION:
                    raise ValueError("numerical precision changed before a reused cache lookup")
                self._reuse_hits += 1
            return super()._cached(key)

        def close(self):
            try:
                dev._json(self.output_root.parent / "reuse_execution.json", {
                    "imported_cache_count": len(getattr(self, "_reuse_keys", ())),
                    "reused_cache_lookup_count": getattr(self, "_reuse_hits", 0),
                    "candidate_generation_changed": False, "partial_predictions_reused": False})
            finally:
                super().close()

    return VerifiedReuseEvaluator


@contextmanager
def _resume_driver(plan: VerifiedDevReuse):
    """Limit constructor/snapshot substitution to this single driver call."""
    with _DRIVER_LOCK:
        original_evaluator, original_snapshot = dev.GPUEvaluator, dev._source_snapshot

        def snapshot(output):
            hashes = original_snapshot(output)
            for relative in RESUME_SOURCES:
                source = ROOT / relative
                destination = Path(output) / "source_snapshot" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                hashes[relative] = dev.file_sha256(source)
            dev._json(Path(output) / "reuse_provenance.json", plan.audit)
            return hashes

        dev.GPUEvaluator, dev._source_snapshot = reuse_evaluator_class(plan), snapshot
        try:
            yield
        finally:
            dev.GPUEvaluator, dev._source_snapshot = original_evaluator, original_snapshot


def run_resume_dev_controls(config: dev.DevControlConfig, reuse_from: str | Path) -> dict[str, Any]:
    """Run the original complete candidate grid in a new output directory."""
    if config.device not in ("cuda", "cuda:0"):
        raise ValueError("real recovery runs require one permitted CUDA device")
    configure_control_precision()
    torch.set_num_threads(config.cpu_threads)
    plan = validate_reuse_source(config, reuse_from)
    values = {field.name: getattr(config, field.name) for field in fields(dev.DevControlConfig)}
    recovered = ResumeDevControlConfig(**values, reuse_from=plan.audit["reuse_from"],
        reuse_run_config_sha256=plan.audit["source_run_config_sha256"],
        reuse_candidate_results_sha256=plan.audit["source_candidate_results_sha256"],
        reuse_audit_path=str(Path(config.output_dir).resolve() / "reuse_provenance.json"),
        reuse_audit_content_sha256=content_digest(plan.audit))
    with _resume_driver(plan):
        # Supplying evaluator/bank arguments here would mark the run as a
        # fixture. Keep the original real construction and candidate loop.
        return dev.run_dev_controls(recovered)
