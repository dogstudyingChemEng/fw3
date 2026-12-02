"""Dev-only matched controls with a fixed all-independent parent state.

Every evaluated candidate is serialized as a complete four-scene deployment,
reloaded, and evaluated through the same dense-update inference path. Test
files are never opened. The caller must freeze candidates before any separate
test process; this driver neither selects a winner on test nor launches test.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import platform
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors import safe_open

from scfc_select_v2.candidates import BLOCK_BUDGETS, ETA_GRID, RANK_GRID
from scfc_select_v2.lora_io import adapter_deltas
from scfc_select_v2.state import AtomDictionary, GroupState

from .candidates import Candidate, isolation_candidate
from .compute import build_group_from_seed
from .controls_candidates import make_controlled_candidates, make_direct_rank_candidates
from .controls_data import activate_control_splits
from .controls_train import configure_control_precision, guard_single_gpu
from .deployment import deployment_files, load_bundle, materialize_binding, write_bundle
from .evaluation import f1
from .gpu_evaluate import GPUEvaluator, content_digest
from .jvp_signatures import JVPSignatureBank
from .pareto import EvaluationVector, domination_relations, pareto_frontier
from .state import ParameterBinding, ParameterOrganizationState

DEV_SCREEN_SIZE = 2048


@dataclass(frozen=True)
class DevControlConfig:
    manifest: str | Path
    adapters_json: str | Path
    assets_dir: str | Path
    signature_cache: str | Path
    target_scene: str
    output_dir: str | Path
    batch_size: int = 32
    cpu_threads: int = 8
    device: str = "cuda"
    seed: int = 13
    signature_text_batch_size: int = 32
    signature_direction_batch_size: int = 8
    signature_probe_bytes: int = 600_000_000


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False,
                                  default=str) + "\n", encoding="utf-8")
    pending.replace(path)


def _event(name: str, **fields: Any) -> None:
    print(json.dumps({"event": name, "utc": datetime.now(timezone.utc).isoformat(), **fields},
                     ensure_ascii=False, default=str), flush=True)


def validate_gpu_visibility(device: str) -> dict[str, Any]:
    """Pin one permitted physical GPU by UUID, then verify logical cuda:0."""
    if torch.device(device).type != "cuda":
        return {"device": device, "physical_gpu": None}
    if torch.device(device).index not in (None, 0):
        raise ValueError("single-GPU controls use logical cuda:0 only")
    gpu = guard_single_gpu()
    if not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable; controlled experiments do not silently fall back")
    properties = torch.cuda.get_device_properties(0)
    actual_uuid = str(getattr(properties, "uuid", "")).removeprefix("GPU-").lower()
    if actual_uuid != gpu["uuid"].removeprefix("GPU-").lower():
        raise RuntimeError("logical cuda:0 does not match the permitted physical GPU UUID")
    return {**gpu, "logical_device": "cuda:0", "torch_uuid": actual_uuid, "name": properties.name}


def cosine_mapping_fp64(left: Mapping[str, torch.Tensor], right: Mapping[str, torch.Tensor],
                        *, chunk_size: int = 1_048_576) -> float:
    """Global cosine with FP64 chunk accumulation and no giant concatenation."""
    if set(left) != set(right) or not left:
        raise ValueError("cosine inputs must have the same nonempty module set")
    if chunk_size < 1:
        raise ValueError("chunk size must be positive")
    dot = torch.zeros((), dtype=torch.float64)
    norm_left = dot.clone()
    norm_right = dot.clone()
    for key in sorted(left):
        x = left[key].detach().cpu().reshape(-1)
        y = right[key].detach().cpu().reshape(-1)
        if left[key].shape != right[key].shape:
            raise ValueError(f"cosine shapes differ in {key}")
        for offset in range(0, x.numel(), chunk_size):
            a = x[offset:offset + chunk_size].double()
            b = y[offset:offset + chunk_size].double()
            if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
                raise ValueError("non-finite cosine inputs")
            dot += torch.dot(a, b)
            norm_left += torch.dot(a, a)
            norm_right += torch.dot(b, b)
    denominator = float(torch.sqrt(norm_left * norm_right))
    return 0.0 if denominator == 0 else max(-1.0, min(1.0, float(dot) / denominator))


def bind_control_signature_cache(cache_dir: str | Path, manifest_path: str | Path,
                                 manifest: Mapping[str, Any]) -> Path:
    """Initialize a new cache or share one belonging to this exact new split."""
    cache = Path(cache_dir).resolve()
    marker = cache / "controls_cache_identity.json"
    lock = cache / ".controls_cache.lock"
    if cache.is_dir() and not marker.exists():
        unknown = {path.name for path in cache.iterdir()} - {lock.name, marker.name + ".pending"}
        if unknown:
            raise FileExistsError("signature cache is nonempty without a controls identity; refusing historical writes")
    cache.mkdir(parents=True, exist_ok=True)
    identity = {"format_version": "scfc-controls-cache-v1", "manifest_sha256": file_sha256(manifest_path),
                "calibration_sha256": manifest["calibration_sha256"], "backend": "local-attention-ad-jvp-v1"}
    with lock.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if marker.exists():
            if json.loads(marker.read_text()) != identity:
                raise ValueError("signature cache belongs to a different controlled split")
        else:
            unknown = {path.name for path in cache.iterdir()} - {lock.name}
            if unknown:
                raise FileExistsError("unregistered signature cache files appeared during initialization")
            _json(marker, identity)
    return cache


def load_control_seed_group(source_scene: str, source_adapter: str | Path, signature_cache: str | Path,
                            *, device: str = "cpu", max_rank: int = 8) -> tuple[GroupState, dict[str, Any]]:
    """Build a source dictionary once and share its exact BF16 atoms across targets.

The cached object never contains JVP signatures. Each lookup returns a new
in-memory GroupState, so ensure_group_signatures may populate that instance
without changing the shared seed artifact. A per-identity lock plus atomic
directory publication prevents a reader from observing half-written atoms.
    """
    started = time.monotonic()
    source, cache = Path(source_adapter).resolve(), Path(signature_cache).resolve()
    marker = cache / "controls_cache_identity.json"
    if not marker.is_file():
        raise ValueError("seed groups require a registered control signature cache")
    project = Path(__file__).resolve().parents[1]
    source_files = ("scfc_select_v3/compute.py", "scfc_select_v3/controls_dev.py",
                    "scfc_select_v2/lora_io.py", "scfc_select_v2/state.py",
                    "scfc_lora/shared_baseline.py", "scfc_lora/lora_composition.py",
                    "scfc_lora/parameter_ops.py", "scfc_lora/function_signature.py")
    adapter_files = {name: {"sha256": file_sha256(source / name), "bytes": (source / name).stat().st_size}
                     for name in ("adapter_model.safetensors", "adapter_config.json")}
    identity = {"format_version": "scfc-controls-seed-group-v1", "seed_scene": source_scene,
                "source_adapter": str(source), "group_id": f"candidate_{source_scene}",
                "adapter_files": adapter_files, "max_rank_per_module": int(max_rank),
                "singular_threshold": 1e-8, "atom_dtype": "bfloat16",
                "source_sha256": {name: file_sha256(project / name) for name in source_files},
                "control_cache_identity": json.loads(marker.read_text()),
                "numeric_precision": {"tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                                      "tf32_cudnn": torch.backends.cudnn.allow_tf32,
                                      "float32_matmul_precision": torch.get_float32_matmul_precision()}}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    directory = cache / "seed_groups"
    directory.mkdir(exist_ok=True)
    entry, lock = directory / key, directory / (key + ".lock")
    hit = False
    with lock.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if entry.exists():
            hit = True
        else:
            group = build_group_from_seed(identity["group_id"], source_scene, source, max_rank=max_rank,
                                          singular_threshold=1e-8, device=device)
            payload = {"group_id": group.group_id, "seed_scene": group.seed_scene,
                       "seed_adapter": group.seed_adapter, "seed_adapter_bytes": group.seed_adapter_bytes,
                       "merged_atom_bytes": group.merged_atom_bytes, "version": group.version,
                       "modules": {name: {"module_key": module.module_key,
                                          "u": module.u.detach().cpu().contiguous(),
                                          "vh": module.vh.detach().cpu().contiguous()}
                                   for name, module in sorted(group.modules.items())}}
            if any(file_sha256(source / name) != row["sha256"] for name, row in adapter_files.items()):
                raise RuntimeError("seed adapter changed during dictionary construction")
            pending = directory / f"{key}.partial_{uuid.uuid4().hex}"
            pending.mkdir()
            torch.save(payload, pending / "atoms.pt")
            metadata = {"identity": identity, "payload_sha256": file_sha256(pending / "atoms.pt"),
                        "dictionary_sha256": content_digest(payload["modules"]),
                        "created_utc": datetime.now(timezone.utc).isoformat(), "creation_device": str(device),
                        "build_seconds": time.monotonic() - started}
            _json(pending / "provenance.json", metadata)
            pending.rename(entry)
        metadata = json.loads((entry / "provenance.json").read_text())
        if metadata.get("identity") != identity:
            raise ValueError("cached seed-group provenance does not match the requested source")
        if file_sha256(entry / "atoms.pt") != metadata["payload_sha256"]:
            raise ValueError("cached seed-group payload checksum mismatch")
        payload = torch.load(entry / "atoms.pt", map_location="cpu", weights_only=True)
        if content_digest(payload["modules"]) != metadata["dictionary_sha256"]:
            raise ValueError("cached seed-group dictionary content checksum mismatch")
        if payload["group_id"] != identity["group_id"] or payload["seed_scene"] != source_scene:
            raise ValueError("cached seed-group names do not match the requested source")
        modules = {}
        for name, row in payload["modules"].items():
            if set(row) != {"module_key", "u", "vh"} or row["module_key"] != name:
                raise ValueError("seed cache may contain only atom factors, never function signatures")
            if any(row[k].dtype != torch.bfloat16 or not bool(torch.isfinite(row[k]).all()) for k in ("u", "vh")):
                raise ValueError("cached seed factors must be finite BF16")
            modules[name] = AtomDictionary(**row)
        group = GroupState(**{**payload, "modules": modules})
    return group, {"cache_key": key, "cache_hit": hit, "entry_path": str(entry),
                   "payload_sha256": metadata["payload_sha256"],
                   "provenance_sha256": file_sha256(entry / "provenance.json"),
                   "dictionary_sha256": metadata["dictionary_sha256"], "identity": identity,
                   "creation_device": metadata["creation_device"], "build_seconds": metadata["build_seconds"],
                   "lookup_seconds": time.monotonic() - started}


def _read_adapters(path: Path, scenes: set[str]) -> tuple[dict[str, str], dict[str, Any]]:
    mapping = json.loads(path.read_text())
    if not isinstance(mapping, dict) or set(mapping) != scenes or any(not isinstance(v, str) for v in mapping.values()):
        raise ValueError("adapters JSON must map every controlled scene to one BF16 adapter path")
    adapters, provenance = {}, {}
    for scene, directory in sorted(mapping.items()):
        adapter = Path(directory).resolve()
        weight = adapter / "adapter_model.safetensors"
        config = adapter / "adapter_config.json"
        with safe_open(str(weight), framework="pt", device="cpu") as handle:
            dtypes = {key: str(handle.get_tensor(key).dtype) for key in handle.keys()}
        if not dtypes or any(value != "torch.bfloat16" for value in dtypes.values()):
            raise ValueError(f"all independent adapter tensors must be BF16: {scene}")
        adapters[scene] = str(adapter)
        provenance[scene] = {"path": str(adapter), "files": {
            name: {"sha256": file_sha256(adapter / name), "bytes": (adapter / name).stat().st_size}
            for name in ("adapter_model.safetensors", "adapter_config.json")}, "tensor_dtypes": dtypes}
        if not config.is_file():
            raise FileNotFoundError(config)
    return adapters, provenance


def _read_assets(root: Path, manifest: Mapping[str, Any]) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    router_path, schemas_path = root / "router.pt", root / "schema_registry.json"
    router = torch.load(router_path, map_location="cpu", weights_only=True)
    schemas = json.loads(schemas_path.read_text())
    provenance = json.loads((root / "router_provenance.json").read_text())
    scenes = set(manifest["scenes"])
    if set(router.get("prototypes", {})) != scenes or set(schemas.get("scenes", {})) != scenes:
        raise ValueError("routing assets must cover exactly the controlled scenes")
    for scene in scenes:
        if provenance.get(scene, {}).get("train_sha256") != manifest["scenes"][scene]["sha256"]["train"]:
            raise ValueError(f"router prototype does not match controlled training data: {scene}")
    assets = {name: {"path": str((root / name).resolve()), "sha256": file_sha256(root / name),
                     "bytes": (root / name).stat().st_size}
              for name in ("router.pt", "schema_registry.json", "router_provenance.json")}
    return router, schemas, assets


def _guard_output(config: DevControlConfig, adapters: Mapping[str, str]) -> None:
    output, cache = Path(config.output_dir).resolve(), Path(config.signature_cache).resolve()
    protected = [Path(config.manifest).resolve().parent, Path(config.assets_dir).resolve(),
                 *(Path(value).resolve() for value in adapters.values())]
    for path in (output, cache):
        if any(path == parent or parent in path.parents for parent in protected):
            raise ValueError("outputs/caches may not be placed inside input data, adapters or routing assets")
    if output == cache or output in cache.parents or cache in output.parents:
        raise ValueError("dev output and shared signature cache must be disjoint")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"dev output must be a new directory: {output}")


def _vector(metrics: Mapping[str, Mapping[str, Any]], *, target_scene: str,
            baseline: Mapping[str, Mapping[str, Any]], steady_bytes: int) -> EvaluationVector:
    scores = {scene: f1(value) for scene, value in metrics.items()}
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores.values()):
        raise ValueError("invalid scene F1")
    totals = {key: 0 for key in ("tp", "fp", "fn")}
    for value in metrics.values():
        counts = value["span_multiset"]
        for key in totals:
            count = counts[key]
            if isinstance(count, bool) or int(count) != count or count < 0:
                raise ValueError("invalid extraction count")
            totals[key] += int(count)
    denominator = 2 * totals["tp"] + totals["fp"] + totals["fn"]
    old = {scene: score for scene, score in scores.items() if scene != target_scene}
    return EvaluationVector(steady_bytes, sum(scores.values()) / len(scores),
                            2 * totals["tp"] / denominator if denominator else 0.0,
                            min(scores.values()), old,
                            {scene: score - f1(baseline[scene]) for scene, score in old.items()})


def _source_snapshot(output: Path) -> dict[str, str]:
    project = Path(__file__).resolve().parents[1]
    relative = ["scfc_select_v3/controls_dev.py", "scfc_select_v3/controls_candidates.py",
                "scfc_select_v3/controls_data.py", "scfc_select_v3/controls_train.py",
                "scfc_select_v3/compute.py", "scfc_select_v3/fitting.py",
                "scfc_select_v3/deployment.py", "scfc_select_v3/storage.py", "scfc_select_v3/state.py",
                "scfc_select_v3/gpu_evaluate.py", "scfc_select_v3/jvp_signatures.py", "scfc_select_v3/pareto.py",
                "scfc_select_v2/evaluate.py", "scfc_select_v2/lora_io.py", "scfc_select_v2/state.py",
                "scfc_lora/scfc_projection.py", "scfc_lora/evaluation_engine.py", "scfc_lora/lora_composition.py",
                "scfc_lora/parameter_ops.py", "scfc_lora/function_signature.py",
                "scfc_lora/span_prompt.py", "scfc_lora/span_metrics.py", "scripts/v3/dev_controls.py"]
    hashes = {}
    for name in relative:
        path = project / name
        destination = output / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        hashes[name] = file_sha256(path)
    return hashes


def run_dev_controls(config: DevControlConfig, *, evaluator: Any = None, bank: Any = None) -> dict[str, Any]:
    """Run a target admission against the same three independent old bindings."""
    if config.batch_size != 32 or config.cpu_threads < 1:
        raise ValueError("the frozen control protocol requires batch32 and positive CPU threads")
    gpu = validate_gpu_visibility(config.device)
    numeric_precision = configure_control_precision()
    manifest = activate_control_splits(config.manifest, validate_splits=("train", "dev"))
    scenes = sorted(manifest["scenes"])
    if config.target_scene not in scenes or len(scenes) != 4:
        raise ValueError("this controlled protocol requires one target among exactly four scenes")
    adapters, adapter_provenance = _read_adapters(Path(config.adapters_json), set(scenes))
    _guard_output(config, adapters)
    if file_sha256(manifest["calibration_path"]) != manifest["calibration_sha256"]:
        raise ValueError("train calibration checksum mismatch")
    router, schemas, assets = _read_assets(Path(config.assets_dir), manifest)
    output = Path(config.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_hashes = _source_snapshot(output)
    cache = bind_control_signature_cache(config.signature_cache, config.manifest, manifest)
    torch.set_num_threads(config.cpu_threads)
    torch.manual_seed(config.seed)
    run_config = {**asdict(config), "manifest_sha256": file_sha256(config.manifest),
                  "adapters_json_sha256": file_sha256(config.adapters_json), "adapters": adapter_provenance,
                  "assets": assets, "source_sha256": source_hashes, "python": platform.python_version(),
                  "torch": str(torch.__version__), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "gpu": gpu, "numeric_precision": numeric_precision,
                  "evaluation_split": "dev", "subset_size": DEV_SCREEN_SIZE, "test_opened": False,
                  "execution_kind": "injected_test_fixture" if evaluator is not None or bank is not None else "real_gpu_controls",
                  "storage_dtype": "bfloat16", "inference_representation": "dense_delta_for_every_family",
                  "grid": {"etas": list(ETA_GRID), "ranks": list(RANK_GRID), "block_budgets": list(BLOCK_BUDGETS)},
                  "eta_rule": "target dev span F1, then smaller full deployment, then lexicographically largest candidate ID",
                  "parent_policy": "all three other scenes independently stored in BF16; unchanged for all arms",
                  "common_base_and_runtime_cost": "excluded equally; complete adaptation/router/schema/version bundle counted"}
    _json(output / "run_config.json", run_config)
    owns_evaluator = evaluator is None
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    evaluator = evaluator or GPUEvaluator(output / "evaluation", device=config.device, dtype="bfloat16",
                                           batch_size=config.batch_size, allow_test=False)
    try:
        if bool(getattr(evaluator, "allow_test", False)):
            raise ValueError("dev controls require an evaluator with test access disabled")
        bank = bank or JVPSignatureBank(
            evaluator.composed, cache, calibration_path=manifest["calibration_path"],
            text_batch_size=config.signature_text_batch_size,
            direction_batch_size=config.signature_direction_batch_size,
            max_probe_bytes=config.signature_probe_bytes,
        )
        provenance = bank.provenance() if callable(getattr(bank, "provenance", None)) else {}
        _json(output / "signature_provenance.json", provenance)
        parent_scenes = [scene for scene in scenes if scene != config.target_scene]
        parent = ParameterOrganizationState(
            bindings={scene: ParameterBinding(scene, "D", full_adapter=adapters[scene], schema_id=scene)
                      for scene in parent_scenes}, schema_registry=schemas, version=0,
        )
        parent_dir = output / "parent_deployment"
        parent_components = write_bundle(parent_dir, deployment_files(parent, router=router))
        target_deltas = adapter_deltas(adapters[config.target_scene])
        baseline_metrics: dict[str, dict[str, Any]] = {}
        old_delta_hashes: dict[str, str] = {}

        def evaluate(candidate: Candidate, group: Any = None) -> dict[str, Any]:
            _event("control_candidate_start", scene=config.target_scene, candidate_id=candidate.candidate_id,
                   completed_candidates=len(rows))
            state = ParameterOrganizationState(groups={} if group is None else {group.group_id: group},
                bindings=dict(parent.bindings), schema_registry=schemas, version=1)
            state.bind(ParameterBinding(config.target_scene, candidate.family, candidate.group_id,
                                         candidate.coefficients, candidate.residual, candidate.full_adapter,
                                         schema_id=config.target_scene))
            bundle = output / "candidate_deployments" / hashlib.sha256(candidate.candidate_id.encode()).hexdigest()[:24]
            measured = write_bundle(bundle, deployment_files(state, router=router))
            loaded, loaded_router = load_bundle(bundle)
            if content_digest(loaded_router) != content_digest(router):
                raise RuntimeError("router payload changed on deployment reload")
            metrics, delta_hashes = {}, {}
            for scene in scenes:
                deltas = materialize_binding(loaded, scene)
                delta_hashes[scene] = content_digest(deltas)
                if scene in old_delta_hashes and delta_hashes[scene] != old_delta_hashes[scene]:
                    raise RuntimeError("controlled parent binding changed")
                metrics[scene] = dict(evaluator.evaluate_deltas(
                    scene, deltas, split="dev", subset=True, subset_size=DEV_SCREEN_SIZE,
                    cache_key=f"controls|{config.target_scene}|{candidate.candidate_id}|{scene}", tag="controls_dev",
                ))
                del deltas
            if not baseline_metrics:
                baseline_metrics.update(metrics)
                old_delta_hashes.update({scene: delta_hashes[scene] for scene in parent_scenes})
            vector = _vector(metrics, target_scene=config.target_scene, baseline=baseline_metrics,
                             steady_bytes=sum(measured.values()))
            mode = candidate.parameters.get("mode")
            metric = candidate.parameters.get("projection_metric", "independent")
            if mode == "direct_rank_svd":
                metric = "direct_rank"
            row = {"candidate_id": candidate.candidate_id, "family": candidate.family,
                   "metric": metric, "source_group": candidate.group_id,
                   "source_scene": None if group is None else group.seed_scene,
                   "parameters": candidate.parameters, "bundle_path": str(bundle),
                   "bundle_files": {name: {"bytes": size, "sha256": file_sha256(bundle / name)}
                                    for name, size in measured.items()},
                   "vector": vector.to_record(), "target_metrics": metrics[config.target_scene],
                   "scene_metrics": metrics, "scene_delta_sha256": delta_hashes,
                   "incremental_bytes": sum(measured.values()) - sum(parent_components.values()),
                   "target_f1_delta_vs_independent": f1(metrics[config.target_scene]) - f1(baseline_metrics[config.target_scene]),
                   "evaluation_protocol": {"split": "dev", "subset_size": DEV_SCREEN_SIZE,
                                           "representation": "dense_delta", "from_reloaded_bundle": True}}
            rows.append(row)
            with (output / "candidate_results.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            candidate.materialized = None
            _event("control_candidate_complete", scene=config.target_scene, candidate_id=candidate.candidate_id,
                   target_f1=f1(metrics[config.target_scene]), steady_bytes=vector.deployment_bytes,
                   completed_candidates=len(rows), elapsed_seconds=time.monotonic() - started)
            return row

        independent = isolation_candidate(config.target_scene, adapters[config.target_scene])
        independent.candidate_id = f"independent|{config.target_scene}|D|bf16"
        independent.parameters = {"mode": "independent_bf16", "storage_dtype": "bfloat16"}
        evaluate(independent)
        direct = make_direct_rank_candidates(config.target_scene, adapters[config.target_scene],
                                             output / "direct_rank_adapters", device=config.device)
        for candidate in direct:
            candidate.candidate_id = "direct_rank|" + candidate.candidate_id
            evaluate(candidate)
        del direct, independent
        _event("control_target_signatures", scene=config.target_scene)
        phi_target = bank.delta_signatures(target_deltas)
        compatibility, selected_etas, seed_group_cache = {}, {}, {}
        for source_scene in parent_scenes:
            _event("control_source_start", scene=config.target_scene, source_scene=source_scene)
            group, seed_cache_record = load_control_seed_group(source_scene, adapters[source_scene], cache,
                                                               max_rank=8, device=config.device)
            seed_group_cache[group.group_id] = seed_cache_record
            _json(output / "seed_group_cache.json", seed_group_cache)
            source_deltas = adapter_deltas(adapters[source_scene])
            phi_source = bank.delta_signatures(source_deltas)
            compatibility[group.group_id] = {
                "seed_scene": source_scene,
                "function_response_similarity": cosine_mapping_fp64(phi_target, phi_source),
                "parameter_space_similarity": cosine_mapping_fp64(target_deltas, source_deltas),
                "text_prototype_similarity": cosine_mapping_fp64(
                    {"prototype": router["prototypes"][config.target_scene]},
                    {"prototype": router["prototypes"][source_scene]}),
                "accumulation_dtype": "float64", "role": "diagnostic; not candidate acceptance",
            }
            del source_deltas, phi_source
            for metric in ("jvp", "parameter"):
                a_candidates = make_controlled_candidates(group, target_deltas, metric=metric, bank=bank,
                    phi_temporary=phi_target, include_families=("A",), device=config.device)
                a_rows = [evaluate(candidate, group) for candidate in a_candidates]
                best = max(a_rows, key=lambda row: (f1(row["target_metrics"]), -row["vector"]["deployment_bytes"],
                                                    row["candidate_id"]))
                eta = float(best["parameters"]["eta"])
                selected_etas[f"{metric}|{group.group_id}"] = {"eta": eta, "a_candidate_id": best["candidate_id"]}
                del a_candidates
                residuals = make_controlled_candidates(group, target_deltas, metric=metric, bank=bank,
                    phi_temporary=phi_target, include_families=("B", "C"), selected_eta=eta, device=config.device)
                for candidate in residuals:
                    evaluate(candidate, group)
                del residuals
            del group
        expected = 1 + len(RANK_GRID) + len(parent_scenes) * 2 * (len(ETA_GRID) + len(RANK_GRID) + len(BLOCK_BUDGETS))
        if len(rows) != expected or len({row["candidate_id"] for row in rows}) != expected:
            raise RuntimeError("controlled candidate grid is incomplete or duplicated")
        references = [row for row in rows if row["metric"] in {"independent", "direct_rank"}]
        metric_frontiers, group_frontiers = {}, {}
        for metric in ("jvp", "parameter"):
            metric_rows = [row for row in rows if row["metric"] == metric]
            metric_frontiers[metric] = pareto_frontier([*references, *metric_rows])
            group_frontiers[metric] = {
                group_id: pareto_frontier([*references, *(row for row in metric_rows if row["source_group"] == group_id)])
                for group_id in compatibility
            }
        result = {"format_version": "scfc-controls-dev-v1", "status": "complete_dev_controls",
                  "target_scene": config.target_scene, "parent_scenes": parent_scenes,
                  "run_config_path": str(output / "run_config.json"),
                  "run_config_sha256": file_sha256(output / "run_config.json"),
                  "parent_bundle_path": str(parent_dir), "parent_steady_bytes": sum(parent_components.values()),
                  "candidate_count": len(rows), "records": rows, "selected_etas": selected_etas,
                  "seed_group_cache": seed_group_cache,
                  "compatibility": compatibility, "metric_frontiers": metric_frontiers,
                  "group_frontiers": group_frontiers, "combined_frontier": pareto_frontier(rows),
                  "domination_relations": domination_relations(rows),
                  "frontier_scope": "fixed all-independent parent; finite registered grid; dev screening only",
                  "frontier_reference_candidates": [row["candidate_id"] for row in references],
                  "test_opened": False, "test_selection_performed": False,
                  "elapsed_seconds": time.monotonic() - started,
                  "signature_provenance_path": str(output / "signature_provenance.json"),
                  "candidate_results_sha256": file_sha256(output / "candidate_results.jsonl")}
        _json(output / "dev_results.json", result)
        _event("controls_dev_complete", scene=config.target_scene, candidate_count=len(rows),
               elapsed_seconds=result["elapsed_seconds"])
        return result
    except BaseException as error:
        _json(output / "failure.json", {"status": "failed", "error_type": type(error).__name__, "error": str(error),
                                        "completed_candidates": len(rows), "test_opened": False})
        raise
    finally:
        if owns_evaluator:
            evaluator.close()
