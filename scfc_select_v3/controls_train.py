"""Fresh independent controls trained on the new train/dev split only.

This module deliberately has no eager torch import. The physical-GPU guard
must run before CUDA initialization. Historical training entry points that
load test data are not called.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
ALLOWED_SCENES = ("conll2003", "scierc", "wnut17", "fewnerd")
BASE_MODEL = "/home/kanghouyu/models/Llama-3.2-1B"


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _empty_output(path: Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"refusing nonempty output: {path}")
    path.mkdir(parents=True, exist_ok=True)


def resolve_allowed_gpu(visibility: str | None, inventory: str) -> dict[str, Any]:
    """Resolve one explicit physical 0/1/2 or its full UUID, without CUDA."""
    if not visibility or visibility.strip() != visibility or "," in visibility:
        raise ValueError("CUDA_VISIBLE_DEVICES must select exactly one physical GPU 0, 1, or 2")
    allowed: dict[str, str] = {}
    for line in inventory.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2 or not parts[1].startswith("GPU-"):
            raise ValueError("invalid nvidia-smi GPU identity record")
        index, uuid = parts
        if index in {"0", "1", "2"}:
            if index in allowed:
                raise ValueError("duplicate physical GPU index")
            allowed[index] = uuid
    if visibility in {"0", "1", "2"}:
        index = visibility
        if index not in allowed:
            raise ValueError(f"could not verify permitted physical GPU {index}")
    else:
        matches = [index for index, uuid in allowed.items() if uuid == visibility]
        if len(matches) != 1:
            raise ValueError("GPU visibility is not a verified physical GPU 0, 1, or 2 UUID")
        index = matches[0]
    return {"requested_visibility": visibility, "physical_index": int(index),
            "uuid": allowed[index], "effective_visibility": allowed[index]}


def guard_single_gpu() -> dict[str, Any]:
    """Pin the permitted physical GPU by UUID before torch can initialize."""
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visibility or visibility.strip() != visibility or "," in visibility:
        raise ValueError("set CUDA_VISIBLE_DEVICES to one permitted physical GPU 0, 1, or 2")
    if visibility not in {"0", "1", "2"} and not visibility.startswith("GPU-"):
        raise ValueError("physical GPU3 and unrestricted GPU visibility are forbidden")
    loaded_torch = sys.modules.get("torch")
    if loaded_torch is not None and loaded_torch.cuda.is_initialized():
        raise RuntimeError("GPU guard must run before CUDA initialization")
    # Do not query or initialize physical GPU3, even when resolving UUIDs.
    inventory = subprocess.run(
        ["nvidia-smi", "--id=0,1,2", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=20,
    ).stdout
    record = resolve_allowed_gpu(visibility, inventory)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = record["effective_visibility"]
    return record


def load_training_examples(manifest: Mapping[str, Any], scene: str) -> tuple[Any, Any, dict[str, Any]]:
    """Read only the two new training/selection files; never open a test file."""
    from scfc_lora.span_data import load_span_examples

    row = manifest["scenes"][scene]
    examples, inputs = {}, {}
    for split in ("train", "dev"):
        path = Path(row[split]).resolve()
        actual = sha256(path)
        if actual != row["sha256"][split]:
            raise ValueError(f"{scene}/{split} hash differs from frozen split manifest")
        examples[split] = load_span_examples(path, scene)
        if not examples[split] or len(examples[split]) != row["counts"][split]:
            raise ValueError(f"{scene}/{split} count differs from manifest or is empty")
        inputs[split] = {"path": str(path), "sha256": actual, "samples": len(examples[split])}
    return examples["train"], examples["dev"], inputs


def convert_adapter_bf16(source: str | Path, destination: str | Path) -> dict[str, Any]:
    """Cast original A/B factors directly; preserve rank, alpha and config bytes."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if (source == destination or source in destination.parents or destination in source.parents):
        raise ValueError("BF16 conversion must use a separate sibling output directory")
    source_weights = source / "adapter_model.safetensors"
    source_config = source / "adapter_config.json"
    source_sha = {p.name: sha256(p) for p in (source_weights, source_config)}
    config = json.loads(source_config.read_text())
    tensors = load_file(str(source_weights), device="cpu")
    if not tensors:
        raise ValueError("adapter contains no tensors")
    converted, rows = {}, {}
    for name, tensor in sorted(tensors.items()):
        if not name.endswith((".lora_A.weight", ".lora_B.weight")):
            raise ValueError(f"unexpected non-LoRA tensor in independent adapter: {name}")
        if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"invalid adapter tensor: {name}")
        counterpart = (name.replace(".lora_A.weight", ".lora_B.weight")
                       if name.endswith(".lora_A.weight") else name.replace(".lora_B.weight", ".lora_A.weight"))
        if counterpart not in tensors:
            raise ValueError(f"unpaired LoRA tensor: {name}")
        cast = tensor.to(torch.bfloat16).contiguous()
        if not bool(torch.isfinite(cast).all()):
            raise ValueError(f"BF16 conversion overflow: {name}")
        converted[name] = cast
        rows[name] = {"shape": list(tensor.shape), "source_dtype": str(tensor.dtype),
                      "stored_dtype": str(cast.dtype), "numel": tensor.numel(),
                      "max_abs_quantization_error": float((tensor.float() - cast.float()).abs().max())}
    with safe_open(str(source_weights), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    _empty_output(destination)
    save_file(converted, str(destination / source_weights.name), metadata=metadata)
    shutil.copyfile(source_config, destination / source_config.name)
    reloaded = load_file(str(destination / source_weights.name), device="cpu")
    exact_cast = set(reloaded) == set(converted) and all(
        value.dtype == torch.bfloat16 and torch.equal(value, converted[name])
        for name, value in reloaded.items()
    )
    config_unchanged = (destination / source_config.name).read_bytes() == source_config.read_bytes()
    source_unchanged = all(sha256(source / name) == value for name, value in source_sha.items())
    if not (exact_cast and config_unchanged and source_unchanged):
        raise RuntimeError("BF16 conversion verification failed")
    audit = {"source": str(source), "destination": str(destination),
             "operation": "direct original A/B factor cast to BF16; no SVD, rescaling, or retraining",
             "rank": config.get("r"), "lora_alpha": config.get("lora_alpha"),
             "source_sha256": source_sha,
             "output_sha256": {name: sha256(destination / name) for name in source_sha},
             "source_deployment_bytes": sum((source / name).stat().st_size for name in source_sha),
             "bf16_deployment_bytes": sum((destination / name).stat().st_size for name in source_sha),
             "all_stored_tensors_bf16": True, "exact_direct_cast_verified": exact_cast,
             "config_bytes_unchanged": config_unchanged, "source_files_unchanged": source_unchanged,
             "tensor_audit": rows,
             "execution_precision_note": "BF16 persistence; current v3 loader expands factors to FP32 for adapter calculations"}
    return audit


def _source_hashes() -> dict[str, str]:
    relative = ["scfc_select_v3/controls_train.py", "scripts/v3/train_controls.py",
                "scfc_select_v3/controls_data.py", "scfc_select_v2/train.py",
                "scfc_select_v2/paths.py", "scfc_lora/independent_lora.py",
                "scfc_lora/generative.py", "scfc_lora/generative_span.py",
                "scfc_lora/span_data.py", "scfc_lora/span_prompt.py",
                "scfc_lora/span_metrics.py", "scfc_lora/schema.py"]
    return {name: sha256(ROOT / name) for name in relative}


def _base_model_identity() -> dict[str, Any]:
    base = Path(BASE_MODEL)
    files = sorted({*base.glob("*.safetensors"), *base.glob("*.bin"), *base.glob("*.json"),
                    *base.glob("*.model"), *base.glob("*.tiktoken")})
    if not (base / "config.json").is_file() or not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise FileNotFoundError(f"frozen base-model weights/config missing: {base}")
    return {"path": str(base), "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}}


def configure_control_precision() -> dict[str, Any]:
    """Explicitly use full FP32 matmul semantics for all fresh controls."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return {"tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


class _Tee:
    def __init__(self, terminal: Any, log: Any) -> None:
        self.terminal, self.log = terminal, log

    def write(self, value: str) -> int:
        self.terminal.write(value)
        self.log.write(value)
        self.log.flush()
        return len(value)

    def flush(self) -> None:
        self.terminal.flush()
        self.log.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.terminal, name)


def train_control(*, manifest_path: str | Path, scene: str, output: str | Path,
                  seed: int = 13, cpu_threads: int = 8, eval_batch_size: int = 32) -> dict[str, Any]:
    """Fresh base -> fresh LoRA -> dev-selected checkpoint -> direct BF16 copy."""
    if scene not in ALLOWED_SCENES or seed != 13:
        raise ValueError("this frozen control protocol supports four scenes and seed13 only")
    if cpu_threads < 1 or eval_batch_size < 1:
        raise ValueError("CPU threads and evaluation batch size must be positive")
    gpu = guard_single_gpu()
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    os.environ["V2_LOSS_CHUNK"] = "256"
    os.environ["PYTHONHASHSEED"] = str(seed)
    output = Path(output).resolve()
    manifest_path = Path(manifest_path).resolve()
    _empty_output(output)
    with (output / "runtime.log").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(_Tee(sys.stdout, log)), contextlib.redirect_stderr(_Tee(sys.stderr, log)):
            try:
                return _train_control(manifest_path, scene, output, seed, cpu_threads, eval_batch_size, gpu)
            except BaseException as error:
                traceback.print_exc()
                _write_json(output / "failure.json", {"status": "failed", "error_type": type(error).__name__,
                                                       "error": str(error), "test_read": False})
                raise


def _train_control(manifest_path: Path, scene: str, output: Path, seed: int,
                   cpu_threads: int, eval_batch_size: int, gpu: dict[str, Any]) -> dict[str, Any]:
    import gc
    from dataclasses import asdict
    import torch

    from scfc_lora.generative_span import SpanGenerativeLoRAExtractor
    from scfc_lora.independent_lora import IndependentConfig, evaluate, set_seed
    from scfc_lora.schema import SchemaRegistry
    from scfc_lora.span_prompt import PROMPT_TEMPLATE
    from scfc_select_v2.paths import SCHEMA_PATH
    from scfc_select_v2.train import LOSS_CHUNK, build_features_no_skip, train
    from scfc_select_v3.controls_data import activate_control_splits

    if LOSS_CHUNK != 256:
        raise RuntimeError("frozen training requires LOSS_CHUNK=256; start a fresh process")
    torch.set_num_threads(cpu_threads)
    precision = configure_control_precision()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one verified permitted CUDA device is required")
    torch.cuda.set_device(0)
    properties = torch.cuda.get_device_properties(0)
    actual_uuid = str(getattr(properties, "uuid", "")).removeprefix("GPU-").lower()
    if actual_uuid != gpu["uuid"].removeprefix("GPU-").lower():
        raise RuntimeError("CUDA device identity differs from the verified physical GPU")
    gpu.update({"logical_device": "cuda:0", "name": properties.name, "torch_uuid": actual_uuid})
    manifest_sha = sha256(manifest_path)
    manifest = activate_control_splits(manifest_path)
    if sha256(manifest_path) != manifest_sha:
        raise RuntimeError("split manifest changed while being activated")
    train_examples, dev_examples, input_records = load_training_examples(manifest, scene)
    row = manifest["scenes"][scene]
    config = IndependentConfig(seed=seed, min_epochs=3, max_epochs=8, patience=2, min_delta=.0005,
                               learning_rate=2e-4, batch_size=8, eval_batch_size=eval_batch_size,
                               gradient_accumulation_steps=1, max_length=int(row["max_length"]),
                               lora_r=8, lora_alpha=16, lora_dropout=.05,
                               model_name=BASE_MODEL, torch_dtype="bfloat16", local_files_only=True)
    types = SchemaRegistry.load(str(SCHEMA_PATH)).require(scene).entity_types
    sources = _source_hashes()
    versions = {}
    for package in ("torch", "transformers", "peft", "safetensors", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    run_config = {"method": "fresh_independent_control", "scene_id": scene, "seed": seed,
                  "config": asdict(config), "model_name": BASE_MODEL, "gpu": gpu,
                  "cpu_threads": cpu_threads, "python": sys.version, "packages": versions,
                  "cuda_version": torch.version.cuda, "loss_chunk": LOSS_CHUNK,
                  "manifest_path": str(manifest_path), "manifest_sha256": manifest_sha,
                  "input_data": input_records, "source_sha256": sources,
                  "base_model_identity": _base_model_identity(),
                  "schema_path": str(SCHEMA_PATH), "schema_sha256": sha256(SCHEMA_PATH),
                  "schema_entity_types": types, "schema_in_prompt": False,
                  "prompt_sha256": hashlib.sha256(PROMPT_TEMPLATE.encode()).hexdigest(),
                  "adapter_source": "fresh LoRA initialized from the same frozen base; no historical adapter reused",
                  "test_policy": "test file contents are never opened by this training driver",
                  "selection_policy": "best raw dev span F1; frozen significant-improvement early stopping",
                  "max_new_tokens": int(row["max_new_tokens"]), "no_skip_policy": True,
                  **precision,
                  "status": "training"}
    _write_json(output / "run_config.json", run_config)
    (output / "prompt_template.txt").write_text(PROMPT_TEMPLATE, encoding="utf-8")
    print(json.dumps({"event": "fresh_control_training", "scene": scene, "gpu": gpu,
                      "train_samples": len(train_examples), "dev_samples": len(dev_examples)}), flush=True)
    set_seed(seed)
    extractor = SpanGenerativeLoRAExtractor(BASE_MODEL, "cuda:0", config.torch_dtype, True,
                                           lora_r=8, lora_alpha=16, lora_dropout=.05)
    features = build_features_no_skip(train_examples, extractor.tokenizer, config.max_length)
    run_config.update({"train_used_samples": len(features), "train_skipped": 0,
                       "train_prompt_target_max_tokens": max(len(item["input_ids"]) for item in features)})
    _write_json(output / "run_config.json", run_config)
    started = time.perf_counter()
    metrics, best_dir, epochs = train(extractor, features, dev_examples, types, output, config,
                                      int(row["max_new_tokens"]), progress_every_steps=1)
    _write_json(output / "train_metrics.json", metrics)
    _write_json(output / "epoch_metrics.json", epochs)
    del extractor, features
    gc.collect()
    torch.cuda.empty_cache()
    reloaded = SpanGenerativeLoRAExtractor(BASE_MODEL, "cuda:0", config.torch_dtype, True,
                                          lora_r=8, lora_alpha=16, lora_dropout=.05)
    model = reloaded.load_adapter(best_dir)
    try:
        dev = evaluate(reloaded, model, dev_examples, types, int(row["max_new_tokens"]),
                       config.eval_batch_size, output / "dev_predictions.jsonl", "dev")
    finally:
        del model, reloaded
        gc.collect()
        torch.cuda.empty_cache()
    _write_json(output / "final_dev.json", dev)
    conversion = convert_adapter_bf16(best_dir, output / "best_adapter_bf16")
    _write_json(output / "bf16_conversion_audit.json", conversion)
    if _source_hashes() != sources or sha256(manifest_path) != manifest_sha:
        raise RuntimeError("source or split-manifest identity changed during training")
    for split, record in input_records.items():
        if sha256(record["path"]) != record["sha256"]:
            raise RuntimeError(f"{split} changed during training")
    result = {"status": "complete_fresh_control_train_dev_only", "scene_id": scene, "seed": seed,
              "best_adapter": str(best_dir.resolve()), "best_adapter_bf16": str((output / "best_adapter_bf16").resolve()),
              "train_samples": len(train_examples), "dev_samples": len(dev_examples),
              "train": metrics, "dev": dev, "test_read": False, "test_evaluated": False,
              "manifest_sha256": manifest_sha, "source_sha256": sources,
              "conversion_audit": str(output / "bf16_conversion_audit.json"),
              "elapsed_training_and_dev_seconds": time.perf_counter() - started}
    _write_json(output / "evaluation.json", result)
    run_config["status"] = result["status"]
    _write_json(output / "run_config.json", run_config)
    print(json.dumps({"event": "control_training_complete", "scene": scene,
                      "dev_f1": dev["span_multiset"]["f1"], "best_adapter_bf16": result["best_adapter_bf16"]}), flush=True)
    return result
