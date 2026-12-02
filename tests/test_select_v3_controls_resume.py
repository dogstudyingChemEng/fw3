"""CPU regression checks for complete-cache reuse without candidate changes."""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import test_select_v3_controls_dev as dev_tests
from scfc_lora.span_data import gold_entities
from scfc_lora.span_metrics import compute_span_metrics
from scfc_select_v3 import controls_dev as dev, controls_resume as resume, gpu_evaluate
from scfc_select_v3.deployment import deployment_files, load_bundle, materialize_binding, write_bundle
from scfc_select_v3.gpu_evaluate import GPUEvaluator, content_digest
from scfc_select_v3.state import ParameterBinding, ParameterOrganizationState

inputs = dev_tests.inputs


@pytest.fixture
def saved_run(inputs, monkeypatch):
    config, manifest = inputs
    root = Path(config.output_dir).parent
    # The existing dev-driver fixture does not need parsed text. This recovery
    # fixture uses real normalized train/dev rows and never reads its test file.
    for scene, info in manifest["scenes"].items():
        for split in ("train", "dev"):
            path = Path(info[split])
            path.write_text(json.dumps({"id": scene + split, "text": scene + split,
                                        "tokens": [scene + split], "entities": []}) + "\n")
            info["sha256"][split] = dev.file_sha256(path)
    Path(config.manifest).write_text(json.dumps(manifest))
    (Path(config.assets_dir) / "router_provenance.json").write_text(json.dumps({
        scene: {"train_sha256": info["sha256"]["train"]} for scene, info in manifest["scenes"].items()}))
    resume.activate_control_splits(config.manifest)
    resume.configure_control_precision()
    torch.set_num_threads(1)
    base = root / "base"
    base.mkdir()
    (base / "weights.bin").write_bytes(b"synthetic CPU model identity")
    monkeypatch.setattr(resume, "BASE_MODEL", str(base))
    monkeypatch.setattr(gpu_evaluate, "BASE_MODEL", str(base))
    base_identity = {"path": str(base), "files": {"weights.bin": {
        "bytes": (base / "weights.bin").stat().st_size, "sha256": dev.file_sha256(base / "weights.bin")}}}
    old = Path(config.output_dir)
    old.mkdir()
    adapters, provenance = dev._read_adapters(Path(config.adapters_json), set(manifest["scenes"]))
    router, schemas, assets = dev._read_assets(Path(config.assets_dir), manifest)
    # Each synthetic adapter needs its own parent training proof.
    relocated = {}
    import shutil
    for scene, adapter in adapters.items():
        target = root / "training" / scene / "best_adapter_bf16"
        target.parent.mkdir(parents=True)
        shutil.copytree(adapter, target)
        proof = {"status": "complete_fresh_control_train_dev_only", "manifest_sha256": dev.file_sha256(config.manifest),
                 "input_data": {split: {"sha256": manifest["scenes"][scene]["sha256"][split]} for split in ("train", "dev")},
                 "source_sha256": {}, "base_model_identity": base_identity,
                 "schema_path": str(resume.SCHEMA_PATH), "schema_sha256": dev.file_sha256(resume.SCHEMA_PATH)}
        (target.parent / "run_config.json").write_text(json.dumps(proof))
        relocated[scene] = str(target)
    Path(config.adapters_json).write_text(json.dumps(relocated))
    adapters, provenance = dev._read_adapters(Path(config.adapters_json), set(manifest["scenes"]))
    source_hashes = dev._source_snapshot(old)
    run = {**asdict(config), "execution_kind": "real_gpu_controls", "test_opened": False,
           "evaluation_split": "dev", "subset_size": 2048, "numeric_precision": resume.PRECISION,
           "storage_dtype": "bfloat16", "inference_representation": "dense_delta_for_every_family",
           "grid": {"etas": list(dev.ETA_GRID), "ranks": list(dev.RANK_GRID), "block_budgets": list(dev.BLOCK_BUDGETS)},
           "python": platform.python_version(), "torch": str(torch.__version__), "manifest_sha256": dev.file_sha256(config.manifest),
           "adapters_json_sha256": dev.file_sha256(config.adapters_json), "adapters": provenance,
           "assets": assets, "source_sha256": source_hashes}
    dev._json(old / "run_config.json", run)
    state = ParameterOrganizationState(schema_registry=schemas)
    for scene, adapter in adapters.items():
        state.bind(ParameterBinding(scene, "D", full_adapter=adapter, schema_id=scene))
    bundle = old / "candidate_deployments" / "independent"
    measured = write_bundle(bundle, deployment_files(state, router=router))
    loaded, _ = load_bundle(bundle)
    metrics, deltas, hashes, cache_paths = {}, {}, {}, {}
    probe = object.__new__(GPUEvaluator)
    probe.allow_test, probe.dtype, probe.batch_size, probe.min_batch_size = False, "bfloat16", 32, 1
    probe._source_identity, probe._file_hashes = GPUEvaluator._implementation_digest(), {}
    for scene in manifest["scenes"]:
        delta = materialize_binding(loaded, scene)
        deltas[scene] = delta
        hashes[scene] = content_digest(delta)
        identity = probe._identity(scene, hashes[scene], split="dev", subset=True, subset_size=2048,
                                   representation="dense_delta")
        key = content_digest(identity)
        examples = resume.dev_screening_subset(resume.load_scene_examples(scene, "dev"), 2048)
        types = resume.scene_types(scene)
        rows = [{"example_id": ex.example_id, "scene_id": scene, "split": "dev", "text": ex.text,
                 "tokens": list(ex.tokens), "gold_entities": gold_entities(ex), "schema_types": types,
                 "parsed_prediction": [], "raw_generation": "[]", "token_count": len(ex.tokens),
                 "json_syntax_valid": True, "json_structure_valid": True} for ex in examples]
        prediction = old / "evaluation/predictions" / (scene + ".jsonl")
        prediction.parent.mkdir(parents=True, exist_ok=True)
        prediction.write_text("".join(json.dumps(row) + "\n" for row in rows))
        metric = {**compute_span_metrics(rows, types), "scene_id": scene, "split": "dev", "subset": True,
                  "subset_size": 2048, "requested_batch_size": 32, "effective_batch_size": 32,
                  "evaluated_samples": len(rows), "cache_identity": identity, "canonical_cache_key": key,
                  "prediction_path": str(prediction), "prediction_sha256": dev.file_sha256(prediction)}
        cache_file = old / "evaluation/eval_cache" / (hashlib.sha256(key.encode()).hexdigest() + ".json")
        dev._json(cache_file, metric)
        cache_paths[scene] = cache_file
        metrics[scene] = {**metric, "cache_hit": False, "requested_cache_key": "fixture", "requested_tag": "fixture"}
    record = {"candidate_id": f"independent|{config.target_scene}|D|bf16", "family": "D", "metric": "independent",
              "bundle_path": str(bundle), "bundle_files": {name: {"bytes": size, "sha256": dev.file_sha256(bundle/name)} for name,size in measured.items()},
              "scene_metrics": metrics, "target_metrics": metrics[config.target_scene], "scene_delta_sha256": hashes,
              "vector": dev._vector(metrics,target_scene=config.target_scene,baseline=metrics,steady_bytes=sum(measured.values())).to_record(),
              "evaluation_protocol": {"split":"dev","subset_size":2048,"representation":"dense_delta","from_reloaded_bundle":True}}
    (old / "candidate_results.jsonl").write_text(json.dumps(record) + "\n")
    partial = old / "evaluation/predictions/unfinished.partial.jsonl"
    partial.write_text("{unfinished")
    new_config = replace(config, output_dir=root / "new_run", device="cuda")
    return SimpleNamespace(config=new_config, old=old, record=record, deltas=deltas,
                           cache_paths=cache_paths, partial=partial, base=base)


def test_complete_cache_import_hits_and_different_payload_misses(saved_run, monkeypatch):
    plan = resume.validate_reuse_source(saved_run.config, saved_run.old)
    assert len(plan.entries) == 4 and plan.audit["completed_candidate_count"] == 1
    assert plan.audit["excluded_partial_files"] == [str(saved_run.partial)]
    model = torch.nn.Linear(1, 1)
    composed = SimpleNamespace(model=model, device="cpu")
    cls = resume.reuse_evaluator_class(plan)
    evaluator = cls(Path(saved_run.config.output_dir)/"evaluation", device="cpu", dtype="bfloat16",
                    batch_size=32, allow_test=False, composed=composed)
    scene = saved_run.config.target_scene
    result = evaluator.evaluate_deltas(scene, saved_run.deltas[scene], split="dev", subset=True, subset_size=2048)
    assert result["cache_hit"] and result["prediction_path"].startswith(str(saved_run.old))
    changed = {key: value + 1 for key,value in saved_run.deltas[scene].items()}
    identity = evaluator._identity(scene,content_digest(changed),split="dev",subset=True,subset_size=2048,representation="dense_delta")
    assert evaluator._cached(content_digest(identity)) is None
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with pytest.raises(ValueError,match="precision changed"):
            evaluator._cached(result["canonical_cache_key"])
    finally:
        resume.configure_control_precision()
        evaluator.close()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("kind", ["prediction", "bundle", "source", "base", "precision", "partial"])
def test_invalid_reuse_is_rejected(saved_run, kind):
    if kind == "prediction":
        Path(saved_run.record["target_metrics"]["prediction_path"]).write_text("corrupt\n")
    elif kind == "bundle":
        (Path(saved_run.record["bundle_path"])/"parameters.pt").write_bytes(b"corrupt")
    elif kind == "source":
        (saved_run.old/"source_snapshot/scfc_select_v3/controls_dev.py").write_text("changed")
    elif kind == "base":
        (saved_run.base/"weights.bin").write_bytes(b"different")
    elif kind == "precision":
        path=saved_run.old/"run_config.json"
        value=json.loads(path.read_text())
        value["numeric_precision"]["tf32_matmul"]=True
        path.write_text(json.dumps(value))
    else:
        scene=saved_run.config.target_scene
        metric=saved_run.record["scene_metrics"][scene]
        metric["prediction_path"]=str(saved_run.partial)
        metric["prediction_sha256"]=dev.file_sha256(saved_run.partial)
        saved_run.record["target_metrics"]=metric
        saved_run.cache_paths[scene].write_text(json.dumps(resume._stable_metrics(metric)))
        (saved_run.old/"candidate_results.jsonl").write_text(json.dumps(saved_run.record)+"\n")
    with pytest.raises(ValueError):
        resume.validate_reuse_source(saved_run.config,saved_run.old)
    assert not Path(saved_run.config.output_dir).exists()


def test_original_driver_is_called_without_injection_and_new_sources_are_pinned(saved_run, monkeypatch):
    original_class,original_snapshot=dev.GPUEvaluator,dev._source_snapshot
    seen={}
    def original_driver(config):
        seen["config"]=config
        output=Path(config.output_dir)
        output.mkdir()
        hashes=dev._source_snapshot(output)
        for relative in resume.RESUME_SOURCES:
            assert hashes[relative]==dev.file_sha256(output/"source_snapshot"/relative)
        assert issubclass(dev.GPUEvaluator,GPUEvaluator)
        assert content_digest(json.loads((output/"reuse_provenance.json").read_text()))==config.reuse_audit_content_sha256
        return {"status":"fixture_dispatch_only"}
    monkeypatch.setattr(dev,"run_dev_controls",original_driver)
    result=resume.run_resume_dev_controls(saved_run.config,saved_run.old)
    assert result["status"]=="fixture_dispatch_only"
    assert seen["config"].reuse_from==str(saved_run.old)
    assert dev.GPUEvaluator is original_class and dev._source_snapshot is original_snapshot


def test_driver_substitution_is_restored_on_failure(saved_run,monkeypatch):
    original_class,original_snapshot=dev.GPUEvaluator,dev._source_snapshot
    def failure(config):raise RuntimeError("interrupted")
    monkeypatch.setattr(dev,"run_dev_controls",failure)
    with pytest.raises(RuntimeError,match="interrupted"):
        resume.run_resume_dev_controls(saved_run.config,saved_run.old)
    assert dev.GPUEvaluator is original_class and dev._source_snapshot is original_snapshot
