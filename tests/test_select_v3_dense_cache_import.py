from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scfc_select_v3 import gpu_evaluate as gpu
from scfc_select_v3.dense_cache_import import import_dense_cache


SOURCE = Path(gpu.__file__).parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root):
    return {str(path.relative_to(root)): sha256(path)
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def environment(tmp_path, monkeypatch):
    data = tmp_path / "dev.jsonl"
    data.write_text('{"id":"a","tokens":["one"],"entities":[]}\n'
                    '{"id":"b","tokens":["two"],"entities":[]}\n')
    schema = tmp_path / "schema.json"
    schema.write_text("{}")
    monkeypatch.setitem(gpu.SCENES, "s", {"dev": str(data), "test": str(data), "max_new_tokens": 8})
    monkeypatch.setattr(gpu, "SCHEMA_PATH", schema)

    def forbid_inference(*args, **kwargs):
        raise AssertionError("dense import must not install parameters or invoke inference")

    monkeypatch.setattr(gpu, "install_deltas", forbid_inference)
    monkeypatch.setattr(gpu, "install_adapter_exact", forbid_inference)
    provenance = {
        "backend": "jvp", "semantics": "strict_jvp",
        "source_sha256": sha256(SOURCE / "jvp_signatures.py"),
        "base_state_sha256": "b" * 64,
        "local_linearization_dtype": "torch.float32",
        "model_metadata": {"model_config": {"hidden_size": 1}, "numeric_policy": {"tf32": False}},
        "calibration_sha256": "c" * 64,
        "cuda_compute_capability": (8, 0),
        "projection_precomputation": {"path": "/different/target/cache"},
        "validation_evidence": {"path": "/target/validation.json"},
        "scope": "local attention", "source_file": "jvp_signatures.py",
    }

    def make(name, *, source=False):
        evaluator = gpu.GPUEvaluator(
            tmp_path / name, device="cpu", batch_size=8,
            composed=SimpleNamespace(model=torch.nn.Linear(1, 1), remove_slot=lambda _: None),
        )
        if source:
            directory = evaluator.output_root / "source_snapshot"
            directory.mkdir(parents=True)
            hashes = {}
            for filename in ("gpu_evaluate.py", "jvp_signatures.py"):
                target = directory / filename
                target.write_bytes((SOURCE / filename).read_bytes())
                hashes[filename] = sha256(target)
            source_provenance = deepcopy(provenance)
            source_provenance.update(projection_precomputation={"path": "/source/cache"},
                                     validation_evidence={"path": "/source/validation.json"},
                                     scope="same semantics, different explanation", source_file="historical.py")
            (evaluator.output_root / "run_config.json").write_text(json.dumps({
                "signature_backend": "jvp", "signature_provenance": source_provenance,
                "source_sha256": hashes,
            }))
        return evaluator

    return make, provenance, {"module.q_proj": torch.tensor([[1., 2.], [3., 4.]])}


def record(evaluator, deltas, *, subset_size=None, text="[]", representation="dense_delta"):
    identity = evaluator._identity("s", gpu.content_digest(deltas), split="dev",
                                   subset=subset_size is not None, subset_size=subset_size,
                                   representation=representation)
    key = gpu.content_digest(identity)
    output = evaluator.output_root / "predictions" / f"dev_s_{key}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 2 if subset_size is None else min(2, subset_size)
    output.write_text("".join(json.dumps({"example_id": str(i), "raw_text": text}) + "\n"
                              for i in range(count)))
    metrics = {
        "samples": count, "evaluated_samples": count,
        "span_multiset": {"tp": 0, "fp": 0, "fn": 0, "precision": 0, "recall": 0, "f1": 0},
        "cache_identity": identity, "canonical_cache_key": key,
        "prediction_path": str(output), "prediction_sha256": sha256(output),
        "scene_id": "s", "split": "dev", "subset": subset_size is not None, "subset_size": subset_size,
        "requested_batch_size": evaluator.batch_size, "effective_batch_size": evaluator.batch_size,
        "oom_retries": [],
    }
    evaluator._store(key, metrics)
    return key, metrics


def edit_config(source, mutate):
    path = source.output_root / "run_config.json"
    config = json.loads(path.read_text())
    mutate(config)
    path.write_text(json.dumps(config))


def test_exact_dense_inputs_hit_with_screen_full_identity_and_source_unchanged(environment):
    make, provenance, deltas = environment
    source, target = make("source", source=True), make("target")
    screen_key, screen = record(source, deltas, subset_size=1)
    full_key, full = record(source, deltas)
    record(source, deltas, representation="adapter")
    before = snapshot(source.output_root)
    report = import_dense_cache(target, [source.output_root], provenance)
    assert (report["imported"], report["skipped"]) == (2, 1)
    assert snapshot(source.output_root) == before
    for key, original, size in ((screen_key, screen, 1), (full_key, full, None)):
        hit = target.evaluate_deltas("s", deltas, subset_size=size)
        assert hit["cache_hit"] is True
        assert hit["canonical_cache_key"] == key
        assert hit["samples"] == original["samples"]
        copied = Path(hit["prediction_path"])
        assert copied.is_relative_to(target.output_root)
        assert copied.read_bytes() == Path(original["prediction_path"]).read_bytes()
        assert hit["cache_import"]["source_cache_sha256"] == before[str(source._cache_file(key).relative_to(source.output_root))]
    # The importer seeds only the exact future lookup key. A new parameter
    # tensor must reach inference (forbidden by the fixture), not the cache.
    changed = {key: value + 1 for key, value in deltas.items()}
    with pytest.raises(AssertionError, match="must not install"):
        target.evaluate_deltas("s", changed)
    again = import_dense_cache(target, [source.output_root], provenance)
    assert (again["imported"], again["already_present"]) == (0, 2)
    assert len(list((target.output_root / "predictions").glob("*.jsonl"))) == 2


@pytest.mark.parametrize("difference", ["legacy", "base", "jvp", "dtype", "model", "calibration", "missing_config",
                                        "evaluator_snapshot", "jvp_snapshot", "declared_hash"])
def test_unverified_source_rejected_before_copy(environment, difference):
    make, provenance, deltas = environment
    source, target = make("source", source=True), make("target")
    record(source, deltas)
    if difference == "missing_config":
        (source.output_root / "run_config.json").unlink()
    elif difference in {"evaluator_snapshot", "jvp_snapshot"}:
        filename = "gpu_evaluate.py" if difference == "evaluator_snapshot" else "jvp_signatures.py"
        with (source.output_root / "source_snapshot" / filename).open("a") as handle:
            handle.write("\n# corrupted snapshot\n")
    else:
        def mutate(config):
            if difference == "legacy":
                config["signature_backend"] = "legacy_response"
            elif difference == "declared_hash":
                config["source_sha256"]["gpu_evaluate.py"] = "d" * 64
            else:
                keys = {"base": "base_state_sha256", "jvp": "source_sha256", "dtype": "local_linearization_dtype",
                        "model": "model_metadata", "calibration": "calibration_sha256"}
                config["signature_provenance"][keys[difference]] = (
                    {"model_config": {"hidden_size": 2}} if difference == "model"
                    else "torch.float16" if difference == "dtype" else "d" * 64)
        edit_config(source, mutate)
    before = snapshot(source.output_root)
    with pytest.raises((ValueError, OSError)):
        import_dense_cache(target, [source.output_root], provenance)
    assert not target.output_root.exists()
    assert snapshot(source.output_root) == before


@pytest.mark.parametrize("difference", ["implementation", "batch", "schema", "data", "payload_sha", "canonical_key", "filename"])
def test_identity_mismatch_never_imports(environment, difference):
    make, provenance, deltas = environment
    source, target = make("source", source=True), make("target")
    key, metrics = record(source, deltas)
    if difference == "implementation":
        target._source_identity = "different implementation"
    elif difference == "batch":
        target.batch_size = 4
    elif difference == "schema":
        Path(gpu.SCHEMA_PATH).write_text('{"entity":"changed"}')
    elif difference == "data":
        Path(gpu.SCENES["s"]["dev"]).write_text('{"id":"changed"}\n')
    elif difference == "filename":
        source._cache_file(key).rename(source._cache_file(key).with_name("wrong.json"))
    else:
        if difference == "payload_sha":
            metrics["cache_identity"]["payload_sha256"] = "not a digest"
        else:
            metrics["canonical_cache_key"] = "incorrect"
        source._store(key, metrics)
    before = snapshot(source.output_root)
    report = import_dense_cache(target, [source.output_root], provenance)
    assert report["imported"] == 0
    assert report["skipped"] == 1
    assert not target.output_root.exists()
    assert snapshot(source.output_root) == before


@pytest.mark.parametrize("corruption", ["missing_hash", "wrong_hash", "rows", "partial", "bad_json", "oom", "effective_batch"])
def test_unverified_predictions_and_oom_runs_are_skipped(environment, corruption):
    make, provenance, deltas = environment
    source, target = make("source", source=True), make("target")
    key, metrics = record(source, deltas)
    path = Path(metrics["prediction_path"])
    if corruption == "missing_hash":
        metrics.pop("prediction_sha256")
    elif corruption == "wrong_hash":
        path.write_text('{"changed":true}\n')
    elif corruption == "rows":
        metrics["samples"] = metrics["evaluated_samples"] = 3
    elif corruption == "partial":
        partial = path.with_suffix(".partial.jsonl")
        path.rename(partial)
        metrics["prediction_path"] = str(partial)
    elif corruption == "bad_json":
        path.write_text("unfinished\n")
        metrics["prediction_sha256"] = sha256(path)
    elif corruption == "oom":
        metrics["oom_retries"] = [{"from_batch_size": 8, "to_batch_size": 4}]
    else:
        metrics["effective_batch_size"] = 4
    source._store(key, metrics)
    before = snapshot(source.output_root)
    report = import_dense_cache(target, [source.output_root], provenance)
    assert report["imported"] == 0
    assert report["skipped"] == 1
    assert not target.output_root.exists()
    assert snapshot(source.output_root) == before


def test_duplicate_sources_copy_once_and_conflicts_fail_before_writes(environment):
    make, provenance, deltas = environment
    first, second = make("first", source=True), make("second", source=True)
    record(first, deltas)
    record(second, deltas)
    target = make("target")
    report = import_dense_cache(target, [first.output_root, second.output_root], provenance)
    assert (report["imported"], report["duplicate_sources"]) == (1, 1)
    record(second, deltas, text="different prediction")
    untouched = make("untouched")
    before_first, before_second = snapshot(first.output_root), snapshot(second.output_root)
    with pytest.raises(ValueError, match="conflicting prediction"):
        import_dense_cache(untouched, [first.output_root, second.output_root], provenance)
    assert not untouched.output_root.exists()
    assert snapshot(first.output_root) == before_first
    assert snapshot(second.output_root) == before_second


def test_destination_conflicts_are_never_overwritten(environment):
    make, provenance, deltas = environment
    source, target = make("source", source=True), make("target")
    record(source, deltas)
    record(target, deltas, text="different destination")
    before = snapshot(target.output_root)
    with pytest.raises(ValueError, match="destination"):
        import_dense_cache(target, [source.output_root], provenance)
    assert snapshot(target.output_root) == before


def test_overlap_and_external_destination_symlink_rejected(environment):
    make, provenance, deltas = environment
    source, target = make("source", source=True), make("target")
    record(source, deltas)
    before = snapshot(source.output_root)
    with pytest.raises(ValueError, match="overlap"):
        import_dense_cache(source, [source.output_root], provenance)
    target.output_root.mkdir()
    (target.output_root / "predictions").symlink_to(source.output_root / "predictions", target_is_directory=True)
    with pytest.raises(ValueError, match="inside"):
        import_dense_cache(target, [source.output_root], provenance)
    assert snapshot(source.output_root) == before


def test_all_source_provenance_checked_before_any_copy(environment):
    make, provenance, deltas = environment
    valid = make("a_valid", source=True)
    invalid = make("z_invalid", source=True)
    target = make("target")
    record(valid, deltas)
    record(invalid, deltas)
    edit_config(invalid, lambda cfg: cfg.update(signature_backend="legacy_response"))
    with pytest.raises(ValueError):
        import_dense_cache(target, [valid.output_root, invalid.output_root], provenance)
    assert not target.output_root.exists()


@pytest.mark.parametrize("field", ["base_state_sha256", "source_sha256", "local_linearization_dtype", "model_metadata"])
def test_missing_current_provenance_refused_even_without_sources(environment, field):
    make, provenance, _ = environment
    target = make("target")
    provenance.pop(field)
    with pytest.raises(ValueError):
        import_dense_cache(target, [], provenance)
    assert not target.output_root.exists()
