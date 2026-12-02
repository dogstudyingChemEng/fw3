from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scfc_select_v3 import gpu_evaluate as gpu
from scfc_select_v3.cache_import import import_independent_cache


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
        raise AssertionError("cache import must not install an adapter or invoke inference")

    monkeypatch.setattr(gpu, "install_adapter_exact", forbid_inference)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"real adapter bytes are hashed, not loaded")
    (adapter / "adapter_config.json").write_text('{"r":8}')

    def evaluator(name, **kwargs):
        return gpu.GPUEvaluator(tmp_path / name, device="cpu", batch_size=8,
                                composed=SimpleNamespace(model=torch.nn.Linear(1, 1)), **kwargs)

    return evaluator, {"s": adapter}


def record(evaluator, adapters, *, subset_size=None, text="[]", representation="adapter"):
    payload = gpu.content_digest({name: evaluator._file_digest(adapters["s"] / name)
                                  for name in ("adapter_model.safetensors", "adapter_config.json")})
    identity = evaluator._identity("s", payload, split="dev", subset=subset_size is not None,
                                   subset_size=subset_size, representation=representation)
    key = gpu.content_digest(identity)
    output = evaluator.output_root / "predictions" / f"dev_s_{key}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 2 if subset_size is None else min(2, subset_size)
    output.write_text("".join(json.dumps({"example_id": str(i), "raw_text": text}) + "\n" for i in range(count)))
    metrics = {
        "samples": count, "evaluated_samples": count,
        "span_multiset": {"tp": 0, "fp": 0, "fn": 0, "precision": 0, "recall": 0, "f1": 0},
        "cache_identity": identity, "canonical_cache_key": key,
        "prediction_path": str(output), "prediction_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "scene_id": "s", "split": "dev", "subset": subset_size is not None, "subset_size": subset_size,
        "requested_batch_size": evaluator.batch_size, "effective_batch_size": evaluator.batch_size,
        "oom_retries": [],
    }
    evaluator._store(key, metrics)
    return key, metrics


def snapshot(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def test_exact_baselines_copy_and_hit_with_screen_full_separate(environment):
    make, adapters = environment
    source, target = make("legacy"), make("new")
    screen_key, screen = record(source, adapters, subset_size=1)
    full_key, full = record(source, adapters)
    record(source, adapters, representation="dense_delta")
    original = snapshot(source.output_root)
    report = import_independent_cache(target, [source.output_root], adapters)
    assert report["imported"] == 2
    assert report["skipped"] == 1
    assert snapshot(source.output_root) == original
    for key, original_metrics, size in [(screen_key, screen, 1), (full_key, full, None)]:
        # evaluate_adapter's real identity/cache lookup proves the copied result
        # is used. The fixture deliberately forbids installation/inference.
        hit = target.evaluate_adapter("s", adapters["s"], subset_size=size)
        assert hit["cache_hit"] is True
        assert hit["canonical_cache_key"] == key
        assert hit["samples"] == original_metrics["samples"]
        copied = Path(hit["prediction_path"])
        assert copied.is_relative_to(target.output_root)
        assert copied != Path(original_metrics["prediction_path"])
        assert copied.read_bytes() == Path(original_metrics["prediction_path"]).read_bytes()
        assert hit["cache_import"]["source_cache_sha256"] == original[str(source._cache_file(key).relative_to(source.output_root))]
    repeated = import_independent_cache(target, [source.output_root], adapters)
    assert (repeated["imported"], repeated["already_present"]) == (0, 2)
    assert len(list((target.output_root / "predictions").glob("*.jsonl"))) == 2


@pytest.mark.parametrize("difference", ["implementation", "batch", "adapter", "schema", "data"])
def test_no_inferred_equivalence_for_identity_changes(environment, difference):
    make, adapters = environment
    source, target = make("legacy"), make("new")
    record(source, adapters)
    if difference == "implementation":
        target._source_identity = "different implementation"
    elif difference == "batch":
        target.batch_size = 4
    elif difference == "adapter":
        (adapters["s"] / "adapter_model.safetensors").write_bytes(b"updated adapter")
    elif difference == "schema":
        Path(gpu.SCHEMA_PATH).write_text('{"entity":"changed"}')
    else:
        Path(gpu.SCENES["s"]["dev"]).write_text('{"id":"changed"}\n')
    report = import_independent_cache(target, [source.output_root], adapters)
    assert report["imported"] == 0
    assert report["skipped"] == 1
    assert not target.output_root.exists()


@pytest.mark.parametrize("corruption", ["missing_hash", "wrong_hash", "rows", "partial", "bad_json", "key",
                                        "oom_retries", "effective_batch"])
def test_incomplete_or_unverified_entries_are_skipped(environment, corruption):
    make, adapters = environment
    source, target = make("legacy"), make("new")
    key, metrics = record(source, adapters)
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
        metrics["prediction_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif corruption == "key":
        metrics["canonical_cache_key"] = "incorrect key"
    elif corruption == "oom_retries":
        metrics["oom_retries"] = [{"from_batch_size": 8, "to_batch_size": 4}]
    else:
        metrics["effective_batch_size"] = 4
    source._store(key, metrics)
    original = snapshot(source.output_root)
    report = import_independent_cache(target, [source.output_root], adapters)
    assert report["imported"] == 0
    assert report["skipped"] == 1
    assert snapshot(source.output_root) == original
    assert not target.output_root.exists()


def test_conflicting_completed_sources_raise_before_any_copy(environment):
    make, adapters = environment
    a, b, target = make("a"), make("b"), make("new")
    record(a, adapters, text="first prediction")
    record(b, adapters, text="different prediction")
    original_a, original_b = snapshot(a.output_root), snapshot(b.output_root)
    with pytest.raises(ValueError, match="conflicting prediction bytes"):
        import_independent_cache(target, [a.output_root, b.output_root], adapters)
    assert not target.output_root.exists()
    assert snapshot(a.output_root) == original_a
    assert snapshot(b.output_root) == original_b


def test_identical_duplicate_sources_import_once(environment):
    make, adapters = environment
    a, b, target = make("a"), make("b"), make("new")
    record(a, adapters)
    record(b, adapters)
    report = import_independent_cache(target, [a.output_root, b.output_root], adapters)
    assert (report["imported"], report["duplicate_sources"]) == (1, 1)
    assert len(list((target.output_root / "predictions").glob("*.jsonl"))) == 1


def test_existing_different_destination_is_never_overwritten(environment):
    make, adapters = environment
    source, target = make("legacy"), make("new")
    record(source, adapters)
    record(target, adapters, text="different destination")
    before = snapshot(target.output_root)
    with pytest.raises(ValueError, match="conflicting destination cache"):
        import_independent_cache(target, [source.output_root], adapters)
    assert snapshot(target.output_root) == before


def test_source_destination_overlap_and_external_symlink_are_rejected(environment):
    make, adapters = environment
    source, target = make("legacy"), make("new")
    record(source, adapters)
    with pytest.raises(ValueError, match="must not overlap"):
        import_independent_cache(source, [source.output_root], adapters)
    target.output_root.mkdir()
    (target.output_root / "predictions").symlink_to(source.output_root / "predictions", target_is_directory=True)
    before = snapshot(source.output_root)
    with pytest.raises(ValueError, match="must remain inside"):
        import_independent_cache(target, [source.output_root], adapters)
    assert snapshot(source.output_root) == before
