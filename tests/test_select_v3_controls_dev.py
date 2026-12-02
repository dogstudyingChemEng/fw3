"""Dev controls preserve the fixed parent, use reloads, and cannot read test."""
from __future__ import annotations

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from scfc_select_v3 import controls_dev as dev
from scfc_select_v3.gpu_evaluate import content_digest


class IdentityBank:
    def provenance(self):
        return {"backend": "synthetic_identity_for_cpu_test", "real_experiment": False}

    def atom_signatures(self, key, u, vh):
        return torch.stack([torch.outer(u[:, index].float(), vh[index].float()).flatten()
                            for index in range(u.shape[1])])

    def signature_for_delta(self, key, delta):
        return delta.detach().float().cpu().flatten()

    def delta_signatures(self, deltas):
        return {key: self.signature_for_delta(key, value) for key, value in deltas.items()}


class RecordingEvaluator:
    allow_test = False

    def __init__(self):
        self.calls = []
        self.cache = {}

    def evaluate_adapter(self, *args, **kwargs):
        raise AssertionError("adapter inference would change the controlled numerical path")

    def evaluate_deltas(self, scene, deltas, **kwargs):
        assert kwargs["split"] == "dev" and kwargs["subset"] is True and kwargs["subset_size"] == 2048
        digest = content_digest(deltas)
        self.calls.append({"scene": scene, "digest": digest, **kwargs})
        key = (scene, digest)
        if key not in self.cache:
            signal = sum(float(matrix.norm()) for matrix in deltas.values())
            tp = min(10, max(1, int(signal) % 10 + 1))
            fp, fn = 2, 10 - tp
            self.cache[key] = {"span_multiset": {"tp": tp, "fp": fp, "fn": fn,
                                               "f1": 2 * tp / (2 * tp + fp + fn)},
                               "evaluated_samples": 4, "split": "dev", "fixture": True}
        return dict(self.cache[key])


@pytest.fixture
def inputs(tmp_path):
    from scfc_lora import independent_lora
    from scfc_select_v2 import paths

    old_paths = copy.deepcopy(paths.SCENES)
    old_independent = copy.deepcopy(independent_lora.SCENES)
    scenes = ("conll2003", "fewnerd", "scierc", "wnut17")
    data = tmp_path / "data"
    data.mkdir()
    manifest = {"format_version": "scfc-controls-splits-v1", "scenes": {}, "calibration_count": 256}
    for scene in scenes:
        info = {"max_length": 512, "max_new_tokens": 8, "sha256": {}, "counts": {}}
        for split in ("train", "dev", "test"):
            path = data / f"{scene}_{split}.jsonl"
            path.write_text(json.dumps({"id": scene + split, "text": scene + split, "entities": []}) + "\n")
            info[split] = str(path)
            info["sha256"][split] = dev.file_sha256(path)
            info["counts"][split] = 1
        manifest["scenes"][scene] = info
    calibration = data / "calibration.jsonl"
    calibration.write_text("{}\n" * 256)
    manifest.update({"calibration_path": str(calibration), "calibration_sha256": dev.file_sha256(calibration)})
    manifest_path = data / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    adapter_map = {}
    generator = torch.Generator().manual_seed(20261113)
    for scene in scenes:
        adapter = tmp_path / "teachers" / scene
        adapter.mkdir(parents=True)
        prefix = "base_model.model.model.layers.0.self_attn.q_proj"
        tensors = {f"{prefix}.lora_A.weight": torch.randn(8, 16, generator=generator).bfloat16(),
                   f"{prefix}.lora_B.weight": torch.randn(16, 8, generator=generator).bfloat16()}
        save_file(tensors, str(adapter / "adapter_model.safetensors"))
        (adapter / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 8, "lora_alpha": 16,
            "bias": "none", "inference_mode": True, "target_modules": ["q_proj"],
            "base_model_name_or_path": "fixture", "rank_pattern": {}, "alpha_pattern": {},
        }))
        adapter_map[scene] = str(adapter)
    adapters = tmp_path / "adapters.json"
    adapters.write_text(json.dumps(adapter_map))
    assets = tmp_path / "assets"
    assets.mkdir()
    torch.save({"prototypes": {scene: torch.eye(4)[i] for i, scene in enumerate(scenes)}, "temperature": 0.07},
               assets / "router.pt")
    (assets / "schema_registry.json").write_text(json.dumps({"scenes": {scene: {"entity_types": ["entity"]}
                                                                                  for scene in scenes}}))
    (assets / "router_provenance.json").write_text(json.dumps({scene: {"train_sha256": info["sha256"]["train"]}
                                                               for scene, info in manifest["scenes"].items()}))
    config = dev.DevControlConfig(manifest_path, adapters, assets, tmp_path / "signatures", "wnut17",
                                  tmp_path / "dev_run", device="cpu", cpu_threads=1)
    try:
        yield config, manifest
    finally:
        paths.SCENES.clear()
        paths.SCENES.update(old_paths)
        independent_lora.SCENES.clear()
        independent_lora.SCENES.update(old_independent)


def test_complete_matched_grid_never_opens_test_and_records_real_bundles(inputs, monkeypatch):
    config, manifest = inputs
    forbidden = {Path(info["test"]).resolve() for info in manifest["scenes"].values()}
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path.resolve() in forbidden:
            raise AssertionError("dev controls attempted to open independent holdout")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    evaluator = RecordingEvaluator()
    result = dev.run_dev_controls(config, evaluator=evaluator, bank=IdentityBank())
    assert result["status"] == "complete_dev_controls"
    assert result["target_scene"] == "wnut17" and result["candidate_count"] == 76
    assert result["test_opened"] is False and result["test_selection_performed"] is False
    rows = result["records"]
    assert len({row["candidate_id"] for row in rows}) == 76
    assert {metric: sum(row["metric"] == metric for row in rows) for metric in
            ("jvp", "parameter", "independent", "direct_rank")} == {
        "jvp": 36, "parameter": 36, "independent": 1, "direct_rank": 3,
    }
    assert len(evaluator.calls) == 76 * 4
    for scene in result["parent_scenes"]:
        hashes = {row["scene_delta_sha256"][scene] for row in rows}
        assert len(hashes) == 1
        assert all(row["vector"]["old_scene_delta"][scene] == 0 for row in rows)
    for row in rows:
        bundle = Path(row["bundle_path"])
        assert row["vector"]["deployment_bytes"] == sum(record["bytes"] for record in row["bundle_files"].values())
        for filename, record in row["bundle_files"].items():
            assert (bundle / filename).stat().st_size == record["bytes"]
            assert dev.file_sha256(bundle / filename) == record["sha256"]
        assert row["evaluation_protocol"]["from_reloaded_bundle"] is True
    assert set(result["metric_frontiers"]) == {"jvp", "parameter"}
    assert set(result["group_frontiers"]["jvp"]) == set(result["compatibility"])
    assert set(result["seed_group_cache"]) == set(result["compatibility"])
    for record in result["seed_group_cache"].values():
        assert dev.file_sha256(Path(record["entry_path"]) / "atoms.pt") == record["payload_sha256"]
    assert set(result["selected_etas"]) == {f"{metric}|candidate_{scene}" for metric in ("jvp", "parameter")
                                            for scene in result["parent_scenes"]}
    for entry in result["compatibility"].values():
        assert entry["accumulation_dtype"] == "float64"
    persisted = json.loads((Path(config.output_dir) / "dev_results.json").read_text())
    assert persisted["candidate_count"] == 76
    run_config = json.loads(Path(result["run_config_path"]).read_text())
    assert run_config["execution_kind"] == "injected_test_fixture"
    assert run_config["numeric_precision"] == {"tf32_matmul": False, "tf32_cudnn": False,
                                                "float32_matmul_precision": "highest"}
    dependencies = {"scfc_lora/parameter_ops.py", "scfc_lora/function_signature.py"}
    for relative in dependencies:
        assert dev.file_sha256(Path(config.output_dir) / "source_snapshot" / relative) == run_config["source_sha256"][relative]
    assert all(dependencies <= set(record["identity"]["source_sha256"])
               for record in result["seed_group_cache"].values())
    assert not list(Path(config.output_dir).glob("**/*dense*.pt"))


def test_driver_refuses_existing_output_without_changing_it(inputs):
    config, _ = inputs
    output = Path(config.output_dir)
    output.mkdir()
    sentinel = output / "historical.json"
    sentinel.write_text("retained")
    with pytest.raises(FileExistsError, match="new directory"):
        dev.run_dev_controls(config, evaluator=RecordingEvaluator(), bank=IdentityBank())
    assert sentinel.read_text() == "retained" and list(output.iterdir()) == [sentinel]


def test_signature_cache_is_new_or_exactly_the_same_control_split(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    data = {"calibration_sha256": "abc"}
    cache = tmp_path / "cache"
    dev.bind_control_signature_cache(cache, manifest, data)
    dev.bind_control_signature_cache(cache, manifest, data)
    (cache / "signature.pt").write_text("current run cache")
    dev.bind_control_signature_cache(cache, manifest, data)
    with pytest.raises(ValueError, match="different controlled split"):
        dev.bind_control_signature_cache(cache, manifest, {"calibration_sha256": "other"})
    old = tmp_path / "old_cache"
    old.mkdir()
    (old / "old.pt").write_text("historical")
    with pytest.raises(FileExistsError, match="historical writes"):
        dev.bind_control_signature_cache(old, manifest, data)
    assert [path.name for path in old.iterdir()] == ["old.pt"]


def test_concurrent_seed_lookups_build_once_and_do_not_persist_response_signatures(inputs, monkeypatch):
    config, manifest = inputs
    dev.configure_control_precision()
    dev.bind_control_signature_cache(config.signature_cache, config.manifest, manifest)
    adapters = json.loads(Path(config.adapters_json).read_text())
    real_builder = dev.build_group_from_seed
    calls = []

    def observed_builder(*args, **kwargs):
        calls.append(args[0])
        time.sleep(0.05)
        return real_builder(*args, **kwargs)

    monkeypatch.setattr(dev, "build_group_from_seed", observed_builder)

    def lookup(_):
        return dev.load_control_seed_group("conll2003", adapters["conll2003"], config.signature_cache, device="cpu")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lookup, range(4)))
    assert calls == ["candidate_conll2003"]
    assert sum(not metadata["cache_hit"] for _, metadata in results) == 1
    assert len({metadata["dictionary_sha256"] for _, metadata in results}) == 1
    assert len({metadata["payload_sha256"] for _, metadata in results}) == 1
    first, metadata = results[0]
    for module in first.modules.values():
        module.signatures = torch.ones(module.k, 2)
    fresh, repeated = lookup(None)
    assert repeated["cache_hit"] and repeated["payload_sha256"] == metadata["payload_sha256"]
    assert all(module.signatures is None for module in fresh.modules.values())
    for key, module in fresh.modules.items():
        assert torch.equal(module.u, first.modules[key].u)
        assert torch.equal(module.vh, first.modules[key].vh)


def test_seed_identity_changes_with_adapter_and_corruption_is_rejected(inputs):
    config, manifest = inputs
    dev.configure_control_precision()
    dev.bind_control_signature_cache(config.signature_cache, config.manifest, manifest)
    source = Path(json.loads(Path(config.adapters_json).read_text())["conll2003"])
    _, before = dev.load_control_seed_group("conll2003", source, config.signature_cache, device="cpu")
    weight = source / "adapter_model.safetensors"
    tensors = load_file(str(weight))
    tensors[next(iter(tensors))] = (tensors[next(iter(tensors))].float() * 2).bfloat16()
    save_file(tensors, str(weight))
    _, after = dev.load_control_seed_group("conll2003", source, config.signature_cache, device="cpu")
    assert before["cache_key"] != after["cache_key"] and not after["cache_hit"]
    assert Path(before["entry_path"]).is_dir()
    payload = Path(after["entry_path"]) / "atoms.pt"
    payload.write_bytes(payload.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        dev.load_control_seed_group("conll2003", source, config.signature_cache, device="cpu")


def test_fp64_cosine_matches_explicit_reference_for_nontrivial_large_values():
    generator = torch.Generator().manual_seed(914)
    x = {"b": torch.randn(1317, generator=generator) * 1e4, "a": torch.randn(127, generator=generator) * 1e-3}
    y = {key: value * 0.3 + torch.randn(value.shape, generator=generator) for key, value in x.items()}
    a, b = (torch.cat([items[key].double() for key in sorted(items)]) for items in (x, y))
    expected = float(torch.dot(a, b) / (a.norm() * b.norm()))
    assert dev.cosine_mapping_fp64(x, y, chunk_size=17) == pytest.approx(expected, abs=2e-15)
    assert dev.cosine_mapping_fp64(x, x, chunk_size=17) == pytest.approx(1.0, abs=2e-15)
    assert dev.cosine_mapping_fp64({"x": torch.zeros(2)}, {"x": torch.ones(2)}) == 0.0
    with pytest.raises(ValueError, match="module set"):
        dev.cosine_mapping_fp64({"a": torch.ones(2)}, {"b": torch.ones(2)})


@pytest.mark.parametrize("visibility", ["3", "0,3", "0,1", ""])
def test_gpu_guard_rejects_forbidden_or_multiple_visibility(monkeypatch, visibility):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visibility)
    with pytest.raises(ValueError):
        dev.validate_gpu_visibility("cuda")


def test_frozen_protocol_refuses_other_batch_size(inputs):
    config, _ = inputs
    with pytest.raises(ValueError, match="batch32"):
        dev.run_dev_controls(replace(config, batch_size=64), evaluator=RecordingEvaluator(), bank=IdentityBank())
