"""Synthetic report fixtures only: no real models, datasets, or scientific results."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts import report_author_full_model as report
from scfc_lora.span_data import SpanEntity, SpanExample, gold_entities
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.supplement.runtime import atomic_json, examples_hash, file_hash


def _read(path):
    return json.loads(path.read_text())


def _parameter(digest):
    return {"weight": {"shape": [2, 2], "dtype": "torch.float32", "sha256": digest,
                       "canonical_name": "weight"}}


def _unit(directory, examples, cfg, identity, correct):
    rows = []
    for i, ex in enumerate(examples):
        predicted = gold_entities(ex) if i < correct else []
        rows.append({"example_id": ex.example_id, "scene_id": ex.scene_id, "text": ex.text,
            "token_count": len(ex.tokens), "gold_entities": gold_entities(ex), "parsed_prediction": predicted,
            "raw_generation": json.dumps({"entities": predicted}), "json_syntax_valid": True,
            "json_structure_valid": True, "hit_max_new_tokens": False})
    atomic_json(directory / "eval_config.json", {"identity": identity, "batch_size": cfg["eval_batch"],
        "max_length": cfg["max_length"], "max_new_tokens": cfg["max_new_tokens"],
        "example_ids": [e.example_id for e in examples], "schema_types": ["person"],
        "examples_sha256": examples_hash(examples),
        "prompt_parser_sha256": file_hash(report.ROOT / "scfc_lora/span_prompt.py"),
        "metric_sha256": file_hash(report.ROOT / "scfc_lora/span_metrics.py")})
    (directory / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    metrics = compute_span_metrics(rows, ["person"])
    atomic_json(directory / "metrics.json", metrics)
    return {"samples": len(rows), "metrics": metrics}


def _overlay(directory, spec, identity, cfg, source):
    path = directory / "overlays" / f"{spec['name']}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"SYNTHETIC_TEST_ONLY:{identity['seed']}:{spec['name']}".encode())
    base, output = _parameter("a" * 64), _parameter("b" * 64)
    single = spec["kind"] == "single"
    count = 1 if single else len(cfg["scene_order"])
    audit = {"status": "complete", "operation": "official_single_model_dare" if single else "official_dare_average_merging",
        "method": "mask_model_weights" if single else "mask_merging",
        "official_entrypoint": "mask_model_weights + MergingMethod.copy_params_to_model" if single else "MergingMethod.get_merged_model",
        "p": spec["p"], "drop_rate": spec["p"], "mask_seed": 0, "source_count": count,
        "mask_apply_method": None if single else "average_merging", "weight_format": "delta_weight",
        "mask_strategy": "random", "use_weight_rescale": True, "exclude_param_names_regex": [],
        "zero_reference": False, "svd_truncation": False, "base_mutation": not single, "source_mutation": True,
        "parameter_count": 4, "parameter_order": ["weight"], "upstream": source,
        "input_inventory": {"base_parameters": base, "source_parameters": [deepcopy(output) for _ in range(count)],
            "source_count": count, "full_parameter_count": 4, "parameter_order": ["weight"], "buffers": {}},
        "output_parameters": output, "rng_before_sha256": "c" * 64, "rng_after_sha256": "d" * 64,
        "identity": identity, "candidate": spec, "scene_order": cfg["scene_order"]}
    audit_path = directory / "audits" / f"{spec['name']}.json"
    atomic_json(audit_path, audit)
    record = {"path": str(path), "sha256": file_hash(path), "audit_sha256": file_hash(audit_path),
        "metadata": {"identity": identity, "candidate": spec}, "output_parameters": output, "base_parameters": base,
        "full_parameter_sha256": report.manifest_digest(output), "base_parameter_sha256": report.manifest_digest(base),
        "changed_parameter_names": ["weight"], "changed_parameter_count": 1, "full_parameter_name_count": 1,
        "payload_bytes": 16, "file_bytes": path.stat().st_size, "roundtrip_exact": True,
        "storage": "absolute_complete_parameter_tensors_not_deltas"}
    return record, {"path": str(audit_path), "sha256": file_hash(audit_path)}


@pytest.fixture
def campaign(tmp_path):
    current, old = tmp_path / "current", tmp_path / "history"
    source_path = tmp_path / "upstream" / "author.py"
    source_path.parent.mkdir()
    source_path.write_text("# Synthetic author-source identity; never executed.\n")
    source = {"path": str(source_path.parent), "commit": "synthetic-test-commit", "git_clean": True,
        "file_sha256": {"author.py": file_hash(source_path)}, "imported_module_paths": {"author": str(source_path)}}
    cfg = {"seeds": [13, 42], "dtypes": ["bfloat16", "float32"], "scene_order": ["ai", "music"],
        "methods": [{"name": name, "kind": kind, "p": p} for name, (kind, p) in report.METHODS.items()],
        "old_campaign": str(old), "eval_batch": 256, "max_length": 384, "max_new_tokens": 160,
        "upstream_commit": source["commit"], "mask_seed": 0, "expected_rows": 60, "expected_units": 40}
    examples, scene_manifest = {}, {}
    for scene, count in (("ai", 1), ("music", 2)):
        examples[scene] = [SpanExample(f"crossner/{scene}/val/{i}", (name, "runs"), f"{name} runs",
            (SpanEntity(name, "person", 0, 1),), scene) for i, name in enumerate(("Alice", "Bob")[:count])]
        scene_manifest[scene] = {"types": ["person"], "train": [], "test": [], "val": [
            {"example_id": e.example_id, "tokens": list(e.tokens), "text": e.text, "scene_id": scene,
             "entities": gold_entities(e)} for e in examples[scene]]}
    manifest_path = old / "m0_data/crossner_manifest.json"
    atomic_json(manifest_path, {"manifest_version": 1, "scenes": scene_manifest})
    atomic_json(current / "protocol.json", cfg)
    protocol_hash = file_hash(current / "protocol.json")
    atomic_json(current / "official_source.json", source)
    atomic_json(current / "m0_frozen.json", {"ready_for_formal_runs": True,
        "protocol_sha256": protocol_hash, "frozen_files": {str(manifest_path): file_hash(manifest_path),
            str(source_path): file_hash(source_path)}})
    for seed in cfg["seeds"]:
        directory = current / f"seed_{seed}"
        identity = {"protocol_sha256": protocol_hash, "seed": seed, "upstream_commit": source["commit"],
                    "experiment_id": "synthetic-test"}
        overlays, audits = {}, {}
        for method in cfg["methods"]:
            for scene in cfg["scene_order"]:
                name = report.overlay_name(method["name"], scene)
                if name in overlays:
                    continue
                spec = {"name": name, "kind": method["kind"], "p": method["p"],
                    **({"scene": scene} if method["kind"] == "single" else {})}
                overlays[name], audits[name] = _overlay(directory, spec, identity, cfg, source)
        atomic_json(directory / "build_complete.json", {"status": "complete", "identity": identity,
                                                       "overlays": overlays, "audits": audits})
        for dtype in cfg["dtypes"]:
            for method in cfg["methods"]:
                name = method["name"]
                output = directory / dtype / name
                eval_identity = {**identity, "dtype": dtype, "method": name, "split": "val"}
                records, per_scene = {}, {}
                for scene in cfg["scene_order"]:
                    key = report.overlay_name(name, scene)
                    record = overlays[key]
                    correct = (2 if seed == 13 else 1) if name == "i8_full" else (
                        0 if name == "single_dare_p0p9" or dtype == "bfloat16" else 1)
                    records[scene] = _unit(output / scene / "val", examples[scene], cfg,
                        {**eval_identity, "scene": scene, "deployment_sha256": record["sha256"],
                         "model_representation": "full_hf_absolute_weights"}, correct)
                    per_scene[scene] = {"overlay_name": key, "overlay_sha256": record["sha256"]}
                aggregate = report.aggregate_scenes(records)
                atomic_json(output / "dev_complete.json", {"status": "complete", "identity": eval_identity,
                    "per_scene": per_scene, **{k: aggregate[k] for k in ("samples", *report.SCORES)},
                    "metrics_sha256": {str(output / s / "val/metrics.json"): file_hash(output / s / "val/metrics.json")
                        for s in cfg["scene_order"]}})
        for scene in cfg["scene_order"]:
            old_dir = old / "crossner" / f"seed_{seed}" / scene / "i8"
            old_dir.mkdir(parents=True)
            package = old_dir / "deploy.pt"
            package.write_bytes(b"synthetic-old-package")
            _unit(old_dir / "val", examples[scene], cfg, {"scene": scene, "candidate": "i8", "split": "val",
                "files": {str(package): file_hash(package)}}, 2)
    return current


def test_full_raw_campaign_keeps_precisions_and_pairing_separate(campaign):
    result = report.summarize(campaign)
    assert result["status"] == "complete"
    assert (result["generated_rows"], result["evaluation_units"], result["overlay_count"]) == (60, 40, 14)
    score = result["by_dtype"]["bfloat16"]["i8_full"]["macro_entity_f1"]
    assert score["by_seed"] == pytest.approx({"13": 1.0, "42": 5 / 6})
    assert score["mean"] == pytest.approx(11 / 12)
    assert score["sample_std"] == pytest.approx((1 / 6) / 2**0.5)
    assert result["paired_minus_same_dtype_i8"]["float32"]["single_dare_p0p9"]["macro_entity_f1"]["mean"] == pytest.approx(-11 / 12)
    assert result["float32_minus_bfloat16"]["merge_p0"]["macro_entity_f1"]["mean"] == pytest.approx(5 / 6)
    assert result["historical_i8"]["macro_entity_f1"]["mean"] == 1
    assert result["full_i8_minus_historical_i8"]["float32"]["macro_entity_f1"]["mean"] == pytest.approx(-1 / 12)
    rendered = report.markdown(result)
    assert "历史原 I8" in rendered and "未搜索合并系数" in rendered
    assert "单列而不混作同精度基线" in rendered


def test_full_model_identity_rejects_mixed_precision(campaign):
    path = campaign / "seed_13/bfloat16/i8_full/ai/val/eval_config.json"
    value = _read(path)
    value["identity"]["dtype"] = "float32"
    atomic_json(path, value)
    with pytest.raises(ValueError, match="Evaluation identity mismatch"):
        report.summarize(campaign)


def test_scene_cannot_use_another_independent_overlay(campaign):
    path = campaign / "seed_13/bfloat16/i8_full/dev_complete.json"
    value = _read(path)
    value["per_scene"]["ai"] = value["per_scene"]["music"]
    atomic_json(path, value)
    with pytest.raises(ValueError, match="different full-model overlay"):
        report.summarize(campaign)


def test_forged_raw_metrics_fail_after_completion_rehashed(campaign):
    base = campaign / "seed_13/bfloat16/i8_full"
    metric_path = base / "ai/val/metrics.json"
    metrics = _read(metric_path)
    metrics["entity_set"]["f1"] = 0.99
    atomic_json(metric_path, metrics)
    done = _read(base / "dev_complete.json")
    done["metrics_sha256"][str(metric_path)] = file_hash(metric_path)
    atomic_json(base / "dev_complete.json", done)
    with pytest.raises(ValueError, match="Raw metrics disagree"):
        report.summarize(campaign)


def test_original_average_call_cannot_be_replaced_by_task_arithmetic(campaign):
    build_path = campaign / "seed_13/build_complete.json"
    build = _read(build_path)
    audit_path = Path(build["audits"]["merge_p0"]["path"])
    audit = _read(audit_path)
    audit["mask_apply_method"] = "task_arithmetic"
    atomic_json(audit_path, audit)
    build["audits"]["merge_p0"]["sha256"] = file_hash(audit_path)
    build["overlays"]["merge_p0"]["audit_sha256"] = file_hash(audit_path)
    atomic_json(build_path, build)
    with pytest.raises(ValueError, match="author_call.mask_apply_method"):
        report.summarize(campaign)


def test_missing_raw_result_never_produces_complete_summary(campaign):
    missing = campaign / "seed_42/float32/merge_p0p2/music/val/predictions.jsonl"
    missing.unlink()
    result = report.summarize(campaign)
    assert result["status"] == "incomplete" and result["missing"] == str(missing)
    assert "by_dtype" not in result
    assert "未完成" in report.markdown(result)


def test_single_and_merge_must_share_converted_input_models(campaign):
    build_path = campaign / "seed_13/build_complete.json"
    build = _read(build_path)
    audit_path = Path(build["audits"]["merge_p0p1"]["path"])
    audit = _read(audit_path)
    audit["input_inventory"]["source_parameters"][0]["weight"]["sha256"] = "e" * 64
    atomic_json(audit_path, audit)
    build["audits"]["merge_p0p1"]["sha256"] = file_hash(audit_path)
    build["overlays"]["merge_p0p1"]["audit_sha256"] = file_hash(audit_path)
    atomic_json(build_path, build)
    with pytest.raises(ValueError, match="different converted source models"):
        report.summarize(campaign)


def test_overlay_content_hash_is_verified(campaign):
    path = campaign / "seed_13/overlays/i8_ai.pt"
    path.write_bytes(b"changed model bytes")
    with pytest.raises(ValueError, match="Full-model overlay changed"):
        report.summarize(campaign)
