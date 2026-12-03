"""Synthetic population/cost/export fixtures; never scientific model evidence."""
from copy import deepcopy
import json

import pytest

from scripts import export_author_full_model_records as export
from scripts import finalize_author_full_model as final
from scripts.report_author_full_model import aggregate_results, aggregate_scenes, markdown
from scfc_lora.supplement.runtime import atomic_json, file_hash


def _metrics(samples):
    return {"samples": samples, "entity_set": {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5},
            "span_multiset": {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5},
            "peak_allocated_bytes": 1024**3, "peak_reserved_bytes": 2 * 1024**3}


@pytest.fixture
def population(tmp_path):
    campaign = tmp_path / "author_full_model_20261203_v1"
    scenes = ["ai", "literature", "music", "politics", "science"]
    cfg = {"experiment_id": campaign.name, "seeds": [13, 42, 123], "dtypes": ["bfloat16", "float32"],
        "scene_order": scenes, "new_training_steps": 0, "expected_groups": 30, "expected_units": 150,
        "expected_rows": 63630, "expected_overlays": 39, "upstream_commit": "a" * 40,
        "methods": [{"name": n, "kind": k, "p": p} for n, (k, p) in final.METHODS.items()],
        "allowed_gpus": [0, 1, 2, 3], "model_path": "/synthetic/model-name"}
    atomic_json(campaign / "protocol.json", cfg)
    source = {"commit": "a" * 40, "file_sha256": {p: "b" * 64 for p in export.source_view.__globals__["SOURCE_FILES"]}}
    atomic_json(campaign / "official_source.json", source)
    per_seed, history, audits = {}, {}, {}
    for seed in cfg["seeds"]:
        per_seed[str(seed)] = {}
        for dtype in cfg["dtypes"]:
            per_seed[str(seed)][dtype] = {}
            for name in final.METHODS:
                per_scene = {}
                for scene, n in zip(scenes, [350, 400, 450, 450, 471]):
                    unit = campaign / f"seed_{seed}" / dtype / name / scene / "val"
                    metrics = _metrics(n)
                    atomic_json(unit / "metrics.json", metrics)
                    path = unit / "predictions.jsonl"
                    path.write_text('{}\n' * n)
                    per_scene[scene] = {"samples": n, "metrics": metrics, "predictions_path": str(path),
                        "predictions_sha256": file_hash(path), "deployment_sha256": "c" * 64}
                per_seed[str(seed)][dtype][name] = aggregate_scenes(per_scene)
                receipt = {"status": "completed", "exit_code": 0, "gpu": 0,
                    "created_utc": "2026-12-03T00:00:00+00:00", "started_utc": "2026-12-03T00:00:01+00:00",
                    "finished_utc": "2026-12-03T00:00:03+00:00",
                    "argv": ["python", "-m", "scfc_lora.author_full_model.worker", "--campaign", str(campaign),
                        "--stage", "dev", "--seed", str(seed), "--dtype", dtype, "--method", name]}
                atomic_json(campaign / "jobs" / f"dev_{seed}_{dtype}_{name}_attempt1/receipt.json", receipt)
        history[str(seed)] = deepcopy(per_seed[str(seed)]["bfloat16"]["i8_full"])
        audits[str(seed)] = {f"synthetic_{i}": {"sha256": "d" * 64, "operation": "synthetic_only", "p": 0,
            "source_count": 1, "parameter_count": 4, "overlay_sha256": "e" * 64,
            "full_parameter_sha256": "f" * 64, "base_parameter_sha256": "0" * 64,
            "input_source_parameter_sha256": ["1" * 64]} for i in range(13)}
        atomic_json(campaign / f"build_jobs/seed_{seed}/attempt_1/receipt.json", {"seed": seed, "exit_code": 0})
    summary = {"status": "complete", "split": "val", "method_groups": 30, "evaluation_units": 150,
        "generated_rows": 63630, "overlay_count": 39, "seeds": [str(s) for s in cfg["seeds"]],
        "scenes": scenes, "dtypes": cfg["dtypes"], "protocol_sha256": file_hash(campaign / "protocol.json"),
        "official_source": source, "per_seed": per_seed, "author_call_audits": audits,
        **aggregate_results(per_seed, history, cfg)}
    atomic_json(campaign / "summary.json", summary)
    (campaign / "summary.md").write_text(markdown(summary))
    return campaign, cfg, summary


def test_cost_separates_formal_engineering_and_failed_rows(population):
    campaign, cfg, summary = population
    engineering = campaign / "preflight/bfloat16"
    atomic_json(engineering / "metrics.json", _metrics(2))
    (engineering / "predictions.jsonl").write_text('{}\n' * 2)
    failure = campaign / "failed_attempts/interrupted/ai/val"
    failure.mkdir(parents=True)
    (failure / "predictions.jsonl").write_text('{}\n' * 3)
    failed_receipt = final.read(next(campaign.glob("jobs/*/receipt.json")))
    failed_receipt.update(status="failed", exit_code=1)
    failed_receipt.pop("started_utc")
    atomic_json(campaign / "jobs/retry_before_start/receipt.json", failed_receipt)
    cost = final.cost_summary(campaign, summary, cfg)
    assert cost["formal_generated_rows"] == 63630
    assert cost["engineering"]["generated_rows"] == 2
    assert cost["archived_failures"]["generated_rows"] == 3
    assert cost["receipt_accounting"]["formal_success"]["worker_elapsed_seconds_sum"] == 60
    assert cost["receipt_accounting"]["formal_success"]["admission_wait_seconds_sum"] == 30
    assert cost["receipt_accounting"]["formal_failed"]["never_started_attempts"] == 1
    assert cost["receipt_accounting"]["formal_failed"]["worker_elapsed_seconds_sum"] == 0
    assert cost["training_steps"] == cost["svd_calls"] == 0
    assert cost["cpu_build"]["elapsed_seconds"] is None
    assert cost["cpu_build"]["worker_elapsed_seconds_sum"] is None
    assert cost["cpu_build"]["wall_clock_seconds"] is None
    assert cost["cpu_build"]["untimed_attempts"] == 3


def test_cpu_build_receipt_times_are_distinct_from_parallel_wall_time(population):
    campaign, cfg, summary = population
    for path, start, finish in zip(sorted(campaign.glob("build_jobs/*/*/receipt.json")), [0, 2, 5], [10, 12, 25]):
        value = final.read(path)
        value.update(started_utc=f"2026-12-03T00:00:{start:02d}+00:00",
                     finished_utc=f"2026-12-03T00:00:{finish:02d}+00:00")
        atomic_json(path, value)
    cost = final.cost_summary(campaign, summary, cfg)
    cpu = cost["cpu_build"]
    assert cpu["elapsed_seconds"] == cpu["worker_elapsed_seconds_sum"] == 40
    assert cpu["wall_clock_seconds"] == 25
    assert (cpu["timed_attempts"], cpu["untimed_attempts"]) == (3, 0)
    assert export.cost_view(cost, summary, cfg)["cpu_build"] == cpu
    rendered = final.render_report(summary, cost)
    assert "CPU 构建 worker 墙钟时长合计 0.7 分钟" in rendered
    assert "构建阶段墙钟 0.4 分钟" in rendered
    assert "CPU 建模阶段未记录" not in rendered


def test_cpu_partial_receipt_does_not_understate_full_cost():
    builds = [{"exit_code": 0, "started_utc": "2026-12-03T00:00:00+00:00",
               "finished_utc": "2026-12-03T00:00:10+00:00"},
              {"exit_code": 1, "started_utc": "2026-12-03T00:00:05+00:00"}]
    cpu = final.cpu_build_timing(builds)
    assert cpu["worker_elapsed_seconds_sum"] is cpu["wall_clock_seconds"] is cpu["elapsed_seconds"] is None
    assert cpu["recorded_worker_elapsed_seconds_sum"] == 10
    assert (cpu["timed_attempts"], cpu["untimed_attempts"]) == (1, 1)
    builds[1]["finished_utc"] = "2026-12-03T00:00:04+00:00"
    with pytest.raises(ValueError, match="CPU build receipt timing order"):
        final.cpu_build_timing(builds)


def test_duplicate_success_receipt_does_not_count_as_extra_valid_group(population):
    campaign, cfg, summary = population
    value = final.read(next(campaign.glob("jobs/*/receipt.json")))
    atomic_json(campaign / "jobs/duplicate_success/receipt.json", value)
    with pytest.raises(ValueError, match="uniquely cover"):
        final.cost_summary(campaign, summary, cfg)


def test_finalize_rejects_stale_stored_summary_before_writing(population, monkeypatch):
    campaign, _, summary = population
    monkeypatch.setattr(final, "summarize", lambda _: summary)
    stored = deepcopy(summary)
    stored["by_dtype"]["float32"]["i8_full"]["macro_entity_f1"]["mean"] = 0.9
    atomic_json(campaign / "summary.json", stored)
    with pytest.raises(ValueError, match="Raw metrics disagree"):
        final.finalize(campaign)
    assert not (campaign / "cost_summary.json").exists()
    assert not (campaign / "FINAL_REPORT.md").exists()


def test_allowlist_export_renders_reports_without_freeform_or_raw_paths(population):
    campaign, cfg, summary = population
    summary["free_note"] = "DO_NOT_EXPORT_SYNTHETIC_SAMPLE_SENTENCE"
    atomic_json(campaign / "summary.json", summary)
    cost = final.cost_summary(campaign, summary, cfg)
    atomic_json(campaign / "cost_summary.json", cost)
    (campaign / "FINAL_REPORT.md").write_text(final.render_report(summary, cost))
    (campaign / "summary.md").write_text(markdown(summary) + "DO_NOT_EXPORT_SYNTHETIC_SAMPLE_SENTENCE")
    blobs, entries, _ = export.prepare_exports(campaign, campaign.parent / "records")
    assert len(blobs) == len(entries) == 7
    assert all(name.endswith((".json", ".md")) for name in blobs)
    assert all(b"DO_NOT_EXPORT_SYNTHETIC_SAMPLE_SENTENCE" not in blob for blob in blobs.values())
    assert all(b"predictions_path" not in blob and b"input_sha256" not in blob for blob in blobs.values())
    public = json.loads(blobs["summary.json"])
    assert public["generated_rows"] == 63630 and public["historical_i8"]["representation"]
    assert "作者原始" in blobs["FINAL_REPORT.md"].decode()


def test_sample_bearing_json_refuses_export(population):
    _, cfg, summary = population
    summary["raw_generation"] = "synthetic example"
    with pytest.raises(ValueError, match="Dataset/sample field"):
        export.summary_view(summary, cfg)


def test_export_cost_must_be_bound_to_current_summary(population):
    campaign, cfg, summary = population
    cost = final.cost_summary(campaign, summary, cfg)
    atomic_json(campaign / "cost_summary.json", cost)
    summary["extra_aggregate"] = 1
    atomic_json(campaign / "summary.json", summary)
    with pytest.raises(ValueError, match="stale summary"):
        export.prepare_exports(campaign, campaign.parent / "records")


def test_export_preserves_history_and_updates_verified_bundle(population):
    campaign, cfg, summary = population
    cost = final.cost_summary(campaign, summary, cfg)
    atomic_json(campaign / "cost_summary.json", cost)
    (campaign / "FINAL_REPORT.md").write_text(final.render_report(summary, cost))
    output = campaign.parent / "synthetic_review_bundle"
    output.mkdir()
    original = b"# Synthetic older review record\n"
    (output / "history.md").write_bytes(original)
    (output / "README.md").write_text("# Synthetic review bundle\n")
    atomic_json(output / "PROVENANCE.json", {"files": [{"export": "history.md", "export_sha256": export.sha(original)}],
        "generated_files_sha256": {"README.md": file_hash(output / "README.md")}})
    result = export.build(campaign, output)
    assert result["status"] == "verified" and result["appended_files"] == 7
    assert (output / "history.md").read_bytes() == original
    before = (output / "README.md").read_bytes()
    export.build(campaign, output)
    assert (output / "README.md").read_bytes() == before
    assert export.verify(output)["dataset_examples_or_weights_included"] is False


def test_jsonl_accounting_counts_only_valid_object_lines(tmp_path):
    path = tmp_path / "failed_predictions.jsonl"
    path.write_bytes(b'{}\n[]\nnot json\n\n{"x": NaN}\n{"partial":')
    assert final._row_count(path) == {"valid_object_rows": 1, "invalid_lines": 3,
                                    "partial_lines": 1, "blank_lines": 1}
    path.write_bytes(b'{"complete": true}')
    assert final._row_count(path)["valid_object_rows"] == 1
    assert final._row_count(path)["partial_lines"] == 0
    path.write_bytes(b'{"partial_utf8": "\xe4')
    assert final._row_count(path)["partial_lines"] == 1


def test_failed_and_engineering_partial_rows_are_not_generated_samples(population):
    campaign, cfg, summary = population
    failure = campaign / "failed_attempts/interrupted/ai/val"
    failure.mkdir(parents=True)
    (failure / "predictions.jsonl").write_bytes(b'{}\n{"cut":')
    engineering = campaign / "preflight_attempts/attempt1/float32"
    engineering.mkdir(parents=True)
    (engineering / "predictions.jsonl").write_bytes(b'{}\ninvalid\n')
    cost = final.cost_summary(campaign, summary, cfg)
    assert cost["formal_generated_rows"] == 63630
    assert cost["archived_failures"]["generated_rows"] == 1
    assert cost["archived_failures"]["partial_lines"] == 1
    assert cost["engineering"]["generated_rows"] == 1
    assert cost["engineering"]["invalid_lines"] == 1
    public = export.cost_view(cost, summary, cfg)
    assert public["prediction_line_accounting"] == cost["prediction_line_accounting"]
    assert public["archived_failures"]["partial_lines"] == 1


def test_formal_invalid_tail_refuses_cost_finalization(population):
    campaign, cfg, summary = population
    path = next(campaign.glob("seed_*/*/*/*/val/predictions.jsonl"))
    with path.open("ab") as stream:
        stream.write(b'{"cut":')
    with pytest.raises(ValueError, match="invalid, partial or blank"):
        final.cost_summary(campaign, summary, cfg)


def test_export_refuses_raw_evidence_changed_after_finalization(population):
    campaign, cfg, summary = population
    cost = final.cost_summary(campaign, summary, cfg)
    atomic_json(campaign / "cost_summary.json", cost)
    path = next(campaign.glob("seed_*/*/*/*/val/predictions.jsonl"))
    raw = path.read_text()
    path.write_text(raw.replace('{}', '{"changed": 1}', 1))
    with pytest.raises(ValueError, match="Cost-bound source changed after finalization"):
        export.prepare_exports(campaign, campaign.parent / "records")


def test_protocol_nested_extensions_do_not_leak_into_export(population):
    _, cfg, _ = population
    cfg["methods"][0]["free_note"] = {"sample_sentence": "DO_NOT_EXPORT_NESTED_EXAMPLE"}
    cfg["peak_mib"] = {"bfloat16": 1000, "float32": 2000,
                       "free_note": {"sample_sentence": "DO_NOT_EXPORT_NESTED_EXAMPLE"}}
    public = export.protocol_view(cfg)
    assert "DO_NOT_EXPORT_NESTED_EXAMPLE" not in json.dumps(public)
    assert all(set(row) == {"name", "kind", "p"} for row in public["methods"])
    cfg["peak_mib"]["float32"] = {"free_note": "DO_NOT_EXPORT_NESTED_EXAMPLE"}
    with pytest.raises(ValueError, match="finite numerical scalar"):
        export.protocol_view(cfg)


def test_cost_hash_inventory_cannot_omit_or_escape_raw_evidence(population):
    campaign, cfg, summary = population
    cost = final.cost_summary(campaign, summary, cfg)
    missing = next(k for k in cost["input_sha256"] if k.endswith("predictions.jsonl"))
    digest = cost["input_sha256"].pop(missing)
    with pytest.raises(ValueError, match="omit formal prediction"):
        export.verify_cost_inputs(campaign, cost, summary)
    cost["input_sha256"][missing] = digest
    cost["input_sha256"]["../outside.json"] = "a" * 64
    with pytest.raises(ValueError, match="escaped campaign"):
        export.verify_cost_inputs(campaign, cost, summary)


def test_drop_effects_use_same_seed_differences_and_export_identically(population):
    campaign, cfg, summary = population
    entity = {"i8_full": [0.2, 0.5, 0.8], "single_dare_p0p9": [0.3, 0.4, 0.8],
              "merge_p0": [0.1, 0.2, 0.3], "merge_p0p1": [0.2, 0.4, 0.6], "merge_p0p2": [0.2, 0.1, 0.6]}
    span = {"i8_full": [0.05, 0.1, 0.15], "single_dare_p0p9": [0.01, 0.08, 0.15],
            "merge_p0": [0.02, 0.04, 0.06], "merge_p0p1": [0.01, 0.03, 0.05], "merge_p0p2": [0.03, 0.05, 0.07]}
    for dtype, scale in (("bfloat16", 1.0), ("float32", 0.5)):
        for index, seed in enumerate(["13", "42", "123"]):
            for name in final.METHODS:
                row = summary["per_seed"][seed][dtype][name]
                row["macro_entity_f1"] = entity[name][index] * scale
                row["macro_span_f1"] = span[name][index] * scale
    effects = final.paired_drop_effects(summary)
    single = effects["bfloat16"]["single_dare_p0p9 − i8_full"]
    assert single["macro_entity_f1"]["by_seed"] == pytest.approx({"13": 0.1, "42": -0.1, "123": 0.0})
    assert single["macro_entity_f1"]["mean"] == pytest.approx(0.0)
    assert single["macro_entity_f1"]["sample_std"] == pytest.approx(0.1)
    assert single["macro_span_f1"]["mean"] == pytest.approx(-0.02)
    assert single["macro_span_f1"]["sample_std"] == pytest.approx(0.02)
    assert single["macro_entity_f1"]["n"] == 3
    merge = effects["bfloat16"]["merge_p0p1 − merge_p0"]["macro_entity_f1"]
    assert merge["mean"] == pytest.approx(0.2) and merge["sample_std"] == pytest.approx(0.1)
    assert effects["bfloat16"]["merge_p0p2 − merge_p0"]["macro_entity_f1"]["sample_std"] == pytest.approx(0.2)
    assert effects["float32"]["merge_p0p1 − merge_p0"]["macro_entity_f1"]["mean"] == pytest.approx(0.1)
    public = export.summary_view(summary, cfg)
    assert final.paired_drop_effects(public) == effects
    cost = final.cost_summary(campaign, summary, cfg)
    internal_report = final.render_report(summary, cost)
    public_report = final.render_report(public, export.cost_view(cost, summary, cfg))
    assert internal_report == public_report
    assert "| bfloat16 | merge_p0p1 − merge_p0 | 3 | +0.200000 ± 0.100000 | -0.010000 ± 0.000000 |" in internal_report
