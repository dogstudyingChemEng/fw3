"""Cost accounting over persisted CPU fixtures, including failures and resume gaps."""

import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/summarize_supplement_costs.py"
spec = importlib.util.spec_from_file_location("supplement_costs", SCRIPT)
costs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(costs)
START = datetime(2026, 12, 1, tzinfo=timezone.utc)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def lines(path, rows, suffix=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + suffix)


def receipt(root, name, start, finish, *, status="completed", gpu=0, worker_start=None):
    value = {"status": status, "gpu": gpu, "created_utc": (START + timedelta(seconds=start)).isoformat(),
             "started_utc": (START + timedelta(seconds=start if worker_start is None else worker_start)).isoformat(),
             "argv": [sys.executable, "-m", "scfc_lora.supplement.run", "--stage", "i3-dev",
                      "--dataset", "crossner", "--seed", "13"], "cwd": str(root)}
    if finish is not None:
        value.update(finished_utc=(START + timedelta(seconds=finish)).isoformat(),
                     exit_code=0 if status == "completed" else 1)
    path = root / "jobs" / name / "receipt.json"
    write(path, value)
    return path.parent


def evaluation(root, candidate="i8", *, count=4, segment_count=4, seconds=8, partial=False):
    directory = root / "crossner/seed_13/ai" / candidate / "val"
    write(directory / "eval_config.json", {"example_ids": [f"id-{i}" for i in range(4)]})
    rows = [{"example_id": f"id-{i}", "generated_tokens": 10,
             "gold_entities": [{"unread_quality_field": "ignored"}], "raw_generation": "not analyzed"}
            for i in range(count)]
    lines(directory / "predictions.jsonl", rows, '{"example_id":' if partial else "")
    if seconds is not None:
        write(directory / "metrics.json", {"samples": count, "last_segment_samples": segment_count,
              "last_segment_seconds": seconds, "last_segment_generated_tokens": segment_count * 10,
              "entity_set": {"f1": 0.123456789}})
    return directory


def test_shared_predictions_count_once_and_resumed_time_is_lower_bound(tmp_path):
    directory = evaluation(tmp_path, segment_count=2, seconds=4)
    # Several policies and a path alias all reuse one generation artifact.
    write(tmp_path / "summary.json", {"policies": {name: str(directory) for name in ("P", "I8", "fallback")}})
    alias = tmp_path / "crossner/seed_13/music/i8/val"
    alias.parent.mkdir(parents=True)
    alias.symlink_to(directory, target_is_directory=True)
    ledger = costs.summarize(tmp_path, START + timedelta(seconds=60))
    rows = ledger["generation"]["records"]
    assert len(rows) == 1
    row = rows[0]
    assert row["evaluation_complete"] is True
    assert row["complete_prediction_rows"] == 4
    assert row["generated_tokens_observed"] == 40
    assert row["timing_coverage"] == "lower_bound"
    assert row["elapsed_seconds_observed"] == 4
    assert row["timed_segment_samples_per_second"] == 0.5
    assert row["timed_segment_tokens_per_second"] == 5
    assert ledger["generation"]["groups"][0]["timed_segment_samples_per_second"] == 0.5
    assert "0.123456789" not in json.dumps(ledger)


def test_partial_prediction_lines_do_not_become_completed_samples_or_known_time(tmp_path):
    evaluation(tmp_path, count=3, seconds=None, partial=True)
    ledger = costs.summarize(tmp_path, START)
    row, = ledger["generation"]["records"]
    assert row["complete_prediction_rows"] == 3
    assert row["malformed_or_partial_rows"] == 1
    assert row["evaluation_complete"] is False
    assert row["timing_coverage"] == "missing"
    assert row["elapsed_seconds_observed"] is None
    assert row["timed_segment_samples_per_second"] is None
    assert ledger["generation"]["groups"][0]["missing"]["elapsed_seconds_observed"] == 1


def test_whole_evaluation_timing_uses_complete_sample_and_token_counts(tmp_path):
    evaluation(tmp_path)
    row, = costs.summarize(tmp_path, START)["generation"]["records"]
    assert row["timing_coverage"] == "complete"
    assert row["timed_segment_samples_per_second"] == 0.5
    assert row["timed_segment_tokens_per_second"] == 5


def test_zero_step_failure_is_charged_and_log_memory_copies_are_not_double_counted(tmp_path):
    directory = tmp_path / "crossner/seed_13/ai/i3"
    memory = {"status": "failed", "completed_steps": 0, "error_type": "TimeoutError",
              "error": "memory admission timed out", "peak_reserved_bytes": 2048}
    write(directory / "train_memory.json", memory)
    job = receipt(tmp_path, "i3_attempt1", 0, 310, status="failed")
    write(job / "train_memory.json", memory)
    lines(job / "worker.log", [
        {"event": "cuda_memory_wait", "output": str(directory), "step": 0, "remaining_seconds": 300},
        {"event": "cuda_memory_timeout", "output": str(directory), "step": 0, "remaining_seconds": 0},
        {"event": "train_failed_no_retry", "output": str(directory), **memory},
    ])
    ledger = costs.summarize(tmp_path, START + timedelta(seconds=400))
    row, = ledger["training"]["records"]
    assert row["status"] == "failed" and row["steps"] == 0
    assert row["elapsed_seconds"] is None
    assert row["zero_step_failure"] == 1
    assert ledger["jobs"]["terminal_gpu_bound_job_wall_seconds_sum"] == 310
    assert ledger["jobs"]["records"][0]["logged_admission_wait_seconds_lower_bound"] == 300
    assert ledger["training"]["groups"][0]["zero_step_failure"] == 1


def test_completed_training_and_archived_partial_attempt_have_separate_cost_rows(tmp_path):
    directory = tmp_path / "crossner/seed_13/ai/i8"
    write(directory / "train_metrics.json", {"steps": 200, "elapsed_seconds": 10})
    write(directory / "train_memory.json", {"status": "completed", "completed_steps": 200})
    write(directory / "train_config.json", {"steps": 200})
    archive = directory / "incomplete_attempt_123"
    write(archive / "train_config.json", {"steps": 200})
    lines(archive / "train.jsonl", [{"step": 1}, {"step": 2}, {"step": 3}])
    records = costs.summarize(tmp_path, START)["training"]["records"]
    assert len(records) == 2
    completed = next(row for row in records if row["status"] == "completed")
    partial = next(row for row in records if row["status"] == "archived_incomplete")
    assert completed["steps"] == 200 and completed["elapsed_seconds"] == 10
    assert partial["steps"] == 3 and partial["elapsed_seconds"] is None
    assert partial["family"] == completed["family"] == "I8"


def test_failed_concurrent_job_wall_sum_is_distinct_from_union_and_active_receipts(tmp_path):
    receipt(tmp_path, "first", 0, 10, worker_start=2, gpu=0)
    receipt(tmp_path, "failed", 5, 15, status="failed", gpu=1)
    receipt(tmp_path, "unverified", 20, None, status="running", gpu=3)
    sampled = START + timedelta(seconds=40)
    ledger = costs.summarize(tmp_path, sampled)
    jobs = ledger["jobs"]
    assert jobs["terminal_gpu_bound_job_wall_seconds_sum"] == 20
    assert jobs["terminal_gpu_bound_worker_wall_seconds_sum"] == 18
    assert jobs["terminal_gpu_bound_interval_union_seconds"] == 15
    assert jobs["terminal_gpu_bound_span_seconds"] == 15
    active = next(row for row in jobs["records"] if row["status"] == "running")
    assert active["liveness"] == "unverified_no_proc_check"
    assert active["unverified_seconds_since_recorded_start"] == 20
    assert "wrapper_wall_seconds" not in active
    assert jobs["unverified_active_receipts"] == 1
    assert ledger["sampled_at_utc"] == sampled.isoformat()
    assert ledger["extrapolated_total_runtime_seconds"] is None


def test_merge_segments_preserve_repeated_actual_work_without_multiplying_candidates(tmp_path):
    path = tmp_path / "crossner/seed_13/merges/merge_manifest.json"
    write(path, {"build_complete": True, "candidates": {f"ta_{i}": {} for i in range(20)},
                 "build_segments": [{"method": "TA", "elapsed_seconds": 2},
                                    {"method": "TA", "elapsed_seconds": 3},
                                    {"method": "TIES", "elapsed_seconds": 7},
                                    {"method": "base_calibration", "elapsed_seconds": 11},
                                    {"method": "SSR_source_factorization", "elapsed_seconds": 13},
                                    {"method": "SSR_n8", "elapsed_seconds": 17}]})
    ledger = costs.summarize(tmp_path, START)
    groups = {row["method"]: row for row in ledger["merge_builds"]["groups"]}
    assert groups["TA"]["records"] == 2 and groups["TA"]["elapsed_seconds"] == 5
    assert len(ledger["merge_builds"]["records"]) == 6
    assert sum(row["elapsed_seconds"] for row in groups.values()) == 53


def test_m0_costs_are_separate_and_untimed_witness_is_not_given_invented_cost(tmp_path):
    write(tmp_path / "capacity_probe/train_metrics.json", {"steps": 3, "elapsed_seconds": 2})
    write(tmp_path / "merge_memory_probe.json", {"elapsed_seconds": 1.5, "scope": "capacity only"})
    write(tmp_path / "environment_witness.json", {"finite": True})
    lines(tmp_path / "sanity_worker.log", [{"event": "stage_complete", "elapsed_seconds": 9}])
    ledger = costs.summarize(tmp_path, START)
    assert ledger["training"]["records"][0]["scope"] == "engineering_preflight_or_probe"
    probes = {row["source"]: row for row in ledger["standalone_probes"]}
    assert probes["merge_memory_probe.json"]["elapsed_seconds"] == 1.5
    assert probes["environment_witness.json"]["elapsed_seconds"] is None
    assert probes["sanity_worker.log"]["elapsed_seconds"] == 9
    assert "merge_memory_probe.json" in ledger["source_files"]


def test_cli_writes_json_and_markdown_without_loading_cuda(tmp_path):
    root, output = tmp_path / "campaign", tmp_path / "out/costs.json"
    write(root / "protocol.json", {"crossner_seeds": [13, 42, 123]})
    result = subprocess.run([sys.executable, str(SCRIPT), "--campaign", str(root), "--out", str(output)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    ledger = json.loads(output.read_text())
    assert ledger["status"] == "observed_partial_cost_ledger"
    assert output.with_suffix(".md").exists()
    assert "not kernel time" in output.with_suffix(".md").read_text()


def test_failed_steps_and_corresponding_archive_are_not_both_added_after_success(tmp_path):
    directory = tmp_path / "crossner/seed_13/ai/i3"
    archive = directory / "incomplete_attempt_123"
    write(directory / "train_metrics.json", {"steps": 200, "elapsed_seconds": 10})
    write(directory / "train_config.json", {"steps": 200})
    write(archive / "train_config.json", {"steps": 200})
    lines(archive / "train.jsonl", [{"step": 1}, {"step": 2}, {"step": 3}])
    job = receipt(tmp_path, "failed_i3", 0, 10, status="failed")
    lines(job / "worker.log", [{"event": "train_failed_no_retry", "output": str(directory),
                                "completed_steps": 3, "status": "failed", "error": "OOM"}])
    ledger = costs.summarize(tmp_path, START + timedelta(seconds=30))
    rows = ledger["training"]["records"]
    assert len(rows) == 2
    assert sum(row["steps"] for row in rows) == 203
    failed = next(row for row in rows if row["status"] == "failed")
    assert failed["archive_evidence"].endswith("incomplete_attempt_123")
    assert "potential_duplicate" in failed["archive_linkage"]
    assert any("Archived logs lack immutable attempt IDs" in text for text in ledger["limitations"])


def test_diagnostics_count_observed_flags_and_keep_missing_fields_unknown(tmp_path):
    directory = evaluation(tmp_path, count=3, seconds=None)
    lines(directory / "predictions.jsonl", [
        {"example_id": "a", "generated_tokens": 10, "prompt_truncated": True,
         "hit_max_new_tokens": True, "json_syntax_valid": False, "json_structure_valid": False},
        {"example_id": "b", "generated_tokens": 5, "prompt_truncated": False,
         "hit_max_new_tokens": False, "json_syntax_valid": True, "json_structure_valid": False},
        {"example_id": "c", "generated_tokens": 3},
    ])
    write(directory / "metrics.json", {"samples": 3, "peak_allocated_bytes": 8 * 2**30,
          "peak_reserved_bytes": 16 * 2**30, "json_syntax_valid_rate": 1 / 3})
    ledger = costs.summarize(tmp_path, START)
    group, = ledger["diagnostics"]["groups"]
    assert group["prompt_truncation_count"] == 1
    assert group["generation_limit_hit_count"] == 1
    assert group["json_syntax_failure_count"] == 1
    assert group["json_structure_failure_count"] == 2
    assert group["json_syntax_failure_observed_rows"] == 2
    assert group["json_syntax_failure_missing_rows"] == 1
    assert group["excluded_long_samples"] is None
    assert group["peak_reserved_bytes_max"] == 16 * 2**30
    assert "prior training allocations" in group["memory_scope"]
    assert ledger["generation"]["records"][0]["reported_diagnostics"]["json_syntax_valid_rate"] == 1 / 3


def test_training_exclusion_counts_and_memory_maxima_do_not_sum_peaks(tmp_path):
    for scene, peak in (("ai", 12), ("music", 16)):
        directory = tmp_path / "crossner/seed_13" / scene / "i8"
        write(directory / "train_config.json", {"input_samples": 10, "usable_samples": 8,
                                                "dropped_ids": ["long-1", "long-2"]})
        write(directory / "train_metrics.json", {"steps": 200, "elapsed_seconds": 10,
                                                 "peak_reserved_bytes": peak * 2**30})
    ledger = costs.summarize(tmp_path, START)
    group, = ledger["diagnostics"]["groups"]
    assert group["input_samples"] == 20
    assert group["usable_samples"] == 16
    assert group["excluded_long_samples"] == 4
    assert group["peak_reserved_bytes_max"] == 16 * 2**30
    assert group["peak_allocated_bytes_max"] is None
    assert group["peak_allocated_bytes_missing_records"] == 2
    assert group["json_syntax_failure_count"] is None
    assert "Source common-prefix" in " ".join(ledger["limitations"])
    assert "pure-inference" in costs.markdown(ledger)


def test_failed_test_archive_adds_saved_work_without_duplicate_receipt_or_inode(tmp_path):
    archive_root = tmp_path / "dispatch/recovery_few_test13_20261202T010203Z"
    archive = archive_root / "failed_test_cache/fewnerd/seed_13/H1/i3/test"
    current = tmp_path / "fewnerd/seed_13/H1/i3/test"
    for directory, count in ((archive, 256), (current, 500)):
        write(directory / "eval_config.json", {"example_ids": [f"id-{i}" for i in range(500)]})
        lines(directory / "predictions.jsonl", [{"example_id": f"id-{i}", "generated_tokens": 10}
                                                for i in range(count)])
    write(current / "metrics.json", {"samples": 500, "last_segment_samples": 500,
                                      "last_segment_seconds": 50, "last_segment_generated_tokens": 5000})
    # An additional archive name for the same physical predictions must not
    # charge a second 256-row attempt. The real recovery moves, not copies.
    alias = tmp_path / "dispatch/recovery_few_test13_20261202T010204Z/failed_test_cache/fewnerd/seed_13/H1/i3/test"
    alias.mkdir(parents=True)
    (alias / "predictions.jsonl").hardlink_to(archive / "predictions.jsonl")
    job = receipt(tmp_path, "fewnerd_test_seed13_attempt1", 0, 100, status="failed")
    events = [{"event": "cuda_oom_retry", "attempt": index} for index in (1, 2, 3)]
    lines(job / "worker.log", events)
    # Historical receipt/log snapshots under dispatch are not a second job.
    write(archive_root / "old_job/receipt.json", json.loads((job / "receipt.json").read_text()))
    lines(archive_root / "old_job/worker.log", events)
    ledger = costs.summarize(tmp_path, START + timedelta(seconds=200))
    rows = ledger["generation"]["records"]
    assert len(rows) == 2
    assert sum(row["complete_prediction_rows"] for row in rows) == 756
    failed = next(row for row in rows if row["scope"] == "formal_failed_evaluation")
    assert {key: failed[key] for key in ("dataset", "seed", "scene", "candidate", "family")} == {
        "dataset": "fewnerd", "seed": "13", "scene": "H1", "candidate": "i3", "family": "I3"}
    assert failed["original_evaluation_path"] == "fewnerd/seed_13/H1/i3/test"
    assert failed["scientific_summary_inclusion"] is False
    assert failed["complete_prediction_rows"] == 256 and failed["evaluation_complete"] is False
    assert failed["elapsed_seconds_observed"] is None and failed["timing_coverage"] == "missing"
    assert next(row for row in rows if row["scope"] == "formal")["complete_prediction_rows"] == 500
    assert ledger["jobs"]["terminal_gpu_bound_job_wall_seconds_sum"] == 100
    assert ledger["jobs"]["oom_retries_observed"] == 3
    assert ledger["jobs"]["failed_terminal_attempts"] == 1
    assert "not extra independent samples" in costs.markdown(ledger)


@pytest.mark.parametrize("path", [
    "benchmark/recovery_few_test13_20261202T010203Z/failed_test_cache/fewnerd/seed_13/H1/i3/test",
    "dispatch/ordinary_backup/failed_test_cache/fewnerd/seed_13/H1/i3/test",
    "dispatch/recovery_few_test13_20261202T010203Z/probe_cache/fewnerd/seed_13/H1/i3/test",
    "dispatch/recovery_few_test13_20261202T010203Z/failed_test_cache/crossner/seed_13/ai/i3/test",
    "dispatch/recovery_few_test13_20261202T010203Z/failed_test_cache/fewnerd/seed_42/H1/i3/test",
    "dispatch/recovery_few_test13_20261202T010203Z/failed_test_cache/fewnerd/seed_13/H1/i3/val",
])
def test_only_explicit_failed_formal_test_archive_layout_is_reclassified(tmp_path, path):
    assert costs.location(tmp_path, tmp_path / path)["scope"] == "engineering_preflight_or_probe"
    assert costs.location(tmp_path, tmp_path / "fewnerd/seed_13/H1/i3/test")["scope"] == "formal"
