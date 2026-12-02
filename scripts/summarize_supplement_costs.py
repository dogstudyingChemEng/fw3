"""Read-only, CPU-only cost ledger for observed supplemental experiment artifacts.

Durations are host wall-clock observations, never GPU kernel time. Component
timings overlap wrapper timings and must not be added to them. Only cost fields
are extracted from evaluation artifacts; scores, predictions, and gold labels
are not used to choose or compare scientific configurations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


DATASETS = {"crossner", "fewnerd"}


def family(candidate):
    for prefix, name in (("ta_", "TA"), ("ties_", "TIES"), ("ssr_", "SSR")):
        if candidate.startswith(prefix):
            return name
    return candidate.upper() if candidate else "unknown"


def number(value):
    return value if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None


def stamp(value):
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Receipt timestamps must include a timezone")
    return parsed.timestamp()


def interval_union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def argument(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default


class Sources:
    def __init__(self, campaign):
        self.root = campaign
        self.files = {}
        self.issues = []

    def relative(self, path):
        return str(path.relative_to(self.root))

    def text(self, path):
        raw = path.read_bytes()
        self.files[self.relative(path)] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        return raw.decode("utf-8")

    def read(self, path):
        if not path.exists():
            return {}
        try:
            return json.loads(self.text(path))
        except (ValueError, OSError) as error:
            self.issues.append({"path": self.relative(path), "error": str(error)})
            return {}

    def lines(self, path):
        if not path.exists():
            return
        for index, line in enumerate(self.text(path).splitlines()):
            try:
                yield index, json.loads(line)
            except ValueError:
                yield index, None


def location(root, directory):
    parts = directory.relative_to(root).parts
    recovery = re.fullmatch(r"recovery_few_test(\d+)_\d{8}T\d{6}Z", parts[1]) if len(parts) == 8 else None
    if (recovery and parts[0] == "dispatch" and parts[2:4] == ("failed_test_cache", "fewnerd")
            and parts[4] == f"seed_{recovery[1]}" and parts[7] == "test"
            and parts[6] in {"i8", "i3", "r0", "r1", "r2", "r4"}):
        return {"scope": "formal_failed_evaluation", "dataset": parts[3], "seed": recovery[1],
                "scene": parts[5], "candidate": parts[6], "family": family(parts[6]),
                "original_evaluation_path": "/".join(parts[3:]),
                "scientific_summary_inclusion": False,
                "interpretation": "Failed formal test-cache rows are extra observed generation work, "
                                  "not scientific summary results or additional independent samples."}
    formal = len(parts) >= 4 and parts[0] in DATASETS and parts[1].startswith("seed_")
    return {"scope": "formal" if formal else "engineering_preflight_or_probe",
            "dataset": parts[0] if formal else "preflight",
            "seed": parts[1][5:] if formal else None,
            "scene": parts[2] if formal else None,
            "candidate": parts[3] if formal else directory.name,
            "family": family(parts[3]) if formal else parts[0]}


def collect_jobs(src, cutoff):
    records, failures = [], []
    for path in sorted((src.root / "jobs").glob("*/receipt.json")):
        receipt = src.read(path)
        argv = receipt.get("argv", [])
        module, stage = argument(argv, "-m", ""), argument(argv, "--stage", "")
        formal = (module in {"scfc_lora.supplement.merge_worker", "scfc_lora.supplement.campaign"} or
                  module == "scfc_lora.supplement.run" and stage in {"seed-dev", "i3-dev", "i3-train", "seed-test"})
        record = {"source": src.relative(path), "name": path.parent.name,
                  "scope": "formal" if formal else "engineering_preflight_or_other",
                  "dataset": argument(argv, "--dataset", "crossner" if formal else "unknown"),
                  "stage": stage, "gpu": receipt.get("gpu"), "status": receipt.get("status"),
                  "exit_code": receipt.get("exit_code"), "argv": argv}
        terminal = receipt.get("status") in {"completed", "failed"} and receipt.get("exit_code") is not None
        record["liveness"] = "terminal_receipt" if terminal else "unverified_no_proc_check"
        created = started = finished = None
        try:
            created, started, finished = (stamp(receipt.get(key)) for key in ("created_utc", "started_utc", "finished_utc"))
            if terminal and created is not None and finished is not None and created <= finished <= cutoff:
                record.update(wrapper_wall_seconds=finished - created, interval=[created, finished])
                if started is not None and created <= started <= finished:
                    record.update(worker_wall_seconds=finished - started, prelaunch_wait_seconds=started - created)
                elif started is None:
                    record["prelaunch_wait_seconds"] = finished - created
            elif not terminal and created is not None and created <= cutoff:
                record["unverified_seconds_since_receipt_creation"] = cutoff - created
                if started is not None and started <= cutoff:
                    record["unverified_seconds_since_recorded_start"] = cutoff - started
            else:
                record["timing_missing_or_invalid"] = True
        except ValueError as error:
            src.issues.append({"path": src.relative(path), "error": str(error)})
        counts, wait_ranges, failure_events, stage_times = Counter(), {}, [], []
        for _, event in src.lines(path.parent / "worker.log"):
            if not isinstance(event, dict) or "event" not in event:
                continue
            counts[event["event"]] += 1
            if event["event"] == "stage_complete" and number(event.get("elapsed_seconds")) is not None:
                stage_times.append(event["elapsed_seconds"])
            if event["event"] in {"cuda_memory_wait", "cuda_memory_timeout"}:
                key = tuple(event.get(k) for k in ("stage", "output", "step", "offset", "attempt"))
                remaining = number(event.get("remaining_seconds"))
                if remaining is not None:
                    values = wait_ranges.setdefault(key, [])
                    if not values or remaining > values[-1][1]:
                        values.append([remaining, remaining])
                    else:
                        values[-1][1] = remaining
            if event["event"] == "train_failed_no_retry":
                failure_events.append(event)
        record["event_counts"] = dict(counts)
        record["logged_admission_wait_seconds_lower_bound"] = sum(a - b for groups in wait_ranges.values() for a, b in groups)
        record["stage_wall_seconds_logged"] = stage_times
        # A copied train_memory snapshot and its log event describe the same failed attempt.
        memory = src.read(path.parent / "train_memory.json")
        if memory.get("status") == "failed" and not failure_events:
            failure_events = [memory]
        for index, event in enumerate(failure_events):
            output = event.get("output")
            directory = Path(output) if output else None
            if directory is not None and not directory.is_absolute():
                directory = Path(receipt.get("cwd", str(src.root))) / directory
            try:
                info = location(src.root, directory.resolve()) if directory else {}
            except ValueError:
                info = {}
            failures.append({**info, "scope": record["scope"], "dataset": record["dataset"],
                             "family": info.get("family", "I3" if stage.startswith("i3") else "unknown"),
                             "status": "failed", "steps": number(event.get("completed_steps")),
                             "elapsed_seconds": number(event.get("elapsed_seconds")),
                             "source": record["source"], "job": record["name"], "failure_event": index,
                             "output": str(directory.resolve()) if directory else None,
                             "error_type": event.get("error_type"), "error": event.get("error"),
                             "peak_allocated_bytes": event.get("peak_allocated_bytes"),
                             "peak_reserved_bytes": event.get("peak_reserved_bytes")})
        records.append(record)
    return records, failures


def collect_training(src, failures):
    directories = {path.parent.resolve() for name in ("train_metrics.json", "train_memory.json", "train.jsonl", "train_config.json")
                   for path in src.root.rglob(name) if "jobs" not in path.relative_to(src.root).parts}
    records = []
    for directory in sorted(directories):
        info = location(src.root, directory)
        metrics, memory = src.read(directory / "train_metrics.json"), src.read(directory / "train_memory.json")
        config = src.read(directory / "train_config.json")
        logged_steps = [row.get("step", 0) for _, row in src.lines(directory / "train.jsonl") if isinstance(row, dict)]
        status = "completed" if metrics else "incomplete"
        if "incomplete_attempt_" in str(directory.relative_to(src.root)):
            status = "archived_incomplete"
        elif memory.get("status") == "failed":
            status = "failed"
        if status == "failed" and any(row.get("output") == str(directory) and row.get("error") == memory.get("error") for row in failures):
            continue
        steps = number(metrics.get("steps", memory.get("completed_steps", max(logged_steps, default=None))))
        if status == "archived_incomplete" and steps is not None:
            target = directory
            while target.name and not target.name.startswith("incomplete_attempt_"):
                target = target.parent
            matches = [row for row in failures if row.get("output") == str(target.parent)
                       and row.get("steps") == steps and not row.get("archive_evidence")]
            if matches:
                # There is no immutable attempt id in archived logs. Keep the
                # evidence, but do not add a possibly duplicated set of steps.
                matches[0]["archive_evidence"] = src.relative(directory)
                matches[0]["archive_linkage"] = "potential_duplicate_same_target_and_steps; excluded from additive totals"
                continue
        dropped = metrics.get("dropped_samples")
        if dropped is None and isinstance(config.get("dropped_ids"), list):
            dropped = len(config["dropped_ids"])
        records.append({**info, "source": src.relative(directory), "status": status,
                        "steps": steps, "requested_steps": config.get("steps"),
                        "input_samples": number(config.get("input_samples")),
                        "usable_samples": number(metrics.get("usable_samples", config.get("usable_samples"))),
                        "excluded_long_samples": number(dropped),
                        "elapsed_seconds": number(metrics.get("elapsed_seconds")),
                        "timing_coverage": "recorded_training_call" if metrics.get("elapsed_seconds") is not None else "missing",
                        "peak_allocated_bytes": metrics.get("peak_allocated_bytes", memory.get("peak_allocated_bytes")),
                        "peak_reserved_bytes": metrics.get("peak_reserved_bytes", memory.get("peak_reserved_bytes"))})
    return records + failures


def collect_generation(src):
    directories = {path.parent.resolve() for name in ("eval_config.json", "predictions.jsonl") for path in src.root.rglob(name)}
    records, seen_predictions = [], set()
    for directory in sorted(directories):
        predictions = directory / "predictions.jsonl"
        if predictions.exists():
            stat = predictions.stat()
            inode = (stat.st_dev, stat.st_ino)
            if inode in seen_predictions:
                continue
            seen_predictions.add(inode)
        info = location(src.root, directory)
        config, metrics = src.read(directory / "eval_config.json"), src.read(directory / "metrics.json")
        count = tokens = malformed = duplicates = missing_tokens = 0
        ids = set()
        flags = {name: {"observed": 0, "positive": 0} for name in
                 ("prompt_truncated", "hit_max_new_tokens", "json_syntax_valid", "json_structure_valid")}
        for _, row in src.lines(predictions):
            if not isinstance(row, dict) or "example_id" not in row:
                malformed += 1
                continue
            count += 1
            duplicates += row["example_id"] in ids
            ids.add(row["example_id"])
            for name, counts in flags.items():
                if type(row.get(name)) is bool:
                    counts["observed"] += 1
                    counts["positive"] += row[name]
            token_count = number(row.get("generated_tokens"))
            if token_count is None:
                missing_tokens += 1
            else:
                tokens += token_count
        segment_samples = number(metrics.get("last_segment_samples"))
        seconds = number(metrics.get("last_segment_seconds"))
        segment_tokens = number(metrics.get("last_segment_generated_tokens"))
        full_timing = (predictions.exists() and seconds is not None and segment_samples == count
                       and metrics.get("samples") == count and not malformed and not duplicates)
        diagnostic_counts = {}
        for flag, label in (("prompt_truncated", "prompt_truncation"), ("hit_max_new_tokens", "generation_limit_hit"),
                            ("json_syntax_valid", "json_syntax_failure"), ("json_structure_valid", "json_structure_failure")):
            observed, positive = flags[flag]["observed"], flags[flag]["positive"]
            diagnostic_counts[label + "_count"] = (observed - positive if flag.startswith("json_") else positive) if observed else None
            diagnostic_counts[label + "_observed_rows"] = observed
            diagnostic_counts[label + "_missing_rows"] = count - observed
        records.append({**info, "source": src.relative(directory), "split": directory.name,
                        "complete_prediction_rows": count, "unique_sample_ids": len(ids),
                        "generated_tokens_observed": tokens, "rows_missing_token_count": missing_tokens,
                        "malformed_or_partial_rows": malformed, "duplicate_sample_rows": duplicates,
                        "expected_samples": len(config["example_ids"]) if "example_ids" in config else None,
                        "evaluation_complete": bool(metrics) and metrics.get("samples") == count
                        and ("example_ids" not in config or len(config["example_ids"]) == count)
                        and not malformed and not duplicates,
                        "elapsed_seconds_observed": seconds, "timing_coverage": "complete" if full_timing else "lower_bound" if seconds is not None else "missing",
                        "timed_segment_samples": segment_samples, "timed_segment_tokens": segment_tokens,
                        **diagnostic_counts,
                        "peak_allocated_bytes": number(metrics.get("peak_allocated_bytes")),
                        "peak_reserved_bytes": number(metrics.get("peak_reserved_bytes")),
                        "reported_diagnostics": {key: metrics[key] for key in
                            ("prompt_truncated_count", "json_syntax_valid_rate", "json_structure_valid_rate", "max_length_hit_rate") if key in metrics},
                        "timed_segment_samples_per_second": segment_samples / seconds if seconds and segment_samples is not None else None,
                        "timed_segment_tokens_per_second": segment_tokens / seconds if seconds and segment_tokens is not None else None})
    return records


def collect_merges(src):
    records = []
    for path in sorted(src.root.glob("*/seed_*/merges/merge_manifest.json")):
        manifest = src.read(path)
        for index, segment in enumerate(manifest.get("build_segments", [])):
            records.append({"source": src.relative(path), "segment_index": index,
                            "dataset": path.relative_to(src.root).parts[0], "method": segment.get("method", "unknown"),
                            "elapsed_seconds": number(segment.get("elapsed_seconds")),
                            "gpu": segment.get("precision", {}).get("cuda_visible_devices"),
                            "build_complete": manifest.get("build_complete") is True})
    return records


def group_costs(rows, keys, numeric):
    groups = {}
    for row in rows:
        key = tuple(row.get(name) for name in keys)
        group = groups.setdefault(key, {**dict(zip(keys, key)), "records": 0,
                                       **{field: 0 for field in numeric}, "missing": {field: 0 for field in numeric}})
        group["records"] += 1
        for field in numeric:
            value = number(row.get(field))
            if value is None:
                group["missing"][field] += 1
            else:
                group[field] += value
    return list(groups.values())


def diagnostic_groups(training, generation):
    labels = ("prompt_truncation", "generation_limit_hit", "json_syntax_failure", "json_structure_failure")
    numeric = ["input_samples", "usable_samples", "excluded_long_samples", "complete_prediction_rows"]
    numeric += [label + suffix for label in labels for suffix in ("_count", "_observed_rows", "_missing_rows")]
    rows = [dict(row, phase="training", split=None) for row in training]
    rows += [dict(row, phase="generation") for row in generation]
    keys = ["scope", "dataset", "family", "phase", "split"]
    groups = group_costs(rows, keys, numeric)
    for group in groups:
        for field in numeric:
            if group["missing"][field] == group["records"]:
                group[field] = None
        members = [row for row in rows if all(row.get(key) == group[key] for key in keys)]
        for field in ("peak_allocated_bytes", "peak_reserved_bytes"):
            known = [number(row.get(field)) for row in members if number(row.get(field)) is not None]
            group[field + "_max"] = max(known) if known else None
            group[field + "_missing_records"] = len(members) - len(known)
        group["memory_scope"] = ("training_call_process_allocator_peak" if group["phase"] == "training" else
                                 "evaluation_segment_process_allocator_peak; reserved may retain prior training allocations")
    return groups


def summarize(campaign, now=None):
    root = Path(campaign).resolve()
    sampled = now or datetime.now(timezone.utc)  # One clock sample for every open interval.
    if sampled.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    src = Sources(root)
    protocol = src.read(root / "protocol.json")
    src.read(root / "m0_frozen.json")
    jobs, failures = collect_jobs(src, sampled.timestamp())
    training, generation, merges = collect_training(src, failures), collect_generation(src), collect_merges(src)
    probes = []
    paths = set(root.glob("*probe*.json")) | {root / "environment_doc_validation.json", root / "environment_witness.json"}
    for path in sorted(paths):
        if path.exists():
            data = src.read(path)
            seconds = data.get("elapsed_seconds", data.get("witness", {}).get("elapsed_wall_time_seconds"))
            probes.append({"source": src.relative(path), "elapsed_seconds": number(seconds),
                           "timing_coverage": "recorded_probe_only" if number(seconds) is not None else "missing",
                           "scope": data.get("scope", "environment/capacity probe; not a scientific result")})
    for path in sorted(root.glob("*.log")):
        for index, event in src.lines(path):
            if isinstance(event, dict) and event.get("event") == "stage_complete":
                probes.append({"source": src.relative(path), "line": index + 1,
                               "elapsed_seconds": number(event.get("elapsed_seconds")),
                               "timing_coverage": "recorded_stage_wall_overlaps_components",
                               "scope": "engineering/preflight stage; not additive with its training/generation components"})
    for row in training:
        row["zero_step_failure"] = int(row["status"] == "failed" and row.get("steps") == 0)
    terminal_gpu = [row for row in jobs if row["gpu"] is not None and "interval" in row]
    intervals = [row["interval"] for row in terminal_gpu]
    ledger = {"schema_version": 1, "campaign": str(root), "sampled_at_utc": sampled.isoformat(),
              "status": "observed_partial_cost_ledger", "extrapolated_total_runtime_seconds": None,
              "registered_seeds": {name: protocol.get(f"{name}_seeds", []) for name in sorted(DATASETS)},
              "training": {"records": training, "groups": group_costs(training, ["scope", "dataset", "family", "status"], ["steps", "elapsed_seconds", "zero_step_failure"])},
              "generation": {"records": generation, "groups": group_costs(generation, ["scope", "dataset", "family", "split", "timing_coverage"],
                  ["complete_prediction_rows", "generated_tokens_observed", "elapsed_seconds_observed", "timed_segment_samples", "timed_segment_tokens"])},
              "merge_builds": {"records": merges, "groups": group_costs(merges, ["dataset", "method"], ["elapsed_seconds"])},
              "jobs": {"records": jobs, "groups": group_costs(jobs, ["scope", "dataset", "status", "gpu"],
                  ["wrapper_wall_seconds", "worker_wall_seconds", "prelaunch_wait_seconds", "logged_admission_wait_seconds_lower_bound"]),
                  "terminal_gpu_bound_job_wall_seconds_sum": sum(row["wrapper_wall_seconds"] for row in terminal_gpu),
                  "terminal_gpu_bound_worker_wall_seconds_sum": sum(row.get("worker_wall_seconds", 0) for row in terminal_gpu),
                  "terminal_gpu_bound_interval_union_seconds": interval_union(intervals),
                  "terminal_gpu_bound_span_seconds": max(end for _, end in intervals) - min(start for start, _ in intervals) if intervals else 0,
                  "failed_terminal_attempts": sum(row.get("exit_code") not in {None, 0} for row in jobs),
                  "oom_retries_observed": sum(row["event_counts"].get("cuda_oom_retry", 0) for row in jobs),
                  "logged_admission_wait_seconds_lower_bound": sum(row["logged_admission_wait_seconds_lower_bound"] for row in jobs),
                  "unverified_active_receipts": sum(row["liveness"] == "unverified_no_proc_check" for row in jobs)},
              "standalone_probes": probes, "diagnostics": {"groups": diagnostic_groups(training, generation)},
              "limitations": [
                  "No extrapolation to unfinished candidates, seeds, datasets, or total completion time.",
                  "Job durations are GPU-bound wrapper/worker wall clocks, including waits and overhead; they are not GPU kernel time or utilization.",
                  "Concurrent job wall sums differ from interval union and first-to-last span. Failed terminal attempts remain charged.",
                  "Nonterminal receipts have unverified liveness; their since-start intervals are not included in confirmed terminal cost sums.",
                  "Training, generation, merge segments, probes, and wrapper timings overlap and must not be added together.",
                  "Recorded training-call and generation-segment elapsed times may include admission waits and host overhead; they are not isolated optimizer or GPU compute timings.",
                  "Source common-prefix numerical audits execute repeated forwards that cannot be reconstructed from prediction row counts; their time is within receipted worker wall clocks but separate attribution is missing.",
                  "Archived logs lack immutable attempt IDs. Matching failed-log and archive evidence is marked potential_duplicate and counted once; unresolved archive linkage makes such totals conservative.",
                  "Engineering probes and smoke checks include both M0 and later capacity/throughput work; their scope label is not a claim about execution chronology.",
                  "Training exclusion totals count model-run sample exposures, not unique dataset examples. Missing diagnostic fields remain missing; reported zeros require observed fields.",
                  "Memory is reported as maxima, never added across jobs. Evaluation-segment reserved peaks may include allocator caches retained from preceding training and are not pure-inference memory requirements.",
                  "Evaluation last_segment timing covers only the saved segment after resume; earlier segment time/tokens may be missing. Throughput uses matched segment numerators only.",
                  "Persisted complete prediction rows are counted once per physical artifact, not once per strategy referencing that artifact; discarded/recomputed generations may be unrecorded.",
                  "formal_failed_evaluation identifies moved failed-test caches in the explicit dispatch/recovery_few_test<seed>_<UTC>/failed_test_cache/fewnerd/seed_<seed>/<scene>/<candidate>/test layout. Their persisted rows are additional observed work, excluded from formal scientific summaries and not extra independent samples. Job wall clocks and OOM events remain counted only from original job receipts/logs.",
                  "Partial writes, preemption before metric/segment persistence, model loading, package I/O, retries, and unreceipted M0 commands may lack separately attributable timings.",
                  "This is a non-atomic read of advancing artifacts with one sampled clock; no process or GPU is queried and no quality score is analyzed.",
              ], "source_files": src.files, "issues": src.issues}
    for group in ledger["generation"]["groups"]:
        seconds = group["elapsed_seconds_observed"]
        group["timed_segment_samples_per_second"] = (group["timed_segment_samples"] / seconds
            if seconds and not group["missing"]["timed_segment_samples"] and not group["missing"]["elapsed_seconds_observed"] else None)
        group["timed_segment_tokens_per_second"] = (group["timed_segment_tokens"] / seconds
            if seconds and not group["missing"]["timed_segment_tokens"] and not group["missing"]["elapsed_seconds_observed"] else None)
    return ledger


def markdown(ledger):
    jobs = ledger["jobs"]
    lines = ["# Supplemental observed cost ledger", "", f"Snapshot: {ledger['sampled_at_utc']}", "",
             "Partial observations only; no extrapolated completion time. GPU-bound wall time is not kernel time.", "",
             f"Terminal GPU-bound job wall sum: {jobs['terminal_gpu_bound_job_wall_seconds_sum']:.2f} s; "
             f"interval union: {jobs['terminal_gpu_bound_interval_union_seconds']:.2f} s; "
             f"first-to-last span: {jobs['terminal_gpu_bound_span_seconds']:.2f} s.",
             f"Unverified nonterminal receipts: {jobs['unverified_active_receipts']} (excluded from those sums).", "",
             f"Failed terminal attempts: {jobs['failed_terminal_attempts']}; logged OOM retries: {jobs['oom_retries_observed']}; "
             f"logged admission waiting lower bound: {jobs['logged_admission_wait_seconds_lower_bound']:.2f} s (already within job wall clocks).", "",
             "## Training", "", "| Scope | Dataset | Family | Status | Attempts | Steps | Recorded seconds | Missing timings | Zero-step failures |",
             "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for row in ledger["training"]["groups"]:
        lines.append(f"| {row['scope']} | {row['dataset']} | {row['family']} | {row['status']} | {row['records']} | {row['steps']} | {row['elapsed_seconds']:.2f} | {row['missing']['elapsed_seconds']} | {row['zero_step_failure']} |")
    lines += ["", "## Generation", "", "| Scope | Dataset | Family | Split | Timing | Rows | Tokens | Recorded seconds | Segment samples/s |",
              "|---|---|---|---|---|---:|---:|---:|---:|"]
    for row in ledger["generation"]["groups"]:
        speed = row["timed_segment_samples_per_second"]
        speed_text = f"{speed:.2f}" if speed is not None else "—"
        seconds_text = f"{row['elapsed_seconds_observed']:.2f}" if row['missing']['elapsed_seconds_observed'] < row['records'] else "missing"
        lines.append(f"| {row['scope']} | {row['dataset']} | {row['family']} | {row['split']} | {row['timing_coverage']} | {row['complete_prediction_rows']} | {row['generated_tokens_observed']} | {seconds_text} | {speed_text} |")
    lines += ["", "## Merge build segments", "", "| Dataset | Method | Segments | Recorded seconds |", "|---|---|---:|---:|"]
    for row in ledger["merge_builds"]["groups"]:
        lines.append(f"| {row['dataset']} | {row['method']} | {row['records']} | {row['elapsed_seconds']:.2f} |")
    lines += ["", "## Offline diagnostics", "",
              "Counts cover observed fields only; missing counts are not zero. Exclusions count repeated model-run exposures. Memory columns are maxima, not sums.", "",
              "| Scope / family | Phase / split | Long train exclusions | Prompt truncations / observed | Generation cap hits / observed | JSON syntax failures / observed | JSON structure failures / observed | Peak allocated GiB | Peak reserved GiB |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in ledger["diagnostics"]["groups"]:
        excluded = str(row["excluded_long_samples"]) if row["missing"]["excluded_long_samples"] < row["records"] else "missing"
        counts = [f"{row[label + '_count']} / {row[label + '_observed_rows']}" if row[label + '_observed_rows'] else "missing"
                  for label in ("prompt_truncation", "generation_limit_hit", "json_syntax_failure", "json_structure_failure")]
        peaks = [f"{row[field + '_max'] / 2**30:.3f}" if row[field + '_max'] is not None else "missing"
                 for field in ("peak_allocated_bytes", "peak_reserved_bytes")]
        lines.append(f"| {row['scope']} / {row['family']} | {row['phase']} / {row['split'] or '—'} | {excluded} | " + " | ".join(counts + peaks) + " |")
    lines += ["", "Evaluation reserved peaks may retain earlier training allocator caches; they do not establish pure-inference memory requirements."]
    lines += ["", "## Limits and omitted costs", ""] + [f"- {item}" for item in ledger["limitations"]]
    lines += ["", "Engineering/preflight training and generation appear in their own scope above. Standalone probes and every receipt, source hash, failure, and missing field are itemized in the companion JSON.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="JSON output; a companion .md is also written")
    args = parser.parse_args()
    ledger = summarize(args.campaign)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ledger, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    args.out.with_suffix(".md").write_text(markdown(ledger))
    print(json.dumps({"json": str(args.out.resolve()), "markdown": str(args.out.with_suffix('.md').resolve()),
                      "training_records": len(ledger['training']['records']), "evaluation_records": len(ledger['generation']['records']),
                      "job_records": len(ledger['jobs']['records']), "issues": len(ledger['issues'])}))


if __name__ == "__main__":
    main()
