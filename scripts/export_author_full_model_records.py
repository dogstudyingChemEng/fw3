"""Append only aggregate author full-model DARE records to the advisor bundle.

python scripts/export_author_full_model_records.py --campaign artifacts/author_full_model_20261203_v1 --output records
No predictions, examples, input inventories, model tensors, or source logs are copied.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.export_official_dare_records import source_view  # noqa: E402
from scripts.export_review_records import (  # noqa: E402
    FOLLOWUP_DATA_KEYS, assert_no_examples, read, select, sha, verify,
)
from scripts.finalize_author_full_model import _timestamp, render_report, validate_population  # noqa: E402
from scripts.report_author_full_model import METHODS, SCORES, markdown, require  # noqa: E402
from scfc_lora.supplement.runtime import file_hash  # noqa: E402

DESTINATION = Path("20261203/author_full_model")
README_START = "<!-- author-full-model-records:start -->"
README_END = "<!-- author-full-model-records:end -->"
FORBIDDEN = FOLLOWUP_DATA_KEYS | {"raw_generation", "raw_predictions", "input_text", "sample_text"}
SEEDS = {"13", "42", "123"}
SCENES = {"ai", "literature", "music", "politics", "science"}


def _number(value, *, integer=False, nullable=False):
    if nullable and value is None:
        return value
    require(type(value) in ({int} if integer else {int, float}) and math.isfinite(value),
            "Aggregate export requires a finite numerical scalar")
    return value


def _stats(row):
    output = {}
    for score in SCORES:
        stats = row[score]
        require(isinstance(stats, dict) and isinstance(stats["by_seed"], dict)
                and set(stats["by_seed"]) == SEEDS, "Aggregate seed score map differs")
        output[score] = {"n": _number(stats["n"], integer=True), "mean": _number(stats["mean"]),
            "sample_std": _number(stats["sample_std"], nullable=True),
            "by_seed": {seed: _number(stats["by_seed"][seed]) for seed in sorted(SEEDS)}}
    return output


def candidate_view(record):
    require(set(record["per_scene"]) == SCENES, "Unexpected aggregate scene names")
    return {"samples": _number(record["samples"], integer=True),
        **{score: _number(record[score]) for score in SCORES},
        "per_scene": {scene: {"samples": _number(row["samples"], integer=True),
            "metrics": {metric: {key: _number(row["metrics"][metric][key], integer=key in {"tp", "fp", "fn"})
                for key in ("tp", "fp", "fn", "precision", "recall", "f1")}
                for metric in ("entity_set", "span_multiset")}} for scene, row in record["per_scene"].items()}}


def summary_view(summary, protocol):
    assert_no_examples(summary, forbidden=FORBIDDEN)
    validate_population(summary, protocol)
    require(set(summary["per_seed"]) == set(summary["seeds"]) == {str(s) for s in protocol["seeds"]},
            "Summary seed coverage differs")
    require(summary["scenes"] == protocol["scene_order"] and summary["dtypes"] == protocol["dtypes"],
            "Summary scene/precision labels differ")
    rows = units = groups = 0
    for seed in summary["per_seed"].values():
        require(set(seed) == set(protocol["dtypes"]), "Summary precision coverage differs")
        for methods in seed.values():
            require(set(methods) == {m["name"] for m in protocol["methods"]}, "Summary method coverage differs")
            for record in methods.values():
                require(set(record["per_scene"]) == set(protocol["scene_order"]), "Summary scene coverage differs")
                require(record["samples"] == sum(r["samples"] for r in record["per_scene"].values()),
                        "Summary sample aggregation differs")
                rows += record["samples"]
                units += len(record["per_scene"])
                groups += 1
    require(rows == summary["generated_rows"] and units == summary["evaluation_units"]
            and groups == summary["method_groups"], "Summary population totals differ")
    result = select(summary, ("status", "split", "generated_rows", "evaluation_units", "method_groups",
        "overlay_count", "seeds", "scenes", "dtypes", "protocol_sha256"))
    result["official_source"] = source_view(summary["official_source"])
    result["per_seed"] = {seed: {dtype: {name: candidate_view(row) for name, row in methods.items()}
        for dtype, methods in dtypes.items()} for seed, dtypes in summary["per_seed"].items()}
    result["by_dtype"] = {dtype: {name: {"kind": METHODS[name][0], "p": METHODS[name][1], **_stats(row)}
        for name, row in methods.items()} for dtype, methods in summary["by_dtype"].items()}
    result["paired_minus_same_dtype_i8"] = {dtype: {name: _stats(row) for name, row in methods.items()}
        for dtype, methods in summary["paired_minus_same_dtype_i8"].items()}
    for key in ("float32_minus_bfloat16", "full_i8_minus_historical_i8"):
        result[key] = {name: _stats(row) for name, row in summary[key].items()}
    history = summary["historical_i8"]
    result["historical_i8"] = {**_stats(history), "per_seed": {
        seed: candidate_view(row) for seed, row in history["per_seed"].items()},
        "representation": "Historical BF16 base plus separate FP32 LoRA branch; separate reference only"}
    result["scope"] = "Fixed post-review CrossNER dev diagnostics using unchanged author full-model functions; " \
        "no test selection, hyperparameter optimization, SVD, or storage-efficiency claim."
    return result


def protocol_view(protocol):
    result = select(protocol, ("experiment_id", "upstream_commit",
        "mask_seed", "eval_batch", "max_length", "max_new_tokens", "expected_rows", "expected_units",
        "expected_overlays", "expected_groups", "new_training_steps", "weight_format", "mask_strategy",
        "use_weight_rescale", "mask_apply_method", "merge_dtype", "merge_device",
        "margin_mib", "cpu_threads", "created_at_utc"))
    fixed_strings = {"experiment_id": "author_full_model_20261203_v1", "weight_format": "delta_weight",
        "mask_strategy": "random", "mask_apply_method": "average_merging", "merge_dtype": "float32", "merge_device": "cpu"}
    for key, value in result.items():
        if key in fixed_strings:
            require(value == fixed_strings[key], f"Unexpected protocol value: {key}")
        elif key == "upstream_commit":
            require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{40}", value), "Invalid author commit")
        elif key == "created_at_utc":
            require(isinstance(value, str), "Invalid protocol timestamp type")
            _timestamp(value)
        elif key == "use_weight_rescale":
            require(value is True, "Author weight rescaling must remain enabled")
        else:
            _number(value, integer=True)
    for key, expected in (("seeds", {13, 42, 123}), ("allowed_gpus", {0, 1, 2, 3})):
        if key in protocol:
            values = protocol[key]
            require(isinstance(values, list) and all(type(v) is int for v in values)
                    and len(values) == len(set(values)) and set(values) <= expected, "Invalid protocol integer list")
            result[key] = list(values)
    for key, expected in (("scene_order", SCENES), ("dtypes", {"bfloat16", "float32"})):
        values = protocol[key]
        require(isinstance(values, list) and all(isinstance(v, str) for v in values)
                and set(values) == expected and len(values) == len(expected), "Invalid protocol categorical list")
        result[key] = list(values)
    require(isinstance(protocol["methods"], list) and len(protocol["methods"]) == len(METHODS), "Invalid method list")
    result["methods"] = []
    for method in protocol["methods"]:
        require(isinstance(method, dict) and isinstance(method["name"], str) and method["name"] in METHODS,
                "Invalid protocol method")
        kind, rate = METHODS[method["name"]]
        require(method["kind"] == kind and _number(method["p"]) == rate, "Invalid method kind/rate")
        result["methods"].append({"name": method["name"], "kind": kind, "p": rate})
    if "peak_mib" in protocol:
        require(isinstance(protocol["peak_mib"], dict), "Invalid memory budget map")
        result["peak_mib"] = {dtype: _number(protocol["peak_mib"][dtype], integer=True) for dtype in result["dtypes"]}
    if "exclude_param_names_regex" in protocol:
        require(protocol["exclude_param_names_regex"] == [], "Unexpected excluded model parameters")
        result["exclude_param_names_regex"] = []
    model = Path(protocol["model_path"]).name
    require(re.fullmatch(r"[A-Za-z0-9._-]+", model) is not None, "Unsafe model name")
    result["base_model_name"] = model
    result["input_representation"] = "Actual complete HF model weights converted from frozen LoRA packages"
    result["output_representation"] = "Exact absolute-weight overlays reconstructed into ordinary complete HF models"
    result["selection_policy"] = "Fixed configurations; no dev/test-based search in this diagnostic"
    return result


def audit_view(summary):
    result = {"status": "complete", "per_seed": {}}
    for seed, records in summary["author_call_audits"].items():
        result["per_seed"][seed] = {name: select(row, (
            "sha256", "operation", "p", "source_count", "parameter_count", "overlay_sha256",
            "full_parameter_sha256", "base_parameter_sha256", "input_source_parameter_sha256"))
            for name, row in records.items()}
    require(sum(len(r) for r in result["per_seed"].values()) == summary["overlay_count"],
            "Author-call aggregate coverage differs")
    result["meaning"] = "Aggregate hashes bind unchanged author calls, full source models and reconstructed weights; " \
        "tensors, per-parameter inventories and raw predictions remain local."
    return result


def cost_view(cost, summary, protocol):
    assert_no_examples(cost, forbidden=FORBIDDEN)
    require(cost["status"] == "complete" and cost["protocol_sha256"] == summary["protocol_sha256"]
            and cost["upstream_commit"] == protocol["upstream_commit"], "Cost/source/protocol identity differs")
    require(cost["formal_groups"] == summary["method_groups"]
            and cost["formal_eval_units"] == summary["evaluation_units"]
            and cost["formal_generated_rows"] == summary["generated_rows"]
            and cost["full_model_overlays"] == summary["overlay_count"]
            and cost["training_steps"] == cost["svd_calls"] == 0, "Cost population differs")
    result = select(cost, ("status", "protocol_sha256", "summary_sha256", "upstream_commit", "formal_groups",
        "formal_eval_units", "formal_generated_rows", "full_model_overlays", "training_steps", "svd_calls",
        "gpu_ids_used", "formal_gpu_stage_wall_seconds", "peak_allocated_mib", "peak_reserved_mib"))
    result["receipt_accounting"] = {name: select(row, ("attempts", "worker_elapsed_seconds_sum",
        "admission_wait_seconds_sum", "never_started_attempts")) for name, row in cost["receipt_accounting"].items()}
    for key in ("engineering", "archived_failures"):
        result[key] = select(cost[key], ("generated_rows", "prediction_units", "completed_metric_units", "completed_metric_rows",
            "invalid_lines", "partial_lines", "blank_lines"))
    result["prediction_line_accounting"] = {category: {
        key: _number(cost["prediction_line_accounting"][category][key], integer=True)
        for key in ("valid_object_rows", "invalid_lines", "partial_lines", "blank_lines")}
        for category in ("formal", "engineering", "archived_failures")}
    result["cpu_build"] = select(cost["cpu_build"], ("completed_attempts", "failed_attempts", "elapsed_seconds",
        "worker_elapsed_seconds_sum", "wall_clock_seconds", "timed_attempts", "untimed_attempts",
        "recorded_worker_elapsed_seconds_sum"))
    result["gpu_attempts"] = [select(row, ("stage", "status", "exit_code", "gpu", "created_utc", "started_utc",
        "finished_utc", "worker_elapsed_seconds", "admission_wait_seconds", "seed", "dtype", "method"))
        for row in cost["gpu_attempts"]]
    result["timing_definition"] = "Receipt worker time excludes prior memory-admission waiting, which is separate; internal worker waiting remains included. " \
        "Concurrent workers on shared GPUs do not measure exclusive GPU-hours. Engineering/failed output is " \
        "excluded from formal results. CPU build worker time sums receipt wall durations; build stage wall spans " \
        "first start through last finish. Both full CPU aggregates are null if any receipt lacks timestamps, " \
        "with recorded partial duration separate. CPU elapsed_seconds aliases worker_elapsed_seconds_sum; " \
        "do not double-count it. Generated rows count valid JSON objects; invalid/partial/blank lines are separate. " \
        "Unpersisted interrupted output is unavailable."
    return result


def _json_bytes(value):
    assert_no_examples(value, forbidden=FORBIDDEN)
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def _source_label(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else f"<LOCAL_CAMPAIGN>/{path.name}"


def verify_cost_inputs(campaign, cost, summary):
    """Prevent exporting stale results after any cost-bound raw evidence changes."""
    inventory = cost.get("input_sha256")
    require(isinstance(inventory, dict) and {"summary.json", "protocol.json"} <= set(inventory),
            "Cost input hash inventory is missing")
    required = {"summary.json", "protocol.json"}
    for seed in summary["per_seed"].values():
        for dtype in seed.values():
            for method in dtype.values():
                for row in method["per_scene"].values():
                    path = Path(row["predictions_path"]).resolve()
                    require(path.is_relative_to(campaign), "Formal evidence escaped campaign")
                    required.update(str(p.relative_to(campaign)) for p in (path, path.parent / "metrics.json"))
    require(required <= set(inventory), "Cost input hashes omit formal prediction/metric evidence")
    for name, digest in inventory.items():
        require(isinstance(name, str) and isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest),
                "Invalid cost input path/digest")
        relative = Path(name)
        path = (campaign / relative).resolve()
        require(not relative.is_absolute() and ".." not in relative.parts and path.is_relative_to(campaign),
                "Cost input path escaped campaign")
        require(file_hash(path) == digest, f"Cost-bound source changed after finalization: {name}")


def prepare_exports(campaign, output):
    campaign = Path(campaign).resolve()
    protocol, summary, cost = (read(campaign / name) for name in ("protocol.json", "summary.json", "cost_summary.json"))
    require(summary["protocol_sha256"] == sha((campaign / "protocol.json").read_bytes()), "Summary protocol is stale")
    require(cost["summary_sha256"] == sha((campaign / "summary.json").read_bytes()), "Cost report uses a stale summary")
    verify_cost_inputs(campaign, cost, summary)
    source = read(campaign / "official_source.json")
    require(source["commit"] == protocol["upstream_commit"] == summary["official_source"]["commit"], "Author source version differs")
    public_summary = summary_view(summary, protocol)
    public_cost = cost_view(cost, summary, protocol)
    views = {"summary.json": ("summary.json", public_summary),
        "protocol.json": ("protocol.json", protocol_view(protocol)),
        "official_source.json": ("official_source.json", source_view(source)),
        "author_call_summary.json": ("summary.json", audit_view(summary)),
        "cost_summary.json": ("cost_summary.json", public_cost)}
    blobs, entries = {}, []
    for name, (source_name, value) in views.items():
        source_path = campaign / source_name
        value = deepcopy(value)
        value["_record_export"] = {"source": _source_label(source_path), "source_sha256": sha(source_path.read_bytes()),
            "view": "explicit aggregate field projection", "not_a_raw_reproducibility_archive": True}
        blobs[name] = _json_bytes(value)
        entries.append({"source": _source_label(source_path), "source_sha256": sha(source_path.read_bytes()),
            "export": str(DESTINATION / name), "export_sha256": sha(blobs[name]), "bytes": len(blobs[name]),
            "transform": "author_full_model_aggregate_projection"})
    # Regenerate from allowlisted values: never copy free-form Markdown that may contain examples.
    reports = {"summary.md": markdown(public_summary), "FINAL_REPORT.md": render_report(public_summary, public_cost)}
    require((campaign / "FINAL_REPORT.md").read_text() == render_report(summary, cost), "Final report is stale")
    for name, text in reports.items():
        source_path = campaign / name
        blobs[name] = text.encode()
        entries.append({"source": _source_label(source_path), "source_sha256": sha(source_path.read_bytes()),
            "export": str(DESTINATION / name), "export_sha256": sha(blobs[name]), "bytes": len(blobs[name]),
            "transform": "regenerated_markdown_from_aggregate_allowlist"})
    return blobs, entries, summary["protocol_sha256"]


def build(campaign, output):
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    require(output != ROOT and not any(output.is_relative_to(ROOT / name)
            for name in ("artifacts", "data", "data_repaired", ".git")), "Unsafe export output directory")
    verify(output)
    original = read(output / "PROVENANCE.json")
    blobs, entries, protocol_hash = prepare_exports(campaign, output)
    prefix = str(DESTINATION) + "/"
    retained = [row for row in original["files"] if not row["export"].startswith(prefix)]
    require({r["export"] for r in original["files"] if r["export"].startswith(prefix)} <= {r["export"] for r in entries},
            "Refusing to remove previously exported full-model records")
    manifest = deepcopy(original)
    manifest["files"] = retained + entries
    manifest["additional_exporters"] = [r for r in manifest.get("additional_exporters", [])
        if r.get("scope") != str(DESTINATION)] + [{"exporter": "scripts/export_author_full_model_records.py",
            "exporter_sha256": sha(Path(__file__).read_bytes()), "scope": str(DESTINATION),
            "protocol_sha256": protocol_hash, "files": [r["export"] for r in entries],
            "preserved_prior_file_count": len(retained)}]
    readme = re.sub(re.escape(README_START) + r".*?" + re.escape(README_END) + r"\n*", "",
                    (output / "README.md").read_text(), flags=re.DOTALL).rstrip()
    readme += f"\n\n{README_START}\n## 作者原始 DARE 完整模型复跑\n\n" \
        f"- [20261203 完整模型双精度结果]({DESTINATION}/FINAL_REPORT.md)：未修改作者函数，" \
        "实际完整 CrossNER 模型输入；区分单模型 p=0.9 与多模型 DARE 后平均，历史 LoRA 路径只作参照。" \
        "固定配置开发集诊断，不是测试集或完整调参最优结果。\n\n" \
        "追加导出：`python scripts/export_author_full_model_records.py " \
        "--campaign artifacts/author_full_model_20261203_v1 --output records`。" \
        "验证：`python scripts/export_review_records.py --verify records`。历史记录保持原样。\n" \
        f"{README_END}\n"
    manifest["generated_files_sha256"]["README.md"] = sha(readme.encode())
    with tempfile.TemporaryDirectory(prefix="author-full-model-export-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        shutil.copytree(output, staging)
        for name, blob in blobs.items():
            dest = staging / DESTINATION / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
        (staging / "README.md").write_text(readme)
        (staging / "PROVENANCE.json").write_bytes(_json_bytes(manifest))
        # Older records may link repository source files outside the records directory.
        for path in staging.rglob("*.md"):
            for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                relative = unquote(target.split("#", 1)[0])
                staged_target = (path.parent / relative).resolve()
                if not staged_target.exists():
                    real_target = (output / path.relative_to(staging).parent / relative).resolve()
                    require(real_target.exists() and staged_target.is_relative_to(Path(temporary)),
                            f"Cannot safely validate exported Markdown link: {target}")
                    staged_target.parent.mkdir(parents=True, exist_ok=True)
                    staged_target.symlink_to(real_target)
        verify(staging)
        for name, blob in blobs.items():
            destination = output / DESTINATION / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(blob)
        (output / "README.md").write_text(readme)
        (output / "PROVENANCE.json").write_bytes(_json_bytes(manifest))
    result = verify(output)
    result.update(appended_files=len(entries), preserved_prior_file_count=len(retained))
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "records")
    args = parser.parse_args()
    try:
        result = build(args.campaign, args.output)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"Author full-model export refused: {error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
