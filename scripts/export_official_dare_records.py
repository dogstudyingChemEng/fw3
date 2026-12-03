"""Append completed, data-free official DARE records to an existing review bundle.

python scripts/export_official_dare_records.py \
    --campaign artifacts/official_dare_20261203_v1 --output records

Only explicit aggregate projections and named reports are exported. Existing
review records retain their bytes and provenance. No training or inference runs.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.export_review_records import (  # noqa: E402
    FOLLOWUP_DATA_KEYS, assert_no_examples, read, scrub, select, sha, verify,
)

DESTINATION = Path("20261203/official_dare")
SOURCE_FILES = {
    "utils/utils.py", "model_merging_methods/task_vector.py",
    "model_merging_methods/mask_weights_utils.py", "model_merging_methods/merging_methods.py",
}
METRICS = ("entity_set", "span_multiset")
SCORES = ("macro_entity_f1", "macro_span_f1")
PRF_FIELDS = ("tp", "fp", "fn", "precision", "recall", "f1")
README_START = "<!-- official-dare-records:start -->"
README_END = "<!-- official-dare-records:end -->"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def candidate_view(record):
    result = select(record, ("samples", *SCORES, "drop_rate", "official_candidate"))
    if "config" in record:
        result["config"] = select(record["config"],
            ("name", "drop_rate", "lambda_mean", "official_scaling"))
    result["per_scene"] = {scene: {
        "samples": row["samples"],
        "metrics": {metric: select(row["metrics"][metric], PRF_FIELDS) for metric in METRICS},
    } for scene, row in record["per_scene"].items()}
    return result


def summary_view(summary, protocol):
    """Reject unfinished/sample-bearing input, then retain only numerical views."""
    assert_no_examples(summary, forbidden=FOLLOWUP_DATA_KEYS)
    assert_no_examples(protocol, forbidden=FOLLOWUP_DATA_KEYS)
    require(summary.get("status") == "complete" and summary.get("split") == "val",
            "Official DARE export requires a complete development-only summary")
    require(summary["official_generated_rows"] == protocol["expected_dev_rows"]
            and summary["official_evaluation_units"] == protocol["expected_evaluation_units"],
            "Summary and protocol completion counts differ")
    require(set(summary["per_seed"]) == set(protocol["candidates"])
            == set(summary["seeds"]) == set(summary["historical"]),
            "Summary training-seed coverage differs")
    rows = units = 0
    for seed, records in summary["per_seed"].items():
        expected = {row["name"]: row for row in protocol["candidates"][seed]}
        require(set(records) == set(expected), "Summary candidate coverage differs")
        for name, record in records.items():
            require(record["config"] == expected[name]
                    and set(record["per_scene"]) == set(summary["scenes"]),
                    "Summary candidate/scene identity differs")
            require(record["samples"] == sum(r["samples"] for r in record["per_scene"].values()),
                    "Summary candidate sample count differs")
            rows += record["samples"]
            units += len(record["per_scene"])
    require(rows == summary["official_generated_rows"] and units == summary["official_evaluation_units"],
            "Summary totals disagree with candidate/scene records")
    result = select(summary, ("status", "split", "official_generated_rows", "official_evaluation_units",
                              "seeds", "scenes", "protocol_sha256", "interpretation"))
    result["per_seed"] = {seed: {name: candidate_view(row) for name, row in candidates.items()}
                          for seed, candidates in summary["per_seed"].items()}
    result["by_candidate"] = {
        name: {"drop_rate": row["drop_rate"], **{
            score: select(row[score], ("n", "mean", "sample_std", "by_seed")) for score in SCORES}}
        for name, row in summary["by_candidate"].items()}
    result["historical"] = {seed: {
        "I8": candidate_view(row["I8"]),
        "dense": {name: candidate_view(record) for name, record in row["dense"].items()},
    } for seed, row in summary["historical"].items()}
    result["official_minus_historical_dense"] = {
        seed: {name: select(row, ("drop_rate", *SCORES)) for name, row in rows.items()}
        for seed, rows in summary["official_minus_historical_dense"].items()}
    return result


def protocol_view(protocol):
    result = select(protocol, (
        "experiment_id", "seeds", "scene_order", "candidates", "upstream_commit", "mask_seed",
        "merge_device", "merge_dtype", "eval_batch", "max_length", "max_new_tokens",
        "expected_dev_rows", "expected_evaluation_units", "expected_candidates", "training_steps",
        "worker_peak_mib", "worker_margin_mib", "allowed_gpus", "resource_policy",
        "statistical_status", "representation", "forward", "randomness", "selection", "created_at_utc",
    ))
    result["base_model_name"] = Path(protocol["model_path"]).name
    result["resource_amendment"] = "resource_amendment_R401.json and resource_amendment_R402.json; " \
        "resource caps and occupancy-based rescheduling only, numerical protocol unchanged"
    return result


def source_view(source):
    require(set(source["file_sha256"]) == SOURCE_FILES,
            "Official source export must contain exactly four relative source-file hashes")
    require(re.fullmatch(r"[a-f0-9]{40}", source["commit"]) is not None
            and all(re.fullmatch(r"[a-f0-9]{64}", value) for value in source["file_sha256"].values()),
            "Invalid official commit or source digest")
    return {"commit": source["commit"], "file_sha256": source["file_sha256"]}


def numerical_view(summary):
    result = {"status": "complete", "per_seed": {}}
    for seed, records in summary["numerical_audits"].items():
        result["per_seed"][seed] = {}
        require(set(records) == set(summary["per_seed"][seed]), "Numerical candidate coverage differs")
        for name, row in records.items():
            require(row["status"] == "passed" and row["rng_replay_matches"], "Numerical witness did not pass")
            record = select(row, ("status", "source_count", "module_count", "drop_rate", "lambda_mean",
                                   "scaling_coefficient", "mask_seed", "official_calls", "rng_replay_matches"))
            for field in ("same_mask_reference", "p0_task_arithmetic"):
                value = row.get(field)
                if value is not None:
                    require(value["passed"], "Numerical comparison did not pass")
                    record[field] = select(value, ("passed", "max_absolute", "max_relative_frobenius",
                        "tolerance_relative", "source_masking_passed", "per_source_max_absolute",
                        "per_source_max_relative_frobenius"))
                else:
                    require(field == "p0_task_arithmetic" and row["drop_rate"] != 0,
                            "Missing required numerical comparison")
                    record[field] = None
            record["mask_counts"] = select(row["mask_counts"], ("total", "dropped", "observed_drop_rate"))
            result["per_seed"][seed][name] = record
    require(set(result["per_seed"]) == set(summary["per_seed"]), "Numerical training-seed coverage differs")
    result["meaning"] = "Same-mask arithmetic witnesses and real dev inference are separate evidence; " \
        "native official masks differ from the historical implementation's random sequence."
    return result


def resource_r402_view(value):
    require(value.get("id") == "R402" and value.get("numerical_changes") is False
            and value.get("full_candidate_restart") is True,
            "R402 must preserve the numerical protocol and restart complete candidates")
    result = select(value, ("id", "numerical_changes", "batch_size", "full_candidate_restart"))
    result["jobs"] = [select(row, (
        "previous_attempt", "seed", "candidate", "previous_gpu", "replacement_gpu",
        "peak_mib", "margin_mib", "discarded_generation_rows", "archived_output", "reason",
    )) for row in value["jobs"]]
    return result


def cost_view(value, protocol):
    assert_no_examples(value, forbidden=FOLLOWUP_DATA_KEYS)
    require(value.get("status") == "complete", "Cost summary is not complete")
    require(value["formal_candidates"] == protocol["expected_candidates"]
            and value["formal_eval_units"] == protocol["expected_evaluation_units"]
            and value["formal_generated_rows"] == protocol["expected_dev_rows"]
            and value["training_steps"] == protocol["training_steps"]
            and value["upstream_commit"] == protocol["upstream_commit"],
            "Cost summary completion counts or source version differ from protocol")
    result = select(value, (
        "status", "formal_candidates", "formal_eval_units", "formal_generated_rows",
        "discarded_generated_rows", "training_steps", "upstream_commit", "gpu_ids_used",
        "gpu_worker_elapsed_seconds_sum", "wall_clock_seconds", "peak_allocated_mib",
        "peak_reserved_mib", "interpretation",
    ))
    result["worker_attempts"] = select(value["worker_attempts"], ("completed", "failed"))
    return result


def _json_bytes(value):
    assert_no_examples(value, forbidden=FOLLOWUP_DATA_KEYS)
    return (json.dumps(scrub(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def _source_label(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else f"<LOCAL_CAMPAIGN>/{path.name}"


def _final_markdown(raw, source, destination, campaign, output, names):
    def replace(match):
        label, target = match.groups()
        if target.startswith(("https://", "http://", "mailto:", "#")):
            return match.group(0)
        target, marker, fragment = unquote(target.strip("<>")).partition("#")
        source_target = Path(target)
        resolved = (source_target if source_target.is_absolute() else source.parent / source_target).resolve()
        if resolved.parent == campaign and resolved.name in names:
            chosen = output / DESTINATION / resolved.name
        elif resolved.is_relative_to(ROOT) and resolved.exists() and not any(
                part in {"artifacts", "data", "data_repaired", "logs", "profile_output", ".git", ".aris"}
                for part in resolved.relative_to(ROOT).parts):
            chosen = resolved
        else:
            raise ValueError(f"Unexported local link in FINAL_REPORT.md: {target}")
        link = os.path.relpath(chosen, destination.parent)
        return f"[{label}]({link}{marker}{fragment})"
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", replace, raw.decode()).encode()


def prepare_exports(campaign, output):
    """Prepare every output in memory before touching an existing review bundle."""
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    summary_path, protocol_path = campaign / "summary.json", campaign / "protocol.json"
    summary, protocol = read(summary_path), read(protocol_path)
    require(protocol.get("experiment_id") == "official_dare_20261203_v1", "Unexpected official campaign")
    require(summary["protocol_sha256"] == sha(protocol_path.read_bytes()), "Summary uses stale protocol")
    source = read(campaign / "official_source.json")
    require(source["commit"] == protocol["upstream_commit"], "Official source version differs")
    amendment = read(campaign / "resource_amendment_R401.json")
    require(amendment["id"] == "R401" and amendment["numerical_changes"] is False,
            "Resource amendment changes the numerical protocol")
    p0_path = campaign / "p0_vs_historical_numerical.json"
    p0_comparison = read(p0_path)
    require(p0_comparison.get("status") == "complete"
            and p0_comparison["protocol"]["sha256"] == summary["protocol_sha256"],
            "Historical p=0 matrix comparison is incomplete or uses a different protocol")
    assert_no_examples(p0_comparison, forbidden=FOLLOWUP_DATA_KEYS)
    views = {
        "summary.json": (summary_path, summary_view(summary, protocol)),
        "protocol.json": (protocol_path, protocol_view(protocol)),
        "official_source.json": (campaign / "official_source.json", source_view(source)),
        "numerical_summary.json": (summary_path, numerical_view(summary)),
        "p0_vs_historical_numerical.json": (p0_path, p0_comparison),
        "resource_amendment_R401.json": (campaign / "resource_amendment_R401.json", select(amendment,
            ("id", "reason", "old_peak_mib", "new_peak_mib", "margin_mib", "batch_size",
             "numerical_changes", "failed_attempt", "replacement_attempt", "gpu",
             "observed_prior_peak_reserved_mib"))),
        "resource_amendment_R402.json": (campaign / "resource_amendment_R402.json",
            resource_r402_view(read(campaign / "resource_amendment_R402.json"))),
    }
    cost_path = campaign / "cost_summary.json"
    if cost_path.exists():
        views["cost_summary.json"] = (cost_path, cost_view(read(cost_path), protocol))
    blobs, entries = {}, []
    for name, (source_path, view) in views.items():
        assert_no_examples(view, forbidden=FOLLOWUP_DATA_KEYS)
        view["_record_export"] = {"source": _source_label(source_path),
            "source_sha256": sha(source_path.read_bytes()), "view": "explicit aggregate field projection",
            "not_a_raw_reproducibility_archive": True}
        blobs[name] = _json_bytes(view)
        entries.append({"source": _source_label(source_path), "source_sha256": sha(source_path.read_bytes()),
            "export": str(DESTINATION / name), "export_sha256": sha(blobs[name]),
            "bytes": len(blobs[name]), "transform": "official_dare_aggregate_projection"})
    markdown_names = ["summary.md"]
    if (campaign / "FINAL_REPORT.md").exists():
        markdown_names.append("FINAL_REPORT.md")
    names = set(blobs) | set(markdown_names)
    for name in markdown_names:
        source_path = campaign / name
        raw = source_path.read_bytes()
        blob = raw if name == "summary.md" else _final_markdown(
            raw, source_path, output / DESTINATION / name, campaign, output, names)
        blobs[name] = blob
        entries.append({"source": _source_label(source_path), "source_sha256": sha(raw),
            "export": str(DESTINATION / name), "export_sha256": sha(blob), "bytes": len(blob),
            "transform": "verbatim_markdown" if blob == raw else "portable_markdown_links"})
    return blobs, entries, summary["protocol_sha256"]


def build(campaign, output):
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    require(output != ROOT and not any(output.is_relative_to(ROOT / name)
            for name in ("artifacts", "data", "data_repaired", ".git")),
            "Export output must not overwrite repository root, data, or artifacts")
    require((output / "PROVENANCE.json").is_file(),
            "Append export requires an existing review bundle; export_review_records.py creates it")
    verify(output)
    original = read(output / "PROVENANCE.json")
    blobs, entries, protocol_hash = prepare_exports(campaign, output)
    old_prefix = str(DESTINATION) + "/"
    retained = [row for row in original["files"] if not row["export"].startswith(old_prefix)]
    existing_names = {row["export"] for row in original["files"] if row["export"].startswith(old_prefix)}
    require(existing_names <= {row["export"] for row in entries},
            "Refusing to remove previously exported official records")
    manifest = deepcopy(original)
    manifest["files"] = retained + entries
    metadata = {"exporter": "scripts/export_official_dare_records.py", "exporter_sha256": sha(Path(__file__).read_bytes()),
                "scope": str(DESTINATION), "protocol_sha256": protocol_hash,
                "files": [row["export"] for row in entries],
                "preserved_prior_file_count": len(retained)}
    prior = manifest.get("additional_exporters", [])
    manifest["additional_exporters"] = [r for r in prior if r.get("scope") != str(DESTINATION)] + [metadata]
    readme = (output / "README.md").read_text()
    readme = re.sub(re.escape(README_START) + r".*?" + re.escape(README_END) + r"\n*", "", readme,
                    flags=re.DOTALL).rstrip()
    entry = "FINAL_REPORT.md" if "FINAL_REPORT.md" in blobs else "summary.md"
    readme += f"\n\n{README_START}\n## 官方 DARE 代码核验\n\n" \
        f"- [20261203 官方代码开发集核验]({DESTINATION}/{entry})：直接调用固定版本 MergeLM，" \
        "包含 p=0 与小丢弃率对照；仍是固定 λ 的开发集诊断，不是新测试集或完整调参最优结果。\n\n" \
        "追加导出：`python scripts/export_official_dare_records.py " \
        "--campaign artifacts/official_dare_20261203_v1 --output records`。" \
        "已有历史文件保持原样；验证仍使用 `python scripts/export_review_records.py --verify records`。\n" \
        f"{README_END}\n"
    manifest["generated_files_sha256"]["README.md"] = sha(readme.encode())
    # Validate the complete future bundle before publishing any changed file.
    with tempfile.TemporaryDirectory(prefix="official-dare-export-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        shutil.copytree(output, staging)
        for name, blob in blobs.items():
            dest = staging / DESTINATION / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
        (staging / "README.md").write_text(readme)
        (staging / "PROVENANCE.json").write_bytes(_json_bytes(manifest))
        # Portable source-code links were computed for the real output location.
        for path in staging.rglob("*.md"):
            for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                relative = unquote(target.split("#", 1)[0])
                staged_target = (path.parent / relative).resolve()
                if not staged_target.exists():
                    real_target = (output / path.relative_to(staging).parent / relative).resolve()
                    require(real_target.exists(), f"Missing exported Markdown link: {target}")
                    require(staged_target.is_relative_to(Path(temporary)),
                            f"Cannot safely stage an external relative link: {target}")
                    # verify() resolves paths physically; a temporary link is only for staging validation.
                    staged_target.parent.mkdir(parents=True, exist_ok=True)
                    staged_target.symlink_to(real_target)
        verify(staging)
        for name, blob in blobs.items():
            dest = output / DESTINATION / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
        (output / "README.md").write_text(readme)
        (output / "PROVENANCE.json").write_bytes(_json_bytes(manifest))
    result = verify(output)
    result.update({"appended_files": len(entries), "preserved_prior_file_count": len(retained)})
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "records")
    args = parser.parse_args()
    try:
        result = build(args.campaign, args.output)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"Official DARE export refused: {error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
