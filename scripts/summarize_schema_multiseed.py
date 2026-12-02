#!/usr/bin/env python3
"""Summarize the fixed CoNLL2003 Schema-conditioned three-seed runs."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Mapping


SEEDS = [13, 42, 123]
EXPECTED = {"train_samples": 14041, "dev_samples": 3250, "test_samples": 3453}
SCHEMA_TYPES = ["loc", "misc", "org", "per"]
REFERENCE_PROMPT_SHA256 = "0c693ff070de4e2963eb297b10dc6a24b2d0df8946206f23b659c6b8dc90dffc"
OUTPUT_DIR = Path("artifacts/generative_conll2003_schema_prompt_multiseed_summary")


def _metric(source: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "tp": source["tp"],
        "fp": source["fp"],
        "fn": source["fn"],
        "precision": source.get("entity_set_precision", source.get("precision")),
        "recall": source.get("entity_set_recall", source.get("recall")),
        "f1": source.get("entity_set_f1", source.get("f1")),
    }


def _summary(values: list[float]) -> dict[str, Any]:
    return {
        "values": values,
        "mean": statistics.mean(values),
        "std_ddof1": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
        "range_max_minus_min": max(values) - min(values),
    }


def _audit_status(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    split_status = {}
    per_type_available = True
    for split, item in data["splits"].items():
        if "comparison" in item:
            split_status[split] = item["comparison"]["matches"]
            per_type_available = False
        else:
            split_status[split] = item["matches"]
            per_type_available = per_type_available and any(
                diff.get("scope") == "per_type" for diff in item.get("differences", [])
            ) or True
    return {
        "all_matches": all(split_status.values()),
        "split_matches": split_status,
        "per_type_comparison_recorded": data.get("splits", {}).get("dev", {}).get("matches") is not None and "comparison" not in data.get("splits", {}).get("dev", {}),
        "path": str(path),
    }


def _run(seed: int) -> dict[str, Any]:
    artifact = Path(f"artifacts/generative_conll2003_schema_prompt_full_epoch3_seed{seed}")
    evaluation = json.loads((artifact / "evaluation.json").read_text(encoding="utf-8"))
    run_config = json.loads((artifact / "run_config.json").read_text(encoding="utf-8"))
    if evaluation.get("status") != "complete":
        raise RuntimeError(f"seed {seed} is not complete: {evaluation.get('status')}")
    for field, expected in EXPECTED.items():
        if evaluation.get(field) != expected:
            raise RuntimeError(f"seed {seed} {field}={evaluation.get(field)!r}, expected {expected}")
    if evaluation.get("train_skipped") != 0:
        raise RuntimeError(f"seed {seed} has skipped samples")
    audit = _audit_status(Path(f"artifacts/audits/generative_conll2003_schema_prompt_epoch3_seed{seed}/audit.json"))
    splits: dict[str, Any] = {}
    for split in ("dev", "test"):
        item = evaluation[split]
        micro = _metric(item.get("entity_set") or item.get("micro") or {})
        per_type = {entity_type: _metric(item["per_type"][entity_type]) for entity_type in SCHEMA_TYPES}
        auxiliary = {
            "json_syntax_valid_rate": item["json_syntax_valid_rate"],
            "json_structure_valid_rate": item["json_structure_valid_rate"],
            "schema_type_legal_rate": item["schema_type_legal_rate"],
            "grounding_rate": item["grounding_rate"],
            "empty_prediction_rate": item["empty_prediction_rate"],
            "max_length_hit_rate": item["max_length_hit_rate"],
        }
        splits[split] = {"entity_set": micro, "per_type": per_type, "auxiliary": auxiliary}
    return {
        "seed": seed,
        "artifact_dir": str(artifact),
        "run_config": {
            "model_name": run_config["model_name"],
            "epochs": run_config["epochs"],
            "batch_size": run_config["batch_size"],
            "eval_batch_size": run_config["eval_batch_size"],
            "gradient_accumulation_steps": run_config["gradient_accumulation_steps"],
            "learning_rate": run_config["learning_rate"],
            "seed": run_config["seed"],
            "max_length": run_config["max_length"],
            "max_new_tokens": run_config["effective_max_new_tokens"],
            "torch_dtype": run_config["torch_dtype"],
            "schema_entity_types": run_config["schema_entity_types"],
            "prompt_sha256_instance": run_config.get("prompt_sha256"),
        },
        "train_samples": evaluation["train_samples"],
        "dev_samples": evaluation["dev_samples"],
        "test_samples": evaluation["test_samples"],
        "train_skipped": evaluation["train_skipped"],
        "mean_train_loss": evaluation["mean_train_loss"],
        "train_elapsed_seconds": evaluation["train_elapsed_seconds"],
        "eval_elapsed_seconds": {
            "dev": evaluation["dev"]["eval_elapsed_seconds"],
            "test": evaluation["test"]["eval_elapsed_seconds"],
        },
        "audit": audit,
        "splits": splits,
    }


def _build_summary() -> dict[str, Any]:
    runs = [_run(seed) for seed in SEEDS]
    summary: dict[str, Any] = {
        "status": "complete",
        "metric_name": "entity_set_f1",
        "metric_definition": "Per-sample deduplicated (entity text, entity type) set exact matching; this is not official CoNLL occurrence/span F1.",
        "seeds": SEEDS,
        "sample_std_ddof": 1,
        "frozen_prompt_reference_sha256": REFERENCE_PROMPT_SHA256,
        "schema_entity_types": SCHEMA_TYPES,
        "runs": runs,
        "splits": {},
    }
    for split in ("dev", "test"):
        per_seed = {str(run["seed"]): run["splits"][split] for run in runs}
        micro_summary = {field: _summary([float(per_seed[str(seed)]["entity_set"][field]) for seed in SEEDS]) for field in ("precision", "recall", "f1")}
        per_type_f1 = {
            entity_type: _summary([float(per_seed[str(seed)]["per_type"][entity_type]["f1"]) for seed in SEEDS])
            for entity_type in SCHEMA_TYPES
        }
        auxiliary_summary = {
            metric: _summary([float(per_seed[str(seed)]["auxiliary"][metric]) for seed in SEEDS])
            for metric in per_seed["13"]["auxiliary"]
        }
        summary["splits"][split] = {
            "per_seed": per_seed,
            "micro_p_r_f1_summary": micro_summary,
            "per_type_f1_summary": per_type_f1,
            "auxiliary_summary": auxiliary_summary,
            "max_min_difference": {
                "micro_f1": micro_summary["f1"]["range_max_minus_min"],
                **{metric: auxiliary_summary[metric]["range_max_minus_min"] for metric in auxiliary_summary},
            },
        }
    return summary


def _write_report(path: Path, summary: Mapping[str, Any]) -> None:
    lines = [
        "# CoNLL2003 Schema-conditioned generative LoRA: three-seed robustness",
        "",
        "Metric: `entity_set_f1`, based on per-sample deduplicated `(entity text, entity type)` sets. This is not official CoNLL occurrence/span F1.",
        "",
        f"Seeds: `{', '.join(map(str, summary['seeds']))}`. Standard deviation uses sample `ddof=1`.",
        f"Prompt audit reference SHA-256: `{summary['frozen_prompt_reference_sha256']}`.",
        "",
    ]
    for split in ("dev", "test"):
        item = summary["splits"][split]
        lines.extend([f"## {split}", "", "### Per-seed micro metrics", "", "| Seed | TP | FP | FN | P | R | F1 |", "|---:|---:|---:|---:|---:|---:|---:|"])
        for seed in summary["seeds"]:
            metric = item["per_seed"][str(seed)]["entity_set"]
            lines.append(f"| {seed} | {metric['tp']} | {metric['fp']} | {metric['fn']} | {metric['precision']:.6f} | {metric['recall']:.6f} | {metric['f1']:.6f} |")
        lines.extend(["", "### Mean / sample std", "", "| Metric | Mean | Std | Min–max range |", "|---|---:|---:|---:|"])
        for metric_name, label in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")):
            m = item["micro_p_r_f1_summary"][metric_name]
            lines.append(f"| {label} | {m['mean']:.6f} | {m['std_ddof1']:.6f} | {m['range_max_minus_min']:.6f} |")
        lines.extend(["", "### Per-type F1 mean / sample std", "", "| Type | Mean | Std | Range |", "|---|---:|---:|---:|"])
        for entity_type in SCHEMA_TYPES:
            m = item["per_type_f1_summary"][entity_type]
            lines.append(f"| {entity_type} | {m['mean']:.6f} | {m['std_ddof1']:.6f} | {m['range_max_minus_min']:.6f} |")
        lines.extend(["", "### Auxiliary metrics mean / sample std", "", "| Metric | Mean | Std | Range |", "|---|---:|---:|---:|"])
        for metric_name, m in item["auxiliary_summary"].items():
            lines.append(f"| {metric_name} | {m['mean']:.6f} | {m['std_ddof1']:.6f} | {m['range_max_minus_min']:.6f} |")
        lines.extend(["", f"Micro F1 max–min difference: `{item['max_min_difference']['micro_f1']:.6f}`.", ""])
    lines.extend(["## Run completeness and audits", ""])
    for run in summary["runs"]:
        lines.append(f"- Seed {run['seed']}: train/dev/test `{run['train_samples']}/{run['dev_samples']}/{run['test_samples']}`, skipped `{run['train_skipped']}`, audit matches `{run['audit']['all_matches']}`, train loss `{run['mean_train_loss']:.8f}`, train time `{run['train_elapsed_seconds']:.2f}s`, dev/test eval time `{run['eval_elapsed_seconds']['dev']:.2f}s/{run['eval_elapsed_seconds']['test']:.2f}s`.")
    lines.extend(["", "The first seed's historical audit predates the per-type audit script; seeds 42 and 123 have independent micro and per-type comparisons. No seed was selected or tuned using test results."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(f"summary output directory is non-empty: {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = _build_summary()
    (OUTPUT_DIR / "multiseed_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(OUTPUT_DIR / "REPORT.md", summary)
    print(json.dumps({"status": summary["status"], "seeds": summary["seeds"], "output_dir": str(OUTPUT_DIR)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
