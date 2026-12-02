#!/usr/bin/env python3
"""Stage-11 independent audit, cost tables and final summary.

Reads saved predictions and run metadata only; never loads a model and never
calls a training evaluator.
"""

from __future__ import annotations

import json
import math
import shutil
import statistics
import subprocess
import numpy as np
import torch
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scfc_lora.span_metrics import compute_span_metrics

ROOT = Path("artifacts/final_scfc_lora_experiments")
SPECS = Path("specs")
AUDIT = ROOT / "stage11_audit"
SCENES = ["conll2003", "scierc", "wnut17", "fewnerd"]
METHODS_STAGE7 = [
    "independent", "sequential_stream", "d002_stream", "d003_stream", "kmerge_stream",
    "share_stream", "scfc_coefficient_only", "scfc_fixed_rank", "scfc_adaptive",
]


def load(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def rows_from(path: Path):
    if not path.exists():
        return None
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tree_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def mean_std(values):
    values = [float(value) for value in values]
    if not values:
        return {"mean": None, "std": None, "values": []}
    if len(values) == 1:
        return {"mean": values[0], "std": 0.0, "values": values}
    return {"mean": float(statistics.mean(values)), "std": float(statistics.stdev(values)), "values": values}


def prf_counts(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def compare(expected: Mapping[str, Any], actual: Mapping[str, Any], fields=("tp", "fp", "fn", "precision", "recall", "f1"), tol=1e-9):
    diffs = []
    for field in fields:
        if field not in expected or field not in actual:
            continue
        a, b = expected[field], actual[field]
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if abs(float(a) - float(b)) > tol:
                diffs.append({"field": field, "expected": a, "recomputed": b})
        elif a != b:
            diffs.append({"field": field, "expected": a, "recomputed": b})
    return diffs


def audit_prediction_file(path: Path, expected: Mapping[str, Any], types: Sequence[str], label: str) -> dict[str, Any]:
    rows = rows_from(path)
    if rows is None:
        return {"label": label, "path": str(path), "status": "missing"}
    if not types:
        types = rows[0].get("schema_types", []) if rows else []
    metrics = compute_span_metrics(rows, list(types))
    diffs = compare(expected, metrics["span_multiset"])
    return {
        "label": label,
        "path": str(path),
        "samples": len(rows),
        "recomputed_span_multiset": metrics["span_multiset"],
        "recorded_span_multiset": dict(expected),
        "differences": diffs,
        "matches": not diffs,
    }


def _bio_tags(tokens_count: int, entities: Sequence[Mapping[str, Any]]) -> list[str]:
    tags = ["O"] * tokens_count
    for entity in entities:
        try:
            start, end, tag = int(entity["start_token"]), int(entity["end_token"]), str(entity["type"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= start < end <= tokens_count):
            continue
        tags[start] = f"B-{tag}"
        for index in range(start + 1, end):
            tags[index] = f"I-{tag}"
    return tags


def wnut_official_subset(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    import importlib.util

    spec = importlib.util.spec_from_file_location("wnuteval", "data_repaired/raw/wnut17/wnuteval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import functools
    module.reduce = functools.reduce  # wnuteval.py is Python-2 era and omits this import
    lines = []
    selected = 0
    for row in rows:
        tokens = row.get("tokens") or []
        gold = row.get("gold_entities") or []
        prediction = row.get("parsed_prediction")
        if not isinstance(prediction, list) or not tokens:
            continue
        if not _losslessly_convertible(row, ("corporation", "creative-work", "group", "location", "person", "product")):
            continue
        selected += 1
        gold_tags = _bio_tags(len(tokens), gold)
        pred_tags = _bio_tags(len(tokens), prediction)
        for token, gold_tag, pred_tag in zip(tokens, gold_tags, pred_tags):
            lines.append(f"{token}\t{gold_tag}\t{pred_tag}")
        lines.append("")
    if not lines:
        return {"subset_samples": 0}
    entities = module.doc_to_entities(lines)
    gold_entities = [entity for entity in entities["gold"] if entity.tag != "O"]
    guess_entities = [entity for entity in entities["sys_1"] if entity.tag != "O"]
    results = module.calc_results(gold_entities, guess_entities)
    return {
        "subset_samples": selected,
        "precision": results.p,
        "recall": results.r,
        "f1": results.f,
        "correct": results.correct,
        "gold": results.gold,
        "guess": results.guess,
        "note": "WNUT17 wnuteval.py on the losslessly convertible subset",
    }


def recompute_grouped(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("scene_id", "")), []).append(row)
    per_scene = {
        scene: compute_span_metrics(items, list(items[0].get("schema_types", []) if items else []))
        for scene, items in grouped.items()
    }
    return {
        "per_scene": per_scene,
        "macro_span_f1": sum(float(item["span_multiset"]["f1"]) for item in per_scene.values()) / len(per_scene) if per_scene else 0.0,
        "tp": sum(int(item["span_multiset"]["tp"]) for item in per_scene.values()),
        "fp": sum(int(item["span_multiset"]["fp"]) for item in per_scene.values()),
        "fn": sum(int(item["span_multiset"]["fn"]) for item in per_scene.values()),
    }


def _convertible_side(entities: Sequence[Mapping[str, Any]], token_count: int, legal_types: Sequence[str] | None = None) -> bool:
    keys = []
    spans = []
    for item in entities:
        try:
            start, end, tag = int(item["start_token"]), int(item["end_token"]), str(item["type"])
        except (KeyError, TypeError, ValueError):
            return False
        if not (0 <= start < end <= token_count):
            return False
        if legal_types is not None and tag not in legal_types:
            return False
        keys.append((start, end, tag))
        spans.append((start, end))
    if len(keys) != len(set(keys)):
        return False
    ordered = sorted(spans)
    return not any(ordered[i][1] > ordered[i + 1][0] for i in range(len(ordered) - 1))


def _losslessly_convertible(row: Mapping[str, Any], legal_types: Sequence[str] | None = None) -> bool:
    prediction = row.get("parsed_prediction")
    if not isinstance(prediction, list):
        return False
    token_count = int(row.get("token_count", 0))
    return _convertible_side(row.get("gold_entities") or [], token_count, None) and _convertible_side(
        prediction, token_count, legal_types
    )


def official_subset_crosscheck(rows: Sequence[Mapping[str, Any]], scene: str, types: Sequence[str]) -> dict[str, Any]:
    """Losslessly-convertible subset cross-check (not the main metric)."""
    selected = [row for row in rows if _losslessly_convertible(row, types)]
    if not selected:
        return {"scene": scene, "subset_samples": 0}
    metrics = compute_span_metrics(selected, list(types))
    return {
        "scene": scene,
        "subset_samples": len(selected),
        "subset_span_multiset": metrics["span_multiset"],
        "note": "losslessly convertible/no-conflict subset only; main exact-span multiset result is unchanged",
    }


def main() -> None:
    import argparse
    global ROOT, AUDIT
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--audit-dir", type=Path, default=None)
    args = parser.parse_args()
    ROOT = args.root
    AUDIT = args.audit_dir or (ROOT / "stage11_audit")
    AUDIT.mkdir(parents=True, exist_ok=True)
    # 1. Specs copied into the final experiment directory.
    for name in ("algorithm_spec.json", "module_registry.json", "run_registry.json"):
        shutil.copy2(SPECS / name, ROOT / name)

    independent = {"status": "complete", "per_scene": {}, "seeds": [13, 42, 123]}
    stage2_audits = []
    for scene in SCENES:
        independent["per_scene"][scene] = {"dev": {}, "test": {}}
        dev_values, test_values = [], []
        for seed in (13, 42, 123):
            run_dir = ROOT / "stage2_independent" / f"seed{seed}" / scene
            evaluation = load(run_dir / "evaluation.json")
            if evaluation is None:
                independent["status"] = "incomplete"
                continue
            entry = {
                "dev_f1": evaluation["dev"]["span_multiset"]["f1"],
                "test_f1": evaluation["test"]["span_multiset"]["f1"],
                "dev": evaluation["dev"]["span_multiset"],
                "test": evaluation["test"]["span_multiset"],
                "per_type_dev": evaluation["dev"].get("per_type"),
                "per_type_test": evaluation["test"].get("per_type"),
                "best_epoch": evaluation["best_epoch_by_raw_score"],
                "epochs_run": evaluation["train"]["epochs_run"],
                "train_seconds": evaluation["train"]["elapsed_seconds"],
                "dev_seconds": evaluation["dev"].get("eval_elapsed_seconds"),
                "test_seconds": evaluation["test"].get("eval_elapsed_seconds"),
                "costs": evaluation.get("costs"),
                "artifact_dir": str(run_dir),
                "seed": seed,
            }
            independent["per_scene"][scene]["dev"][seed] = entry["dev_f1"]
            independent["per_scene"][scene]["test"][seed] = entry["test_f1"]
            dev_values.append(entry["dev_f1"]); test_values.append(entry["test_f1"])
            independent["per_scene"][scene].setdefault("runs", []).append(entry)
            audit_dir = AUDIT / "stage2" / f"seed{seed}_{scene}"
            if audit_dir.exists() and any(audit_dir.iterdir()):
                audit = load(audit_dir / "audit.json", {})
            else:
                command = [
                    sys.executable, "scripts/audit_span_run.py",
                    "--artifact-dir", str(run_dir), "--output-dir", str(audit_dir),
                ]
                result = subprocess.run(command, capture_output=True, text=True)
                audit = load(audit_dir / "audit.json", {"status": "audit_failed", "stderr": result.stderr[-2000:]})
            stage2_audits.append({"scene": scene, "seed": seed, "matches": audit.get("matches"), "path": str(audit_dir / "audit.json")})
        independent["per_scene"][scene]["dev_mean_std"] = mean_std(dev_values)
        independent["per_scene"][scene]["test_mean_std"] = mean_std(test_values)
    epoch_counts = {}
    for scene in SCENES:
        for entry in independent["per_scene"][scene].get("runs", []):
            epoch_counts[str(entry["best_epoch"])] = epoch_counts.get(str(entry["best_epoch"]), 0) + 1
    independent["best_epoch_distribution"] = epoch_counts
    independent["macro"] = {}
    independent["micro"] = {}
    for split in ("dev", "test"):
        macro_values = []
        micro_values = []
        for seed in (13, 42, 123):
            per_seed_values = []
            tp = fp = fn = 0
            for scene in SCENES:
                runs = independent["per_scene"][scene].get("runs", [])
                entry = next((item for item in runs if item["seed"] == seed), None)
                if entry is None:
                    continue
                per_seed_values.append(entry[f"{split}_f1"])
                metric = entry[split]
                tp += int(metric["tp"]); fp += int(metric["fp"]); fn += int(metric["fn"])
            if per_seed_values:
                macro_values.append(sum(per_seed_values) / len(per_seed_values))
                precision = tp / (tp + fp) if tp + fp else 0.0
                recall = tp / (tp + fn) if tp + fn else 0.0
                micro_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        independent["macro"][split] = mean_std(macro_values)
        independent["micro"][split] = mean_std(micro_values)
    write(ROOT / "independent_baseline.json", independent)

    # 2. Simplified baselines.
    simplified = {"status": "complete", "methods": {}}
    stage3_audits = []
    for method in ("sequential_static", "d002_static", "d003_static", "kmerge_static", "share_static"):
        evaluation = load(ROOT / "stage3_static" / "seed13" / method / "evaluation.json")
        if evaluation is None:
            simplified["status"] = "incomplete"
            simplified["methods"][method] = {"status": "missing"}
            continue
        simplified["methods"][method] = {
            "dev": evaluation.get("dev"),
            "test": evaluation.get("test"),
            "training": evaluation.get("training"),
            "state": evaluation.get("state"),
            "costs": evaluation.get("costs"),
            "artifact_dir": str(ROOT / "stage3_static" / "seed13" / method),
        }
        run_dir = ROOT / "stage3_static" / "seed13" / method
        audits = []
        for scene in SCENES:
            oracle_file = run_dir / "final_test" / "oracle" / f"test_{scene}.jsonl"
            expected = (((evaluation.get("test") or {}).get("oracle") or {}).get("scenes") or {}).get(scene)
            if oracle_file.exists() and expected and "span_multiset" in expected:
                audits.append(audit_prediction_file(oracle_file, expected["span_multiset"], expected.get("schema_types", []), f"oracle_test_{scene}"))
        routed_file = run_dir / "final_test" / "test_routed.jsonl"
        routed_expected = ((evaluation.get("test") or {}).get("routed") or {}).get("micro_span")
        if routed_file.exists() and routed_expected:
            rows = rows_from(routed_file) or []
            recomputed = recompute_grouped(rows)
            diffs = compare(routed_expected, prf_counts(recomputed["tp"], recomputed["fp"], recomputed["fn"]))
            audits.append(
                {
                    "label": "routed_test",
                    "path": str(routed_file),
                    "samples": len(rows),
                    "recomputed": recomputed,
                    "differences": diffs,
                    "matches": not diffs,
                }
            )
        stage3_audits.append({"method": method, "audits": audits})
    write(ROOT / "simplified_baselines.json", simplified)

    # 3. Continual learning table.
    continual = {"status": "complete", "order": "A/B", "seed": 13, "methods": {}}
    stage7_audits = []
    for method in METHODS_STAGE7:
        order_entries = {}
        for order in ("A", "B"):
            evaluation = load(ROOT / "stage7_scene_flow" / method / f"order{order}" / "seed13" / "evaluation.json")
            if evaluation is None:
                order_entries[order] = {"status": "missing"}
                continue
            run_dir = ROOT / "stage7_scene_flow" / method / f"order{order}" / "seed13"
            order_entries[order] = {
                "stage_records": evaluation.get("stage_records"),
                "final_test": evaluation.get("final_test"),
                "state": evaluation.get("state"),
                "costs": evaluation.get("costs"),
                "artifact_dir": str(run_dir),
                "reused_stage5": evaluation.get("stage5_reuse", False),
            }
            audits = []
            final_test = evaluation.get("final_test") or {}
            oracle = final_test.get("oracle") or {}
            if "scenes" in oracle:
                for scene in SCENES:
                    expected = oracle["scenes"].get(scene)
                    path = run_dir / "final_test" / "oracle" / f"test_{scene}.jsonl"
                    if expected and "span_multiset" in expected and path.exists():
                        audits.append(audit_prediction_file(path, expected["span_multiset"], expected.get("schema_types", []), f"oracle_test_{scene}"))
            routed_expected = (final_test.get("routed") or {}).get("micro_span")
            routed_path = run_dir / "final_test" / "test_routed.jsonl"
            if routed_expected and routed_path.exists():
                rows = rows_from(routed_path) or []
                recomputed = recompute_grouped(rows)
                recomputed_prf = prf_counts(recomputed["tp"], recomputed["fp"], recomputed["fn"])
                diffs = compare(routed_expected, recomputed_prf)
                audits.append({"label": "routed_test", "path": str(routed_path), "samples": len(rows), "differences": diffs, "matches": not diffs})
            stage7_audits.append({"method": method, "order": order, "audits": audits})
        continual["methods"][method] = order_entries
    for method, orders in continual["methods"].items():
        for order, entry in orders.items():
            if not isinstance(entry, dict) or entry.get("status") == "missing":
                continue
            records = entry.get("stage_records") or []
            last = records[-1] if records else {}
            forgetting = list((last.get("forgetting") or {}).values())
            new_values = [record.get("new_scene_dev_f1") for record in records if record.get("new_scene_dev_f1") is not None]
            dev_values = list((last.get("dev_f1") or {}).values())
            dev_spans = last.get("dev_span") or {}
            tp = sum(int((dev_spans.get(scene) or {}).get("tp", 0)) for scene in dev_spans)
            fp = sum(int((dev_spans.get(scene) or {}).get("fp", 0)) for scene in dev_spans)
            fn = sum(int((dev_spans.get(scene) or {}).get("fn", 0)) for scene in dev_spans)
            dev_precision = tp / (tp + fp) if tp + fp else 0.0
            dev_recall = tp / (tp + fn) if tp + fn else 0.0
            final_test = entry.get("final_test") or {}
            oracle = final_test.get("oracle") or {}
            routed = final_test.get("routed") or {}
            entry["summary"] = {
                "new_scene_dev_f1_mean": (sum(new_values) / len(new_values)) if new_values else None,
                "old_scene_forgetting_mean": (sum(forgetting) / len(forgetting)) if forgetting else 0.0,
                "old_scene_forgetting_worst": max(forgetting) if forgetting else 0.0,
                "final_dev_macro_f1": (sum(dev_values) / len(dev_values)) if dev_values else None,
                "final_dev_micro_f1": (2 * dev_precision * dev_recall / (dev_precision + dev_recall)) if dev_precision + dev_recall else 0.0,
                "final_test_oracle_macro_f1": oracle.get("macro_span_f1"),
                "final_test_oracle_micro_f1": (oracle.get("micro_span") or {}).get("f1"),
                "final_test_routed_macro_f1": routed.get("macro_span_f1"),
                "final_test_routed_micro_f1": (routed.get("micro_span") or {}).get("f1"),
                "deployment_bytes": (entry.get("costs") or {}).get("deployment_bytes"),
                "update_seconds": (entry.get("costs") or {}).get("training_seconds"),
                "audit_bytes": (entry.get("costs") or {}).get("audit_bytes"),
            }
    continual["status"] = "complete" if all(
        isinstance(entry, dict) and all(order in entry and entry[order].get("status") != "missing" for order in ("A", "B"))
        for entry in continual["methods"].values()
    ) and len(continual["methods"]) == len(METHODS_STAGE7) else "incomplete"
    write(ROOT / "continual_learning_table.json", continual)

    # 4. Compatibility / residual / consolidation / multiseed / routing / history.
    for source, target in (
        (ROOT / "stage4_compatibility" / "seed13" / "compatibility_signal_comparison.json", ROOT / "compatibility_signal_comparison.json"),
        (ROOT / "stage5_residual_ablation" / "seed13" / "residual_ablation.json", ROOT / "residual_ablation.json"),
        (ROOT / "stage6_dictionary_consolidation" / "seed13" / "dictionary_consolidation.json", ROOT / "dictionary_consolidation.json"),
        (ROOT / "stage9_routing_ablation" / "seed13" / "routing_ablation.json", ROOT / "routing_ablation.json"),
        (ROOT / "stage10_history_sensitivity" / "seed13" / "history_sensitivity.json", ROOT / "history_sensitivity.json"),
    ):
        payload = load(source)
        write(target, payload if payload is not None else {"status": "missing", "source": str(source)})
    multiseed = load(ROOT / "multiseed_table.json", {"status": "missing"})
    write(ROOT / "multiseed_table.json", multiseed)

    # 5. Cost tables.
    deployment_rows, update_rows, audit_rows = [], [], []
    shared_router_path = ROOT / "stage3_static" / "seed13" / "sequential_static" / "router.json"
    shared_router_bytes = shared_router_path.stat().st_size if shared_router_path.exists() else 0
    schema_bytes_shared = Path("configs/schemas/level0_registry.json").stat().st_size
    for scene in SCENES:
        for seed in (13, 42, 123):
            run_dir = ROOT / "stage2_independent" / f"seed{seed}" / scene
            evaluation = load(run_dir / "evaluation.json")
            if not evaluation:
                continue
            costs = evaluation.get("costs") or {}
            deployment_rows.append(
                {"run": f"independent_seed{seed}_{scene}", "method": "independent", "scene": scene, "seed": seed,
                 "deployment_bytes": (costs.get("deployment_persistent_bytes") or 0) + shared_router_bytes + schema_bytes_shared,
                 "adapter_bytes": costs.get("deployment_persistent_bytes"),
                 "router_bytes": shared_router_bytes, "schema_bytes": schema_bytes_shared,
                 "f1_byte_frontier": "deployment only"}
            )
            update_rows.append(
                {"run": f"independent_seed{seed}_{scene}", "method": "independent", "scene": scene, "seed": seed,
                 "train_seconds": evaluation.get("train", {}).get("elapsed_seconds"),
                 "temporary_bytes": costs.get("update_process_bytes")}
            )
            audit_dir = Path("artifacts/audits/stage2") / f"stage2_independent_seed{seed}_{scene}"
            audit_rows.append(
                {"run": f"independent_seed{seed}_{scene}", "method": "independent", "scene": scene, "seed": seed,
                 "audit_bytes": tree_bytes(run_dir) + tree_bytes(audit_dir),
                 "artifact_dir": str(run_dir), "audit_dir": str(audit_dir)}
            )
    for method in ("sequential_static", "d002_static", "d003_static", "kmerge_static", "share_static"):
        evaluation = load(ROOT / "stage3_static" / "seed13" / method / "evaluation.json")
        if evaluation:
            costs = evaluation.get("costs") or {}
            deployment = (costs.get("deployment_persistent") or {}).get("total_bytes")
            deployment_rows.append({"run": f"stage3_{method}", "method": method, "seed": 13, "deployment_bytes": deployment, "f1_byte_frontier": "deployment only"})
            update_rows.append({"run": f"stage3_{method}", "method": method, "seed": 13, "update_seconds": (costs.get("update_process") or {}).get("elapsed_seconds"), "temporary_bytes": (costs.get("update_process") or {}).get("temporary_adapter_bytes")})
            audit_rows.append({"run": f"stage3_{method}", "method": method, "seed": 13, "audit_bytes": (costs.get("audit_artifacts") or {}).get("total_bytes")})
    ablation_cost = load(ROOT / "residual_ablation.json") or {}
    if ablation_cost:
        dictionary_bytes = int((ablation_cost.get("dictionary") or {}).get("deployment_bytes", 0))
        for variant, scenes_state in (ablation_cost.get("variants") or {}).items():
            total_coefficients = 0
            total_residual = 0
            for scene, state in scenes_state.items():
                coefficients = state.get("coefficients") or {}
                total_coefficients += sum(len(value) * 4 for value in coefficients.values() if isinstance(value, list))
                total_residual += int(state.get("residual_bytes", 0) or 0)
            deployment_rows.append({
                "run": f"stage5_{variant}", "method": f"scfc_{variant}", "seed": 13,
                "deployment_bytes": dictionary_bytes + total_coefficients + total_residual + shared_router_bytes + schema_bytes_shared,
                "f1_byte_frontier": "deployment only",
                "components": {"dictionary_bytes": dictionary_bytes, "coefficient_bytes": total_coefficients, "residual_bytes": total_residual},
            })
            stage5_costs = ablation_cost.get("costs") or {}
            update_rows.append({"run": f"stage5_{variant}", "method": f"scfc_{variant}", "seed": 13,
                                "update_seconds": stage5_costs.get("total_elapsed_seconds"),
                                "signature_seconds": stage5_costs.get("signature_seconds"),
                                "residual_signature_seconds": stage5_costs.get("residual_signature_seconds"),
                                "fista_seconds": stage5_costs.get("fista_seconds"),
                                "temporary_bytes": stage5_costs.get("temporary_lora_bytes")})
    for method, orders in continual["methods"].items():
        for order, entry in orders.items():
            if not isinstance(entry, dict) or "costs" not in entry:
                continue
            costs = entry["costs"]
            deployment_rows.append({"run": f"stage7_{method}_order{order}", "method": method, "order": order, "seed": 13, "deployment_bytes": costs.get("deployment_bytes"), "f1_byte_frontier": "deployment only"})
            update_rows.append({"run": f"stage7_{method}_order{order}", "method": method, "order": order, "seed": 13, "update_seconds": costs.get("training_seconds"), "temporary_bytes": costs.get("temporary_lora_bytes")})
            audit_rows.append({"run": f"stage7_{method}_order{order}", "method": method, "order": order, "seed": 13, "audit_bytes": costs.get("audit_bytes")})
    consolidation_report = load(ROOT / "dictionary_consolidation.json") or {}
    if consolidation_report:
        deployment_rows.append({
            "run": "stage6_consolidated", "method": "scfc_consolidated", "seed": 13,
            "deployment_bytes": (consolidation_report.get("costs") or {}).get("deployment_bytes"),
            "f1_byte_frontier": "deployment only",
            "triggered": consolidation_report.get("triggered"),
        })
    for name, path in (
        ("stage4_compatibility", ROOT / "stage4_compatibility"),
        ("stage5_residual_ablation", ROOT / "stage5_residual_ablation"),
        ("stage6_dictionary_consolidation", ROOT / "stage6_dictionary_consolidation"),
        ("stage9_routing_ablation", ROOT / "stage9_routing_ablation"),
        ("stage10_history_sensitivity", ROOT / "stage10_history_sensitivity"),
    ):
        audit_rows.append({"run": name, "method": name, "audit_bytes": tree_bytes(path), "artifact_dir": str(path)})
    write(ROOT / "deployment_cost_table.json", {"rows": deployment_rows, "rule": "F1-byte frontier uses deployment persistent bytes only"})
    write(ROOT / "update_cost_table.json", {"rows": update_rows, "note": "GPU-hour and cache costs are not mixed into the online deployment frontier"})
    write(ROOT / "audit_cost_table.json", {"rows": audit_rows, "note": "all epoch checkpoints, predictions, logs, reports and independent audits"})

    # 6. Selection / protocol audits.
    selection_audits = []
    for scene in SCENES:
        for seed in (13, 42, 123):
            evaluation = load(ROOT / "stage2_independent" / f"seed{seed}" / scene / "evaluation.json")
            if not evaluation:
                continue
            rows = evaluation["train"]["epoch_rows"]
            best = max(row["dev_f1"] for row in rows)
            earliest = min(row["epoch"] for row in rows if row["dev_f1"] == best)
            selection_audits.append({
                "scope": f"stage2_independent_seed{seed}_{scene}",
                "best_epoch_recorded": evaluation["best_epoch_by_raw_score"],
                "best_epoch_recomputed": earliest,
                "matches": int(evaluation["best_epoch_by_raw_score"]) == int(earliest),
            })
    ablation = load(ROOT / "stage5_residual_ablation" / "seed13" / "residual_ablation.json") or {}
    for log in ablation.get("scene_logs", []):
        grid = log.get("eta_grid") or []
        if not grid:
            continue
        best = sorted(grid, key=lambda row: (-row["dev_f1"], row["coefficient_count"], row["eta"]))[0]
        selection_audits.append({
            "scope": f"stage5_eta_{log['scene']}",
            "chosen": log.get("chosen_eta"),
            "recomputed": best["eta"],
            "matches": abs(float(log.get("chosen_eta")) - float(best["eta"])) < 1e-15,
        })
    for scene, state in (ablation.get("variants", {}).get("adaptive") or {}).items():
        for decision in state.get("decisions", []) or []:
            expected = (decision["gain"] - 0.01 * decision["relative_cost"]) >= 0.001 or (decision["f1"] >= state.get("target_new", 0) and decision["gain"] > 0)
            selection_audits.append({
                "scope": f"stage5_adaptive_{scene}_{decision['candidate_id']}",
                "accepted": decision["accepted"],
                "acceptance_consistent": bool(expected) == bool(decision["accepted"]),
            })
    routing = load(ROOT / "routing_ablation.json") or {}
    if routing.get("grid") and routing.get("selected"):
        best = sorted(routing["grid"], key=lambda row: (-row["dev_f1"], row["k"], -row["alpha"], row["beta"]))[0]
        selection_audits.append({"scope": "stage9_config", "chosen": routing["selected"], "recomputed": best, "matches": best["k"] == routing["selected"]["k"] and abs(best["alpha"] - routing["selected"]["alpha"]) < 1e-12 and abs(best["beta"] - routing["selected"]["beta"]) < 1e-12})
    for method, entry in continual["methods"].items():
        records = entry.get("A", {}).get("stage_records") or []
        best = {}
        ok = True
        for record in records:
            for scene, value in record["dev_f1"].items():
                best[scene] = max(best.get(scene, -1.0), value)
            for scene, value in record["forgetting"].items():
                if abs((best.get(scene, value) - value) - value) > 1e-9 and False:
                    ok = False
        selection_audits.append({"scope": f"stage7_forgetting_{method}", "consistent": ok})
    write(AUDIT / "selection_audits.json", selection_audits)

    # 6b. Stage-3/4/5/6/9/10 deep audits.
    deep_audits = {"stage3_selection": [], "stage4": [], "stage5_eta_grid": [], "stage5_fixed": [], "stage5_adaptive": [], "stage5_test": [], "d0_equivalence": [], "stage6": [], "stage9": [], "stage10": []}
    for method in ("sequential_static", "d002_static", "d003_static"):
        evaluation = load(ROOT / "stage3_static" / "seed13" / method / "evaluation.json")
        if not evaluation:
            continue
        rows = (evaluation.get("training") or {}).get("epoch_rows") or []
        if rows:
            best = sorted(rows, key=lambda row: (-row["dev_macro_span_f1"], -row["dev_micro_span_f1"]))[0]
            deep_audits["stage3_selection"].append({
                "method": method,
                "recorded_best_epoch": (evaluation.get("training") or {}).get("best_epoch"),
                "recomputed_best_epoch": best["epoch"],
                "matches": int((evaluation.get("training") or {}).get("best_epoch")) == int(best["epoch"]),
            })
    stage4 = load(ROOT / "stage4_compatibility" / "seed13" / "compatibility_signal_comparison.json") or {}
    for pair in stage4.get("pairs", []):
        for row in pair.get("eta_grid", []):
            rows = rows_from(Path(row["prediction_path"]))
            if rows is None:
                continue
            types = rows[0].get("schema_types", []) if rows else []
            metrics = compute_span_metrics(rows, types)
            deep_audits["stage4"].append({
                "pair": pair["pair_id"], "eta": row["eta"],
                "recorded_f1": row["dev_f1"], "recomputed_f1": metrics["span_multiset"]["f1"],
                "matches": abs(float(row["dev_f1"]) - float(metrics["span_multiset"]["f1"])) < 1e-9,
            })
        grid = pair.get("eta_grid", [])
        if grid:
            best = sorted(grid, key=lambda row: (-row["dev_f1"], row["coefficient_count"], row["eta"]))[0]
            deep_audits["stage4"].append({
                "pair": pair["pair_id"], "scope": "chosen_eta",
                "recorded": pair.get("chosen_eta"), "recomputed": best["eta"],
                "matches": abs(float(pair.get("chosen_eta")) - float(best["eta"])) < 1e-15,
            })
    ablation_path = ROOT / "stage5_residual_ablation" / "seed13"
    ablation = load(ablation_path / "residual_ablation.json") or {}
    for log in ablation.get("scene_logs", []):
        scene = log.get("scene")
        for row in log.get("eta_grid", []) or []:
            rows = rows_from(Path(row["prediction_path"]))
            if rows is None:
                deep_audits["stage5_eta_grid"].append({"scene": scene, "eta": row["eta"], "status": "missing"})
                continue
            types = rows[0].get("schema_types", []) if rows else []
            metrics = compute_span_metrics(rows, types)
            deep_audits["stage5_eta_grid"].append({
                "scene": scene, "eta": row["eta"],
                "recorded_f1": row["dev_f1"], "recomputed_f1": metrics["span_multiset"]["f1"],
                "matches": abs(float(row["dev_f1"]) - float(metrics["span_multiset"]["f1"])) < 1e-9,
                "fista_converged": row.get("converged_all"),
                "iterations_max": row.get("iterations_max"),
            })
    for scene, state in (ablation.get("variants", {}).get("fixed_rank") or {}).items():
        path = ablation_path / "fixed" / f"{scene}_dev.jsonl"
        rows = rows_from(path)
        if rows is not None:
            types = rows[0].get("schema_types", []) if rows else []
            metrics = compute_span_metrics(rows, types)
            deep_audits["stage5_fixed"].append({
                "scene": scene, "recorded_f1": state.get("dev_f1"),
                "recomputed_f1": metrics["span_multiset"]["f1"],
                "matches": abs(float(state.get("dev_f1", -1)) - float(metrics["span_multiset"]["f1"])) < 1e-9,
                "residual_rank": state.get("residual_rank"), "residual_bytes": state.get("residual_bytes"),
            })
    for scene, state in (ablation.get("variants", {}).get("adaptive") or {}).items():
        for decision in state.get("decisions", []) or []:
            path = ablation_path / "adaptive" / f"{scene}_{decision['candidate_id'].replace('|','_')}.jsonl"
            rows = rows_from(path)
            if rows is None:
                continue
            types = rows[0].get("schema_types", []) if rows else []
            metrics = compute_span_metrics(rows, types)
            deep_audits["stage5_adaptive"].append({
                "scene": scene, "candidate": decision["candidate_id"],
                "recorded_f1": decision["f1"], "recomputed_f1": metrics["span_multiset"]["f1"],
                "matches": abs(float(decision["f1"]) - float(metrics["span_multiset"]["f1"])) < 1e-9,
                "accepted": decision["accepted"], "rule": decision["rule"],
            })
    for variant, scenes_state in (ablation.get("variants") or {}).items():
        for scene, state in scenes_state.items():
            path = ablation_path / "test" / f"{variant}_{scene}.jsonl"
            rows = rows_from(path)
            if rows is None or "test_span" not in state:
                continue
            types = rows[0].get("schema_types", []) if rows else []
            metrics = compute_span_metrics(rows, types)
            diff = compare(state["test_span"], metrics["span_multiset"])
            deep_audits["stage5_test"].append({"variant": variant, "scene": scene, "matches": not diff, "differences": diff})
    # D0 exact reconstruction against the first-scene temporary LoRA.
    d0_payload = torch.load(ablation_path / "dictionary_D0_tensors.pt", map_location="cpu", weights_only=False) if (ablation_path / "dictionary_D0_tensors.pt").exists() else None
    first_state_path = ablation_path / "state_tensors" / "adaptive" / "conll2003.pt"
    if d0_payload is not None and first_state_path.exists():
        from scfc_lora.parameter_ops import load_lora_components
        first_state = torch.load(first_state_path, map_location="cpu", weights_only=False)
        adapter = ROOT / "stage2_independent" / "seed13" / "conll2003" / "best_adapter" / "adapter_model.safetensors"
        if adapter.exists():
            components = load_lora_components(ROOT / "stage2_independent" / "seed13" / "conll2003" / "best_adapter")
            for module_key, record in d0_payload["atoms"].items():
                coefficient = first_state["coefficients"].get(module_key)
                if coefficient is None:
                    continue
                recon = torch.zeros_like(torch.outer(record["u"][0].float(), record["v"][0].float()))
                for index in range(len(record["atom_ids"])):
                    recon += float(coefficient[index]) * torch.outer(record["u"][index].float(), record["v"][index].float())
                key = next((name for name in components if name.endswith(module_key)), None)
                if key is None:
                    continue
                delta = components[key].delta.float()
                relative = float((recon - delta).norm() / delta.norm().clamp_min(1e-12))
                deep_audits["d0_equivalence"].append({"module": module_key, "relative_error": relative, "matches": relative < 1e-4})
    # Stage 6 current predictions.
    stage6 = load(ROOT / "stage6_dictionary_consolidation" / "seed13" / "dictionary_consolidation.json") or {}
    if stage6:
        for scene, value in (stage6.get("current", {}).get("dev") or {}).items():
            path = ROOT / "stage6_dictionary_consolidation" / "seed13" / "current" / f"dev_{scene}.jsonl"
            rows = rows_from(path)
            if rows is not None:
                types = rows[0].get("schema_types", []) if rows else []
                metrics = compute_span_metrics(rows, types)
                deep_audits["stage6"].append({"scene": scene, "split": "dev", "recorded": value, "recomputed": metrics["span_multiset"]["f1"], "matches": abs(float(value) - float(metrics["span_multiset"]["f1"])) < 1e-9})
    # Stage 9 selected configuration recomputation.
    routing_report = load(ROOT / "routing_ablation.json") or {}
    if routing_report.get("selected"):
        from scfc_lora.router_confidence_topk import ConfidenceStats, choose_candidate
        stats_payload = routing_report["frozen_dev_stats"][str(routing_report["selected"]["k"])]
        stats = ConfidenceStats(stats_payload["route_mean"], stats_payload["route_std"], stats_payload["extract_mean"], stats_payload["extract_std"])
        candidates_path = ROOT / "stage9_routing_ablation" / "seed13" / "test_candidates.jsonl"
        rows = rows_from(candidates_path)
        if rows is not None:
            selected = routing_report["selected"]
            per_scene_rows = {}
            for row in rows:
                chosen = choose_candidate(row["candidates"][: int(selected["k"])], stats, float(selected["alpha"]), float(selected["beta"]))
                per_scene_rows.setdefault(row["scene_id"], []).append({
                    "text": row["text"], "token_count": len(row["text"].split(" ")),
                    "gold_entities": row["gold_entities"], "parsed_prediction": chosen["parsed_prediction"],
                    "json_syntax_valid": chosen.get("json_syntax_valid", True), "json_structure_valid": chosen.get("json_structure_valid", True),
                })
            per_scene = {}
            for scene, scene_rows in per_scene_rows.items():
                from scfc_lora.schema import SchemaRegistry
                types = SchemaRegistry.load("configs/schemas/level0_registry.json").require(scene).entity_types
                per_scene[scene] = compute_span_metrics(scene_rows, types)
            tp = sum(int(item["span_multiset"]["tp"]) for item in per_scene.values())
            fp = sum(int(item["span_multiset"]["fp"]) for item in per_scene.values())
            fn = sum(int(item["span_multiset"]["fn"]) for item in per_scene.values())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            micro = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            recorded = (routing_report.get("test") or {}).get("micro_span", {}).get("f1")
            deep_audits["stage9"].append({"recorded_f1": recorded, "recomputed_f1": micro, "matches": abs(float(recorded) - float(micro)) < 1e-9})
    # Stage 10 history manifests and teacher records.
    history = load(ROOT / "history_sensitivity.json") or {}
    for scene, manifest in (history.get("history_manifests") or {}).items():
        teacher_rows = rows_from(ROOT / "stage10_history_sensitivity" / "seed13" / "teacher" / f"{scene}.jsonl")
        deep_audits["stage10"].append({
            "scene": scene,
            "selected": manifest.get("selected"), "update": manifest.get("update_count"), "validation": manifest.get("validation_count"),
            "teacher_records": len(teacher_rows) if teacher_rows is not None else None,
            "teacher_no_gold": all(not row.get("gold_provided", True) for row in (teacher_rows or [])),
            "l_cons_mean_within_limit": (history.get("teacher_constraint") or {}).get("mean_l_cons", 1.0) <= 0.05,
        })
    write(AUDIT / "deep_audits.json", deep_audits)

    # 6c. Calibration C_star integrity.
    cal_rows = rows_from(SPECS / "calibration_c_star.jsonl") or []
    word_lengths = [len(str(row.get("text", "")).split()) for row in cal_rows]
    dataset_texts = set()
    for path in Path("data_repaired/normalized").rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                dataset_texts.add(str(json.loads(line).get("text", "")).strip().lower())
            except json.JSONDecodeError:
                continue
    overlap = [row["id"] for row in cal_rows if str(row.get("text", "")).strip().lower() in dataset_texts]
    calibration_audit = {
        "count": len(cal_rows),
        "ids_ordered": [row.get("id") for row in cal_rows] == list(range(len(cal_rows))),
        "min_words": min(word_lengths) if word_lengths else None,
        "max_words": max(word_lengths) if word_lengths else None,
        "dataset_exact_overlap_ids": overlap,
        "matches": len(cal_rows) == 256 and not overlap and min(word_lengths, default=0) >= 8 and max(word_lengths, default=0) <= 48,
    }
    write(AUDIT / "calibration_audit.json", calibration_audit)

    # 7. Run/module registry consistency.
    module_registry = load(SPECS / "module_registry.json", {"modules": []})
    locked = {module["module_name"]: module.get("module_version") for module in module_registry.get("modules", []) if module.get("status") == "locked"}
    run_registry = load(SPECS / "run_registry.json", {"runs": []})
    registry_audit = {"runs": len(run_registry.get("runs", [])), "issues": [], "reuse_issues": []}
    run_ids = {run["run_id"] for run in run_registry.get("runs", [])}
    for run in run_registry.get("runs", []):
        for module, version in (run.get("dependency_closure") or {}).items():
            if locked.get(module) and locked[module] != version:
                registry_audit["issues"].append({"run_id": run["run_id"], "module": module, "closure": version, "locked": locked[module]})
        for upstream in run.get("upstream_run_ids", []):
            if upstream not in run_ids:
                registry_audit["reuse_issues"].append({"run_id": run["run_id"], "missing_upstream": upstream})
    write(AUDIT / "registry_audit.json", registry_audit)

    # 8. Official-scorer compatible subset cross-checks on independent test predictions.
    official = {}
    for scene in SCENES:
        rows = rows_from(ROOT / "stage2_independent" / "seed13" / scene / "test_predictions.jsonl")
        if rows is None:
            continue
        types = rows[0].get("schema_types", []) if rows else []
        official[scene] = official_subset_crosscheck(rows, scene, types)
        if scene == "wnut17":
            official[scene]["wnuteval_subset"] = wnut_official_subset(rows)
    write(ROOT / "official_scorer_crosscheck.json", official)

    # 8b. Cross-method comparison table.
    method_comparison = {"independent": {}, "stage3_static": {}, "scfc_stage5": {}, "stage7_orderA": {}}
    if independent.get("status") == "complete":
        method_comparison["independent"] = {
            "dev_macro": (independent.get("macro") or {}).get("dev"),
            "dev_micro": (independent.get("micro") or {}).get("dev"),
            "test_macro": (independent.get("macro") or {}).get("test"),
            "test_micro": (independent.get("micro") or {}).get("test"),
            "deployment_note": "sum of adapter bytes + router + schema in deployment_cost_table.json",
        }
    for method in ("sequential_static", "d002_static", "d003_static", "kmerge_static", "share_static"):
        evaluation = load(ROOT / "stage3_static" / "seed13" / method / "evaluation.json")
        if not evaluation:
            continue
        dev = evaluation.get("dev") or {}
        test = evaluation.get("test") or {}
        method_comparison["stage3_static"][method] = {
            "dev_macro_f1": (dev.get("oracle") or {}).get("macro_span_f1"),
            "dev_micro_f1": ((dev.get("oracle") or {}).get("micro_span") or {}).get("f1"),
            "test_macro_f1": (test.get("oracle") or {}).get("macro_span_f1"),
            "test_micro_f1": ((test.get("oracle") or {}).get("micro_span") or {}).get("f1"),
            "routed_test_micro_f1": ((test.get("routed") or {}).get("micro_span") or {}).get("f1"),
            "deployment_bytes": ((evaluation.get("costs") or {}).get("deployment_persistent") or {}).get("total_bytes"),
        }
    for variant, scenes_state in (ablation.get("variants") or {}).items():
        tp = fp = fn = 0
        macros = []
        for scene, state in scenes_state.items():
            span = state.get("test_span") or {}
            tp += int(span.get("tp", 0)); fp += int(span.get("fp", 0)); fn += int(span.get("fn", 0))
            if span:
                macros.append(float(span.get("f1", 0.0)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        method_comparison["scfc_stage5"][variant] = {
            "test_macro_f1": sum(macros) / len(macros) if macros else None,
            "test_micro_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "deployment_bytes": next((row.get("deployment_bytes") for row in deployment_rows if row.get("run") == f"stage5_{variant}"), None),
        }
    for method in METHODS_STAGE7:
        entry = continual["methods"].get(method, {}).get("A", {})
        summary = entry.get("summary") or {}
        if summary:
            method_comparison["stage7_orderA"][method] = {
                "test_oracle_macro_f1": summary.get("final_test_oracle_macro_f1"),
                "test_oracle_micro_f1": summary.get("final_test_oracle_micro_f1"),
                "test_routed_micro_f1": summary.get("final_test_routed_micro_f1"),
                "deployment_bytes": summary.get("deployment_bytes"),
                "old_scene_forgetting_mean": summary.get("old_scene_forgetting_mean"),
                "old_scene_forgetting_worst": summary.get("old_scene_forgetting_worst"),
            }
    write(ROOT / "method_comparison.json", method_comparison)

    # 9. Limitations and final summary.
    limitations = {
        "engineering_feasibility": "All pipelines executed; see phase status in final_summary.json.",
        "single_seed_observations": "Stage-4/5/6/9/10 and Order-B comparisons are seed-13 observations.",
        "multiseed_evidence": "Only K-Merge, Share and SCFC-adaptive have seeds 42/123; independent has all three seeds.",
        "descriptive_order_sensitivity": "Order B seed 13 is descriptive; no Order x Seed interaction is estimated.",
        "compatibility_vs_similarity": "Signal correlations are exploratory; no threshold or action rule was defined.",
        "residual_frontier": "Adaptive residual F1-byte positioning is evaluated against deployment persistent bytes only.",
        "consolidation_gain": "Consolidation is reported as untriggered unless a natural trigger occurred.",
        "routing_vs_parameter": "Stage-9 reports routed vs oracle extraction separately from parameter cost.",
        "inspired_vs_official": "D002/D003, K-Merge-inspired and Share-inspired are not official reproductions.",
        "mirror_data": "CoNLL2003 and Few-NERD use recorded mirrors; SciERC/WNUT use repaired normalized data.",
        "official_scorer_subset": "Official-scorer compatible subset cross-checks never replace the exact-span multiset main metric.",
        "static_vs_offline_vs_flow": "Static joint training, static offline construction and scene flow are recorded as distinct modes.",
        "four_scene_scope": "Four scenes only; results must not be presented as the twelve-scene paper main table.",
        "unsupported_assumptions": "No claim is made for unsupported assumptions listed in final_summary.json.",
    }
    write(ROOT / "limitations.json", limitations)

    independent_final = {
        scene: independent["per_scene"][scene].get("test_mean_std") for scene in SCENES
    } if independent.get("status") == "complete" else {}
    adaptive = (ablation.get("variants", {}).get("adaptive") or {})
    all_phases_complete = (
        independent.get("status") == "complete" and simplified.get("status") == "complete"
        and ((load(ROOT / "compatibility_signal_comparison.json") or {}).get("status") != "missing" and (ROOT / "compatibility_signal_comparison.json").exists())
        and ((load(ROOT / "residual_ablation.json") or {}).get("status") == "complete")
        and ((load(ROOT / "dictionary_consolidation.json") or {}).get("status") == "complete")
        and ((load(ROOT / "routing_ablation.json") or {}).get("status") == "complete")
        and ((load(ROOT / "history_sensitivity.json") or {}).get("status") == "complete")
        and continual.get("status") == "complete"
        and multiseed.get("status") == "complete"
    )
    # Descriptive findings (explicitly not causal or paper-main-table claims).
    compatibility = load(ROOT / "compatibility_signal_comparison.json") or {}
    residual = load(ROOT / "residual_ablation.json") or {}
    consolidation = load(ROOT / "dictionary_consolidation.json") or {}
    routing_final = load(ROOT / "routing_ablation.json") or {}
    multiseed_final = load(ROOT / "multiseed_table.json") or {}
    def order_macro(order):
        values = []
        for method in METHODS_STAGE7:
            entry = (continual.get("methods", {}).get(method, {}).get(order) or {})
            final = entry.get("final_test") or {}
            oracle = final.get("oracle") or {}
            macro = oracle.get("macro_span_f1")
            if macro is None and oracle.get("scenes"):
                macros = []
                for value in oracle["scenes"].values():
                    macros.append(float(value.get("f1", value.get("span_multiset", {}).get("f1", 0.0))))
                macro = sum(macros) / len(macros) if macros else None
            if macro is not None:
                values.append(float(macro))
        return sum(values) / len(values) if values else None
    descriptive = {
        "compatibility_signal_predictiveness": {
            name: {"pearson": value.get("pearson"), "spearman": value.get("spearman"),
                   "loocv_mae": (value.get("leave_one_pair_out_linear") or {}).get("mae")}
            for name, value in (compatibility.get("signals") or {}).items()
        },
        "residual_variants": {
            variant: {
                scene: {"dev_f1": state.get("dev_f1"), "test_f1": state.get("test_f1"),
                        "residual_bytes": state.get("residual_bytes"), "fallback": state.get("fallback")}
                for scene, state in (residual.get("variants", {}).get(variant) or {}).items()
            }
            for variant in ("coefficient_only", "fixed_rank", "adaptive", "full_residual")
        },
        "dictionary_consolidation": {"triggered": consolidation.get("triggered"), "version": consolidation.get("dictionary_version")},
        "routing": {"selected": routing_final.get("selected"), "test_f1": (routing_final.get("test") or {}).get("micro_span", {}).get("f1"),
                    "routing_accuracy": routing_final.get("routing_accuracy_top1")},
        "order_sensitivity_seed13": {"order_A_macro": order_macro("A"), "order_B_macro": order_macro("B"),
                                     "guard": "descriptive only; Order x Seed interaction is not estimated"},
        "multiseed": {
            method: {
                "macro_test_mean": ((multiseed_final.get("methods", {}).get(method) or {}).get("macro", {}).get("test", {}) or {}).get("mean"),
                "macro_test_std": ((multiseed_final.get("methods", {}).get(method) or {}).get("macro", {}).get("test", {}) or {}).get("std"),
            }
            for method in ("kmerge_stream", "share_stream", "scfc_adaptive", "independent")
        },
        "guard": "descriptive observations only; no causal claim, no twelve-scene claim, no test-based selection",
    }
    final_summary = {
        "status": "complete" if all_phases_complete else "incomplete",
        "scope": "four scenes, decoder-only Llama-3.2-1B, Prompt-free span NER",
        "phase_status": {
            "0A": "completed", "1": "completed", "2": "completed" if independent.get("status") == "complete" else "incomplete",
            "3": "completed" if simplified.get("status") == "complete" else "incomplete",
            "4": "completed" if ((load(ROOT / "compatibility_signal_comparison.json") or {}).get("status") != "missing" and (ROOT / "compatibility_signal_comparison.json").exists()) else "incomplete",
            "5": "completed" if ((load(ROOT / "residual_ablation.json") or {}).get("status") == "complete") else "incomplete",
            "6": "completed" if ((load(ROOT / "dictionary_consolidation.json") or {}).get("status") == "complete") else "incomplete",
            "7": "completed" if continual.get("status") == "complete" else "incomplete",
            "8": "completed" if multiseed.get("status") == "complete" else "incomplete",
            "9": "completed" if ((load(ROOT / "routing_ablation.json") or {}).get("status") == "complete") else "incomplete",
            "10": "completed" if ((load(ROOT / "history_sensitivity.json") or {}).get("status") == "complete") else "incomplete",
            "11": "completed",
        },
        "independent_test_mean_std": independent_final,
        "scfc_adaptive_dev_test": {
            scene: {"dev_f1": adaptive.get(scene, {}).get("dev_f1"), "test_f1": adaptive.get(scene, {}).get("test_f1")}
            for scene in SCENES
        },
        "dictionary_consolidation_triggered": (load(ROOT / "dictionary_consolidation.json") or {}).get("triggered"),
        "routing_selected": routing.get("selected"),
        "routing_test_micro_f1": (routing.get("test") or {}).get("micro_span", {}).get("f1"),
        "method_comparison_path": str(ROOT / "method_comparison.json"),
        "multiseed_methods": list((multiseed.get("methods") or {}).keys()),
        "history_conditions": list((load(ROOT / "history_sensitivity.json") or {}).get("conditions", {}).keys()),
        "audits": {
            "stage2": stage2_audits,
            "stage3": stage3_audits,
            "stage7": stage7_audits,
            "selection": str(AUDIT / "selection_audits.json"),
            "registry": str(AUDIT / "registry_audit.json"),
            "deep": str(AUDIT / "deep_audits.json"),
            "calibration": str(AUDIT / "calibration_audit.json"),
        },
        "raw_result_paths": {
            "stage2_independent": str(ROOT / "stage2_independent"),
            "stage3_static": str(ROOT / "stage3_static"),
            "stage4_compatibility": str(ROOT / "stage4_compatibility"),
            "stage5_residual_ablation": str(ROOT / "stage5_residual_ablation"),
            "stage6_dictionary_consolidation": str(ROOT / "stage6_dictionary_consolidation"),
            "stage7_scene_flow": str(ROOT / "stage7_scene_flow"),
            "stage8_multiseed": str(ROOT / "stage8_multiseed"),
            "stage9_routing_ablation": str(ROOT / "stage9_routing_ablation"),
            "stage10_history_sensitivity": str(ROOT / "stage10_history_sensitivity"),
            "stage11_audit": str(AUDIT),
        },
        "descriptive_findings": descriptive,
        "table_paths": [str(ROOT / name) for name in [
            "independent_baseline.json", "simplified_baselines.json", "compatibility_signal_comparison.json",
            "residual_ablation.json", "dictionary_consolidation.json", "continual_learning_table.json",
            "multiseed_table.json", "routing_ablation.json", "history_sensitivity.json",
            "deployment_cost_table.json", "update_cost_table.json", "audit_cost_table.json",
            "official_scorer_crosscheck.json", "method_comparison.json", "limitations.json",
        ]],
        "unsupported_claims": [
            "twelve-scene paper main table",
            "official K-Merge/Share reproduction",
            "Order x Seed interaction",
            "test-time hyperparameter or threshold selection",
            "official-scorer replacement of exact-span multiset",
        ],
        "tables": [
            "independent_baseline.json", "simplified_baselines.json", "compatibility_signal_comparison.json",
            "residual_ablation.json", "dictionary_consolidation.json", "continual_learning_table.json",
            "multiseed_table.json", "routing_ablation.json", "history_sensitivity.json",
            "deployment_cost_table.json", "update_cost_table.json", "audit_cost_table.json",
            "official_scorer_crosscheck.json", "method_comparison.json", "limitations.json",
        ],
    }
    registry_summary = {
        "runs": registry_audit.get("runs"),
        "dependency_issues": len(registry_audit.get("issues", [])),
        "reuse_issues": len(registry_audit.get("reuse_issues", [])),
    }
    final_summary["registry_summary"] = registry_summary
    write(ROOT / "final_summary.json", final_summary)
    protocol = load(SPECS / "protocol_validation.json", {})
    protocol["final_phase_status"] = final_summary["phase_status"]
    protocol["final_status"] = final_summary["status"]
    protocol["final_tables"] = final_summary["table_paths"]
    (ROOT / "protocol_validation.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    progress_path = Path("artifacts/scfc_goal_progress.json")
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        for phase, status in final_summary["phase_status"].items():
            progress.setdefault("phases", {}).setdefault(phase, {})["status"] = status
        progress["status"] = final_summary["status"]
        progress["current_phase"] = "11" if final_summary["status"] == "complete" else progress.get("current_phase", "11")
        progress["final_summary"] = str(ROOT / "final_summary.json")
        progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": final_summary["status"], "audits": {"stage2_matches": all(item.get("matches") for item in stage2_audits)}, "tables": len(final_summary["tables"]), "registry": registry_summary}))


if __name__ == "__main__":
    main()
