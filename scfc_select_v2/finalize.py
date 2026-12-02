"""Phase-8 independent audit of saved runs and final table generation."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from scfc_lora.evaluation_engine import aggregate_metrics
from scfc_lora.span_metrics import compute_span_metrics

from .evaluate import scene_types
from .lora_io import adapter_weight_bytes
from .paths import FINAL_DIR, RUNS_DIR, append_run_event, write_json


def _rows(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _compare(recorded: Mapping[str, Any], recomputed: Mapping[str, Any]) -> dict[str, Any]:
    keys = ["span_multiset", "entity_set", "per_type", "invalid_entity_count",
            "json_syntax_valid_rate", "json_structure_valid_rate", "schema_type_legal_rate"]
    differences = []
    for key in keys:
        if key in recorded and key in recomputed and recorded[key] != recomputed[key]:
            differences.append({"field": key, "recorded": recorded[key], "recomputed": recomputed[key]})
    return {"matches": not differences, "differences": differences}


def audit_search_run(run_dir: str | Path, audit_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((run_dir / "stream_state.json").read_text(encoding="utf-8"))
    final_dev = json.loads((run_dir / "final_dev.json").read_text(encoding="utf-8"))
    splits = {}
    for scene, metrics in final_dev.items():
        path = metrics.get("prediction_path")
        if not path or not Path(path).exists():
            splits[scene] = {"status": "missing_predictions"}
            continue
        rows = _rows(path)
        recomputed = compute_span_metrics(rows, scene_types(scene))
        comparison = _compare(metrics, recomputed)
        splits[scene] = {
            "status": "audited",
            "samples": len(rows),
            "recorded_samples": metrics.get("evaluated_samples"),
            "sample_count_matches": int(metrics.get("evaluated_samples", -1)) == len(rows),
            **comparison,
            "recomputed": recomputed,
        }
    method_bytes = sum(group["dictionary_bytes"] for group in summary["groups"].values()) + sum(
        state["added_bytes"] for state in summary["scene_states"].values()
    )
    result = {
        "run_id": summary["run_id"],
        "method": summary["method"],
        "order": summary["order"],
        "seed": summary["seed"],
        "status": "valid" if all(split.get("matches", False) and split.get("sample_count_matches", False)
                                for split in splits.values()) else "invalid",
        "run_status": summary["status"],
        "test_deferred": True,
        "method_bytes_recomputed": method_bytes,
        "method_bytes_recorded": summary["cost"]["method_bytes"],
        "method_bytes_match": int(method_bytes) == int(summary["cost"]["method_bytes"]),
        "splits": splits,
        "groups": summary["groups"],
        "scene_states": summary["scene_states"],
    }
    write_json(audit_dir / "audit.json", result)
    lines = [
        "# SCFC-Select v2 run audit", "",
        f"- run_id: `{result['run_id']}`", f"- method: `{result['method']}`",
        f"- order: `{result['order']}` seed: `{result['seed']}`",
        f"- run status: `{result['run_status']}`", f"- audit status: `{result['status']}`",
        f"- method bytes match: `{result['method_bytes_match']}`", "",
    ]
    for scene, info in splits.items():
        lines.append(f"## {scene}")
        lines.append(f"- status: `{info.get('status')}`")
        if info.get("status") == "audited":
            lines.append(f"- samples: `{info['samples']}` recorded `{info['recorded_samples']}`")
            lines.append(f"- metrics match: `{info['matches']}`")
        lines.append("")
    (audit_dir / "AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def audit_baseline_run(run_dir: str | Path, audit_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    baseline = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))
    method = baseline.get("method", run_dir.parent.name)
    splits: dict[str, Any] = {}
    for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
        candidates = [
            run_dir / "predictions" / f"dev_{scene}_v1full.jsonl",
            run_dir / "predictions" / f"dev_{scene}_kmerge.jsonl",
            run_dir / "final_dev" / f"dev_epoch0_{scene}.jsonl",
        ]
        path = next((candidate for candidate in candidates if candidate.exists()), None)
        if path is None:
            splits[scene] = {"status": "missing_predictions"}
            continue
        rows = _rows(path)
        recomputed = compute_span_metrics(rows, scene_types(scene))
        recorded = None
        if scene in baseline.get("scenes", {}):
            recorded = baseline["scenes"][scene].get("dev_span")
        if recorded is None and scene in baseline.get("final_dev", {}).get("scenes", {}):
            recorded = baseline["final_dev"]["scenes"][scene].get("span_multiset")
        comparison = _compare(recorded or {}, recomputed)
        splits[scene] = {"status": "audited", "samples": len(rows), **comparison,
                         "recomputed": recomputed}
    result = {
        "run_id": baseline.get("run_id", str(run_dir)),
        "method": method,
        "status": "valid" if all(split.get("matches", False) for split in splits.values()
                                 if split.get("status") == "audited") else "invalid",
        "splits": splits,
    }
    write_json(audit_dir / "audit.json", result)
    return result


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0}


def _independent_records(root: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    for seed in (13, 42, 123):
        scenes = {}
        for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
            evaluation = json.loads((root / scene / f"seed{seed}" / "evaluation.json").read_text(encoding="utf-8"))
            recorded_bytes = int(evaluation.get("costs", {}).get("deployment_persistent_bytes", 0))
            if recorded_bytes <= 0:
                try:
                    recorded_bytes = adapter_weight_bytes(root / scene / f"seed{seed}" / "best_adapter")
                except Exception:
                    recorded_bytes = 0
            scenes[scene] = {
                "dev_f1": float(evaluation["dev"]["span_multiset"]["f1"]),
                "bytes": recorded_bytes,
            }
        order = ("conll2003", "scierc", "wnut17", "fewnerd")
        rollback = sum(scenes[scene]["bytes"] for scene in order[:-1])
        overhead = 4 * (2 * 2048 + 32) + 64 + 916
        records[seed] = {
            "scenes": scenes,
            "method_bytes": sum(scenes[scene]["bytes"] for scene in order),
            "rollback_bytes": rollback,
            "common_overhead_bytes": overhead,
            "total_with_rollback_bytes": sum(scenes[scene]["bytes"] for scene in order) + rollback + overhead,
        }
    return records


def _aggregate_scene_metrics(scene_metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    summary = aggregate_metrics(scene_metrics)
    return {
        "per_scene_f1": {scene: float(metric["span_multiset"]["f1"]) for scene, metric in scene_metrics.items()},
        "macro_span_f1": float(summary["macro_span_f1"]),
        "micro_span": summary["micro_span"],
    }



def _run_record(run_dir: Path) -> dict[str, Any] | None:
    if not (run_dir / "stream_state.json").exists():
        return None
    summary = json.loads((run_dir / "stream_state.json").read_text(encoding="utf-8"))
    final_dev = json.loads((run_dir / "final_dev.json").read_text(encoding="utf-8"))
    aggregate = aggregate_metrics(final_dev)
    forgetting = {}
    for step in summary.get("steps", []):
        for scene, value in (step.get("forgetting") or {}).items():
            forgetting[scene] = max(forgetting.get(scene, 0.0), float(value))
    return {
        "scenes": {scene: float(metric["span_multiset"]["f1"]) for scene, metric in final_dev.items()},
        "macro_span_f1": float(aggregate["macro_span_f1"]),
        "micro_span": aggregate["micro_span"],
        "per_scene_metrics": {
            scene: {
                "span_multiset": metric["span_multiset"],
                "per_type": metric.get("per_type", {}),
            }
            for scene, metric in final_dev.items()
        },
        "groups": summary["groups"],
        "scene_states": summary["scene_states"],
        "cost": summary["cost"],
        "merge_records": summary.get("merge_records", []),
        "forgetting": forgetting,
        "group_count": len(summary["groups"]),
        "residual_bytes": sum(int(state.get("residual_bytes", 0)) for state in summary["scene_states"].values()),
        "rollback_bytes": int(summary["cost"].get("rollback_bytes", 0)),
    }

def build_tables() -> dict[str, Any]:
    independent = _independent_records(RUNS_DIR / "phase2" / "independent")
    select: dict[str, Any] = {}
    for order in ("A", "B"):
        run_dir = RUNS_DIR / "phase5" / "select" / "seed13" / f"order{order}"
        if (run_dir / "stream_state.json").exists():
            record = _run_record(run_dir)
            if record is not None:
                select[f"seed13_order{order}"] = record
    for seed in (42, 123):
        run_dir = RUNS_DIR / "phase6" / "select" / f"seed{seed}" / "orderA"
        if (run_dir / "stream_state.json").exists():
            record = _run_record(run_dir)
            if record is not None:
                select[f"seed{seed}_orderA"] = record
    methods = {}
    for method_dir in sorted((RUNS_DIR / "phase3").glob("*")):
        for baseline in method_dir.glob("**/baseline.json"):
            payload = json.loads(baseline.read_text(encoding="utf-8"))
            methods[payload["method"]] = payload
    test_results: dict[str, dict[str, dict[str, Any]]] = {}
    test_root = RUNS_DIR / "phase8" / "test"
    if test_root.exists():
        for path in sorted(test_root.glob("**/test_evaluation.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            scene = payload.get("scene")
            if not scene or "test" not in payload:
                continue
            # method/seed/scene layout: test/<method>/seed<N>/<scene>/
            parts = path.relative_to(test_root).parts
            if len(parts) < 3:
                continue
            method, seed_dir = parts[0], parts[1]
            seed = int(seed_dir.replace("seed", "")) if seed_dir.startswith("seed") else -1
            test_results.setdefault(method, {}).setdefault(str(seed), {})[scene] = {
                "f1": float(payload["test"]["span_multiset"]["f1"]),
                "audit_matches": bool(payload.get("audit", {}).get("metric_matches", False)),
            }
    # Multi-seed aggregation for Order A select and independent.
    select_multiseed = {}
    for seed in (13, 42, 123):
        key = f"seed{seed}_orderA"
        if key not in select:
            continue
        select_multiseed[str(seed)] = select[key]["scenes"]
    independent_multiseed = {
        str(seed): {scene: record["dev_f1"] for scene, record in independent[seed]["scenes"].items()}
        for seed in independent
    }

    def mean_std(values: Sequence[float]) -> dict[str, float]:
        if not values:
            return {"mean": 0.0, "std_ddof1": 0.0, "n": 0}
        return {
            "mean": statistics.mean(values),
            "std_ddof1": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values),
        }

    def multiseed_summary(records: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
        scenes = sorted({scene for record in records.values() for scene in record})
        per_scene = {scene: mean_std([record[scene] for record in records.values() if scene in record]) for scene in scenes}
        macros = [statistics.mean(record.values()) for record in records.values()]
        return {"per_scene": per_scene, "macro": mean_std(macros)}

    tables = {
        "status": "dev_tables_before_test",
        "independent": {
            "per_seed": independent,
            "multiseed": {
                "per_scene": multiseed_summary(independent_multiseed)["per_scene"],
                "macro": multiseed_summary(independent_multiseed)["macro"],
                "bytes_mean": mean_std([sum(record["bytes"] for record in independent[seed]["scenes"].values()) for seed in independent]),
            },
        },
        "scfc_select": {
            "runs": select,
            "multiseed_orderA": multiseed_summary(select_multiseed),
        },
        "baselines": methods,
        "test_after_freeze": test_results,
        "routing": (
            json.loads((RUNS_DIR / "phase7/routing/seed13/orderA/routing.json").read_text())
            if (RUNS_DIR / "phase7/routing/seed13/orderA/routing.json").exists() else None
        ),
        "history_sensitivity": {
            mode: _run_record(RUNS_DIR / f"phase7/history/{mode}/seed13/orderA")
            for mode in ("full", "finite256", "none")
        },
        "residual_diagnostics": (
            json.loads((RUNS_DIR / "phase4/residual_diagnostics/seed13/orderA/residual_diagnostics.json").read_text())
            if (RUNS_DIR / "phase4/residual_diagnostics/seed13/orderA/residual_diagnostics.json").exists() else None
        ),
        "notes": [
            "Test is deferred; these tables are dev-only.",
            "Ablation runs and Order B are descriptive and are not included in multi-seed means.",
            "Failed or partial runs are absent from these tables.",
            "The v2 design is test-informed; conclusions are exploratory.",
            "Byte comparisons: independent/baseline figures are their saved method bytes; SCFC-Select totals additionally include router, schema, and one rollback version as required. Router+schema common overhead is about 17.5 KB and does not change rankings.",
        ],
    }
    return tables


def write_tables(tables: Mapping[str, Any]) -> None:
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    write_json(FINAL_DIR / "final_tables.json", tables)
    lines = ["# SCFC-Select v2 final tables (dev; test deferred)", ""]
    lines.append("## Independent LoRA")
    lines.append("")
    lines.append("| seed | macro dev F1 | bytes |")
    lines.append("|---|---|---|")
    for seed, record in tables["independent"]["per_seed"].items():
        macro = statistics.mean(item["dev_f1"] for item in record["scenes"].values())
        total = sum(item["bytes"] for item in record["scenes"].values())
        lines.append(f"| {seed} | {macro:.4f} | {total} |")
    lines.append("")
    lines.append("## SCFC-Select")
    lines.append("")
    lines.append("| run | macro dev F1 | groups | total bytes |")
    lines.append("|---|---|---|---|")
    for name, record in tables["scfc_select"]["runs"].items():
        macro = statistics.mean(record["scenes"].values()) if record["scenes"] else 0.0
        lines.append(f"| {name} | {macro:.4f} | {len(record['groups'])} | {record['cost']['deployment_total_bytes']} |")
    lines.append("")
    lines.append("## Per-run details")
    lines.append("")
    lines.append("| run | macro F1 | micro F1 | groups | residual bytes | rollback bytes |")
    lines.append("|---|---|---|---|---|---|")
    for name, record in tables["scfc_select"]["runs"].items():
        lines.append(f"| {name} | {record.get('macro_span_f1', 0):.4f} | {record.get('micro_span', {}).get('f1', 0):.4f} | "
                     f"{record.get('group_count', 0)} | {record.get('residual_bytes', 0)} | {record.get('rollback_bytes', 0)} |")
    lines.append("")
    routing = tables.get("routing")
    if routing:
        lines.append("## Routing (dev)")
        lines.append("")
        lines.append(f"- Oracle macro: `{routing['oracle']['macro_span_f1']:.4f}`")
        lines.append(f"- Top-1 macro: `{routing['top1']['macro_span_f1']:.4f}`, accuracy `{routing['top1']['routing_accuracy']:.4f}`")
        lines.append(f"- selected policy: `{routing['selected_policy']}`")
        lines.append("")
    history = tables.get("history_sensitivity") or {}
    if any(history.values()):
        lines.append("## History sensitivity (dev)")
        lines.append("")
        for mode, record in history.items():
            if record:
                lines.append(f"- {mode}: macro `{record['macro_span_f1']:.4f}`, bytes `{record['cost']['deployment_total_bytes']}`")
        lines.append("")
    diag = tables.get("residual_diagnostics")
    if diag:
        lines.append("## Residual diagnostics")
        lines.append("")
        for scene, record in diag.get("scenes", {}).items():
            lines.append(f"- {scene}: greedy `{record['greedy_rank1']['dev_f1_2048']}`, joint `{record['joint_rank_r']['dev_f1_2048']}`, "
                         f"block `{record['block_sparse']['dev_f1_2048']}`, isolation `{record['isolation']['dev_f1_2048']}`")
        lines.append("")
    lines.append("## Test after freeze")
    lines.append("")
    lines.append("| method | seed | macro test F1 | samples audited |")
    lines.append("|---|---|---|---|")
    for method, seeds in tables.get("test_after_freeze", {}).items():
        for seed, scenes in seeds.items():
            macro = statistics.mean(item["f1"] for item in scenes.values()) if scenes else 0.0
            audited = sum(1 for item in scenes.values() if item["audit_matches"])
            lines.append(f"| {method} | {seed} | {macro:.4f} | {audited}/{len(scenes)} |")
    lines.append("")
    lines.append("## Notes")
    for note in tables["notes"]:
        lines.append(f"- {note}")
    (FINAL_DIR / "FINAL_TABLES.md").write_text("\n".join(lines), encoding="utf-8")


def run_phase8_audit() -> dict[str, Any]:
    audit_root = FINAL_DIR.parent / "audits" / "phase8"
    audit_root.mkdir(parents=True, exist_ok=True)
    results = {}
    for run_dir in sorted((RUNS_DIR / "phase5").glob("**/stream_state.json")):
        parent = run_dir.parent
        results[str(parent)] = audit_search_run(parent, audit_root / parent.name)
    for run_dir in sorted((RUNS_DIR / "phase6").glob("**/stream_state.json")):
        parent = run_dir.parent
        results[str(parent)] = audit_search_run(parent, audit_root / parent.name)
    for baseline in sorted((RUNS_DIR / "phase3").glob("**/baseline.json")):
        parent = baseline.parent
        results[str(parent)] = audit_baseline_run(parent, audit_root / ("baseline_" + parent.name))
    tables = build_tables()
    write_tables(tables)
    append_run_event("run_finished", run_id="v2_p8_audit_all", phase=8,
                     status="complete_dev_audit", audited_runs=len(results))
    return {"audits": results, "tables": tables}
