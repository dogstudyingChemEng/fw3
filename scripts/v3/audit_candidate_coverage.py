#!/usr/bin/env python3
"""Read-only coverage audit of v3 admission artifacts; no GPU or inference.

Expected reusable groups come from preceding committed selections, not from
the current candidate list. This complements, rather than replaces, the raw
prediction audit and Pareto/storage report. Incomplete runs never pass.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any


# Frozen, documented v2 search budget used by this v3 campaign.
ETAS = (1e-6, 1e-5, 1e-4, 1e-3)
RANKS = (1, 2, 4)
BUDGETS = (.01, .05, .10, .25, .50)
ARTIFACTS = ("candidate_results.json", "pareto_frontier.json", "scene_performance.json",
             "storage_accounting.json", "routing_results.json", "update_cost.json", "audit.json")
SIMILARITIES = ("function_response_similarity", "parameter_space_similarity",
                "text_prototype_similarity", "schema_similarity")


class CoverageError(ValueError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CoverageError(message)


def number(value: Any, label: str) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f"{label}: missing/nonfinite number")
    return float(value)


def equal(left: Any, right: Any, label: str) -> None:
    require(math.isclose(number(left, label), number(right, label), rel_tol=1e-10, abs_tol=1e-12),
            f"{label}: recorded {left!r}, expected {right!r}")


def read(path: Path, evidence: dict[str, str]) -> dict:
    data = path.read_bytes()
    result = json.loads(data)
    require(isinstance(result, dict), f"{path}: expected JSON object")
    evidence[str(path)] = hashlib.sha256(data).hexdigest()
    return result


def disk_bytes(path: Path) -> int:
    require(path.is_dir(), f"missing candidate deployment: {path}")
    files = [p for p in path.rglob("*") if p.is_file()]
    require(bool(files), f"empty candidate deployment: {path}")
    return sum(p.stat().st_size for p in files)


def check_evaluation(evaluation: dict, seen: list[str], previous: dict | None,
                     *, full: bool, label: str) -> None:
    require(set(evaluation["metrics"]) == set(evaluation["scene_f1"]) == set(seen),
            f"{label}: old/new scene metrics coverage differs")
    old = set(seen[:-1])
    require(set(evaluation["old_scene_f1"]) == set(evaluation["old_scene_delta"]) == old,
            f"{label}: old-scene F1/change coverage differs")
    expected_policy = ("full_dev_selected", False, None) if full else ("screen", True, 2048)
    require(tuple(evaluation.get(k) for k in ("evaluation_stage", "subset", "subset_size")) == expected_policy,
            f"{label}: evaluation policy differs")
    for scene, score in evaluation["scene_f1"].items():
        require(0 <= number(score, label) <= 1, f"{label}: F1 outside [0,1]")
        if scene in old:
            equal(evaluation["old_scene_f1"][scene], score, f"{label}/{scene}/old_f1")
            require(previous is not None, f"{label}: preceding committed evaluation unavailable")
            equal(evaluation["old_scene_delta"][scene], score - previous["scene_f1"][scene],
                  f"{label}/{scene}/old_delta")
    equal(evaluation["new_scene_f1"], evaluation["scene_f1"][seen[-1]], f"{label}/new_scene_f1")


def check_step(directory: Path, seen: list[str], expected_groups: dict[str, str],
               previous: dict | None, previous_full: dict | None, backend: str,
               evidence: dict[str, str]) -> tuple[dict, dict]:
    payloads = {name: read(directory / name, evidence) for name in ARTIFACTS}
    candidates = payloads["candidate_results.json"]["candidates"]
    ids = [row["candidate_id"] for row in candidates]
    require(len(ids) == len(set(ids)), "duplicate candidate IDs")
    by_id = {row["candidate_id"]: row for row in candidates}
    require(all(row["family"] in "ABCD" and len(row["family"]) == 1 for row in candidates), "unknown candidate family")
    isolated = [row for row in candidates if row["family"] == "D"]
    require(len(isolated) == 1 and isolated[0].get("group_id") is None, "exactly one ungrouped formal D is required")
    shared = [row for row in candidates if row["family"] != "D"]
    require({row.get("group_id") for row in shared} == set(expected_groups),
            f"reusable groups differ from committed history: expected {sorted(expected_groups)}")
    for group in expected_groups:
        rows = [row for row in shared if row["group_id"] == group]
        require(Counter(row["family"] for row in rows) == {"A": 4, "B": 3, "C": 5}, f"{group}: require 4 A / 3 B / 5 C")
        a = [row for row in rows if row["family"] == "A"]
        b = [row for row in rows if row["family"] == "B"]
        c = [row for row in rows if row["family"] == "C"]
        require(sorted(row["parameters"]["eta"] for row in a) == list(ETAS), f"{group}: A eta grid differs")
        require(sorted(row["parameters"]["rank"] for row in b) == list(RANKS), f"{group}: B rank grid differs")
        require(sorted(row["parameters"]["budget"] for row in c) == list(BUDGETS), f"{group}: C budget grid differs")
        etas = {row["parameters"]["eta"] for row in b + c}
        require(len(etas) == 1 and etas <= set(ETAS), f"{group}: residual candidates do not share one screened eta")
    update = payloads["update_cost.json"]
    selected_id = update["selected_candidate"]["candidate_id"]
    require(selected_id in by_id, "committed selection absent from candidate list")
    require(selected_id in {row["candidate_id"] for row in payloads["pareto_frontier.json"]["frontier"]},
            "committed selection absent from saved Frontier")
    chosen = by_id[selected_id]
    require(update["selected_candidate"]["family"] == chosen["family"], "selected family differs across artifacts")
    performance = payloads["scene_performance.json"]
    require(set(performance) == set(ids), "scene_performance candidate coverage differs")
    local_differences, measured = [], {}
    for row in candidates:
        cid, ev, vector = row["candidate_id"], row["evaluation"], row["vector"]
        check_evaluation(ev, seen, previous, full=False, label=cid)
        require(performance[cid] == ev, f"{cid}: scene_performance differs")
        for key in ("old_scene_f1", "old_scene_delta"):
            require(vector[key] == ev[key], f"{cid}: vector/{key} differs")
        bundle = directory / ("deployment" if cid == selected_id else
                              "candidate_deployments/" + hashlib.sha256(cid.encode()).hexdigest()[:20])
        actual = disk_bytes(bundle)
        require(type(vector["deployment_bytes"]) is int and vector["deployment_bytes"] == actual,
                f"{cid}: canonical vector deployment bytes differ from actual bundle")
        require(row["parameters"].get("global_deployment_bytes") == actual, f"{cid}: global byte metadata differs")
        measured[cid] = actual
        if row.get("deployment_bytes") != actual:
            local_differences.append({"candidate_id": cid, "historical_local_bytes": row.get("deployment_bytes"),
                                      "canonical_global_bytes": actual})
    full = update["selected_candidate"]["full_dev_evaluation"]
    check_evaluation(full, seen, previous_full, full=True, label=f"{selected_id}/full_dev")
    require(chosen.get("full_dev_evaluation") == full, "full-dev selection differs across artifacts")
    require(payloads["storage_accounting.json"]["steady_bytes"] == measured[selected_id], "selected steady bytes differ")
    audit = payloads["audit.json"]
    require(audit.get("thresholds", "missing") is None, "threshold-free audit declaration missing")
    compat = audit["compatibility"]
    require(set(compat) == set(expected_groups), "compatibility group coverage differs")
    for group, seed in expected_groups.items():
        require(compat[group]["seed_scene"] == seed, f"{group}: compatibility seed differs from history")
        for key in SIMILARITIES:
            number(compat[group].get(key), f"{group}/{key}")
    gains = audit["shared_f1_change_vs_independent"]
    require(set(gains) == {row["candidate_id"] for row in shared}, "shared F1 change candidate coverage differs")
    for row in shared:
        equal(gains[row["candidate_id"]], row["evaluation"]["new_scene_f1"] - isolated[0]["evaluation"]["new_scene_f1"],
              f"{row['candidate_id']}/shared_f1_change")
    residuals = {row["candidate_id"]: row for row in shared if row["family"] in {"B", "C"}}
    ranking = audit["residual_ranking"]
    expected_backend = {"jvp": "JVPSignatureBank", "legacy_response": "SignatureBank"}.get(backend)
    require(expected_backend is not None and ranking.get("signature_backend") == expected_backend, "residual ranking backend differs")
    incomplete = []
    for criterion in ("parameter_frobenius", "function_response", "actual_dev_gain"):
        rows = ranking[criterion]
        require(len(rows) == len(residuals) and {row["candidate_id"] for row in rows} == set(residuals),
                f"{criterion}: B/C ranking coverage differs")
        available = []
        for row in rows:
            cid = row["candidate_id"]
            candidate = residuals[cid]
            require(row["family"] == candidate["family"] and row["group_id"] == candidate["group_id"], f"{criterion}/{cid}: identity differs")
            equal(row["new_scene_f1"], candidate["evaluation"]["new_scene_f1"], f"{criterion}/{cid}/F1")
            require(tuple(row.get(k) for k in ("evaluation_stage", "subset", "subset_size")) == ("screen", True, 2048),
                    f"{criterion}/{cid}: ranking evaluation policy differs")
            if criterion == "function_response" and (row.get("score") is None or row.get("status") != "cached"
                                                       or row.get("cached_modules_missing") != []):
                incomplete.append(f"{cid}: function response unavailable ({row.get('cached_modules_missing')})")
                continue
            score = number(row.get("score"), f"{criterion}/{cid}/score")
            if criterion != "actual_dev_gain":
                require(score >= 0, f"{criterion}/{cid}: negative norm")
            else:
                baseline = by_id.get(row.get("baseline_candidate_id"), {})
                require(row.get("status") == "comparable" and baseline.get("family") == "A"
                        and baseline.get("group_id") == candidate["group_id"]
                        and baseline.get("parameters", {}).get("eta") == candidate["parameters"]["eta"],
                        f"{cid}: dev-gain baseline is not the same-group same-eta A")
                equal(row["baseline_new_scene_f1"], baseline["evaluation"]["new_scene_f1"], f"{cid}/baseline_f1")
                equal(score, candidate["evaluation"]["new_scene_f1"] - baseline["evaluation"]["new_scene_f1"], f"{cid}/dev_gain")
            available.append((score, cid))
        require(available == sorted(available, key=lambda pair: (-pair[0], pair[1])), f"{criterion}: ranking is not descending")
    pending = [] if payloads["routing_results.json"].get("status") == "complete" else ["routing still pending"]
    result = {"scene": seen[-1], "status": "incomplete" if incomplete else ("pending" if pending else "passed"),
              "expected_groups_from_history": expected_groups, "candidate_count": len(candidates),
              "residual_candidates_checked": len(residuals), "selected_candidate_id": selected_id,
              "actual_candidate_bundle_bytes": measured, "historical_local_cost_fields": local_differences,
              "incomplete": incomplete, "pending": pending}
    return result, {"candidate": chosen, "screen": chosen["evaluation"], "full": full}


def aggregate_status(statuses: list[str]) -> str:
    return next((name for name in ("failed", "incomplete", "pending") if name in statuses), "passed")


def audit_run(root: Path) -> dict:
    evidence: dict[str, str] = {}
    result = {"source": str(root), "status": "pending", "steps": [], "evidence_sha256": evidence}
    if not (root / "run_config.json").is_file():
        return {**result, "reason": "run_config absent; run has not initialized"}
    config = read(root / "run_config.json", evidence)
    order = config["order"]
    require(isinstance(order, list) and bool(order) and all(isinstance(s, str) for s in order)
            and len(set(order)) == len(order), "invalid configured scene order")
    require(config.get("deployment_policy") in {"storage_first", "accuracy_first"}, "explicit policy required")
    summary = read(root / "run_summary.json", evidence) if (root / "run_summary.json").is_file() else {}
    complete = summary.get("status") == "complete"
    if complete:
        require(summary.get("order") == order and summary.get("policy") == config["deployment_policy"], "completed summary config differs")
        require(len(summary.get("decisions", [])) == len(order), "completed summary lacks decisions")
        require(summary.get("dictionary_consolidation") == "not_run", "this auditor covers the admission stream without optional consolidation")
    groups, isolated = {}, {}
    previous = previous_full = None
    history_available = True
    for index, scene in enumerate(order):
        directory = root / f"step{index}_{scene}"
        missing = [name for name in ARTIFACTS if not (directory / name).is_file()]
        if missing or not history_available:
            result["steps"].append({"scene": scene, "status": "incomplete" if complete else "pending",
                                    "missing_artifacts": missing, "history_available": history_available})
            history_available = False
            continue
        expected = {**groups, **isolated}
        try:
            checked, committed = check_step(directory, order[:index + 1], expected, previous, previous_full,
                                            config.get("signature_backend", "legacy_response"), evidence)
            chosen = committed["candidate"]
            if complete:
                decision = summary["decisions"][index]
                require(decision["scene_id"] == scene and decision["selected"]["candidate_id"] == chosen["candidate_id"],
                        "summary differs from committed step selection")
            result["steps"].append(checked)
            if chosen["family"] == "D":
                isolated[f"candidate_{scene}"] = scene
            else:
                groups[chosen["group_id"]] = expected[chosen["group_id"]]
            previous, previous_full = committed["screen"], committed["full"]
        except (CoverageError, OSError, KeyError, TypeError, ValueError) as error:
            result["steps"].append({"scene": scene, "status": "failed", "error": str(error), "expected_groups_from_history": expected})
            history_available = False
    statuses = [step["status"] for step in result["steps"]]
    if not complete:
        statuses.append("pending")
        result["pending_run_summary"] = True
    if (root / "failure.json").is_file():
        result["run_failure"] = read(root / "failure.json", evidence)
        statuses.append("failed")
    result["status"] = aggregate_status(statuses)
    return result


def audit_coverage(run_dirs: list[str | Path], output_path: str | Path) -> dict:
    roots = sorted({Path(path).resolve() for path in run_dirs})
    output = Path(output_path).resolve()
    require(bool(roots) and not output.exists(), "provide runs and a new output file")
    require(all(not output.is_relative_to(root) for root in roots), "output must be outside source runs")
    results = []
    for root in roots:
        try:
            results.append(audit_run(root))
        except (CoverageError, OSError, KeyError, TypeError, ValueError) as error:
            results.append({"source": str(root), "status": "failed", "error": str(error)})
    report = {"status": aggregate_status([row["status"] for row in results]),
              "created_at": datetime.now(timezone.utc).isoformat(), "runs": results, "sources_modified": False,
              "protocol": {"eta_grid": ETAS, "low_rank_grid": RANKS, "block_budget_grid": BUDGETS},
              "cost_field_semantics": {"canonical_total": "vector.deployment_bytes, verified against actual saved bundle files",
                                       "deployment_bytes": "historical local candidate serialization; not the whole-system cost"},
              "scope": "candidate/group/scene/analysis coverage and actual bundle sizes; complements raw-prediction and Pareto audits; does not re-evaluate model or recompute residual norms"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = audit_coverage(args.run, args.output)
    except (CoverageError, OSError) as error:
        parser.exit(1, f"audit_candidate_coverage: {error}\n")
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    if report["status"] != "passed":
        raise SystemExit(1 if report["status"] == "failed" else 2)


if __name__ == "__main__":
    main()
