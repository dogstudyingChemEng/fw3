"""Audit execution completion without changing the frozen experiment outputs.

This separate delivery record distinguishes a predeclared B4 no-go from a
missing required experiment. It does not certify scientific claims or M5 prose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def finite_number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, excluding booleans")
    return value


def recompute_m3(report, seeds):
    """Recompute the allocation gate from the reported per-scene recovery."""
    expected = {str(seed) for seed in seeds}
    if len(expected) != 3:
        raise ValueError("M3 requires exactly three registered seeds")
    if set(report["per_seed"]) != expected:
        raise ValueError("CrossNER summary seed inventory differs from protocol")
    eligible = []
    for seed in map(str, seeds):
        row = report["per_seed"][seed]["P"]
        scenes = row["per_scene"]
        if len(scenes) != 5:
            raise ValueError("M3 requires all five CrossNER scenes")
        recoveries = [None if item["recovery"] is None else finite_number(item["recovery"], "P recovery")
                      for item in scenes.values()]
        feasible = all(value is not None and value >= 0.95 for value in recoveries)
        if row["all_feasible"] is not feasible:
            raise ValueError("Reported P feasibility differs from per-scene recoveries")
        savings = finite_number(row["cost"]["payload_savings"], "P savings")
        if feasible and savings > 0:
            eligible.append(seed)
    return {"run_b4": len(eligible) >= 2, "eligible_count": len(eligible),
            "eligible_seeds": eligible}


def audit_execution(campaign):
    campaign = Path(campaign).resolve()
    issues, evidence, blocks = [], {}, {}

    def checked_json(relative):
        path = campaign / relative
        value = read(path)
        evidence[relative] = digest(path)
        return value

    def check(condition, message):
        if not condition:
            issues.append(message)

    protocol = checked_json("protocol.json")
    frozen = checked_json("m0_frozen.json")
    check(frozen.get("ready_for_formal_runs") is True, "M0 is not ready")
    check(frozen.get("protocol_sha256") == evidence["protocol.json"], "Protocol hash changed")
    check(bool(frozen.get("frozen_files")), "M0 frozen-file inventory is empty")
    for filename, expected in frozen.get("frozen_files", {}).items():
        path = Path(filename)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        check(path.is_file() and digest(path) == expected, f"Frozen file changed: {filename}")

    state = checked_json("dispatch/state.json")
    plan = checked_json("dispatch/plan.json")
    check(plan.get("scope") == "all", "Dispatcher plan does not cover conditional B4")
    check(state.get("plan_sha256") == evidence["dispatch/plan.json"], "Dispatcher plan hash mismatch")
    check(plan.get("context", {}).get("protocol_sha256") == evidence["protocol.json"],
          "Dispatcher protocol differs from frozen protocol")
    check(plan.get("context", {}).get("m0_freeze_sha256") == evidence["m0_frozen.json"],
          "Dispatcher M0 freeze differs")
    expected_jobs = {f"crossner_{kind}_seed{seed}" for seed in protocol["crossner_seeds"]
                     for kind in ("core", "i3", "merge", "test")}
    expected_jobs |= {f"fewnerd_{kind}_seed{seed}" for seed in protocol["fewnerd_seeds"]
                      for kind in ("core", "i3", "test")}
    expected_jobs |= {"i3_branch", "crossner_freeze", "crossner_summarize",
                      "fewnerd_freeze", "fewnerd_summarize", "report"}
    check({job["id"] for job in plan["jobs"]} == expected_jobs,
          "Dispatcher plan omits or adds registered execution jobs")
    check(state.get("status") == "completed", "Dispatcher has not completed")
    check(set(state["jobs"]) == {job["id"] for job in plan["jobs"]}, "Dispatcher job inventory mismatch")
    condition_values = {}
    for relative, key in (("m3_go.json", "run_b4"), ("i3_branch.json", "enabled")):
        try:
            value = checked_json(relative)
            check(type(value.get(key)) is bool, f"Gate must be a strict boolean: {relative}/{key}")
            if type(value.get(key)) is bool:
                condition_values[relative] = value[key]
        except (OSError, ValueError, KeyError):
            issues.append(f"Allocation gate is not yet verifiable: {relative}")
    for job in plan["jobs"]:
        row = state["jobs"].get(job["id"], {})
        status = row.get("status")
        canonical_conditions = []
        if job["id"].startswith("fewnerd_"):
            canonical_conditions.append({"path": "m3_go.json", "key": "run_b4", "equals": True})
            if job["id"].startswith("fewnerd_i3_seed"):
                canonical_conditions.append({"path": "i3_branch.json", "key": "enabled", "equals": True})
        conditions = job.get("conditions", [])
        # JSON equality alone accepts 1 == True. The protocol requires booleans.
        check(conditions == canonical_conditions and all(condition.get("equals") is True for condition in conditions),
              f"Job allocation conditions differ from registered role: {job['id']}")
        if status == "skipped":
            justified = any(condition_values.get(condition["path"]) is False
                            for condition in canonical_conditions)
            check(bool(canonical_conditions) and justified, f"Unjustified skipped job: {job['id']}")
        elif status == "succeeded":
            check(all(condition_values.get(condition["path"]) is True for condition in canonical_conditions),
                  f"Job ran without the registered positive gate: {job['id']}")
            try:
                receipt_path = f"jobs/{job['name']}/receipt.json"
                receipt = checked_json(receipt_path)
                check(receipt.get("status") == "completed" and receipt.get("exit_code") == 0,
                      f"Job lacks successful exit receipt: {job['id']}")
                check(evidence[receipt_path] == row.get("receipt_sha256"),
                      f"Completed receipt changed: {job['id']}")
                marker = checked_json(job["marker"])
                check(evidence[job["marker"]] == row.get("marker_sha256"),
                      f"Completed marker changed: {job['id']}")
                check(all(marker.get(key) == value for key, value in job["identity"].items()),
                      f"Completed marker identity mismatch: {job['id']}")
            except (OSError, ValueError, KeyError) as error:
                issues.append(f"Invalid completion evidence for {job['id']}: {error}")
        else:
            issues.append(f"Job not terminal: {job['id']} ({status})")

    gate = None
    try:
        cross = checked_json("crossner/summary.json")
        check(cross.get("status") == "complete", "CrossNER summary is incomplete")
        check(cross.get("plan_version") == protocol["plan_version"], "CrossNER plan version mismatch")
        gate = recompute_m3(cross, protocol["crossner_seeds"])
        stored = checked_json("m3_go.json")
        check(type(stored.get("run_b4")) is bool and type(stored.get("eligible_count")) is int,
              "M3 gate boolean/count types are invalid")
        check(all(stored.get(key) == gate[key] for key in ("run_b4", "eligible_count")),
              "M3 gate differs from complete-test recovery and savings")
        check(cross.get("m3_gate") == stored, "Summary and stored M3 gate differ")
        blocks["crossner"] = {"status": "complete", "summary": "crossner/summary.json"}
    except (OSError, ValueError, KeyError) as error:
        issues.append(f"CrossNER evidence unavailable or inconsistent: {error}")
        blocks["crossner"] = {"status": "not_verified"}
    if gate is None:
        blocks["fewnerd"] = {"status": "awaiting_M3"}
    elif gate["run_b4"]:
        try:
            few = checked_json("fewnerd/summary.json")
            check(few.get("status") == "complete", "Required B4 summary is incomplete")
            check(few.get("plan_version") == protocol["plan_version"], "B4 plan version mismatch")
            check(set(few["per_seed"]) == {str(seed) for seed in protocol["fewnerd_seeds"]},
                  "B4 summary seed inventory differs")
            blocks["fewnerd"] = {"status": "complete", "summary": "fewnerd/summary.json"}
        except (OSError, ValueError, KeyError) as error:
            issues.append(f"Required B4 evidence unavailable: {error}")
            blocks["fewnerd"] = {"status": "not_verified"}
    else:
        check(not (campaign / "fewnerd/summary.json").exists(), "Unexpected B4 results after negative M3 gate")
        blocks["fewnerd"] = {"status": "not_run_by_predeclared_gate",
                             "reason": "P was feasible with positive savings in fewer than two of three seeds",
                             "table_D": "not_evaluated"}
    if (campaign / "summary.json").exists():
        original = checked_json("summary.json")
        original_status = original.get("status")
    else:
        original_status = None
    return {"created_utc": datetime.now(timezone.utc).isoformat(),
            "plan_version": protocol["plan_version"],
            "status": "execution_complete" if not issues else "incomplete",
            "blocks": blocks, "m3_recomputed": gate, "issues": issues,
            "evidence_sha256": evidence, "original_campaign_report_status": original_status,
            "scope": "Execution gate and immutable receipts only. M5 figures, cost ledger, claims and raw-result audit require separate review.",
            "preservation": "Frozen campaign/summary.json is unchanged; its unconditional two-dataset completeness test can remain incomplete after a legitimate B4 no-go."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit_execution(args.campaign)
    output = args.out or args.campaign / "execution_completion.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "issues": len(result["issues"]), "output": str(output)}))


if __name__ == "__main__":
    main()
