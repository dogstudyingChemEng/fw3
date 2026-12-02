"""Validation-only selection, deployment accounting, and held-out evaluation.

All F1 inputs are scalar entity-set F1 values. Candidate costs describe the
actual saved representation: shared candidates contain coefficients/residuals
only, while ``dictionary_cost`` is counted once when a shared candidate is used.
This module never reads test scores when constructing a decision freeze.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable, Mapping, Sequence


POLICIES = ("I8", "F2", "F2-src0", "V", "V2", "P", "O-P")
SHARED_CANDIDATES = frozenset(("r0", "r1", "r2", "r4"))
SOURCE_THRESHOLD = 0.97
TEST_THRESHOLD = 0.95


class SourceValidationError(ValueError):
    """The source's actual reloaded zero-residual representation failed."""

    def __init__(self, gate: Mapping[str, Any]):
        self.gate = dict(gate)
        super().__init__(f"Source r0 validation failed: {self.gate}")


def _f1(value: float, label: str) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{label}: expected finite F1 in [0, 1], got {value}")
    return value


def _seed_mapping(values: Mapping[Any, Any]) -> dict[str, Any]:
    result = {str(seed): value for seed, value in values.items()}
    if len(result) != len(values):
        raise ValueError("Seed keys collide after conversion to strings")
    return result


def _require_seeds(values: Mapping[Any, Any], expected_seeds: Sequence[Any]) -> dict[str, Any]:
    expected = [str(seed) for seed in expected_seeds]
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Expected seeds must be a nonempty distinct sequence")
    result = _seed_mapping(values)
    if set(result) != set(expected):
        raise ValueError(f"All expected seeds required: expected {expected}, got {list(result)}")
    return {seed: result[seed] for seed in expected}


def schema_jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left, right = set(left), set(right)
    if not left or not right:
        raise ValueError("Schemas must contain at least one training entity type")
    return len(left & right) / len(left | right)


def source_gate(source_val: Mapping[str, float]) -> dict[str, Any]:
    independent = _f1(source_val["i8"], "source/i8")
    shared = _f1(source_val["r0"], "source/r0")
    recovery = shared / independent if independent > 0 else None
    return {
        "passed": recovery is not None and recovery >= SOURCE_THRESHOLD,
        "independent_f1": independent,
        "r0_f1": shared,
        "recovery": recovery,
        "threshold": SOURCE_THRESHOLD,
        "reason": "zero_reference" if recovery is None else (
            "passed" if recovery >= SOURCE_THRESHOLD else "recovery_below_threshold"
        ),
    }


def decide_seed(
    val_f1: Mapping[str, Mapping[str, float]],
    source: str,
    schema_types: Mapping[str, Iterable[str]],
) -> dict[str, Any]:
    """Choose all seven policies from one seed's complete validation matrix.

    Targets require i8/r1/r2/r4; source requires i8/r0/r2. Optional i3 and
    baseline columns are ignored here. A failed source gate raises rather than
    silently changing the source representation or deleting this seed.
    """
    if source not in val_f1 or len(val_f1) < 2:
        raise ValueError("A source and at least one target scene are required")
    if set(schema_types) != set(val_f1):
        raise ValueError("Training schemas must match the validation scene set")
    schemas = {scene: set(types) for scene, types in schema_types.items()}
    values = {}
    for scene, candidates in val_f1.items():
        required = ("i8", "r0", "r2") if scene == source else ("i8", "r1", "r2", "r4")
        missing = set(required) - set(candidates)
        if missing:
            raise ValueError(f"Incomplete validation matrix for {scene}: missing {sorted(missing)}")
        values[scene] = {candidate: _f1(candidates[candidate], f"{scene}/{candidate}")
                         for candidate in required}
    gate = source_gate(values[source])
    if not gate["passed"]:
        raise SourceValidationError(gate)
    targets = [scene for scene in values if scene != source]
    overlaps = {scene: schema_jaccard(schemas[source], schemas[scene]) for scene in targets}
    policies: dict[str, dict[str, Any]] = {}
    fixed = {
        "I8": {scene: "i8" for scene in values},
        "F2": {scene: "r2" for scene in values},
        "F2-src0": {scene: "r0" if scene == source else "r2" for scene in values},
    }
    for policy in POLICIES:
        if policy in fixed:
            choices = fixed[policy]
        else:
            choices = {}
            ranks = (1, 2, 4) if policy == "V" else (2, 4)
            threshold = 0.97 if policy in ("P", "O-P") else 0.95
            for scene in targets:
                independent = values[scene]["i8"]
                choice = "i8"
                allowed = policy != "O-P" or overlaps[scene] >= 0.2
                if independent > 0 and allowed:
                    for rank in ranks:
                        candidate = f"r{rank}"
                        if values[scene][candidate] / independent >= threshold:
                            choice = candidate
                            break
                choices[scene] = choice
            choices[source] = "r0" if any(choices[scene] != "i8" for scene in targets) else "i8"
            choices = {scene: choices[scene] for scene in values}
        shared_targets = [scene for scene in targets if choices[scene] in SHARED_CANDIDATES]
        policies[policy] = {
            "choices": choices,
            "dictionary_open": any(candidate in SHARED_CANDIDATES for candidate in choices.values()),
            "shared_targets": shared_targets,
            "val_recovery": {
                scene: values[scene][candidate] / values[scene]["i8"]
                if values[scene]["i8"] > 0 else None
                for scene, candidate in choices.items()
            },
        }
    return {"source": source, "source_gate": gate, "policies": policies,
            "jaccard": overlaps,
            "zero_reference_scenes": [scene for scene in values if values[scene]["i8"] == 0]}


def freeze_decisions(
    val_by_seed: Mapping[Any, Mapping[str, Mapping[str, float]]],
    expected_seeds: Sequence[Any],
    source: str,
    schema_types: Mapping[str, Iterable[str]],
    *,
    extra_test_candidates: Mapping[Any, Mapping[str, Iterable[str]]] | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Freeze the block only after every seed has complete val and passes r0.

    ``extra_test_candidates`` registers fixed I3/TIES and default/dev-selected
    B1 merge candidates. It must have every expected seed if supplied. A saved
    freeze is write-once; an identical repeated call is idempotent.
    """
    values = {
        seed: {scene: {candidate: _f1(score, f"{seed}/{scene}/{candidate}")
                       for candidate, score in candidates.items()}
               for scene, candidates in scenes.items()}
        for seed, scenes in _require_seeds(val_by_seed, expected_seeds).items()
    }
    extras = _require_seeds(extra_test_candidates, expected_seeds) if extra_test_candidates is not None else {}
    schemas = {scene: sorted(set(types)) for scene, types in schema_types.items()}
    decisions, test_union = {}, {}
    for seed, seed_val in values.items():
        decisions[seed] = decide_seed(seed_val, source, schemas)
        union = {scene: set() for scene in schemas}
        for decision in decisions[seed]["policies"].values():
            for scene, candidate in decision["choices"].items():
                union[scene].add(candidate)
        for scene, candidates in extras.get(seed, {}).items():
            if scene not in union:
                raise ValueError(f"Unknown extra-test scene {scene}")
            if isinstance(candidates, str):
                raise ValueError("Extra candidates must be a sequence, not a single string")
            for candidate in candidates:
                if not isinstance(candidate, str) or not candidate:
                    raise ValueError("Candidate identifiers must be nonempty strings")
                union[scene].add(candidate)
        test_union[seed] = {scene: sorted(candidates) for scene, candidates in union.items()}
    record = {
        "kind": "validation_only_decision_freeze", "version": 1,
        "split_used": "val", "expected_seeds": list(values), "source": source,
        "policy_ids": list(POLICIES), "schema_types": schemas,
        "val_f1": values, "seeds": decisions, "test_union": test_union,
    }
    # F1 values above are plain floats; reject nonfinite extra metadata too.
    text = json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if path.read_text(encoding="utf-8") != text:
                raise FileExistsError(f"Refusing to change frozen decisions: {path}")
        else:
            with path.open("x", encoding="utf-8") as handle:
                handle.write(text)
    return record


def select_b1_config(
    dev_macro_f1: Mapping[str, float],
    default: str,
    tie_order: Sequence[str],
) -> dict[str, Any]:
    """Select one global config per method/rank/seed, ties by declared order.

    TA tie_order is lambda ascending; SSR is sentence count ascending. The
    input values must be five-domain macro F1, never pooled-micro or test F1.
    """
    if len(tie_order) != len(set(tie_order)) or set(tie_order) != set(dev_macro_f1):
        raise ValueError("The entire declared grid must be evaluated exactly once")
    if default not in dev_macro_f1:
        raise ValueError("Default must belong to the declared grid")
    scores = {key: _f1(value, key) for key, value in dev_macro_f1.items()}
    selected = max(tie_order, key=lambda key: scores[key])
    return {"default": default, "selected": selected, "dev_macro_f1": scores,
            "test_configs": list(dict.fromkeys((default, selected)))}


def i3_branch(seed13_val: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """CrossNER seed13-only resource branch; does not relax test feasibility."""
    if len(seed13_val) != 5:
        raise ValueError("The I3 branch requires all five CrossNER domains")
    independent = {scene: _f1(values["i8"], f"{scene}/i8") for scene, values in seed13_val.items()}
    i3 = {scene: _f1(values["i3"], f"{scene}/i3") for scene, values in seed13_val.items()}
    ratios = {scene: i3[scene] / value if value > 0 else None for scene, value in independent.items()}
    denominator = mean(independent.values())
    macro_ratio = mean(i3.values()) / denominator if denominator > 0 else None
    defined = [value for value in ratios.values() if value is not None]
    all_defined = len(defined) == len(ratios)
    worst = min(defined) if all_defined else None
    return {
        "enabled": bool(all_defined and macro_ratio >= 0.95 and worst >= 0.90),
        "source_split": "CrossNER seed13 dev", "macro_f1_ratio": macro_ratio,
        "mean_domain_recovery": mean(defined) if all_defined else None,
        "min_domain_recovery": worst, "per_domain_recovery": ratios,
        "i8_f1": independent, "i3_f1": i3,
        "macro_threshold": 0.95, "minimum_threshold": 0.90,
    }


def _cost_entry(entry: Mapping[str, Any], label: str) -> dict[str, int]:
    result = {}
    for field in ("payload_bytes", "package_bytes"):
        value = entry[field]
        if isinstance(value, bool) or int(value) != value or value < 0:
            raise ValueError(f"{label}/{field} must be a nonnegative integer")
        result[field] = int(value)
    return result


def account_deployment(
    choices: Mapping[str, str],
    candidate_costs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    dictionary_cost: Mapping[str, Any],
) -> dict[str, Any]:
    """Count payload and package bytes, de-duplicating physical storage IDs.

    Shared candidates exclude dictionary bytes. A merge used by multiple
    scenes should expose the same ``storage_id`` in each scene cost entry.
    Metadata necessary for deployment must be included in package_bytes.
    """
    if not choices:
        raise ValueError("An empty service inventory has no deployment comparison")
    entries: dict[str, dict[str, int]] = {}

    def add(entry: Mapping[str, Any], default_id: str) -> None:
        storage_id = str(entry.get("storage_id", default_id))
        cost = _cost_entry(entry, storage_id)
        if storage_id in entries and entries[storage_id] != cost:
            raise ValueError(f"Inconsistent byte counts for {storage_id}")
        entries[storage_id] = cost

    dictionary_open = any(candidate in SHARED_CANDIDATES for candidate in choices.values())
    if dictionary_open:
        add(dictionary_cost, "shared_dictionary")
    for scene, candidate in choices.items():
        add(candidate_costs[scene][candidate], f"{scene}/{candidate}")
    actual = {field: sum(entry[field] for entry in entries.values())
              for field in ("payload_bytes", "package_bytes")}
    reference = {field: sum(_cost_entry(candidate_costs[scene]["i8"], f"{scene}/i8")[field]
                            for scene in choices)
                 for field in ("payload_bytes", "package_bytes")}
    if any(value <= 0 for value in reference.values()):
        raise ValueError("Independent reference byte counts must be positive")
    return {
        **actual, "reference_payload_bytes": reference["payload_bytes"],
        "reference_package_bytes": reference["package_bytes"],
        "payload_savings": 1.0 - actual["payload_bytes"] / reference["payload_bytes"],
        "package_savings": 1.0 - actual["package_bytes"] / reference["package_bytes"],
        "dictionary_open": dictionary_open, "inventory": entries,
    }


def evaluate_strategy(
    decision: Mapping[str, Any],
    test_f1: Mapping[str, Mapping[str, float]],
    cost: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate a frozen choice; missing test predictions are errors, not zeros."""
    per_scene = {}
    for scene, candidate in decision["choices"].items():
        independent = _f1(test_f1[scene]["i8"], f"test/{scene}/i8")
        selected = _f1(test_f1[scene][candidate], f"test/{scene}/{candidate}")
        recovery = selected / independent if independent > 0 else None
        per_scene[scene] = {
            "candidate": candidate, "f1": selected, "i8_f1": independent,
            "recovery": recovery, "absolute_loss": independent - selected,
            "relative_loss": 1.0 - recovery if recovery is not None else None,
            "feasible": recovery is not None and recovery >= TEST_THRESHOLD,
        }
    if not per_scene:
        raise ValueError("Cannot evaluate an empty strategy")
    relative_losses = [row["relative_loss"] for row in per_scene.values() if row["relative_loss"] is not None]
    undefined = [scene for scene, row in per_scene.items() if row["recovery"] is None]
    violations = [scene for scene, row in per_scene.items()
                  if row["recovery"] is not None and not row["feasible"]]
    return {
        "per_scene": per_scene, "mean_f1": mean(row["f1"] for row in per_scene.values()),
        "all_feasible": all(row["feasible"] for row in per_scene.values()),
        "violation_scenes": violations, "violation_count": len(violations),
        "undefined_reference_scenes": undefined, "undefined_reference_count": len(undefined),
        "max_relative_loss": max(relative_losses) if relative_losses else None,
        "max_absolute_loss": max(row["absolute_loss"] for row in per_scene.values()),
        "threshold": TEST_THRESHOLD, "cost": dict(cost),
    }


def m3_gate(
    p_results: Mapping[Any, Mapping[str, Any]],
    expected_seeds: Sequence[Any] = (13, 42, 123),
) -> dict[str, Any]:
    """B4 compute-allocation gate: all three runs known, at least two pass."""
    results = _require_seeds(p_results, expected_seeds)
    if len(results) != 3:
        raise ValueError("The registered CrossNER M3 rule requires three seeds")
    passed = [seed for seed, result in results.items()
              if result["all_feasible"] and result["cost"]["payload_savings"] > 0]
    return {"run_b4": len(passed) >= 2, "eligible_seeds": passed,
            "eligible_count": len(passed), "expected_seeds": list(results),
            "required_count": 2, "strong_crossner_claim": len(passed) == 3,
            "interpretation": "compute_allocation_only"}


def paired_summary(left: Mapping[Any, float], right: Mapping[Any, float]) -> dict[str, Any]:
    """Seed-paired left-minus-right mean, ddof=1 SD, and Student-t 95% CI."""
    left, right = _seed_mapping(left), _seed_mapping(right)
    if not left or set(left) != set(right):
        raise ValueError("Paired summaries require the same nonempty seed set")
    differences = {seed: float(left[seed]) - float(right[seed]) for seed in left}
    if not all(math.isfinite(value) for value in differences.values()):
        raise ValueError("Paired differences must be finite")
    values = list(differences.values())
    average = mean(values)
    sd = stdev(values) if len(values) > 1 else None
    interval = None
    if sd is not None:
        from scipy.stats import t
        margin = float(t.ppf(0.975, df=len(values) - 1)) * sd / math.sqrt(len(values))
        interval = [average - margin, average + margin]
    return {"n": len(values), "difference": "left_minus_right", "per_seed": differences,
            "mean": average, "std_ddof1": sd, "ci95": interval,
            "method": "paired_seed_student_t", "equivalence_claim": False}
