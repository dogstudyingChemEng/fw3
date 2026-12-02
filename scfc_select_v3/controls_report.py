"""Read-only, post-freeze analysis of completed controlled holdout evaluations.

No inference, candidate selection, or raw holdout loading occurs here. Bootstrap
units and all candidate lists were fixed before test. Test nondominance is only
a descriptive property of those already frozen points.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from scfc_lora.evaluation_engine import compute_span_metrics
from .pareto import EvaluationVector, dominates, pareto_frontier

SCENES = ("conll2003", "fewnerd", "scierc", "wnut17")
ANALYSIS_PROTOCOL = {"bootstrap_replicates": 2000, "bootstrap_seed": 20261113,
                     "confidence_level": .95, "interval": "paired cluster percentile",
                     "cluster_key": "_control_group_id", "multiplicity": "exploratory; no correction",
                     "joint_resampling": "paired clusters stratified by scene-membership set",
                     "joint_metrics": ["macro_f1", "micro_f1", "worst_f1"],
                     "joint_references": ["all_independent", "all_direct_rank4"],
                     "joint_pareto_dimensions": ["deployment_bytes", "macro_f1", "micro_f1", "worst_f1", "scene_f1"]}
VECTOR_KEYS = ("deployment_bytes", "macro_f1", "micro_f1", "worst_f1", "old_scene_f1", "old_scene_delta")
ROOT = Path(__file__).resolve().parents[1]


def _sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _check_sha(path: str | Path, expected: str) -> str:
    actual = _sha(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return actual


@dataclass
class PredictionEvidence:
    ids: tuple[str, ...]
    groups: tuple[str, ...]
    counts: np.ndarray
    gold_input_sha256: str
    span: dict[str, Any]
    path: str
    sha256: str


def validate_prediction_counts(metrics: Mapping[str, Any], *, campaign: Path,
                               cache: dict[tuple[str, str], PredictionEvidence]) -> PredictionEvidence:
    """Re-score saved predictions with exactly the production evaluation scorer."""
    path = Path(metrics["prediction_path"]).resolve()
    if not path.is_relative_to(campaign):
        raise ValueError("controlled predictions must belong to this campaign")
    expected_sha = metrics["prediction_sha256"]
    key = (str(path), expected_sha)
    if key in cache:
        evidence = cache[key]
        if evidence.span != metrics["span_multiset"]:
            raise ValueError("one prediction file was assigned contradictory saved metrics")
        if any(name in metrics and metrics[name] != len(evidence.ids) for name in ("samples", "evaluated_samples")):
            raise ValueError("cached prediction assigned contradictory sample counts")
        if metrics.get("control_group_count") != len(set(evidence.groups)) or metrics.get("full_holdout_id_coverage") is not True:
            raise ValueError("cached prediction assigned contradictory holdout coverage")
        return evidence
    _check_sha(path, expected_sha)
    original = Path(metrics["original_prediction_path"]).resolve()
    if not original.is_relative_to(campaign):
        raise ValueError("original predictions must belong to this campaign")
    _check_sha(original, metrics["original_prediction_sha256"])
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if not rows:
        raise ValueError("empty complete-holdout predictions")
    rows.sort(key=lambda row: str(row["example_id"]))
    ids = tuple(str(row["example_id"]) for row in rows)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prediction IDs")
    types = rows[0]["schema_types"]
    if any(row.get("schema_types") != types for row in rows):
        raise ValueError("within-scene schema changed across prediction rows")
    if any(not row.get("_control_group_id") for row in rows):
        raise ValueError("missing pre-frozen bootstrap group ID")
    groups = tuple(str(row["_control_group_id"]) for row in rows)
    full_span = compute_span_metrics(rows, types)["span_multiset"]
    sample_counts = []
    for row in rows:
        sample_span = compute_span_metrics([row], types)["span_multiset"]
        sample_counts.append([sample_span[name] for name in ("tp", "fp", "fn")])
    counts = np.array(sample_counts, dtype=np.int64)
    totals = counts.sum(axis=0)
    if any(int(totals[i]) != full_span[name] for i, name in enumerate(("tp", "fp", "fn"))):
        raise ValueError("per-example production counts do not reproduce whole-file counts")
    if full_span != metrics["span_multiset"]:
        raise ValueError("saved span metrics differ from exact production re-scoring")
    for name in ("samples", "evaluated_samples"):
        if name in metrics and (type(metrics[name]) is not int or metrics[name] != len(rows)):
            raise ValueError("saved sample count does not match predictions")
    if metrics.get("control_group_count") != len(set(groups)) or metrics.get("full_holdout_id_coverage") is not True:
        raise ValueError("saved complete-holdout grouping proof does not match predictions")
    identity = hashlib.sha256()
    for row in rows:
        part = {name: row.get(name) for name in
                ("scene_id", "example_id", "text", "tokens", "token_count", "gold_entities", "schema_types")}
        identity.update(json.dumps(part, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())
        identity.update(b"\n")
    evidence = PredictionEvidence(ids, groups, counts, identity.hexdigest(), full_span, str(path), expected_sha)
    cache[key] = evidence
    return evidence


def _f1_from_counts(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp != 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=tp + fn != 0)
    return np.divide(2 * precision * recall, precision + recall,
                     out=np.zeros_like(tp), where=precision + recall != 0)


def paired_cluster_bootstrap(left: PredictionEvidence, right: PredictionEvidence,
                             protocol: Mapping[str, Any] = ANALYSIS_PROTOCOL) -> dict[str, Any]:
    """Paired percentile intervals for target F1, conditional on fixed models."""
    if dict(protocol) != ANALYSIS_PROTOCOL:
        raise ValueError("bootstrap settings differ from the pre-frozen analysis protocol")
    if left.ids != right.ids or left.groups != right.groups or left.gold_input_sha256 != right.gold_input_sha256:
        raise ValueError("paired prediction IDs, groups, gold or inputs differ")
    clusters, inverse = np.unique(np.asarray(left.groups), return_inverse=True)
    n = len(clusters)
    if n < 2:
        raise ValueError("at least two frozen clusters are needed for uncertainty estimation")
    grouped = np.zeros((n, 6), dtype=np.int64)
    np.add.at(grouped[:, :3], inverse, left.counts)
    np.add.at(grouped[:, 3:], inverse, right.counts)
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    replicates = int(protocol["bootstrap_replicates"])
    samples = np.empty(replicates, dtype=np.float64)
    # Bounded memory: even Few-NERD uses at most 16 draws-by-clusters at once.
    for begin in range(0, replicates, 16):
        stop = min(begin + 16, replicates)
        index = rng.integers(0, n, size=(stop - begin, n))
        totals = grouped[index].sum(axis=1)
        samples[begin:stop] = _f1_from_counts(totals[:, :3]) - _f1_from_counts(totals[:, 3:])
    alpha = (1 - protocol["confidence_level"]) / 2
    interval = np.quantile(samples, [alpha, 1 - alpha]).tolist()
    delta = float(left.span["f1"] - right.span["f1"])
    sizes = np.bincount(inverse)
    return {"delta_f1": delta, "delta_percentage_points": 100 * delta,
            "confidence_interval_f1": interval,
            "confidence_interval_percentage_points": [100 * value for value in interval],
            "macro_delta_percentage_points_fixed_other_three_scenes": 100 * delta / 4,
            "macro_ci_percentage_points_fixed_other_three_scenes": [100 * value / 4 for value in interval],
            "samples": len(left.ids), "clusters": n, "largest_cluster_rows": int(sizes.max()),
            "bootstrap_replicates": replicates, "bootstrap_seed": protocol["bootstrap_seed"],
            "confidence_level": protocol["confidence_level"], "interval": protocol["interval"],
            "multiplicity_adjusted": False, "training_seed_variance_included": False,
            "interpretation": "exploratory paired sample-cluster uncertainty conditional on these fixed trained models"}


def _vector(record: Mapping[str, Any]) -> EvaluationVector:
    return EvaluationVector(**{key: record["vector"][key] for key in VECTOR_KEYS})


def _pareto_ids(rows: list[dict[str, Any]]) -> list[str]:
    reduced = [{"candidate_id": row["candidate_id"], "vector": _vector(row).to_record()} for row in rows]
    return [row["candidate_id"] for row in pareto_frontier(reduced)]


def _joint_dominates(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    a, b = left["vector"], right["vector"]
    a_values = [-a["deployment_bytes"], *(a[k] for k in ("macro_f1", "micro_f1", "worst_f1")),
                *(a["scene_f1"][scene] for scene in SCENES)]
    b_values = [-b["deployment_bytes"], *(b[k] for k in ("macro_f1", "micro_f1", "worst_f1")),
                *(b["scene_f1"][scene] for scene in SCENES)]
    return all(x >= y for x, y in zip(a_values, b_values)) and any(x > y for x, y in zip(a_values, b_values))


def _recompute_vector(scene_metrics: Mapping[str, Any], target: str, measured: int) -> dict[str, Any]:
    if tuple(sorted(scene_metrics)) != SCENES:
        raise ValueError("a controlled vector must contain all four scenes")
    scores = {scene: metrics["span_multiset"]["f1"] for scene, metrics in scene_metrics.items()}
    totals = {key: sum(metrics["span_multiset"][key] for metrics in scene_metrics.values())
              for key in ("tp", "fp", "fn")}
    denom = 2 * totals["tp"] + totals["fp"] + totals["fn"]
    old = {scene: score for scene, score in scores.items() if scene != target}
    return {"deployment_bytes": measured, "macro_f1": sum(scores[scene] for scene in SCENES) / 4,
            "micro_f1": 2 * totals["tp"] / denom if denom else 0.0,
            "worst_f1": min(scores.values()), "scene_f1": scores, "old_scene_f1": old,
            "old_scene_delta": {scene: 0.0 for scene in old}, "pooled_span_counts": totals}


def _verify_sources(frozen: Mapping[str, Any]) -> None:
    for relative in ("scfc_select_v3/controls_report.py", "scripts/v3/report_controls.py",
                     "scfc_select_v3/pareto.py", "scfc_lora/evaluation_engine.py", "scfc_lora/span_metrics.py"):
        path = (ROOT / relative).resolve()
        entry = frozen["files"].get(str(path))
        if entry is None:
            raise ValueError(f"analysis or metric source was not frozen before test: {relative}")
        _check_sha(path, entry["sha256"])


def _bundle_check(row: Mapping[str, Any], frozen_row: Mapping[str, Any], frozen: Mapping[str, Any],
                  checked: dict[str, str]) -> None:
    bundle = Path(frozen_row["bundle_path"]).resolve()
    if Path(row["bundle_path"]).resolve() != bundle:
        raise ValueError("test bundle differs from the frozen candidate")
    entries = frozen_row["bundle_files"]
    if {str(p.relative_to(bundle)) for p in bundle.rglob("*") if p.is_file()} != set(entries):
        raise ValueError("frozen bundle inventory changed")
    total = 0
    for name, entry in entries.items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle) or path.stat().st_size != entry["bytes"]:
            raise ValueError("bundle path or actual file size changed")
        pin = frozen["files"].get(str(path))
        if pin is None or pin["sha256"] != entry["sha256"]:
            raise ValueError("bundle component is not consistently pinned by global freeze")
        if str(path) not in checked:
            checked[str(path)] = _check_sha(path, entry["sha256"])
        total += entry["bytes"]
    if total != row["measured_bytes"] or total != row["vector"]["deployment_bytes"] or total != frozen_row["vector"]["deployment_bytes"]:
        raise ValueError("actual serialized bytes differ between freeze, test and report")


def _point(row: Mapping[str, Any], frozen_row: Mapping[str, Any]) -> dict[str, Any]:
    return {"candidate_id": row["candidate_id"], "metric": row["metric"], "family": row["family"],
            "source_scene": row["source_scene"], "source_group": row["source_group"],
            "parameters": row["parameters"], "deployment_bytes": row["measured_bytes"],
            "target_f1": row["target_metrics"]["span_multiset"]["f1"], "vector": row["vector"],
            "dev_vector": frozen_row["vector"], "freeze_reasons": row["freeze_reasons"],
            "prediction_path": row["target_metrics"]["prediction_path"],
            "prediction_sha256": row["target_metrics"]["prediction_sha256"]}


def analyze_target(result: Mapping[str, Any], frozen: Mapping[str, Any], *, campaign: Path,
                   evidence_cache: dict[tuple[str, str], PredictionEvidence],
                   checked_bundles: dict[str, str]) -> dict[str, Any]:
    target = result["target_scene"]
    registered = frozen["targets"][target]
    frozen_rows = {row["candidate_id"]: row for row in registered["records"]}
    rows = result["records"]
    by_id = {row["candidate_id"]: row for row in rows}
    if len(rows) != len(by_id) or set(by_id) != set(frozen_rows) or result["candidate_count"] != len(rows):
        raise ValueError("test results do not cover exactly the pre-frozen candidate IDs")
    if result["selectors"] != registered["selectors"]:
        raise ValueError("group selection changed after the global freeze")
    baseline_metrics = result["independent_dense"]
    if tuple(sorted(baseline_metrics)) != SCENES:
        raise ValueError("independent references must cover all four scenes")
    baseline_evidence = {scene: validate_prediction_counts(metrics, campaign=campaign, cache=evidence_cache)
                         for scene, metrics in baseline_metrics.items()}
    evidence, points = {}, []
    for row in rows:
        fid = row["candidate_id"]
        original = frozen_rows[fid]
        for field in ("candidate_id", "metric", "family", "source_scene", "source_group", "parameters", "freeze_reasons"):
            if row[field] != original[field]:
                raise ValueError(f"candidate definition changed after freeze: {fid}/{field}")
        _bundle_check(row, original, frozen, checked_bundles)
        metrics = row["target_metrics"]
        identity = metrics["cache_identity"]
        if (metrics.get("split") != "test" or metrics.get("scene_id") != target
                or metrics.get("subset") is not False or metrics.get("subset_size") is not None
                or metrics.get("requested_batch_size") != 32 or identity.get("representation") != "dense_delta"
                or identity.get("payload_sha256") != original["scene_delta_sha256"][target]):
            raise ValueError("candidate inference differs from the frozen full-holdout dense-parameter protocol")
        evidence[fid] = validate_prediction_counts(row["target_metrics"], campaign=campaign, cache=evidence_cache)
        if row["scene_metrics"][target] != row["target_metrics"]:
            raise ValueError("target metrics differ from the matching scene entry")
        for scene in SCENES:
            if scene != target and row["scene_metrics"][scene] != baseline_metrics[scene]:
                raise ValueError("other three scenes are not the fixed independent parent")
        expected_vector = _recompute_vector(row["scene_metrics"], target, row["measured_bytes"])
        if row["vector"] != expected_vector:
            raise ValueError("whole-system test vector does not match the saved scene counts")
        reference = baseline_evidence[target]
        current = evidence[fid]
        if current.ids != reference.ids or current.groups != reference.groups or current.gold_input_sha256 != reference.gold_input_sha256:
            raise ValueError("candidate evaluated different holdout examples/groups/gold than independent")
        points.append(_point(row, original))
    independent_id = registered["independent_candidate_id"]
    independent = by_id[independent_id]
    if independent["metric"] != "independent" or independent["target_metrics"] != baseline_metrics[target]:
        raise ValueError("registered independent candidate is not the target baseline")
    refs = [row for row in rows if row["metric"] in ("independent", "direct_rank")]
    direct = [row for row in refs if row["metric"] == "direct_rank"]
    if len(refs) != 4 or sorted(row["parameters"]["rank"] for row in direct) != [1, 2, 4]:
        raise ValueError("required same-precision independent/direct-rank references missing")
    protocol = frozen["analysis_protocol"]
    comparisons = []
    for row in rows:
        if row["candidate_id"] == independent_id:
            continue
        interval = paired_cluster_bootstrap(evidence[row["candidate_id"]], evidence[independent_id], protocol)
        comparisons.append({"candidate_id": row["candidate_id"], "metric": row["metric"],
                            "reference_id": independent_id, "bytes_delta": row["measured_bytes"] - independent["measured_bytes"],
                            "bytes_saved_fraction": (independent["measured_bytes"] - row["measured_bytes"]) / independent["measured_bytes"],
                            "target_f1_comparison": interval,
                            "dominates_independent_point_estimate": dominates(_vector(row), _vector(independent)),
                            "independent_dominates_point_estimate": dominates(_vector(independent), _vector(row)),
                            "direct_rank_comparisons": [{"reference_id": ref["candidate_id"], "rank": ref["parameters"]["rank"],
                                "bytes_delta": row["measured_bytes"] - ref["measured_bytes"],
                                "target_f1_delta": row["target_metrics"]["span_multiset"]["f1"] - ref["target_metrics"]["span_multiset"]["f1"],
                                "target_f1_comparison": paired_cluster_bootstrap(
                                    evidence[row["candidate_id"]], evidence[ref["candidate_id"]], protocol),
                                "candidate_dominates_point_estimate": dominates(_vector(row), _vector(ref)),
                                "reference_dominates_point_estimate": dominates(_vector(ref), _vector(row))}
                                for ref in direct if ref["candidate_id"] != row["candidate_id"]]})
    matched = []
    for source in (scene for scene in SCENES if scene != target):
        pair = {}
        for metric in ("jvp", "parameter"):
            values = [row for row in rows if row["metric"] == metric and row["source_scene"] == source
                      and row["family"] == "B" and row["parameters"].get("rank") == 4]
            if len(values) != 1:
                raise ValueError("every source/target needs exactly one frozen rank4 B per projection metric")
            pair[metric] = values[0]
        left, right = pair["jvp"], pair["parameter"]
        matched.append({"target_scene": target, "source_scene": source, "rank": 4,
                        "jvp_candidate_id": left["candidate_id"], "parameter_candidate_id": right["candidate_id"],
                        "jvp_eta": left["parameters"]["eta"], "parameter_eta": right["parameters"]["eta"],
                        "same_nominal_dictionary_and_rank_budget": left["source_group"] == right["source_group"],
                        "actual_bytes_equal": left["measured_bytes"] == right["measured_bytes"],
                        "jvp_minus_parameter_bytes": left["measured_bytes"] - right["measured_bytes"],
                        "target_f1_comparison": paired_cluster_bootstrap(evidence[left["candidate_id"]], evidence[right["candidate_id"]], protocol),
                        "jvp_dominates_point_estimate": dominates(_vector(left), _vector(right)),
                        "parameter_dominates_point_estimate": dominates(_vector(right), _vector(left)),
                        "qualification": "eta chosen independently from the same dev grid; pairs share scenes/models and are not independent trials"})
    all_frontier = _pareto_ids(rows)
    reference_vectors = {json.dumps(_vector(row).to_record(), sort_keys=True) for row in refs}
    metric_frontiers, new_vectors = {}, {}
    for metric in ("jvp", "parameter"):
        metric_frontiers[metric] = _pareto_ids([*refs, *(row for row in rows if row["metric"] == metric)])
        unique = {}
        for cid in metric_frontiers[metric]:
            if by_id[cid]["metric"] != metric:
                continue
            vector = _vector(by_id[cid]).to_record()
            encoded = json.dumps(vector, sort_keys=True)
            if encoded not in reference_vectors:
                unique.setdefault(encoded, {"vector": vector, "candidate_ids": []})["candidate_ids"].append(cid)
        new_vectors[metric] = list(unique.values())
    point_map = {row["candidate_id"]: row for row in points}
    selectors = {}
    if set(result["selectors"]) != {"function", "parameter", "text"}:
        raise ValueError("all three frozen group-selection controls are required")
    for name, selector in result["selectors"].items():
        ids = selector["frontier_candidate_ids"]
        if len(set(ids)) != len(ids) or any(cid not in point_map for cid in ids):
            raise ValueError("selector frontier has missing or duplicated frozen points")
        if selector["uses_dev_to_select_group"] is not False or selector["uses_test"] is not False:
            raise ValueError("group selector was not fixed from training compatibility")
        expected_group = min(selector["scores"], key=lambda group: (-selector["scores"][group], group))
        if selector["selected_group"] != expected_group:
            raise ValueError("selected group differs from the frozen similarity/tie rule")
        if any(by_id[cid]["metric"] not in ("independent", "direct_rank")
               and (by_id[cid]["metric"] != "jvp" or by_id[cid]["source_group"] != expected_group) for cid in ids):
            raise ValueError("top1 group selectors must share the JVP generator and reference pool")
        selectors[name] = {**selector, "frozen_dev_frontier_test_points": [point_map[cid] for cid in ids],
                           "equal_candidate_budget": "12 JVP candidates from one group plus four identical references",
                           "actual_storage_budget_is_measured_per_point": True,
                           "inference_cost_saving_from_group_preselection_measured": False}
    native = result["independent_native_adapter"][target]
    native_evidence = validate_prediction_counts(native, campaign=campaign, cache=evidence_cache)
    sensitivity_reference = result["native_sensitivity_dense_reference"][target]
    sensitivity_evidence = validate_prediction_counts(sensitivity_reference, campaign=campaign, cache=evidence_cache)
    reference = baseline_evidence[target]
    if (sensitivity_evidence.ids != reference.ids or sensitivity_evidence.groups != reference.groups
            or sensitivity_evidence.gold_input_sha256 != reference.gold_input_sha256):
        raise ValueError("native numerical-path sensitivity uses different holdout inputs")
    sensitivity = paired_cluster_bootstrap(native_evidence, sensitivity_evidence, protocol)
    return {"target_scene": target, "fixed_parent_scenes": [s for s in SCENES if s != target],
            "independent_candidate_id": independent_id, "independent_point": point_map[independent_id],
            "candidate_count": len(rows), "points": points, "versus_independent": comparisons,
            "matched_B4_jvp_vs_parameter": matched, "selectors": selectors,
            "selectors_choose_identical_group": len({s["selected_group"] for s in selectors.values()}) == 1,
            "descriptive_test_nondominated_ids_among_frozen_points": all_frontier,
            "descriptive_test_nondominated_ids_by_metric_with_references": metric_frontiers,
            "new_nondominated_vectors_vs_independent_and_direct_rank": new_vectors,
            "native_independent_sensitivity": {"dense_f1": sensitivity_evidence.span["f1"],
                "native_f1": native_evidence.span["f1"], "native_minus_dense": sensitivity,
                "same_worker_dense_reference": True,
                "dense_batch_metadata": {key: sensitivity_reference.get(key) for key in ("requested_batch_size", "effective_batch_size", "oom_retries")},
                "native_batch_metadata": {key: native.get(key) for key in ("requested_batch_size", "effective_batch_size", "oom_retries")},
                "effective_batch_matches": native.get("effective_batch_size") == sensitivity_reference.get("effective_batch_size"),
                "scope": "separate numerical-path sensitivity, not part of the main dense-delta Pareto comparison"},
            "frontier_scope": "descriptive test evaluation of dev-frozen candidates and prespecified references; fixed parent; no test model selection"}


def joint_cluster_bootstrap(left: Mapping[str, PredictionEvidence], right: Mapping[str, PredictionEvidence],
                            left_vector: Mapping[str, Any], right_vector: Mapping[str, Any],
                            protocol: Mapping[str, Any] = ANALYSIS_PROTOCOL) -> dict[str, Any]:
    """Preserve paired global clusters and their cross-scene membership."""
    if dict(protocol) != ANALYSIS_PROTOCOL or tuple(sorted(left)) != SCENES or tuple(sorted(right)) != SCENES:
        raise ValueError("joint bootstrap requires the frozen protocol and four scenes")
    group_ids = sorted({group for scene in SCENES for group in left[scene].groups})
    if len(group_ids) < 2:
        raise ValueError("insufficient independent clusters for a joint interval")
    lookup = {group: i for i, group in enumerate(group_ids)}
    grouped = np.zeros((len(group_ids), 4, 6), dtype=np.int64)
    membership = np.zeros(len(group_ids), dtype=np.int64)
    for index, scene in enumerate(SCENES):
        a, b = left[scene], right[scene]
        if a.ids != b.ids or a.groups != b.groups or a.gold_input_sha256 != b.gold_input_sha256:
            raise ValueError("joint paired scene inputs/groups/gold differ")
        indices = np.array([lookup[group] for group in a.groups], dtype=np.int64)
        np.add.at(grouped[:, index, :3], indices, a.counts)
        np.add.at(grouped[:, index, 3:], indices, b.counts)
        membership[np.unique(indices)] |= 1 << index
    strata = {int(bits): np.flatnonzero(membership == bits) for bits in np.unique(membership)}
    repetitions = int(protocol["bootstrap_replicates"])
    samples = {metric: np.empty(repetitions, dtype=np.float64) for metric in protocol["joint_metrics"]}
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    for begin in range(0, repetitions, 8):
        stop = min(begin + 8, repetitions)
        total = np.zeros((stop - begin, 4, 6), dtype=np.int64)
        for positions in strata.values():
            draws = positions[rng.integers(0, len(positions), size=(stop - begin, len(positions)))]
            total += grouped[draws].sum(axis=1)
        lf, rf = _f1_from_counts(total[:, :, :3]), _f1_from_counts(total[:, :, 3:])
        samples["macro_f1"][begin:stop] = lf.mean(axis=1) - rf.mean(axis=1)
        samples["micro_f1"][begin:stop] = (_f1_from_counts(total[:, :, :3].sum(axis=1))
                                                 - _f1_from_counts(total[:, :, 3:].sum(axis=1)))
        samples["worst_f1"][begin:stop] = lf.min(axis=1) - rf.min(axis=1)
    alpha = (1 - protocol["confidence_level"]) / 2
    intervals = {}
    for metric in protocol["joint_metrics"]:
        interval = np.quantile(samples[metric], [alpha, 1 - alpha]).tolist()
        intervals[metric] = {"delta": left_vector[metric] - right_vector[metric],
                             "delta_percentage_points": 100 * (left_vector[metric] - right_vector[metric]),
                             "confidence_interval": interval,
                             "confidence_interval_percentage_points": [100 * value for value in interval]}
    return {"metrics": intervals, "bootstrap_replicates": repetitions,
            "bootstrap_seed": protocol["bootstrap_seed"], "confidence_level": protocol["confidence_level"],
            "resampling": protocol["joint_resampling"], "global_cluster_count": len(group_ids),
            "strata": [{"scenes": [scene for i, scene in enumerate(SCENES) if bits & (1 << i)],
                        "clusters": len(indices)} for bits, indices in strata.items()],
            "singleton_strata": sum(len(indices) == 1 for indices in strata.values()),
            "multiplicity_adjusted": False, "training_seed_variance_included": False,
            "qualification": "conditional on four fixed scenes/models; singleton strata contribute no resampled variance"}


def analyze_joint_systems(results: Mapping[str, Any], frozen: Mapping[str, Any], *, campaign: Path,
                          evidence_cache: dict[tuple[str, str], PredictionEvidence],
                          checked_bundles: dict[str, str]) -> dict[str, Any]:
    registered = frozen.get("joint_systems", {})
    expected_ids = {"all_independent", "all_direct_rank1", "all_direct_rank2", "all_direct_rank4"}
    expected_ids.update(f"star_{source}_{metric}" for source in SCENES for metric in ("jvp", "parameter"))
    if set(registered) != expected_ids:
        raise ValueError("all twelve static joint systems must be registered before test")
    points, evidence = {}, {}
    by_target = {scene: {row["candidate_id"]: row for row in results[scene]["records"]} for scene in SCENES}
    frozen_by_target = {scene: {row["candidate_id"]: row for row in frozen["targets"][scene]["records"]} for scene in SCENES}
    for system_id, system in sorted(registered.items()):
        if (system["system_id"] != system_id or system.get("exact_source_delta_identity_verified") is not True
                or system.get("additional_inference_required") is not False
                or tuple(sorted(system["prediction_sources"])) != SCENES):
            raise ValueError("joint system lacks frozen exact-parameter prediction-reuse proof")
        star = system["kind"] == "shared_star"
        if system["shared_group_count"] != (1 if star else 0):
            raise ValueError("joint shared dictionary counted more than once")
        wrapped = {**system, "vector": {"deployment_bytes": system["measured_bytes"]}}
        _bundle_check(wrapped, wrapped, frozen, checked_bundles)
        metrics, evidence[system_id] = {}, {}
        for scene, source in system["prediction_sources"].items():
            if source["target_scene"] != scene:
                raise ValueError("joint scene prediction source must be its controlled target")
            row = by_target[scene][source["candidate_id"]]
            frozen_row = frozen_by_target[scene][source["candidate_id"]]
            expected_metric = "independent" if star and scene == system["source_scene"] else system["metric"]
            if row["metric"] != expected_metric:
                raise ValueError("joint recipe differs from its prespecified method")
            if expected_metric in ("jvp", "parameter") and (
                    row["family"] != "B" or row["parameters"].get("rank") != 4
                    or row["source_scene"] != system["source_scene"]):
                raise ValueError("star system must use the shared source's frozen rank4 B")
            if expected_metric == "direct_rank" and row["parameters"].get("rank") != system["rank"]:
                raise ValueError("direct-rank joint system uses the wrong rank")
            parameter_identity = frozen_row["scene_delta_sha256"][scene]
            if (source["scene_delta_sha256"] != parameter_identity or system["scene_delta_sha256"][scene] != parameter_identity
                    or row["target_metrics"]["cache_identity"]["payload_sha256"] != parameter_identity
                    or Path(source["source_bundle_path"]).resolve() != Path(row["bundle_path"]).resolve()):
                raise ValueError("joint scene parameters are not identical to the evaluated source")
            metrics[scene] = row["target_metrics"]
            evidence[system_id][scene] = validate_prediction_counts(metrics[scene], campaign=campaign, cache=evidence_cache)
        vector = _recompute_vector(metrics, SCENES[0], system["measured_bytes"])
        # Static joint systems have no old/new distinction; do not freeze any
        # scene F1 as an "old" coordinate or assert zero changes here.
        vector["old_scene_f1"], vector["old_scene_delta"] = {}, {}
        points[system_id] = {"candidate_id": system_id, "system_id": system_id,
                             "kind": system["kind"], "metric": system["metric"],
                             "source_scene": system["source_scene"], "rank": system["rank"],
                             "shared_group_count": system["shared_group_count"],
                             "deployment_bytes": system["measured_bytes"], "vector": vector,
                             "prediction_sources": system["prediction_sources"],
                             "bundle_path": system["bundle_path"], "additional_inference_required": False}
    comparisons = []
    for system_id, point in points.items():
        for reference_id in frozen["analysis_protocol"]["joint_references"]:
            if system_id == reference_id:
                continue
            reference = points[reference_id]
            comparisons.append({"system_id": system_id, "reference_id": reference_id,
                                "bytes_delta": point["deployment_bytes"] - reference["deployment_bytes"],
                                "bytes_saved_fraction": (reference["deployment_bytes"] - point["deployment_bytes"]) / reference["deployment_bytes"],
                                "scene_f1_delta": {scene: point["vector"]["scene_f1"][scene] - reference["vector"]["scene_f1"][scene]
                                                   for scene in SCENES},
                                "paired_cluster_intervals": joint_cluster_bootstrap(evidence[system_id], evidence[reference_id],
                                    point["vector"], reference["vector"], frozen["analysis_protocol"]),
                                "system_dominates_reference_point_estimate": _joint_dominates(point, reference),
                                "reference_dominates_system_point_estimate": _joint_dominates(reference, point)})
    return {"system_count": len(points), "systems": points, "comparisons": comparisons,
            "descriptive_test_nondominated_ids_among_registered_systems": [sid for sid, point in points.items()
                if not any(other != sid and _joint_dominates(value, point) for other, value in points.items())],
            "pareto_dimensions": frozen["analysis_protocol"]["joint_pareto_dimensions"],
            "scope": "twelve pre-registered static four-scene systems; one dictionary per star; not global combination search or test-selected source",
            "selection_after_test": False}


def _plot(report: Mapping[str, Any], output: Path) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    styles = {"independent": ("#111111", "D", "Independent BF16"),
              "direct_rank": ("#777777", "^", "Direct rank compression"),
              "jvp": ("#7B3294", "o", "JVP projection"),
              "parameter": ("#008C95", "s", "Parameter projection")}
    fig, axes = plt.subplots(4, 2, figsize=(11, 14), constrained_layout=True)
    handles = {}
    for index, scene in enumerate(SCENES):
        target = report["targets"][scene]
        nondominated = set(target["descriptive_test_nondominated_ids_among_frozen_points"])
        for col, field in enumerate(("macro_f1", "target_f1")):
            ax = axes[index, col]
            for metric, (color, marker, label) in styles.items():
                points = [p for p in target["points"] if p["metric"] == metric]
                x = [p["deployment_bytes"] / 1048576 for p in points]
                y = [100 * (p["target_f1"] if field == "target_f1" else p["vector"][field]) for p in points]
                handles[metric] = ax.scatter(x, y, color=color, marker=marker, s=34, alpha=.8, label=label)
                selected = [p for p in points if p["candidate_id"] in nondominated]
                ax.scatter([p["deployment_bytes"] / 1048576 for p in selected],
                           [100 * (p["target_f1"] if field == "target_f1" else p["vector"][field]) for p in selected],
                           facecolors="none", edgecolors="black", s=90, linewidths=.8)
            ax.set_title(f"{scene}: fixed independent parent", fontsize=10)
            ax.set_xlabel("Actual serialized deployment (MiB)")
            ax.set_ylabel("Four-scene Macro F1 (%)" if col == 0 else "Target-scene F1 (%)")
            ax.grid(alpha=.2)
    fig.suptitle("Controlled holdout: only pre-frozen candidates\nRings: nondominated among these frozen points; no interpolation", fontsize=13)
    fig.legend(list(handles.values()), [styles[m][2] for m in handles], loc="outside lower center", ncol=2)
    figures = output / "figures"
    figures.mkdir()
    png, svg = figures / "controlled_pareto.png", figures / "controlled_pareto.svg"
    fig.savefig(png, dpi=200)
    fig.savefig(svg)
    plt.close(fig)
    joint = report["joint_systems"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), constrained_layout=True)
    frontier = set(joint["descriptive_test_nondominated_ids_among_registered_systems"])
    for ax, field, label in zip(axes, ("macro_f1", "micro_f1", "worst_f1"), ("Macro", "Micro", "Worst scene")):
        for metric, (color, marker, name) in styles.items():
            values = [p for p in joint["systems"].values() if p["metric"] == metric]
            ax.scatter([p["deployment_bytes"] / 1048576 for p in values], [100*p["vector"][field] for p in values],
                       color=color, marker=marker, s=50, label=name)
            selected = [p for p in values if p["system_id"] in frontier]
            ax.scatter([p["deployment_bytes"] / 1048576 for p in selected], [100*p["vector"][field] for p in selected],
                       facecolors="none", edgecolors="black", s=120, linewidths=.8)
        ax.set_xlabel("Actual joint deployment (MiB)")
        ax.set_ylabel(f"Four-scene {label} F1 (%)")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Twelve pre-registered static systems: each star stores one shared dictionary\nAll sources reported; no test source selection or global optimum claim", fontsize=11)
    joint_png, joint_svg = figures / "joint_system_pareto.png", figures / "joint_system_pareto.svg"
    fig.savefig(joint_png, dpi=200)
    fig.savefig(joint_svg)
    plt.close(fig)
    return {"png": str(png), "svg": str(svg), "joint_png": str(joint_png), "joint_svg": str(joint_svg)}


def _summary(report: Mapping[str, Any]) -> str:
    lines = ["# SCFC 同精度与函数兼容性控制实验结果", "",
             "四个 target 的冻结测试清单均已完成。主表使用同一 BF16 持久化精度和 dense-delta 推理路径；其他三个场景固定独立保存。下面所有点都在查看新 holdout 结果前冻结，测试后没有新增候选、调参或重选部署。", "",
             "F1 按 0–100 表示；MB=1,000,000 字节。成本为完整适配系统包，包含路由、Schema 和必要版本状态，共有冻结基座与通用运行时一致排除。", "",
             "| Target | 同精度独立 MB | 独立 target F1 | 独立四场景 Macro | 冻结测试点数 | JVP 新非支配向量数* | 参数投影新非支配向量数* |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for scene in SCENES:
        target = report["targets"][scene]
        point = target["independent_point"]
        new = target["new_nondominated_vectors_vs_independent_and_direct_rank"]
        lines.append(f"| {scene} | {point['deployment_bytes']/1e6:.6f} | {100*point['target_f1']:.4f} | {100*point['vector']['macro_f1']:.4f} | {target['candidate_count']} | {len(new['jvp'])} | {len(new['parameter'])} |")
    lines += ["", "*分别在该投影方法的已冻结测试点＋独立/直接低秩压缩参照集合中计算，去掉与参照完全相同的评价向量；这不是所有可能组织的最优前沿，也不是显著性结论。", "",
              "## 匹配 rank-4：JVP 减参数投影", "",
              "相同 target/source、字典、名义 rank 和 dev 搜索预算；η 各自从同一 dev 网格选择。实际字节差单独报告。95% 区间为固定模型上的 2,000 次配对文档/重复文本组 bootstrap（seed=20261113），探索性、未做多重比较校正。12 个有向场景对共享数据和模型，不能当作 12 次独立重复。", "",
              "| Target ← Source | target F1差（百分点） | 95%区间 | JVP−参数字节 | JVP η / 参数 η |",
              "|---|---:|---:|---:|---|"]
    for pair in report["matched_B4_jvp_vs_parameter"]:
        ci = pair["target_f1_comparison"]
        low, high = ci["confidence_interval_percentage_points"]
        lines.append(f"| {pair['target_scene']} ← {pair['source_scene']} | {ci['delta_percentage_points']:+.4f} | [{low:+.4f}, {high:+.4f}] | {pair['jvp_minus_parameter_bytes']:+d} | {pair['jvp_eta']:g} / {pair['parameter_eta']:g} |")
    lines += ["", "## 训练相似度 top-1 选组", "",
              "三种选组信号共用每组12个 JVP 候选和4个参照的相同候选预算；组的实际字节可能不同。下表列出冻结的组和 dev 前沿点数；各点测试指标在 report.json 的 selectors 中逐项保留，没有按 test 选择赢家。全组评测缓存的复用不代表实际测得选组节省计算量。", "",
              "| Target | 函数选组（点数） | 参数选组（点数） | 文本选组（点数） |",
              "|---|---|---|---|"]
    for scene in SCENES:
        entries = [report["targets"][scene]["selectors"][key] for key in ("function", "parameter", "text")]
        lines.append("| " + scene + " | " + " | ".join(f"{entry['source_scene']} ({len(entry['frontier_candidate_ids'])})" for entry in entries) + " |")
    lines += ["", "## 十二个预注册静态四场景系统", "",
              "每个星形系统只保存一份共享字典：源场景独立保存，其他三个场景使用同源、同投影方式的固定 rank-4 B。直接复用参数逐项一致的已冻结测试预测，联合包的字节为实际序列化测量。全部源组均列出，没有根据 test 选择源组，也没有全局搜索所有组合。联合支配维度为字节、Macro/Micro/worst 及四个场景各自的 F1。", "",
              "| 系统 | MB | Macro F1 | Micro F1 | Worst F1 | CoNLL | Few-NERD | SciERC | WNUT | 非支配* |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    joint = report["joint_systems"]
    frontier = set(joint["descriptive_test_nondominated_ids_among_registered_systems"])
    for sid, system in joint["systems"].items():
        vector = system["vector"]
        values = [vector[k] for k in ("macro_f1", "micro_f1", "worst_f1")]
        values += [vector["scene_f1"][scene] for scene in SCENES]
        lines.append(f"| {sid} | {system['deployment_bytes']/1e6:.6f} | " + " | ".join(f"{100*v:.4f}" for v in values)
                     + f" | {'是' if sid in frontier else '否'} |")
    lines += ["", "*仅这12个预注册系统间的描述性支配关系。以下置信区间将相同跨场景组共同重采样，并按组所属场景集合分层；固定四场景和模型，未包含训练随机种子或新场景泛化不确定性。", "",
              "| 系统 − 参照 | 字节差 | Macro差及95%区间（百分点） | Micro差及95%区间 | Worst差及95%区间 |",
              "|---|---:|---:|---:|---:|"]
    for comparison in joint["comparisons"]:
        intervals = comparison["paired_cluster_intervals"]["metrics"]
        cells = []
        for metric in ("macro_f1", "micro_f1", "worst_f1"):
            value = intervals[metric]
            low, high = value["confidence_interval_percentage_points"]
            cells.append(f"{value['delta_percentage_points']:+.4f} [{low:+.4f}, {high:+.4f}]")
        lines.append(f"| {comparison['system_id']} − {comparison['reference_id']} | {comparison['bytes_delta']:+d} | "
                     + " | ".join(cells) + " |")
    lines += ["", "## 观察与结论范围", "", *["- " + text for text in report["method_judgment"]["observations"]], "",
              "这是同一语料中新划出的 holdout，四个教师从基座重新训练；历史官方 test 不进入本轮主结论，但原方法曾受历史 test 观察启发的事实仍须披露。WNUT/Few-NERD 缺完整文档ID，文本连通组不能消除全部文档相关性。单seed结果及样本bootstrap不能证明训练种子稳定性。", "",
              "主比较是固定父状态下的 Oracle 参数组织控制实验，不能当作完整场景流或自路由系统优势。原生独立 Adapter 与 dense 路径的差异在 report.json 中单列；没有据此更换主基线。完整每候选成本/F1/对独立及各固定直接压缩参照的差值、配对CI和支配关系见 report.json，候选点表见 candidate_results.csv。", "",
              "![冻结候选的实测前沿](figures/controlled_pareto.png)", "",
              "![预注册联合系统的实测前沿](figures/joint_system_pareto.png)", ""]
    return "\n".join(lines)


def report_controls(campaign: str | Path, output: str | Path) -> dict[str, Any]:
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError("report output must be a new directory")
    if output.parent != campaign:
        raise ValueError("report output must be a new immediate child of the campaign")
    reference = _read(campaign / "freeze_ref.json")
    frozen_path = Path(reference["path"])
    frozen_sha = _check_sha(frozen_path, reference["sha256"])
    frozen = _read(frozen_path)
    if (reference.get("status") != "complete_controls_freeze" or frozen.get("status") != "complete_controls_freeze"
            or Path(frozen["campaign"]).resolve() != campaign or tuple(sorted(frozen["targets"])) != SCENES):
        raise ValueError("report requires the complete global freeze for this campaign")
    if frozen.get("analysis_protocol") != ANALYSIS_PROTOCOL:
        raise ValueError("analysis protocol was not correctly frozen before test")
    _verify_sources(frozen)
    data_ref = _read(campaign / "data_manifest_ref.json")
    if data_ref["manifest_sha256"] != frozen["data_manifest_sha256"] or Path(data_ref["manifest_path"]).resolve() != Path(frozen["data_manifest_path"]).resolve():
        raise ValueError("data reference differs from the global freeze")
    _check_sha(data_ref["manifest_path"], data_ref["manifest_sha256"])
    # Only metadata is read: raw train/dev/holdout contents remain unopened.
    data_manifest = _read(data_ref["manifest_path"])
    results, sources = {}, {str(frozen_path): frozen_sha,
                           str(campaign / "freeze_ref.json"): _sha(campaign / "freeze_ref.json"),
                           str(campaign / "data_manifest_ref.json"): _sha(campaign / "data_manifest_ref.json"),
                           data_ref["manifest_path"]: data_ref["manifest_sha256"]}
    for scene in SCENES:
        path = campaign / "test" / scene / "test_results.json"
        result = _read(path)
        if (result.get("status") != "complete_controls_test" or result.get("target_scene") != scene
                or result.get("freeze_manifest_sha256") != frozen_sha
                or result.get("data_manifest_sha256") != frozen["data_manifest_sha256"]
                or result.get("selection_after_test") is not False or result.get("new_candidates_after_test") is not False):
            raise ValueError("all four completed tests must reference exactly the same freeze and data")
        results[scene] = result
        sources[str(path)] = _sha(path)
    for scene in SCENES:
        baseline = results[SCENES[0]]["independent_dense"][scene]
        if any(result["independent_dense"][scene] != baseline for result in results.values()):
            raise ValueError("target evaluations use different shared independent references")
        if baseline["evaluated_samples"] != data_manifest["scenes"][scene]["counts"]["test"]:
            raise ValueError("test sample count differs from the frozen holdout manifest")
        for row in results[scene]["records"]:
            if row["target_metrics"]["cache_identity"].get("data_sha256") != data_manifest["scenes"][scene]["sha256"]["test"]:
                raise ValueError("prediction data identity differs from the frozen holdout")
    evidence_cache: dict[tuple[str, str], PredictionEvidence] = {}
    checked_bundles: dict[str, str] = {}
    targets = {scene: analyze_target(results[scene], frozen, campaign=campaign, evidence_cache=evidence_cache,
                                     checked_bundles=checked_bundles) for scene in SCENES}
    joint = analyze_joint_systems(results, frozen, campaign=campaign, evidence_cache=evidence_cache,
                                  checked_bundles=checked_bundles)
    pairs = [pair for scene in SCENES for pair in targets[scene]["matched_B4_jvp_vs_parameter"]]
    if len(pairs) != 12:
        raise ValueError("the prespecified twelve directed rank4 comparisons are incomplete")
    direction = {"positive": 0, "zero": 0, "negative": 0}
    exploratory_intervals = {"above_zero": 0, "includes_zero": 0, "below_zero": 0}
    for pair in pairs:
        ci = pair["target_f1_comparison"]
        delta = ci["delta_f1"]
        direction["positive" if delta > 0 else "negative" if delta < 0 else "zero"] += 1
        low, high = ci["confidence_interval_f1"]
        exploratory_intervals["above_zero" if low > 0 else "below_zero" if high < 0 else "includes_zero"] += 1
    new_counts = {metric: sum(len(target["new_nondominated_vectors_vs_independent_and_direct_rank"][metric])
                             for target in targets.values()) for metric in ("jvp", "parameter")}
    dominance = {metric: sum(comparison["metric"] == metric and comparison["dominates_independent_point_estimate"]
                             for target in targets.values() for comparison in target["versus_independent"])
                 for metric in ("jvp", "parameter", "direct_rank")}
    joint_dominance = {reference: sum(comparison["reference_id"] == reference
                                     and joint["systems"][comparison["system_id"]]["kind"] == "shared_star"
                                     and comparison["system_dominates_reference_point_estimate"]
                                     for comparison in joint["comparisons"])
                       for reference in ANALYSIS_PROTOCOL["joint_references"]}
    observations = [f"四个固定父状态问题中，JVP 有 {new_counts['jvp']} 个、参数投影有 {new_counts['parameter']} 个相对独立与直接压缩参照的新增非支配评价向量（各方法冻结点集合内的描述性统计）。",
                    f"按完整评价向量的点估计，JVP/参数投影/直接压缩分别有 {dominance['jvp']}/{dominance['parameter']}/{dominance['direct_rank']} 个候选支配同 target 的同精度独立基线。支配关系不等同于统计或跨场景普遍优势。",
                    f"12 个匹配 B rank4 的 JVP−参数 target F1 差分别有 {direction['positive']} 个正、{direction['zero']} 个零、{direction['negative']} 个负；这是相关场景对的描述，不是独立重复试验。",
                    f"对应探索性95%区间：{exploratory_intervals['above_zero']} 个完全高于零、{exploratory_intervals['includes_zero']} 个包含零、{exploratory_intervals['below_zero']} 个完全低于零；未做多重比较校正。",
                    f"8 个预注册共享星形系统中，分别有 {joint_dominance['all_independent']} 个和 {joint_dominance['all_direct_rank4']} 个在联合评价向量点估计上支配全独立及全直接 rank4；所有四场景 F1 均纳入支配关系，字典仅计一次。",
                    "没有用固定F1保持率或压缩率门槛判通过，也没有把无损/普遍压缩或完整自路由优势写成预定结论。"]
    report = {"format_version": "scfc-controls-report-v1", "status": "complete_controls_report",
              "created_utc": datetime.now(timezone.utc).isoformat(), "campaign": str(campaign),
              "freeze_manifest_sha256": frozen_sha, "data_manifest_sha256": frozen["data_manifest_sha256"],
              "analysis_protocol": ANALYSIS_PROTOCOL, "targets": targets, "joint_systems": joint,
              "matched_B4_jvp_vs_parameter": pairs,
              "dataset_scope": {"same_corpus_new_holdout": True, "historical_test_informed_method": True,
                                "training_seed": 13, "counts": {s: x["counts"] for s, x in data_manifest["scenes"].items()},
                                "actual_holdout_row_fraction": {s: x.get("actual_holdout_row_fraction") for s, x in data_manifest["scenes"].items()}},
              "method_judgment": {"evidence_level": "exploratory single-seed controlled holdout",
                                   "new_nondominated_vectors": new_counts, "point_estimate_dominance_over_independent": dominance,
                                   "matched_B4_difference_directions": direction, "exploratory_interval_directions": exploratory_intervals,
                                   "joint_star_point_estimate_dominance": joint_dominance,
                                   "general_superiority_established": False, "observations": observations,
                                   "scope": "actual evaluated frozen points only; no global optimum, complete stream, routed or multi-seed claim"},
              "validation": {"production_scorer": "scfc_lora.evaluation_engine.compute_span_metrics",
                             "prediction_files_recomputed": len(evidence_cache),
                             "per_example_counts_and_saved_full_f1_exact": True,
                             "bundle_files_hash_verified": len(checked_bundles),
                             "raw_holdout_contents_read_by_report": False,
                             "sources": sources,
                             "predictions": [{"path": e.path, "sha256": e.sha256, "samples": len(e.ids),
                                              "groups": len(set(e.groups)), "gold_input_sha256": e.gold_input_sha256}
                                             for e in evidence_cache.values()]},
              "selection_after_test": False}
    # Validation is complete before publishing any report output.
    output.mkdir(parents=True, exist_ok=False)
    report["figures"] = _plot(report, output)
    _write(output / "report.json", report)
    (output / "SUMMARY.md").write_text(_summary(report), encoding="utf-8")
    fields = ["target_scene", "candidate_id", "metric", "family", "source_scene", "deployment_bytes",
              "target_f1", "macro_f1", "micro_f1", "worst_f1", "dev_frozen", "test_nondominated_among_frozen"]
    with (output / "candidate_results.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scene, target in targets.items():
            frontier = set(target["descriptive_test_nondominated_ids_among_frozen_points"])
            for point in target["points"]:
                writer.writerow({"target_scene": scene, **{key: point[key] for key in fields[1:7]},
                                 "target_f1": point["target_f1"], **{key: point["vector"][key] for key in ("macro_f1", "micro_f1", "worst_f1")},
                                 "dev_frozen": True, "test_nondominated_among_frozen": point["candidate_id"] in frontier})
    _write(output / "report_files.json", {"files": {str(p.relative_to(output)): {"bytes": p.stat().st_size, "sha256": _sha(p)}
                                                    for p in sorted(output.rglob("*")) if p.is_file()}})
    return report
