"""Synthetic CPU-only end-to-end report and integrity checks; no real test data."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scfc_select_v3 import controls_report as report


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _predictions(campaign, scene, name, hits, *, representation="dense_delta", duplicate=False):
    rows = []
    for i in range(4):
        entity = {"start_token": 0, "end_token": 1, "type": "X", "text": "entity"}
        prediction = [entity] if i in hits else []
        if duplicate and i == 0:
            prediction = [entity, entity, {**entity, "end_token": 3}]
        rows.append({"scene_id": scene, "example_id": str(i), "text": f"entity {scene} {i}",
                     "tokens": ["entity", str(i)], "token_count": 2,
                     "gold_entities": [entity], "parsed_prediction": prediction, "schema_types": ["X"],
                     "_control_group_id": "cross_scene" if i < 2 else f"{scene}_{i}"})
    path = campaign / "predictions" / scene / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    original = path.with_suffix(".original.jsonl")
    original.write_text("".join(json.dumps({k: v for k, v in row.items() if k != "_control_group_id"}) + "\n" for row in rows))
    return {**report.compute_span_metrics(rows, ["X"]), "evaluated_samples": 4,
            "scene_id": scene, "split": "test", "subset": False, "subset_size": None,
            "prediction_path": str(path), "prediction_sha256": report._sha(path),
            "original_prediction_path": str(original), "original_prediction_sha256": report._sha(original),
            "control_group_count": 3, "full_holdout_id_coverage": True,
            "cache_identity": {"representation": representation, "payload_sha256": _digest(f"{scene}/{name}"),
                               "data_sha256": _digest(f"test/{scene}")},
            "requested_batch_size": 32, "effective_batch_size": 32, "oom_retries": []}


def _bundle(campaign, name, cost, pins):
    path = campaign / "bundles" / name
    path.mkdir(parents=True)
    (path / "payload.bin").write_bytes(b"x" * cost)
    entry = {"bytes": cost, "sha256": report._sha(path / "payload.bin")}
    pins[str(path / "payload.bin")] = entry
    return str(path), {"payload.bin": entry}


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    data_path = root / "data_manifest.json"
    data = {"scenes": {s: {"train": str(root / "RAW_TRAIN_MUST_NOT_OPEN"),
                           "dev": str(root / "RAW_DEV_MUST_NOT_OPEN"),
                           "test": str(root / "RAW_TEST_MUST_NOT_OPEN"),
                           "counts": {"train": 10, "dev": 4, "test": 4},
                           "sha256": {"test": _digest(f"test/{s}")},
                           "actual_holdout_row_fraction": .2} for s in report.SCENES}}
    _write(data_path, data)
    data_sha = report._sha(data_path)
    _write(root / "data_manifest_ref.json", {"manifest_path": str(data_path), "manifest_sha256": data_sha})
    frozen = {"status": "complete_controls_freeze", "campaign": str(root),
              "data_manifest_path": str(data_path), "data_manifest_sha256": data_sha,
              "analysis_protocol": copy.deepcopy(report.ANALYSIS_PROTOCOL), "targets": {}, "joint_systems": {}, "files": {}}
    for relative in ("scfc_select_v3/controls_report.py", "scripts/v3/report_controls.py", "scfc_select_v3/pareto.py",
                     "scfc_lora/evaluation_engine.py", "scfc_lora/span_metrics.py"):
        path = report.ROOT / relative
        frozen["files"][str(path)] = {"sha256": report._sha(path), "bytes": path.stat().st_size}
    baseline = {s: _predictions(root, s, "D", {0, 1, 2}) for s in report.SCENES}
    results = {}
    for target in report.SCENES:
        definitions = [("D", "independent", None, None, 1000, {0, 1, 2})]
        definitions += [(f"rank{r}", "direct_rank", None, r, 300 + r * 100, set(range(min(r, 3)))) for r in (1, 2, 4)]
        definitions += [(f"{metric}_{source}_B4", metric, source, 4, 1100,
                         {0, 1, 2, 3} if metric == "jvp" else {0, 1, 2})
                        for source in report.SCENES if source != target for metric in ("jvp", "parameter")]
        rows, frozen_rows = [], []
        for cid, metric, source, rank, cost, hits in definitions:
            metrics = baseline[target] if metric == "independent" else _predictions(root, target, cid, hits)
            metrics_by_scene = {**baseline, target: metrics}
            path, files = _bundle(root, f"{target}/{cid}", cost, frozen["files"])
            row = {"candidate_id": cid, "metric": metric, "family": "B" if source else "D",
                   "source_scene": source, "source_group": f"candidate_{source}" if source else None,
                   "parameters": {"rank": rank, "eta": .1} if source else {"rank": rank},
                   "bundle_path": path, "measured_bytes": cost, "target_metrics": metrics,
                   "scene_metrics": metrics_by_scene, "vector": report._recompute_vector(metrics_by_scene, target, cost),
                   "freeze_reasons": ["prespecified_control"]}
            rows.append(row)
            frozen_rows.append({**copy.deepcopy(row), "bundle_files": files,
                                "scene_delta_sha256": {s: m["cache_identity"]["payload_sha256"] for s, m in metrics_by_scene.items()}})
        sources = [s for s in report.SCENES if s != target]
        selectors = {}
        for key, source in zip(("function", "parameter", "text"), sources):
            selectors[key] = {"selected_group": f"candidate_{source}", "source_scene": source,
                              "scores": {f"candidate_{s}": int(s == source) for s in sources},
                              "frontier_candidate_ids": ["D", "rank1", "rank2", "rank4", f"jvp_{source}_B4"],
                              "uses_dev_to_select_group": False, "uses_test": False}
        frozen["targets"][target] = {"records": frozen_rows, "selectors": selectors, "independent_candidate_id": "D"}
        results[target] = {"status": "complete_controls_test", "target_scene": target, "data_manifest_sha256": data_sha,
                           "records": rows, "candidate_count": len(rows), "selectors": selectors,
                           "independent_dense": baseline,
                           "independent_native_adapter": {target: _predictions(root, target, "native", {0, 1, 2}, representation="adapter")},
                           "native_sensitivity_dense_reference": {target: baseline[target]},
                           "selection_after_test": False, "new_candidates_after_test": False}
    systems = [("all_independent", "independent", "independent", None, None, 1000)]
    systems += [(f"all_direct_rank{r}", "direct_rank", "direct_rank", None, r, r * 100) for r in (1, 2, 4)]
    systems += [(f"star_{s}_{m}", "shared_star", m, s, 4, 700) for s in report.SCENES for m in ("jvp", "parameter")]
    for sid, kind, metric, source, rank, cost in systems:
        path, files = _bundle(root, sid, cost, frozen["files"])
        prediction_sources, delta_hashes = {}, {}
        for scene in report.SCENES:
            cid = "D" if kind == "independent" or (kind == "shared_star" and scene == source) else (
                f"rank{rank}" if kind == "direct_rank" else f"{metric}_{source}_B4")
            row = next(r for r in frozen["targets"][scene]["records"] if r["candidate_id"] == cid)
            delta_hashes[scene] = row["scene_delta_sha256"][scene]
            prediction_sources[scene] = {"target_scene": scene, "candidate_id": cid, "source_bundle_path": row["bundle_path"],
                                         "scene_delta_sha256": delta_hashes[scene]}
        frozen["joint_systems"][sid] = {"system_id": sid, "kind": kind, "metric": metric, "source_scene": source, "rank": rank,
                                       "bundle_path": path, "bundle_files": files, "measured_bytes": cost,
                                       "prediction_sources": prediction_sources, "scene_delta_sha256": delta_hashes,
                                       "exact_source_delta_identity_verified": True, "additional_inference_required": False,
                                       "shared_group_count": 1 if kind == "shared_star" else 0}
    _write(root / "freeze" / "freeze_manifest.json", frozen)
    frozen_sha = report._sha(root / "freeze" / "freeze_manifest.json")
    _write(root / "freeze_ref.json", {"path": str(root / "freeze" / "freeze_manifest.json"), "sha256": frozen_sha,
                                      "status": "complete_controls_freeze"})
    for scene, result in results.items():
        result["freeze_manifest_sha256"] = frozen_sha
        _write(root / "test" / scene / "test_results.json", result)
    return root


def test_full_report_only_reads_saved_predictions_and_prespecified_models(campaign, monkeypatch):
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert not path.name.startswith("RAW_"), "report must not read raw data"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    result = report.report_controls(campaign, campaign / "report")
    assert result["status"] == "complete_controls_report"
    assert len(result["matched_B4_jvp_vs_parameter"]) == 12
    assert result["joint_systems"]["system_count"] == 12
    assert len(result["joint_systems"]["comparisons"]) == 22
    assert result["selection_after_test"] is False
    assert result["validation"]["per_example_counts_and_saved_full_f1_exact"] is True
    for figure in result["figures"].values():
        assert Path(figure).stat().st_size > 1000
    for target in result["targets"].values():
        assert target["native_independent_sensitivity"]["native_minus_dense"]["delta_f1"] == 0
        assert set(target["selectors"]) == {"function", "parameter", "text"}
        unique = target["new_nondominated_vectors_vs_independent_and_direct_rank"]["jvp"]
        assert len(unique) == 1
        assert len(unique[0]["candidate_ids"]) == 3
        for comparison in target["versus_independent"]:
            direct = comparison["direct_rank_comparisons"]
            if comparison["metric"] in ("jvp", "parameter"):
                assert {value["rank"] for value in direct} == {1, 2, 4}
            for value in direct:
                interval = value["target_f1_comparison"]
                assert interval["delta_f1"] == value["target_f1_delta"]
                assert interval["bootstrap_replicates"] == 2000
                assert interval["bootstrap_seed"] == 20261113
                assert interval["confidence_level"] == .95
                assert interval["multiplicity_adjusted"] is False
                assert len(interval["confidence_interval_f1"]) == 2
                assert isinstance(value["candidate_dominates_point_estimate"], bool)
    assert result["method_judgment"]["general_superiority_established"] is False
    assert (campaign / "report" / "SUMMARY.md").is_file()
    with pytest.raises(FileExistsError):
        report.report_controls(campaign, campaign / "report")


@pytest.mark.parametrize("field,value", [("status", "running"), ("freeze_manifest_sha256", "bad"),
                                         ("selection_after_test", True)])
def test_incomplete_or_mismatched_test_cannot_publish(campaign, field, value):
    path = campaign / "test" / "wnut17" / "test_results.json"
    result = report._read(path)
    result[field] = value
    _write(path, result)
    with pytest.raises(ValueError, match="four completed tests"):
        report.report_controls(campaign, campaign / "report")
    assert not (campaign / "report").exists()


def test_recompute_uses_span_multiset_and_invalid_entities(tmp_path):
    metrics = _predictions(tmp_path, "conll2003", "duplicates", {0}, duplicate=True)
    evidence = report.validate_prediction_counts(metrics, campaign=tmp_path, cache={})
    assert evidence.span["tp"] == 1
    assert evidence.span["fp"] == 2
    assert evidence.counts.tolist()[0] == [1, 2, 0]
    assert evidence.counts.sum(axis=0).tolist() == [1, 2, 3]
    metrics["span_multiset"]["f1"] += .001
    with pytest.raises(ValueError, match="exact production"):
        report.validate_prediction_counts(metrics, campaign=tmp_path, cache={})


def test_paired_bootstrap_identical_and_pairing_failure(tmp_path):
    metrics = _predictions(tmp_path, "conll2003", "identity", {0, 1})
    evidence = report.validate_prediction_counts(metrics, campaign=tmp_path, cache={})
    result = report.paired_cluster_bootstrap(evidence, evidence)
    assert result["confidence_interval_f1"] == [0, 0]
    assert result["bootstrap_replicates"] == 2000
    changed = copy.deepcopy(evidence)
    changed.gold_input_sha256 = "different"
    with pytest.raises(ValueError, match="gold or inputs"):
        report.paired_cluster_bootstrap(evidence, changed)


def test_joint_bootstrap_preserves_shared_cluster_and_scene_strata(tmp_path):
    evidence = {s: report.validate_prediction_counts(_predictions(tmp_path, s, "D", {0, 1, 2}),
                                                    campaign=tmp_path, cache={}) for s in report.SCENES}
    vector = {key: .5 for key in report.ANALYSIS_PROTOCOL["joint_metrics"]}
    result = report.joint_cluster_bootstrap(evidence, evidence, vector, vector)
    assert result["global_cluster_count"] == 9
    assert result["singleton_strata"] == 1
    assert any(row["scenes"] == list(report.SCENES) and row["clusters"] == 1 for row in result["strata"])
    assert all(row["confidence_interval"] == [0, 0] for row in result["metrics"].values())


def test_joint_dominance_cannot_hide_one_scene_loss():
    vector = {"deployment_bytes": 100, "macro_f1": .7, "micro_f1": .7, "worst_f1": .5,
              "scene_f1": dict(zip(report.SCENES, [.5, .8, .8, .7]))}
    left = copy.deepcopy(vector)
    left.update(deployment_bytes=90, macro_f1=.71, micro_f1=.71)
    left["scene_f1"]["fewnerd"] = .79
    assert not report._joint_dominates({"vector": left}, {"vector": vector})


def test_frozen_bundle_change_refuses_report(campaign):
    path = campaign / "bundles" / "conll2003" / "D" / "payload.bin"
    path.write_bytes(b"y" * path.stat().st_size)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        report.report_controls(campaign, campaign / "report")
    assert not (campaign / "report").exists()


def test_unregistered_candidate_refuses_report(campaign):
    path = campaign / "test" / "conll2003" / "test_results.json"
    value = report._read(path)
    value["records"][0]["candidate_id"] = "test_chosen_model"
    _write(path, value)
    with pytest.raises(ValueError, match="pre-frozen candidate"):
        report.report_controls(campaign, campaign / "report")


def test_joint_reuse_requires_exact_parameter_identity(campaign):
    frozen = report._read(campaign / "freeze" / "freeze_manifest.json")
    frozen["joint_systems"]["all_direct_rank1"]["scene_delta_sha256"]["conll2003"] = "wrong parameters"
    results = {s: report._read(campaign / "test" / s / "test_results.json") for s in report.SCENES}
    with pytest.raises(ValueError, match="parameters are not identical"):
        report.analyze_joint_systems(results, frozen, campaign=campaign, evidence_cache={}, checked_bundles={})


def test_candidate_evaluation_payload_must_be_frozen(campaign):
    scene = "conll2003"
    result = report._read(campaign / "test" / scene / "test_results.json")
    result["records"][1]["target_metrics"]["cache_identity"]["payload_sha256"] = "not the frozen tensor"
    frozen = report._read(campaign / "freeze" / "freeze_manifest.json")
    with pytest.raises(ValueError, match="dense-parameter protocol"):
        report.analyze_target(result, frozen, campaign=campaign, evidence_cache={}, checked_bundles={})


def test_native_sensitivity_uses_local_dense_reference(campaign):
    scene = "conll2003"
    result = report._read(campaign / "test" / scene / "test_results.json")
    result["native_sensitivity_dense_reference"][scene] = _predictions(campaign, scene, "local_dense", {0, 1})
    frozen = report._read(campaign / "freeze" / "freeze_manifest.json")
    target = report.analyze_target(result, frozen, campaign=campaign, evidence_cache={}, checked_bundles={})
    expected = (result["independent_native_adapter"][scene]["span_multiset"]["f1"]
                - result["native_sensitivity_dense_reference"][scene]["span_multiset"]["f1"])
    assert target["native_independent_sensitivity"]["native_minus_dense"]["delta_f1"] == expected
    assert expected != 0


def test_bootstrap_f1_matches_production_float_arithmetic():
    counts = np.array([[3, 2, 4], [0, 0, 0], [1, 0, 2]])
    for values, f1 in zip(counts, report._f1_from_counts(counts)):
        tp, fp, fn = (int(v) for v in values)
        p, r = tp / (tp + fp) if tp + fp else 0, tp / (tp + fn) if tp + fn else 0
        assert f1 == (2 * p * r / (p + r) if p + r else 0)
