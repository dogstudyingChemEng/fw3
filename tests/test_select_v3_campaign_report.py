"""Evidence report tests use measured dummy files; no GPU or scientific claims."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from scfc_select_v3.candidates import Candidate
from scfc_select_v3.pipeline import V3Config, V3Selector

_SCRIPT = Path(__file__).parents[1] / "scripts" / "v3" / "summarize_campaign.py"
_SPEC = importlib.util.spec_from_file_location("summarize_campaign", _SCRIPT)
report_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report_module)


def _write(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _fingerprint(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def _routing(scenes):
    metrics = {"macro_span_f1": .8, "micro_span": {"f1": .8}, "samples": 4 * len(scenes), "scene_routing_accuracy": 1.}
    return {"status": "complete", "split": "dev", "subset_size": 2048, "samples": 4 * len(scenes),
            "conditions": {key: True for key in ("prompt_free", "same_router", "same_schema_registry", "same_examples", "parameter_binding_separate")},
            "top2_policy": {"uses_gold_for_selection": False},
            "methods": {method: {mode: metrics for mode in ("oracle", "routed_top1", "routed_top2")}
                        for method in ("selected", "independent")}}


def _completed(root, adapters, order, policy):
    root.mkdir()
    selector = V3Selector(V3Config(deployment_policy=policy))

    class Eval:
        @staticmethod
        def evaluate_adapter(scene, adapter, **kwargs):
            assert Path(adapter).is_dir()
            return {"span_multiset": {"f1": .8, "tp": 4, "fp": 1, "fn": 1}, "subset": kwargs["subset"]}

        @staticmethod
        def evaluate_deltas(*args, **kwargs):
            raise AssertionError("fixture only has D candidates")

        @staticmethod
        def evaluate_old(scene, **kwargs):
            return {"span_multiset": {"f1": .8, "tp": 4, "fp": 1, "fn": 1}, "subset": kwargs["subset"]}

    decisions = []
    for index, scene in enumerate(order):
        seen = sorted(order[:index + 1])
        result = selector.admit_scene(scene_id=scene, isolation_adapter=adapters[scene], old_scenes=order[:index],
                                      evaluator=Eval(), output_dir=root / f"step{index}_{scene}",
                                      candidates=[Candidate(f"{scene}|D", "D", None, full_adapter=adapters[scene])],
                                      router_parameters={"prototypes": {s: torch.ones(4) for s in seen}},
                                      schema_registry={"scenes": {s: {"entity_types": [s]} for s in seen}},
                                      router_results=_routing(seen))
        decisions.append({"scene_id": scene, "selected": result["selected"], "frontier_size": len(result["frontier"])})
    _write(root / "run_config.json", {"order": order, "seed": 13, "temp_adapters": adapters, "deployment_policy": policy})
    _write(root / "run_summary.json", {"status": "complete", "order": order, "seed": 13, "decisions": decisions})
    _snapshot(root, "from scfc_select_v2.signatures import SignatureBank\nbank = SignatureBank(composed, cache)\n")
    return root


@pytest.fixture
def adapters(tmp_path):
    sources = {}
    for scene in ("a", "b"):
        path = tmp_path / f"adapter_{scene}"
        path.mkdir()
        save_file({"weights": torch.arange(256, dtype=torch.float32)}, path / "adapter_model.safetensors")
        _write(path / "adapter_config.json", {"scene": scene, "r": 2})
        sources[scene] = str(path)
    return sources


def test_reports_order_policy_grid_and_exact_fair_reference_without_source_writes(tmp_path, adapters):
    runs = [_completed(tmp_path / f"{order_name}_{policy}", adapters, order, policy)
            for order_name, order in (("forward", ["a", "b"]), ("reverse", ["b", "a"]))
            for policy in ("storage_first", "accuracy_first")]
    before = {str(run): _fingerprint(run) for run in runs}
    result = report_module.summarize_campaign(runs, tmp_path / "report")
    assert result["status"] == "complete_order_policy_grid"
    assert len(result["order_comparisons"]) == 2
    assert all(not item["observed_order_effect"] for item in result["order_comparisons"])
    for run in result["runs"]:
        ref = run["independent_reference"]
        assert ref["bytes_saved"] == 0
        assert ref["steady_bytes"] == run["final"]["steady_bytes"]
        assert ref["same_router"] and ref["same_schema_registry"] and ref["same_version"]
        assert ref["full_dev_f1"] is None
        assert ref["independent_tensor_payload_bytes_by_dtype"] == {"torch.float32": 2048}
        assert sum(p.stat().st_size for p in Path(ref["deployment_path"]).rglob("*") if p.is_file()) == ref["steady_bytes"]
    assert result["sources_modified"] is False
    assert "parameter_precision_reference" not in result
    assert "auxiliary_cache_storage" not in result
    assert before == {str(run): _fingerprint(run) for run in runs}
    assert set(result["research_answers"]) == {"1_sharing", "2_residuals", "3_isolation", "4_tradeoff", "5_overheads", "6_order"}
    markdown = (tmp_path / "report" / "REPORT.md").read_text()
    assert "没有脱离业务偏好的唯一最优点" in markdown
    assert "完整 Frontier" in markdown
    assert "参数相似度精度参考" not in markdown
    with pytest.raises(FileExistsError):
        report_module.summarize_campaign(runs, tmp_path / "report")


def test_incomplete_runs_are_listed_without_reading_partial_metrics(tmp_path):
    run = tmp_path / "running"
    (run / "step0_a").mkdir(parents=True)
    (run / "step0_a" / "candidate_results.json").write_text("this file is intentionally invalid JSON")
    result = report_module.summarize_campaign([run], tmp_path / "report")
    assert result["status"] == "no_valid_completed_runs"
    assert len(result["incomplete_runs"]) == 1
    assert not result["runs"]


@pytest.mark.parametrize("defect", ["placeholder_routes", "cost_mismatch"])
def test_completed_but_invalid_evidence_is_excluded(tmp_path, adapters, defect):
    run = _completed(tmp_path / "completed", adapters, ["a"], "accuracy_first")
    if defect == "placeholder_routes":
        _write(run / "step0_a" / "routing_results.json", {"status": "post_freeze_required"})
    else:
        path = run / "step0_a" / "storage_accounting.json"
        cost = json.loads(path.read_text())
        cost["after_bytes"] += 10
        _write(path, cost)
    result = report_module.summarize_campaign([run], tmp_path / "report")
    assert not result["runs"]
    assert len(result["rejected_completed_runs"]) == 1
    assert not list((tmp_path / "report").glob("independent_references/*"))


def _snapshot(run, source, config_updates=None, backend_source=None):
    snapshot = run / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    (snapshot / "run.py").write_text(source)
    path = run / "run_config.json"
    config = json.loads(path.read_text())
    config.update(config_updates or {})
    config.setdefault("source_sha256", {})["run.py"] = hashlib.sha256(source.encode()).hexdigest()
    if backend_source is not None:
        (snapshot / "jvp_signatures.py").write_text(backend_source)
    _write(path, config)
    return config


def test_legacy_metrics_remain_valid_but_not_strict_jvp_or_complete_method(tmp_path, adapters):
    run = _completed(tmp_path / "legacy", adapters, ["a"], "accuracy_first")
    _snapshot(run, "from scfc_select_v2.signatures import SignatureBank\nbank = SignatureBank(composed, cache)\n")
    audit_dir = tmp_path / "validation"
    audit_dir.mkdir()
    _write(audit_dir / "inherited_signature_semantics.json", {
        "source": "frozen scfc_select_v2/signatures.py",
        "matches": [{"module": "m", "signature_norm_for_zero_update": 3.25, "nonzero_coordinates": 7}],
        "observation": "nonzero zero-update signature"})
    before = _fingerprint(run)
    result = report_module.summarize_campaign([run], tmp_path / "legacy_report")
    assert len(result["runs"]) == 1
    assert not result["rejected_completed_runs"]
    semantics = result["runs"][0]["signature_semantics"]
    assert semantics["classification"] == "legacy_absolute_response"
    assert semantics["method_fidelity"] == "not_strict_jvp"
    assert semantics["strict_jvp_claim_supported"] is False
    assert semantics["legacy_zero_update_audit"]["nonzero_zero_update_modules"] == 1
    assert result["signature_semantics"]["classification"] == "legacy_absolute_response"
    assert result["complete_method_claim_supported"] is False
    assert result["execution_status"] == result["status"] == "partial_valid_evidence"
    assert result["runs"][0]["final"]["full_dev"]["macro_f1"] == .8
    assert _fingerprint(run) == before
    text = (tmp_path / "legacy_report" / "REPORT.md").read_text()
    assert "不能据此建立严格 Jacobian 方法的有效性结论" in text
    assert "不能作为共享成功的证据" in text
    assert text.index("函数响应语义与结论边界") < text.index("完成运行与独立部署对照")
    assert "--signature-backend legacy_response" in text


def test_jvp_name_without_saved_implementation_provenance_stays_unknown(tmp_path, adapters):
    run = _completed(tmp_path / "unverified", adapters, ["a"], "accuracy_first")
    config = _snapshot(run, "from .jvp_signatures import JVPSignatureBank\nbank = JVPSignatureBank(composed, cache)\n",
                       {"signature_backend": "jvp"})
    semantics = report_module.signature_semantics(run, config)
    assert semantics["classification"] == "unknown"
    assert semantics["strict_jvp_claim_supported"] is False
    assert semantics["complete_method_claim_supported"] is False
    # A missing snapshot must not be inferred from the active workspace.
    (run / "source_snapshot" / "run.py").unlink()
    assert report_module.signature_semantics(run, config)["classification"] == "unknown"


def test_supported_jvp_provenance_preserves_numerical_audit_hash_without_efficacy_claim(tmp_path, adapters):
    run = _completed(tmp_path / "jvp", adapters, ["a"], "accuracy_first")
    backend_source = "class JVPSignatureBank:\n    signature_kind = 'jvp_attention_output_at_frozen_base'\n"
    evidence = run / "validation.json"
    _write(evidence, {"zero_update": {"norm": 0., "passed": True}, "linearity": {"max_error": 1e-8, "passed": True}})
    metadata = {"backend": "jvp", "semantics": "strict_jvp", "source_file": "jvp_signatures.py",
                "source_sha256": hashlib.sha256(backend_source.encode()).hexdigest(),
                "validation": {"zero_update": True, "linearity": True},
                "validation_evidence": {"path": "validation.json", "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()}}
    config = _snapshot(run, "from .jvp_signatures import JVPSignatureBank\nbank = JVPSignatureBank(composed, cache)\n",
                       {"signature_backend": "jvp", "signature_provenance": metadata,
                        "signature_validation_path": str(evidence),
                        "dense_cache_sources": [str(tmp_path / "preserved_jvp")]}, backend_source=backend_source)
    semantics = report_module.signature_semantics(run, config)
    assert semantics["classification"] == "jvp"
    assert semantics["strict_jvp_claim_supported"] is True
    assert semantics["derivative_scope"] == "local_attention_output_at_frozen_base_inputs"
    assert semantics["end_to_end_logit_derivative"] is False
    assert semantics["numerical_validation_evidence"]["hash_verified"] is True
    assert semantics["numerical_validation_evidence"]["record"]["zero_update"]["norm"] == 0.
    assert semantics["method_efficacy_established"] is False
    assert semantics["complete_method_claim_supported"] is False
    report_module.summarize_campaign([run], tmp_path / "jvp_report")
    markdown = (tmp_path / "jvp_report" / "REPORT.md").read_text()
    assert "局部 attention 输出" in markdown
    assert "端到端 logit 导数" in markdown
    assert "--signature-backend jvp" in markdown
    assert f"--signature-validation {evidence.resolve()}" in markdown
    assert f"--reuse-dense-cache {(tmp_path / 'preserved_jvp').resolve()}" in markdown
    # Validation tampering cannot be silently blessed by the jvp config label.
    _write(evidence, {"zero_update": {"norm": 100., "passed": False}})
    assert report_module.signature_semantics(run, config)["classification"] == "unknown"


def test_comment_only_or_hash_mismatched_source_does_not_identify_backend(tmp_path, adapters):
    run = _completed(tmp_path / "unknown", adapters, ["a"], "accuracy_first")
    config = _snapshot(run, "# from scfc_select_v2.signatures import SignatureBank\n# bank = SignatureBank(x, y)\n")
    assert report_module.signature_semantics(run, config)["classification"] == "unknown"
    config = _snapshot(run, "from scfc_select_v2.signatures import SignatureBank\nbank = SignatureBank(x, y)\n")
    config["source_sha256"]["run.py"] = "mismatched"
    assert report_module.signature_semantics(run, config)["classification"] == "unknown"


def test_reproduction_keeps_optional_independent_cache_inputs_and_timing_caveat(tmp_path, adapters):
    run = _completed(tmp_path / "legacy", adapters, ["a"], "accuracy_first")
    config = json.loads((run / "run_config.json").read_text())
    source = tmp_path / "preserved"
    config["independent_cache_sources"] = [str(source)]
    _write(run / "run_config.json", config)
    report_module.summarize_campaign([run], tmp_path / "report")
    markdown = (tmp_path / "report" / "REPORT.md").read_text()
    assert f"--reuse-independent-cache {source.resolve()}" in markdown
    assert "更新用时不能直接与复用缓存的运行比较" in markdown


def test_order_comparison_does_not_conflate_backend_or_implementation_changes():
    def run(order, classification, source_hash=None):
        return {"policy": "accuracy_first", "seed": 13, "order": order,
                "signature_semantics": {"classification": classification,
                                        "signature_provenance": {"source_sha256": source_hash}}}
    legacy = run(["a", "b"], "legacy_absolute_response")
    jvp = run(["b", "a"], "jvp", "implementation-1")
    # No final metrics are needed: these pairs must be excluded before any
    # numeric change can be labeled an admission-order effect.
    assert report_module.order_comparisons([legacy, jvp]) == []
    assert report_module.order_comparisons([run(["a", "b"], "unknown"), run(["b", "a"], "unknown")]) == []
    assert report_module.order_comparisons([run(["a", "b"], "jvp", "v1"), run(["b", "a"], "jvp", "v2")]) == []


def test_explicit_legacy_branch_is_identified_with_jvp_import_available(tmp_path, adapters):
    run = _completed(tmp_path / "legacy_branch", adapters, ["a"], "accuracy_first")
    source = ("from scfc_select_v2.signatures import SignatureBank\n"
              "if config.signature_backend == 'jvp':\n"
              "    from .jvp_signatures import JVPSignatureBank\n"
              "    bank = JVPSignatureBank(composed, cache)\n"
              "else:\n"
              "    bank = SignatureBank(composed, cache)\n")
    config = _snapshot(run, source, {"signature_backend": "legacy_response"})
    semantics = report_module.signature_semantics(run, config)
    assert semantics["classification"] == "legacy_absolute_response"
    assert semantics["method_fidelity"] == "not_strict_jvp"


def _precision_fixture(tmp_path, adapters):
    """Small scalar evidence for report validation, not a numerical experiment."""
    run = _completed(tmp_path / "precision_run", adapters, ["a", "b"], "accuracy_first")
    repo = _SCRIPT.parents[2]
    code = {str(repo / name): hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in (
        "scfc_select_v3/compatibility.py", "scfc_select_v2/lora_io.py", "scfc_lora/shared_baseline.py",
        "scfc_lora/parameter_ops.py", "scfc_lora/lora_composition.py")}
    snapshot = run / "source_snapshot" / "compatibility.py"
    snapshot.write_bytes((repo / "scfc_select_v3/compatibility.py").read_bytes())
    config_path = run / "run_config.json"
    config = json.loads(config_path.read_text())
    config["cpu_threads"] = 8
    config["source_sha256"]["compatibility.py"] = code[str(repo / "scfc_select_v3/compatibility.py")]
    _write(config_path, config)
    audit_path = run / "step1_b" / "audit.json"
    audit = json.loads(audit_path.read_text())
    audit["compatibility"] = {"candidate_a": {"seed_scene": "a", "parameter_space_similarity": .204}}
    _write(audit_path, audit)
    inputs = {scene: {"adapter_dir": path, "source_files": {
        name: {"path": str(Path(path) / name), "sha256": hashlib.sha256((Path(path) / name).read_bytes()).hexdigest(),
               "size_bytes": (Path(path) / name).stat().st_size}
        for name in ("adapter_model.safetensors", "adapter_config.json")}}
        for scene, path in adapters.items()}
    statistics = {"dot": .2, "norm_squared_a": 1., "norm_squared_b": 1., "norm_a": 1., "norm_b": 1.,
                  "denominator": 1., "cosine": .2}
    unit = 2. ** -53
    factor = 17 * unit / (1 - 17 * unit) + 8 * unit / (1 - 8 * unit) + 8 * unit
    def difference(actual, reference):
        delta = actual - reference
        return {"actual_minus_reference": delta, "absolute_difference": abs(delta),
                "relative_difference_to_abs_reference": abs(delta) / abs(reference),
                "signed_relative_difference_to_reference": delta / reference}
    pair = {"pair": ["a", "b"], "dimension": 16, "module_count": 1, "source_adapters": inputs,
            "production_float32": {"cosine": .204}, "reference_float64_module_streaming": statistics,
            "independent_float64_numpy_chunked": {**statistics, "sum_absolute_products": .2, "chunk_elements": 4, "chunks_total": 4},
            "production_vs_reference": {"cosine": difference(.204, .2)},
            "reference_vs_independent": {"cosine": difference(.2, .2)},
            "modules": [{"module": "m", "shape": [4, 4], "dimension": 16, "torch_float64": statistics,
                         "numpy_chunked_float64": statistics}],
            "independent_sum_validation": {"unit_roundoff": unit, "bound_factor": factor, "passed": True,
                "components": {key: {"absolute_difference": 0., "conservative_forward_error_bound": factor * statistics[key],
                                     "within_bound": True} for key in ("dot", "norm_squared_a", "norm_squared_b")}}}
    record = {"schema_version": 1, "analysis": "parameter_similarity_precision_reference",
              "status": "completed_with_documented_float32_sensitivity",
              "mathematical_target": "Cosine of identical CPU float32 dense LoRA deltas produced by the production adapter_deltas path, concatenating the sorted common module keys. The float64 reference changes reduction precision only; it does not redensify LoRA factors in double precision.",
              "environment": {"torch_cuda_initialized_at_start": False, "torch_cuda_initialized_at_end": False,
                              "torch_threads_production_and_densification": 8},
              "analysis_script": {"source_text": "# scalar test evidence\n", "sha256": hashlib.sha256(b"# scalar test evidence\n").hexdigest()},
              "inputs": inputs, "production_code_sha256": code,
              "production_compatibility_snapshot_checks": {str(snapshot): {"sha256": config["source_sha256"]["compatibility.py"]}},
              "run_config_sha256": {str(config_path): hashlib.sha256(config_path.read_bytes()).hexdigest()},
              # Only the config existed at this synthetic historical snapshot;
              # step1_b is a later admission and must still be checked by pair.
              "historical_input_snapshot_sha256": {str(config_path): hashlib.sha256(config_path.read_bytes()).hexdigest()},
              "pair_count": 1, "pairs": [pair], "all_target_seed_rankings": {
                  scene: {"production_rank_descending": [other], "reference_rank_descending": [other], "ranking_changed": False}
                  for scene, other in (("a", "b"), ("b", "a"))},
              "reference_algorithm": "fixture module float64 reduction", "independent_reference_algorithm": "fixture NumPy chunk reduction",
              "limitations": ["Scalar report fixture; not scientific evidence."]}
    reference_path = tmp_path / "explicit_precision_reference.json"
    _write(reference_path, record)
    return run, reference_path, record


def _precision_report(run, path, output):
    return report_module.summarize_campaign([run], output, parameter_precision_reference_path=path,
                                            parameter_precision_reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_precision_reference_preserves_originals_and_reports_dual_values_and_later_groups(tmp_path, adapters):
    run, path, record = _precision_fixture(tmp_path, adapters)
    before, reference_before = _fingerprint(run), path.read_bytes()
    baseline = report_module.summarize_campaign([run], tmp_path / "baseline")
    assert "parameter_precision_reference" not in baseline
    assert not (tmp_path / "baseline" / "parameter_precision_reference.json").exists()
    result = _precision_report(run, path, tmp_path / "with_precision")
    precision = result["parameter_precision_reference"]
    pair = precision["pairs"][0]
    assert precision["hash_verified"] and precision["sha256"] == hashlib.sha256(reference_before).hexdigest()
    assert Path(precision["copied_path"]).read_bytes() == reference_before
    assert precision["copied_sha256"] == precision["sha256"]
    assert pair["production_float32"] == .204 and pair["reference_float64"] == .2
    assert pair["difference"] == record["pairs"][0]["production_vs_reference"]["cosine"]
    assert pair["run_occurrences"][0]["seed_scene"] == "a"
    assert pair["run_occurrences"][0]["exact_production_match"]
    assert pair["rank_checks"]["a"]["production_rank"] == pair["rank_checks"]["a"]["reference_rank"] == 1
    assert not precision["any_ranking_changed"]
    assert precision["current_group_rankings"][0]["reference_groups_descending"] == ["candidate_a"]
    assert baseline["runs"][0]["steps"] == result["runs"][0]["steps"]
    assert baseline["runs"][0]["final"] == result["runs"][0]["final"]
    assert before == _fingerprint(run) and path.read_bytes() == reference_before
    markdown = (tmp_path / "with_precision" / "REPORT.md").read_text()
    assert "0.204000000" in markdown and "0.200000000" in markdown and "2.0000%" in markdown
    assert "同一 dense" in markdown and "不能笼统视为一般噪声" in markdown
    assert "均未改变" in markdown and "未改变原始选中候选、F1、部署 bytes 或任何 Frontier" in markdown


@pytest.mark.parametrize("defect", ["scope", "pair_scene", "duplicate_pair", "missing_pair", "nan", "reference_cosine",
                                    "independent_statistics", "chunk_dimensions", "difference", "ranking", "script_hash", "code_hash",
                                    "adapter_source", "config_hash", "snapshot_hash", "original_value"])
def test_invalid_precision_reference_is_rejected_without_report(tmp_path, adapters, defect):
    run, path, record = _precision_fixture(tmp_path, adapters)
    pair = record["pairs"][0]
    if defect == "scope":
        record["mathematical_target"] = "redensify LoRA factors in float64"
    elif defect == "pair_scene":
        pair["pair"] = ["a", "foreign"]
    elif defect == "duplicate_pair":
        record["pairs"].append(pair)
    elif defect == "missing_pair":
        record["pairs"] = []
    elif defect == "nan":
        pair["production_float32"]["cosine"] = float("nan")
    elif defect == "reference_cosine":
        pair["reference_float64_module_streaming"]["cosine"] = .25
    elif defect == "independent_statistics":
        pair["independent_float64_numpy_chunked"]["dot"] = .3
    elif defect == "chunk_dimensions":
        pair["independent_float64_numpy_chunked"]["chunks_total"] = 3
    elif defect == "difference":
        pair["production_vs_reference"]["cosine"]["absolute_difference"] = 0.
    elif defect == "ranking":
        record["all_target_seed_rankings"]["a"]["ranking_changed"] = True
    elif defect == "script_hash":
        record["analysis_script"]["source_text"] += "# changed\n"
    elif defect == "code_hash":
        record["production_code_sha256"][str(_SCRIPT.parents[2] / "scfc_select_v2/lora_io.py")] = "0" * 64
    elif defect == "adapter_source":
        config_path = run / "run_config.json"
        config = json.loads(config_path.read_text())
        config["temp_adapters"]["b"] = adapters["a"]
        _write(config_path, config)
        record["run_config_sha256"][str(config_path)] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    elif defect == "config_hash":
        record["run_config_sha256"][str(run / "run_config.json")] = "0" * 64
    elif defect == "snapshot_hash":
        (run / "source_snapshot" / "compatibility.py").write_text("# wrong implementation\n")
    elif defect == "original_value":
        audit_path = run / "step1_b" / "audit.json"
        audit = json.loads(audit_path.read_text())
        audit["compatibility"]["candidate_a"]["parameter_space_similarity"] = .205
        _write(audit_path, audit)
    _write(path, record)
    with pytest.raises(report_module.EvidenceError, match="invalid parameter precision reference"):
        _precision_report(run, path, tmp_path / "rejected")
    assert not (tmp_path / "rejected" / "campaign_report.json").exists()
    assert not (tmp_path / "rejected" / "REPORT.md").exists()
    assert not (tmp_path / "rejected" / "independent_references").exists()


def test_precision_reference_requires_explicit_matching_hash_and_complete_runs(tmp_path, adapters):
    run, path, _ = _precision_fixture(tmp_path, adapters)
    with pytest.raises(report_module.EvidenceError, match="both.*path.*SHA256"):
        report_module.summarize_campaign([run], tmp_path / "missing_hash", parameter_precision_reference_path=path)
    with pytest.raises(report_module.EvidenceError, match="SHA256 mismatch"):
        report_module.summarize_campaign([run], tmp_path / "wrong_hash", parameter_precision_reference_path=path,
                                         parameter_precision_reference_sha256="0" * 64)
    (run / "run_summary.json").unlink()
    with pytest.raises(report_module.EvidenceError, match="all requested runs to be complete and valid"):
        _precision_report(run, path, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete" / "REPORT.md").exists()


def _cache_grid(tmp_path, adapters):
    runs = [_completed(tmp_path / f"{order_name}_{policy}", adapters, order, policy)
            for order_name, order in (("forward", ["a", "b"]), ("reverse", ["b", "a"]))
            for policy in ("storage_first", "accuracy_first")]
    cache = tmp_path / "shared_signature_cache"
    projection = cache / "projections"
    projection.mkdir(parents=True)
    (cache / "jvp_one.pt").write_bytes(b"not a tensor")
    (cache / "jvp_two.pt").write_bytes(b"also not a tensor")
    (cache / "metadata.json").write_bytes(b"other cache metadata")
    (projection / "array.npy").write_bytes(b"projection bytes")
    _write(projection / "manifest.json", {"fixture": "metadata-only inventory"})
    declaration = {"path": str(projection),
                   "manifest_sha256": hashlib.sha256((projection / "manifest.json").read_bytes()).hexdigest(),
                   "actual_serialized_bytes": sum(path.stat().st_size for path in projection.iterdir())}
    # Alias declarations must not count this shared directory again.
    alias = tmp_path / "cache_alias"
    alias.symlink_to(cache, target_is_directory=True)
    for index, run in enumerate(runs):
        path = run / "run_config.json"
        config = json.loads(path.read_text())
        config["signature_cache_root"] = str(cache if index % 2 == 0 else alias)
        config["signature_provenance"] = {"projection_precomputation": declaration}
        _write(path, config)
    return runs, cache, projection


def test_completed_grid_inventory_deduplicates_shared_paths_and_preserves_metrics(tmp_path, adapters, monkeypatch):
    runs, cache, projection = _cache_grid(tmp_path, adapters)
    before = {str(run): _fingerprint(run) for run in runs}
    cache_before = _fingerprint(cache)
    baseline = [report_module.inspect_completed_run(run) for run in sorted(runs)]

    def no_tensor_load(*args, **kwargs):
        raise AssertionError("auxiliary cache inventory must not deserialize tensors")

    original_snapshot = report_module.auxiliary_cache_storage
    def guarded_snapshot(*args):
        with monkeypatch.context() as context:
            context.setattr(torch, "load", no_tensor_load)
            context.setattr(report_module, "safe_open", no_tensor_load)
            return original_snapshot(*args)
    monkeypatch.setattr(report_module, "auxiliary_cache_storage", guarded_snapshot)
    result = report_module.summarize_campaign(runs, tmp_path / "report")
    snapshot = result["auxiliary_cache_storage"]
    assert result["status"] == "complete_order_policy_grid"
    assert snapshot["directory_listing_and_metadata_stable"]
    assert snapshot["snapshot_started_utc"].endswith("+00:00")
    assert len(snapshot["caches"]) == 1
    row = snapshot["caches"][0]
    assert row["path"] == str(cache.resolve())
    assert row["consumer_runs"] == sorted(run.name for run in runs)
    assert row["jvp_signatures"] == {"file_count": 2, "actual_serialized_bytes": len(b"not a tensoralso not a tensor")}
    assert row["other_cache_files"] == {"file_count": 1, "actual_serialized_bytes": len(b"other cache metadata")}
    projection_bytes = sum(path.stat().st_size for path in projection.iterdir())
    assert row["projections"] == {"file_count": 2, "actual_serialized_bytes": projection_bytes}
    assert snapshot["projection_caches"][0]["actual_serialized_bytes"] == projection_bytes
    actual = sum(path.stat().st_size for path in cache.rglob("*") if path.is_file())
    assert row["actual_serialized_bytes"] == snapshot["totals"]["actual_serialized_bytes"] == actual
    assert len({item["path"] for item in row["files"]}) == snapshot["totals"]["file_count"] == 5
    assert sum(row[category]["actual_serialized_bytes"] for category in ("jvp_signatures", "projections", "other_cache_files")) == actual
    assert [item["steps"] for item in baseline] == [item["steps"] for item in result["runs"]]
    assert not snapshot["deployment_metrics_modified"] and not snapshot["prediction_audit_files_included"]
    assert before == {str(run): _fingerprint(run) for run in runs} and cache_before == _fingerprint(cache)
    markdown = (tmp_path / "report" / "REPORT.md").read_text()
    assert "完成后辅助缓存占用" in markdown and "不能称为 measured peak" in markdown
    assert "不代表最小必需量、各次接入时占用或历史峰值" in markdown
    assert "Projection 已包含在该合计中" in markdown


@pytest.mark.parametrize("defect", ["missing_cache", "missing_projection", "projection_bytes", "new_file", "resize_file"])
def test_auxiliary_cache_missing_or_unstable_evidence_refuses_final_report(tmp_path, adapters, monkeypatch, defect):
    runs, cache, projection = _cache_grid(tmp_path, adapters)
    if defect == "missing_cache":
        cache.rename(tmp_path / "moved_cache")
    elif defect == "missing_projection":
        projection.rename(cache / "moved_projection")
    elif defect == "projection_bytes":
        (projection / "array.npy").write_bytes(b"changed size")
    else:
        original = report_module._cache_inventory
        calls = 0
        def changed_inventory(roots):
            nonlocal calls
            calls += 1
            if calls == 2:
                (cache / ("jvp_new.pt" if defect == "new_file" else "jvp_one.pt")).write_bytes(b"concurrent cache growth")
            return original(roots)
        monkeypatch.setattr(report_module, "_cache_inventory", changed_inventory)
    with pytest.raises(report_module.EvidenceError, match="cache"):
        report_module.summarize_campaign(runs, tmp_path / "refused_report")
    assert not (tmp_path / "refused_report" / "REPORT.md").exists()
    assert not (tmp_path / "refused_report" / "campaign_report.json").exists()


@pytest.mark.parametrize("pending_run", [False, True])
def test_incomplete_grid_never_inventories_auxiliary_cache(tmp_path, adapters, monkeypatch, pending_run):
    runs, cache, _ = _cache_grid(tmp_path, adapters)
    if pending_run:
        (runs[-1] / "run_summary.json").unlink()
    else:
        runs = runs[:2]
    cache.rename(tmp_path / "missing_but_unmeasured_cache")
    def forbidden(*args):
        raise AssertionError("do not freeze a partial campaign cache snapshot")
    monkeypatch.setattr(report_module, "_cache_inventory", forbidden)
    result = report_module.summarize_campaign(runs, tmp_path / "partial_report")
    assert result["status"] == "partial_valid_evidence"
    assert "auxiliary_cache_storage" not in result
