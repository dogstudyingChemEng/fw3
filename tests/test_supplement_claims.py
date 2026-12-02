"""Complete-summary claim reporting: positive, negative, missing and undefined evidence."""

import importlib.util
import difflib
import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from statistics import mean

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/report_supplement_claims.py"
spec = importlib.util.spec_from_file_location("supplement_claims", SCRIPT)
claims = importlib.util.module_from_spec(spec)
spec.loader.exec_module(claims)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


@pytest.fixture
def campaign(tmp_path):
    protocol = {"plan_version": "claim-fixture", "crossner_seeds": [13, 42, 123],
                "fewnerd_seeds": [13, 42, 123, 2026, 3407], "epsilon": 0.05}
    write(tmp_path / "protocol.json", protocol)
    (tmp_path / "manuscript_revision_checklist.md").write_text(
        "# Historical checklist\n- [ ] Correct the old 19.97% algorithm label.\n- [x] Already checked provenance.\n"
    )
    return tmp_path


def metric(scores, reference, candidate):
    per_scene = {scene: {"candidate": candidate, "f1": score, "i8_f1": reference[scene],
                         "recovery": score / reference[scene] if reference[scene] > 0 else None}
                 for scene, score in scores.items()}
    violations = [scene for scene, row in per_scene.items() if row["recovery"] is not None and row["recovery"] < 0.95]
    undefined = [scene for scene, row in per_scene.items() if row["recovery"] is None]
    return {"per_scene": per_scene, "mean_f1": mean(scores.values()),
            "all_feasible": not violations and not undefined,
            "violation_scenes": violations, "undefined_reference_scenes": undefined}


def make_block(root, dataset="crossner", *, ratios=None, zero_reference_seed=None,
               nonpositive_seed=None, method_scores=None, include_i3=True, write_gate=True):
    protocol = json.loads((root / "protocol.json").read_text())
    seeds = protocol[f"{dataset}_seeds"]
    scenes = [f"scene{i}" for i in range(5 if dataset == "crossner" else 11)]
    ratios = ratios or [0.98] * len(seeds)
    methods = list(claims.POLICIES) + (["I3"] if include_i3 else [])
    if dataset == "crossner":
        methods += [right for _, right in claims.PAIRS]
    frozen = {"kind": "validation_only_decision_freeze", "split_used": "val",
              "dataset": dataset, "plan_version": protocol["plan_version"], "protocol": protocol,
              "expected_seeds": list(map(str, seeds)), "policy_ids": list(claims.POLICIES),
              "schema_types": {scene: ["person"] for scene in scenes}, "source": scenes[0],
              "seeds": {}, "baselines": {}, "test_union": {},
              "i3_branch": {"enabled": include_i3, "frozen_before_test": True}}
    report = {"status": "complete", "dataset": dataset, "plan_version": protocol["plan_version"],
              "expected_seeds": seeds, "source": scenes[0], "test_freeze": f"{dataset}/test_freeze.json",
              "per_seed": {}, "paired_comparisons": {}}
    for index, seed in enumerate(seeds):
        key = str(seed)
        reference = {scene: 0.8 for scene in scenes}
        if seed == zero_reference_seed:
            reference[scenes[0]] = 0.0
        report["per_seed"][key] = {}
        frozen["seeds"][key], frozen["baselines"][key] = {"policies": {}}, {}
        frozen["test_union"][key] = {scene: [] for scene in scenes}
        for method in methods:
            candidate = method.lower().replace("-", "_")
            if method == "I8":
                scores = reference.copy()
            elif method in {"P", "O-P"}:
                scores = {scene: value * ratios[index] for scene, value in reference.items()}
            else:
                default = {"F2": 0.81, "F2-src0": 0.82, "I3": 0.79}.get(method, 0.8 if method in claims.POLICIES else 0.77)
                override = (method_scores or {}).get(method, default)
                score = override[index] if isinstance(override, list) else override
                scores = {scene: score if base else 0.0 for scene, base in reference.items()}
            row = metric(scores, reference, candidate)
            span = metric({scene: value * 0.9 for scene, value in scores.items()},
                          {scene: value * 0.9 for scene, value in reference.items()}, candidate)
            payload = {"I8": 1000, "I3": 375, "F2": 450, "F2-src0": 400}.get(method, 600)
            if "r16" in method:
                payload = 399
            elif "r18" in method:
                payload = 449
            if method in {"P", "O-P"} and seed == nonpositive_seed:
                payload = 1100
            package = payload + 200
            row.update(span_evaluation=span, mean_span_f1=span["mean_f1"], cost={
                "payload_bytes": payload, "package_bytes": package, "reference_payload_bytes": 1000,
                "reference_package_bytes": 1200, "payload_savings": 1 - payload / 1000,
                "package_savings": 1 - package / 1200,
            })
            report["per_seed"][key][method] = row
            choices = {scene: candidate for scene in scenes}
            target = frozen["seeds"][key]["policies"] if method in claims.POLICIES else frozen["baselines"][key]
            target[method] = {"choices": choices}
            for scene in scenes:
                frozen["test_union"][key][scene].append(candidate)
    pairs = claims.PAIRS if dataset == "crossner" else []
    if include_i3:
        pairs = [*pairs, ("P", "I3")]
    for left, right in pairs:
        report["paired_comparisons"][f"{left} minus {right}"] = claims.paired_summary(
            {seed: rows[left]["mean_f1"] for seed, rows in report["per_seed"].items()},
            {seed: rows[right]["mean_f1"] for seed, rows in report["per_seed"].items()},
        )
    if dataset == "crossner":
        eligible = [seed for seed, rows in report["per_seed"].items()
                    if rows["P"]["all_feasible"] and rows["P"]["cost"]["payload_savings"] > 0]
        gate = {"run_b4": len(eligible) >= 2, "eligible_count": len(eligible), "eligible_seeds": eligible,
                "expected_seeds": list(map(str, seeds)), "required_count": 2}
        report["m3_gate"] = gate
        if write_gate:
            write(root / "m3_go.json", gate)
    write(root / dataset / "test_freeze.json", frozen)
    write(root / dataset / "summary.json", report)
    return report, frozen


def test_complete_positive_blocks_supply_evidence_but_do_not_edit_paper(campaign):
    make_block(campaign)
    make_block(campaign, "fewnerd")
    result = claims.build_report(campaign)
    assert result["status"] == "evidence_available"
    assert result["C1"]["crossner"]["eligible_count"] == 3
    assert result["C1"]["fewnerd"]["eligible_count"] == 5
    assert result["paper_edits_applied"] is False and result["tmlr_acceptance_assessment"] is False
    assert len(result["C2"]["comparisons"]) == 6
    assert all(row["status"] == "positive_paired_difference" for row in result["C2"]["comparisons"])
    first = result["C2"]["comparisons"][0]
    assert first["actual_cost_per_seed"]["13"]["payload_difference_left_minus_right"] == 1
    assert first["paired"]["per_seed"]["13"] > 0
    assert result["I3_alternative"]["crossner"]["comparisons"][1]["evidence_source"].endswith("reporting only")
    assert len(result["historical_checklist"]["original_open_items"]) == 1
    assert result["historical_checklist"]["application"]["status"] == "not_recorded"
    text = claims.markdown(result)
    assert "历史暴露" in text and "共享文本" in text and "尚未应用" in text


def test_two_of_three_allocates_b4_but_does_not_pass_strict_c1(campaign):
    make_block(campaign, ratios=[0.98, 0.98, 0.9])
    result = claims.build_report(campaign)
    assert result["C1"]["crossner"]["status"] == "strict_criterion_not_met"
    assert result["C1"]["crossner"]["eligible_count"] == 2
    assert result["M3"]["run_b4"] is True
    assert result["M3"]["allocation_required_count"] == 2
    assert result["M3"]["strict_C1_required_count"] == 3
    assert result["blocks"]["fewnerd"]["status"] == "pending"
    assert result["status"] == "pending"


def test_negative_gate_means_b4_not_evaluated_not_missing_or_zero(campaign):
    make_block(campaign, ratios=[0.98, 0.9, 0.9])
    result = claims.build_report(campaign)
    assert result["status"] == "evidence_available"
    assert result["M3"]["run_b4"] is False
    assert result["blocks"]["fewnerd"]["status"] == "not_evaluated_by_predeclared_gate"
    assert "per_seed" not in result["C1"]["fewnerd"]
    assert "按预定规则未运行" in claims.markdown(result)


def test_missing_m3_is_pending_even_when_crossner_is_complete(campaign):
    make_block(campaign, ratios=[0.9, 0.9, 0.9], write_gate=False)
    result = claims.build_report(campaign)
    assert result["M3"]["status"] == "pending"
    assert result["blocks"]["fewnerd"]["status"] == "pending"
    assert "run_b4" not in result["M3"]


def test_undefined_i8_reference_and_negative_payload_remain_explicit(campaign):
    make_block(campaign, zero_reference_seed=13, nonpositive_seed=42)
    result = claims.build_report(campaign)
    rows = {row["seed"]: row for row in result["C1"]["crossner"]["per_seed"]}
    assert rows["13"]["entity_set"]["undefined_reference_scenes"] == ["scene0"]
    assert rows["13"]["entity_set"]["max_relative_loss"] is None
    assert rows["42"]["cost"]["payload_savings"] < 0
    assert result["C1"]["crossner"]["eligible_count"] == 1
    assert not rows["13"]["passes_primary_and_positive_payload"]


def test_paired_interval_crossing_zero_is_not_called_equivalence(campaign):
    make_block(campaign, method_scores={"TA-r18-calibrated": [0.8, 0.83, 0.78]})
    result = claims.build_report(campaign)
    row = next(row for row in result["C2"]["comparisons"] if row["comparison"] == "F2 minus TA-r18-calibrated")
    assert row["paired"]["ci95"][0] < 0 < row["paired"]["ci95"][1]
    assert row["status"] == "inconclusive_not_equivalence"
    assert row["equivalence_claim"] is False


def test_weak_ties_does_not_hide_negative_ta_and_ssr_comparisons(campaign):
    scores = {right: (0.001 if right.startswith("TIES") else 0.9) for _, right in claims.PAIRS}
    make_block(campaign, method_scores=scores)
    rows = claims.build_report(campaign)["C2"]["comparisons"]
    assert sum(row["status"] == "negative_paired_difference" for row in rows) == 4
    assert sum(row["status"] == "positive_paired_difference" for row in rows) == 2
    assert all(row["generalizes_to_other_merges"] is False for row in rows)


def test_historical_400_panel_never_substitutes_for_complete_test(campaign):
    report, _ = make_block(campaign, ratios=[0.9, 0.9, 0.9])
    report["historical_first400_view"] = {"per_seed": {"forged": "perfect results"},
                                           "paired_comparisons": {"F2 minus TA-r18-calibrated": {"mean": 999}}}
    write(campaign / "crossner/summary.json", report)
    result = claims.build_report(campaign)
    assert result["C1"]["crossner"]["eligible_count"] == 0
    assert all(abs(row["paired"]["mean"]) < 1 for row in result["C2"]["comparisons"])


@pytest.mark.parametrize("damage", ["seed", "version", "choice", "payload", "policy", "nonfinite"])
def test_complete_label_alone_does_not_make_inconsistent_summary_usable(campaign, damage):
    report, _ = make_block(campaign)
    if damage == "seed":
        del report["per_seed"]["123"]
    elif damage == "version":
        report["plan_version"] = "wrong-version"
    elif damage == "choice":
        report["per_seed"]["13"]["P"]["per_scene"]["scene0"]["candidate"] = "unselected"
    elif damage == "payload":
        report["per_seed"]["13"]["P"]["cost"]["payload_savings"] = 0.99
    elif damage == "policy":
        del report["per_seed"]["13"]["V2"]
    else:
        report["per_seed"]["13"]["P"]["per_scene"]["scene0"]["f1"] = float("nan")
    write(campaign / "crossner/summary.json", report)
    result = claims.build_report(campaign)
    assert result["blocks"]["crossner"]["status"] == "invalid_evidence"
    assert "per_seed" not in result["C1"]["crossner"]
    assert result["status"] == "pending"


def test_unfinished_block_is_not_analyzed_and_absent_blocks_stay_pending(campaign):
    write(campaign / "crossner/summary.json", {"status": "incomplete", "per_seed": "do not analyze"})
    result = claims.build_report(campaign)
    assert result["status"] == "pending"
    assert result["C1"]["crossner"] == {"status": "pending"}
    assert all(row["status"] == "pending" for row in result["C2"]["comparisons"])


def test_b4_requires_all_five_seeds_and_discloses_disabled_i3_branch(campaign):
    make_block(campaign)
    make_block(campaign, "fewnerd", ratios=[0.98, 0.98, 0.98, 0.98, 0.9], include_i3=False)
    result = claims.build_report(campaign)
    assert result["C1"]["fewnerd"]["eligible_count"] == 4
    assert result["C1"]["fewnerd"]["status"] == "strict_criterion_not_met"
    assert result["I3_alternative"]["fewnerd"]["status"] == "not_evaluated_by_registered_branch"


def test_bad_or_missing_paired_statistics_do_not_silently_become_support(campaign):
    report, _ = make_block(campaign, ratios=[0.9, 0.9, 0.9])
    report["paired_comparisons"]["F2 minus TA-r18-calibrated"]["ci95"] = [0.9, 1.0]
    del report["paired_comparisons"]["F2-src0 minus SSR-r16-calibrated"]
    write(campaign / "crossner/summary.json", report)
    result = claims.build_report(campaign)
    rows = {row["comparison"]: row for row in result["C2"]["comparisons"]}
    assert rows["F2 minus TA-r18-calibrated"]["status"] == "invalid_evidence"
    assert rows["F2-src0 minus SSR-r16-calibrated"]["status"] == "pending"
    assert result["status"] == "pending"


def test_span_failure_is_not_inferred_away_by_entity_success(campaign):
    report, _ = make_block(campaign)
    row = report["per_seed"]["13"]["P"]
    reference = report["per_seed"]["13"]["I8"]["span_evaluation"]["per_scene"]
    span = metric({scene: 0.5 for scene in reference}, {scene: value["f1"] for scene, value in reference.items()}, "p")
    row.update(span_evaluation=span, mean_span_f1=span["mean_f1"])
    write(campaign / "crossner/summary.json", report)
    result = claims.build_report(campaign)
    first = result["C1"]["crossner"]["per_seed"][0]
    assert first["entity_set"]["all_feasible"] is True
    assert first["span_multiset"]["all_feasible"] is False


def test_cli_pending_report_does_not_change_sources_or_need_gpu(campaign):
    original = deepcopy(json.loads((campaign / "protocol.json").read_text()))
    result = subprocess.run([sys.executable, str(SCRIPT), "--campaign", str(campaign)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    saved = json.loads((campaign / "claim_evidence.json").read_text())
    assert saved["status"] == "pending"
    assert (campaign / "claim_evidence.md").exists()
    assert json.loads((campaign / "protocol.json").read_text()) == original


def test_historical_application_is_recorded_separately_from_new_narrative(campaign):
    note = campaign / "manuscript_corrections_applied.md"
    note.write_text("Historical corrections applied to the recorded scopes only.\n")
    edits_path = campaign / "documentation_history/m5_correction_edits.json"
    write(edits_path, [{"file": "paper.md", "scope": "historical numbers", "old": "old claim",
                       "new": "corrected historical claim", "evidence": "historical_recompute.json",
                       "occurrences": 1}])
    result = claims.build_report(campaign)
    application = result["historical_checklist"]["application"]
    assert application["status"] == "application_recorded_scope_limited"
    assert application["recorded_edit_count"] == 1 and application["recorded_files"] == ["paper.md"]
    assert application["all_checklist_items_completed"] is None and application["all_audits_passed"] is None
    assert set(application["record_sha256"]) == {str(path.relative_to(campaign)) for path in (note, edits_path)}
    assert result["paper_edits_applied"] is False and result["paper_edits_applied_scope"] == "external_new_narrative_application_record"
    assert result["new_experiment_narrative_status"] == "not_applied"
    assert all(action["section"] != "历史修正" for action in result["pending_paper_actions"])
    text = claims.markdown(result)
    assert "仍未应用）" not in text and "原未勾选状态不代表当前仍未应用" in text
    assert "本轮新实验叙述尚未应用" in text and "已另有1项历史修正记录" in text


@pytest.mark.parametrize("edits", [None, [], [{"file": "paper.md"}]])
def test_historical_application_note_alone_or_empty_log_is_not_completion(campaign, edits):
    (campaign / "manuscript_corrections_applied.md").write_text("An application record exists.\n")
    if edits is not None:
        write(campaign / "documentation_history/m5_correction_edits.json", edits)
    application = claims.build_report(campaign)["historical_checklist"]["application"]
    assert application["status"] == "incomplete_application_record"
    assert application["all_checklist_items_completed"] is None
    assert "recorded_edit_count" not in application


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def new_application(campaign, monkeypatch):
    make_block(campaign)
    make_block(campaign, "fewnerd")
    repository = campaign / "repository"
    repository.mkdir()
    monkeypatch.setattr(claims, "ROOT", repository)
    protocol = json.loads((campaign / "protocol.json").read_text())
    protocol_hash = digest(campaign / "protocol.json")
    write(campaign / "m0_frozen.json", {"ready_for_formal_runs": True, "plan_version": protocol["plan_version"],
                                       "protocol_sha256": protocol_hash})
    record = {"schema_version": 1, "kind": "supplement_new_narrative_application",
              "plan_version": protocol["plan_version"], "new_narrative_editing_complete": True,
              "protocol_sha256": protocol_hash, "m0_frozen_sha256": digest(campaign / "m0_frozen.json"),
              "summary_sha256": {name: digest(campaign / name / "summary.json") for name in ("crossner", "fewnerd")},
              "documents": []}
    for relative in claims.MANUSCRIPTS:
        before, after = "# 历史稿\n旧证据保留。\n", "# 修订稿\n旧证据保留。\n新增冻结结果及局限。\n"
        (repository / relative).write_text(after)
        backup_path = campaign / "documentation_history/new_narrative/before" / relative
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_text(before)
        diff_path = campaign / "documentation_history/new_narrative" / f"{relative}.diff"
        diff_path.write_text("".join(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                                       fromfile=f"a/{relative}", tofile=f"b/{relative}")))
        record["documents"].append({"path": relative, "sha256": digest(repository / relative),
                                    "new_narrative_complete": True,
                                    "backup": {"path": str(backup_path.relative_to(campaign)), "sha256": digest(backup_path)},
                                    "diff": {"path": str(diff_path.relative_to(campaign)), "sha256": digest(diff_path)}})
    write(campaign / claims.APPLICATION_RECORD, record)
    return record, repository


def test_new_application_binds_both_manuscripts_results_and_exact_diffs(campaign, new_application):
    result = claims.build_report(campaign)
    application = result["new_experiment_application"]
    assert application["status"] == "applied_record_verified"
    assert result["paper_edits_applied"] is True
    assert application["raw_result_audit_passed"] is None
    assert application["narrative_semantically_verified"] is None
    assert set(application["document_paths"]) == set(claims.MANUSCRIPTS)
    assert result["historical_checklist"]["application"]["status"] == "not_recorded"
    assert "文件身份已核对" in claims.markdown(result)
    assert all(row["status"] == "application_record_verified_not_semantic_review" for row in result["pending_paper_actions"])


def test_missing_new_record_never_inherits_historical_completion(campaign, new_application):
    (campaign / claims.APPLICATION_RECORD).unlink()
    (campaign / "manuscript_corrections_applied.md").write_text("Historical edits completed.\n")
    write(campaign / "documentation_history/m5_correction_edits.json", [{
        "file": "old.md", "scope": "history", "old": "old", "new": "corrected", "evidence": "audit", "occurrences": 1}])
    result = claims.build_report(campaign)
    assert result["new_experiment_narrative_status"] == "not_applied"
    assert result["paper_edits_applied"] is False
    assert result["historical_checklist"]["application"]["status"] == "application_recorded_scope_limited"


@pytest.mark.parametrize("damage", ["manuscript", "summary", "protocol", "m0", "backup", "diff"])
def test_changed_bound_files_mark_new_application_stale(campaign, new_application, damage):
    record, repository = new_application
    doc = record["documents"][0]
    paths = {"manuscript": repository / doc["path"], "summary": campaign / "fewnerd/summary.json",
             "protocol": campaign / "protocol.json", "m0": campaign / "m0_frozen.json",
             "backup": campaign / doc["backup"]["path"], "diff": campaign / doc["diff"]["path"]}
    with paths[damage].open("a") as stream:
        stream.write("\n")
    result = claims.build_report(campaign)
    assert result["new_experiment_narrative_status"] == "stale_application_record"
    assert result["paper_edits_applied"] is False


@pytest.mark.parametrize("damage", ["one_document", "document_not_done", "global_not_done", "incomplete_block", "missing_block"])
def test_partial_application_or_results_cannot_be_promoted(campaign, new_application, damage):
    record, _ = new_application
    if damage == "one_document":
        record["documents"].pop()
    elif damage == "document_not_done":
        record["documents"][1]["new_narrative_complete"] = False
    elif damage == "global_not_done":
        record["new_narrative_editing_complete"] = "true"
    elif damage == "incomplete_block":
        write(campaign / "fewnerd/summary.json", {"status": "pending", "per_seed": "must not analyze"})
    else:
        (campaign / "fewnerd/summary.json").unlink()
    write(campaign / claims.APPLICATION_RECORD, record)
    result = claims.build_report(campaign)
    assert result["new_experiment_narrative_status"] in {"incomplete_application_record", "blocked_incomplete_results"}
    assert result["paper_edits_applied"] is False


@pytest.mark.parametrize("damage", ["wrong_document", "forged_diff", "history_escape", "m0_mismatch"])
def test_invalid_application_evidence_rejected_even_with_updated_hash(campaign, new_application, damage):
    record, _ = new_application
    doc = record["documents"][0]
    if damage == "wrong_document":
        doc["path"] = "other.md"
    elif damage == "forged_diff":
        path = campaign / doc["diff"]["path"]
        path.write_text("Declared done but not an actual diff.\n")
        doc["diff"]["sha256"] = digest(path)
    elif damage == "history_escape":
        doc["backup"]["path"] = "documentation_history/../../outside.md"
    else:
        frozen = json.loads((campaign / "m0_frozen.json").read_text())
        frozen["protocol_sha256"] = "0" * 64
        write(campaign / "m0_frozen.json", frozen)
        record["m0_frozen_sha256"] = digest(campaign / "m0_frozen.json")
    write(campaign / claims.APPLICATION_RECORD, record)
    result = claims.build_report(campaign)
    assert result["new_experiment_narrative_status"] == "invalid_application_record"
    assert result["paper_edits_applied"] is False


@pytest.mark.parametrize("value", [None, [], {"schema_version": True}])
def test_malformed_new_record_is_rejected_without_crashing(campaign, value):
    write(campaign / claims.APPLICATION_RECORD, value)
    result = claims.build_report(campaign)
    assert result["new_experiment_narrative_status"] == "invalid_application_record"
    assert result["paper_edits_applied"] is False
