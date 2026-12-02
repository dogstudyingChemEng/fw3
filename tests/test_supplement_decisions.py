from copy import deepcopy

import pytest

from scfc_lora.supplement.decisions import (
    POLICIES,
    SourceValidationError,
    account_deployment,
    decide_seed,
    evaluate_strategy,
    freeze_decisions,
    i3_branch,
    m3_gate,
    paired_summary,
    select_b1_config,
)


def matrix():
    return {
        "source": {"i8": 0.5, "r0": 0.49, "r2": 0.45},
        "high": {"i8": 0.5, "r1": 0.48, "r2": 0.485, "r4": 0.5},
        "low": {"i8": 0.5, "r1": 0.4, "r2": 0.48, "r4": 0.49},
    }


def schemas():
    return {"source": ["a", "b", "c", "d"], "high": ["a", "b", "c", "x"],
            "low": ["a", "x", "y", "z"]}


def test_seven_policies_source_zero_and_overlap_filter():
    result = decide_seed(matrix(), "source", schemas())
    decisions = result["policies"]
    assert tuple(decisions) == POLICIES
    assert decisions["F2"]["choices"]["source"] == "r2"
    assert decisions["F2-src0"]["choices"]["source"] == "r0"
    assert decisions["V"]["choices"]["high"] == "r1"
    assert decisions["V2"]["choices"]["low"] == "r2"
    assert decisions["P"]["choices"] == {"source": "r0", "high": "r2", "low": "r4"}
    assert decisions["O-P"]["choices"]["low"] == "i8"
    assert decisions["O-P"]["shared_targets"] == ["high"]
    assert result["jaccard"]["low"] == 1 / 7


def test_all_isolated_closes_dictionary_and_restores_source_i8():
    val = matrix()
    for scene in ("high", "low"):
        val[scene].update(r1=0.1, r2=0.2, r4=0.3)
    result = decide_seed(val, "source", schemas())["policies"]
    for policy in ("V", "V2", "P", "O-P"):
        assert set(result[policy]["choices"].values()) == {"i8"}
        assert not result[policy]["dictionary_open"]
    assert result["F2-src0"]["dictionary_open"]


@pytest.mark.parametrize("source_i8,source_r0", [(0.0, 0.2), (0.5, 0.48)])
def test_source_failure_cannot_produce_test_freeze(tmp_path, source_i8, source_r0):
    val = matrix()
    val["source"].update(i8=source_i8, r0=source_r0)
    path = tmp_path / "freeze.json"
    with pytest.raises(SourceValidationError) as exc:
        freeze_decisions({13: val}, [13], "source", schemas(), output_path=path)
    assert not exc.value.gate["passed"]
    assert not path.exists()


def test_freeze_requires_all_seeds_and_all_target_candidates(tmp_path):
    path = tmp_path / "freeze.json"
    with pytest.raises(ValueError, match="All expected seeds"):
        freeze_decisions({13: matrix()}, [13, 42, 123], "source", schemas(), output_path=path)
    val = matrix()
    del val["high"]["r1"]
    with pytest.raises(ValueError, match="Incomplete validation"):
        freeze_decisions({13: val}, [13], "source", schemas(), output_path=path)
    assert not path.exists()


def test_freeze_is_idempotent_and_includes_fixed_test_only_baselines(tmp_path):
    path = tmp_path / "freeze.json"
    values = {seed: matrix() for seed in (13, 42, 123)}
    extra = {seed: {scene: ["i3", "ties_r16"] for scene in schemas()} for seed in values}
    first = freeze_decisions(values, [13, 42, 123], "source", schemas(),
                             extra_test_candidates=extra, output_path=path)
    second = freeze_decisions(values, [13, 42, 123], "source", schemas(),
                              extra_test_candidates=extra, output_path=path)
    assert first == second
    assert first["test_union"]["13"]["source"] == ["i3", "i8", "r0", "r2", "ties_r16"]
    assert first["test_union"]["13"]["high"] == ["i3", "i8", "r1", "r2", "ties_r16"]
    assert "r4" not in first["test_union"]["13"]["high"]
    changed = deepcopy(values)
    changed[42]["high"]["r2"] = 0.46
    with pytest.raises(FileExistsError):
        freeze_decisions(changed, [13, 42, 123], "source", schemas(),
                         extra_test_candidates=extra, output_path=path)


def test_zero_reference_falls_back_and_cannot_pass_test_feasibility():
    val = matrix()
    val["high"]["i8"] = 0.0
    decision = decide_seed(val, "source", schemas())["policies"]["P"]
    assert decision["choices"]["high"] == "i8"
    evaluated = evaluate_strategy(decision, val, {"payload_savings": 0.2})
    assert evaluated["undefined_reference_scenes"] == ["high"]
    assert not evaluated["all_feasible"]
    assert evaluated["per_scene"]["high"]["recovery"] is None


def test_missing_selected_test_is_not_treated_as_zero_or_reselected():
    decision = decide_seed(matrix(), "source", schemas())["policies"]["P"]
    scores = matrix()
    del scores["low"]["r4"]
    with pytest.raises(KeyError):
        evaluate_strategy(decision, scores, {"payload_savings": 0.2})
    assert decision["choices"]["low"] == "r4"


def test_b1_global_config_tie_break_and_default_union():
    result = select_b1_config({"0.5": 0.4, "1": 0.4, "2": 0.3}, "1", ["0.5", "1", "2"])
    assert result["selected"] == "0.5"
    assert result["test_configs"] == ["1", "0.5"]
    result = select_b1_config({"8": 0.4, "32": 0.4}, "8", ["8", "32"])
    assert result["test_configs"] == ["8"]
    with pytest.raises(ValueError, match="entire declared grid"):
        select_b1_config({"8": 0.4}, "8", ["8", "32"])


def test_i3_branch_macro_ratio_is_not_average_of_domain_ratios():
    # Mean of ratios is .98, but the high-reference domain dominates the
    # ratio of macro F1: 1.12/1.2, which is below .95.
    values = {"a": {"i8": 0.8, "i3": 0.72}}
    values.update({scene: {"i8": 0.1, "i3": 0.1} for scene in ("b", "c", "d", "e")})
    result = i3_branch(values)
    assert result["mean_domain_recovery"] == pytest.approx(0.98)
    assert result["macro_f1_ratio"] == pytest.approx(1.12 / 1.2)
    assert not result["enabled"]
    values["a"]["i3"] = 0.76
    assert i3_branch(values)["enabled"]
    values["b"]["i3"] = 0.089
    assert not i3_branch(values)["enabled"]


def cost_fixture():
    result = {}
    for scene in schemas():
        result[scene] = {candidate: {"payload_bytes": size, "package_bytes": size + 20}
                         for candidate, size in (("i8", 1000), ("r0", 10), ("r1", 135),
                                                 ("r2", 260), ("r4", 510))}
    return result, {"payload_bytes": 1000, "package_bytes": 1020}


def test_deployment_counts_source_coefficients_and_dictionary_once():
    candidates, dictionary = cost_fixture()
    costs = account_deployment({"source": "r0", "high": "r4", "low": "i8"}, candidates, dictionary)
    assert costs["payload_bytes"] == 2520
    assert costs["package_bytes"] == 2600
    assert costs["payload_savings"] == pytest.approx(0.16)
    isolated = account_deployment({scene: "i8" for scene in schemas()}, candidates, dictionary)
    assert isolated["payload_savings"] == 0
    assert not isolated["dictionary_open"]


def test_shared_merge_artifact_is_not_counted_once_per_scene():
    candidates, dictionary = cost_fixture()
    for costs in candidates.values():
        costs["ta_r16"] = {"payload_bytes": 2000, "package_bytes": 2020, "storage_id": "ta16.pt"}
    result = account_deployment({scene: "ta_r16" for scene in schemas()}, candidates, dictionary)
    assert result["payload_bytes"] == 2000
    assert len(result["inventory"]) == 1
    assert not result["dictionary_open"]


def test_negative_savings_and_m3_gate_do_not_hide_bad_seeds():
    candidates, dictionary = cost_fixture()
    dictionary = {"payload_bytes": 10000, "package_bytes": 10020}
    cost = account_deployment({scene: "r2" for scene in schemas()}, candidates, dictionary)
    assert cost["payload_savings"] < 0
    results = {13: {"all_feasible": True, "cost": {"payload_savings": 0.2}},
               42: {"all_feasible": True, "cost": {"payload_savings": 0.1}},
               123: {"all_feasible": False, "cost": {"payload_savings": 0.3}}}
    gate = m3_gate(results)
    assert gate["run_b4"]
    assert gate["eligible_count"] == 2
    assert not gate["strong_crossner_claim"]
    results[42]["cost"] = cost
    assert not m3_gate(results)["run_b4"]
    del results[123]
    with pytest.raises(ValueError, match="All expected seeds"):
        m3_gate(results)


def test_paired_summary_uses_seed_pairs_and_sample_sd():
    result = paired_summary({13: 0.5, 42: 0.6, 123: 0.7}, {123: 0.4, 13: 0.4, 42: 0.4})
    assert result["mean"] == pytest.approx(0.2)
    assert result["std_ddof1"] == pytest.approx(0.1)
    assert result["ci95"][0] == pytest.approx(0.2 - 4.302652729911275 * 0.1 / 3 ** 0.5)
    assert result["equivalence_claim"] is False
    with pytest.raises(ValueError, match="same nonempty seed set"):
        paired_summary({13: 0.2, 42: 0.3}, {13: 0.1})
