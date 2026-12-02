"""Synthetic frozen summaries and exact payload algebra; no training or CUDA."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
from statistics import mean

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/plot_supplement_results.py"
spec = importlib.util.spec_from_file_location("supplement_plots", SCRIPT)
plots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plots)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "campaign"
    write_json(root / "protocol.json", {"plan_version": "fixture",
               "crossner_seeds": [13, 42, 123], "fewnerd_seeds": [13, 42, 123, 2026, 3407]})
    return root


def result(method, factor, scene_names):
    primary = {}
    span = {}
    for scene in scene_names:
        candidate = method.lower() if method in {"I8", "I3"} else ("r0" if scene == scene_names[0] and method != "F2" else "r2")
        for metric, target, reference in (("entity_set", primary, 0.8), ("span_multiset", span, 0.4)):
            score = reference * factor
            target[scene] = {"candidate": candidate, "f1": score, "i8_f1": reference,
                             "recovery": factor, "feasible": factor >= 0.95}
    def record(scenes):
        ratios = [row["recovery"] for row in scenes.values()]
        return {"per_scene": scenes, "mean_f1": mean(row["f1"] for row in scenes.values()),
                "threshold": 0.95, "all_feasible": min(ratios) >= 0.95,
                "violation_count": sum(r < 0.95 for r in ratios), "undefined_reference_count": 0}
    for scene in scene_names:
        primary[scene]["metric_counts"] = {}
        for metric, source in (("entity_set", primary), ("span_multiset", span)):
            tp = round(source[scene]["f1"] * 1000)
            primary[scene]["metric_counts"][metric] = {"tp": tp, "fp": 1000 - tp, "fn": 1000 - tp}
    value = record(primary)
    value["span_evaluation"] = record(span)
    value["mean_span_f1"] = value["span_evaluation"]["mean_f1"]
    payload = {"I8": 1000, "I3": 375}.get(method, 500)
    package = payload + 100
    value["cost"] = {"payload_bytes": payload, "package_bytes": package,
                     "reference_payload_bytes": 1000, "reference_package_bytes": 1100,
                     "payload_savings": 1 - payload / 1000, "package_savings": 1 - package / 1100,
                     "dictionary_open": method not in {"I8", "I3"}}
    return value


def summary(dataset="crossner"):
    seeds = [13, 42, 123] if dataset == "crossner" else [13, 42, 123, 2026, 3407]
    names = ["ai", "literature"] if dataset == "crossner" else ["source", "H1", "H2", "M1", "L1"]
    factors = {"I8": 1.0, "F2": 0.9, "F2-src0": 0.95, "V": 0.96, "V2": 0.97, "P": 1.05, "O-P": 1.05}
    return {"dataset": dataset, "status": "complete", "plan_version": "fixture",
            "expected_seeds": seeds, "source": names[0],
            "per_seed": {str(seed): {method: result(method, factor, names) for method, factor in factors.items()}
                         for seed in seeds}}


def add_i3(data):
    for seed, methods in data["per_seed"].items():
        factor = 0.9275 if seed == "13" else 0.99
        methods["I3"] = result("I3", factor, list(methods["I8"]["per_scene"]))


def add_selected_inventory(data, campaign):
    """Synthetic byte splits preserve existing totals; no deployment files are created."""
    for seed, methods in data["per_seed"].items():
        root = campaign.resolve() / data["dataset"] / f"seed_{seed}"
        for method in plots.POLICIES:
            result = methods[method]
            cost = result["cost"]
            inventory = {}
            opened = cost["dictionary_open"]
            if opened:
                inventory[str(root / "dictionary.pt")] = {"payload_bytes": 100, "package_bytes": 110}
            scenes = list(result["per_scene"])
            share, remainder = divmod(cost["payload_bytes"] - 100 * opened, len(scenes))
            for index, scene in enumerate(scenes):
                candidate = result["per_scene"][scene]["candidate"]
                paths = [root / scene / "coefficients.pt"] if candidate.startswith("r") else []
                if candidate != "r0":
                    paths.append(root / scene / candidate / "deploy.pt")
                payload = share + (remainder if index == 0 else 0)
                inventory[" + ".join(map(str, paths))] = {"payload_bytes": payload, "package_bytes": payload + 10}
            cost.update(inventory=inventory, routing_manifest_bytes=100 - 10 * (len(scenes) + opened),
                        deployment_manifest=f"{data['dataset']}/deployments/seed_{seed}/{method}/manifest.json")


def test_scene_storage_keeps_source_r0_and_closed_dictionary_costs_separate(campaign):
    data = summary()
    add_selected_inventory(data, campaign)
    risks = plots.collect_risk_rows(data, data["expected_seeds"], "fixture")
    scenes, _ = plots.summary_tables(data, risks)
    before = copy.deepcopy(scenes)
    enriched, overhead = plots.scene_storage_rows(data, scenes, campaign)
    assert scenes == before
    assert [{key: row[key] for key in old} for row, old in zip(enriched, before)] == before
    source = next(row for row in enriched if row["seed"] == "13" and row["method"] == "F2-src0" and row["is_source"])
    assert source["local_inventory_entry"].endswith("/ai/coefficients.pt")
    assert "r0/deploy" not in source["local_inventory_entry"]
    for global_row in overhead:
        selected = [row for row in enriched if (row["seed"], row["method"]) == (global_row["seed"], global_row["method"])]
        assert sum(row["local_payload_bytes"] for row in selected) + global_row["dictionary_payload_bytes"] == global_row["strategy_payload_bytes"]
        assert sum(row["local_package_bytes"] for row in selected) + global_row["dictionary_package_bytes"] + global_row["routing_manifest_bytes"] == global_row["strategy_package_bytes"]
        if global_row["method"] == "I8":
            assert global_row["dictionary_payload_bytes"] == global_row["dictionary_package_bytes"] == 0
            assert global_row["dictionary_inventory_entry"] == ""
    assert not list(campaign.glob("**/deploy.pt"))  # Accounting needs no package or prediction reads.


@pytest.mark.parametrize("corruption", ["mixed_scene", "wrong_seed", "duplicate_scene", "missing_scene",
                                       "source_r0_deploy", "closed_dictionary", "payload_total", "package_total",
                                       "boolean_bytes", "wrong_manifest"])
def test_scene_storage_rejects_ambiguous_paths_and_inconsistent_totals(campaign, corruption):
    data = summary()
    add_selected_inventory(data, campaign)
    method = "I8" if corruption == "closed_dictionary" else "F2-src0"
    cost = data["per_seed"]["13"][method]["cost"]
    inventory = cost["inventory"]
    source = str(campaign.resolve() / "crossner/seed_13/ai/coefficients.pt")
    compound = next((key for key in inventory if " + " in key), None)
    if corruption == "mixed_scene":
        inventory[compound.replace("/literature/r2/", "/ai/r2/")] = inventory.pop(compound)
    elif corruption == "wrong_seed":
        inventory[compound.replace("seed_13", "seed_42")] = inventory.pop(compound)
    elif corruption == "duplicate_scene":
        inventory[" + ".join(reversed(compound.split(" + ")))] = inventory[compound].copy()
    elif corruption == "missing_scene":
        del inventory[compound]
    elif corruption == "source_r0_deploy":
        inventory[source.replace("coefficients.pt", "r0/deploy.pt")] = inventory.pop(source)
    elif corruption == "closed_dictionary":
        inventory[str(campaign.resolve() / "crossner/seed_13/dictionary.pt")] = {"payload_bytes": 0, "package_bytes": 0}
    elif corruption in {"payload_total", "package_total"}:
        inventory[source][corruption.replace("_total", "_bytes")] += 1
    elif corruption == "boolean_bytes":
        inventory[source]["payload_bytes"] = True
    else:
        cost["deployment_manifest"] = "crossner/deployments/seed_42/F2-src0/manifest.json"
    risks = plots.collect_risk_rows(data, data["expected_seeds"], "fixture")
    scenes, _ = plots.summary_tables(data, risks)
    with pytest.raises(ValueError):
        plots.scene_storage_rows(data, scenes, campaign)


def test_theory_matches_exact_frozen_costs_and_rank3_crossing():
    rows = plots.theoretical_rows(1703936, 1024, range(2, 12))
    index = {(row["n"], row["method"]): row for row in rows}
    assert index[5, "F2"]["payload_bytes"] == 3838976
    assert index[5, "F2-src0"]["payload_bytes"] == 3412992
    assert index[5, "I3"]["payload_bytes"] == 3194880
    assert index[11, "F2-src0"]["payload_bytes"] == 5975040
    assert index[6, "F2-src0"]["payload_bytes"] > index[6, "I3"]["payload_bytes"]
    assert index[7, "F2-src0"]["payload_bytes"] < index[7, "I3"]["payload_bytes"]
    assert index[8, "F2"]["payload_bytes"] > index[8, "I3"]["payload_bytes"]
    assert index[9, "F2"]["payload_bytes"] < index[9, "I3"]["payload_bytes"]
    assert min(row["n"] for row in rows) == 2
    assert index[5, "F2-src0"]["C_over_B_exact"] == "1/1664"
    assert plots.theoretical_rows(16, 32, [2])[2]["savings"] < 0  # Never clip adverse costs.


@pytest.mark.parametrize("n", [0, 1, -1, True, 2.0])
def test_theory_excludes_no_target_and_invalid_scene_counts(n):
    with pytest.raises(ValueError, match="integers >= 2"):
        plots.theoretical_rows(1703936, 1024, [n])


@pytest.mark.parametrize("B,C", [(0, 4), (9, 4), (True, 4), (16, -1), (16, 1.5)])
def test_invalid_theoretical_basis_is_rejected(B, C):
    with pytest.raises(ValueError):
        plots.theoretical_rows(B, C)


def test_risk_uses_only_complete_top_level_seed_choices_and_keeps_negative_loss():
    data = summary()
    data["historical_first400_view"] = {"per_seed": {"13": {"P": {"mean_f1": 0}}}}
    rows = plots.collect_risk_rows(data, [13, 42, 123], "fixture")
    assert len(rows) == 3 * 7 * 2
    p = next(row for row in rows if row["seed"] == "13" and row["method"] == "P" and row["metric"] == "entity_set")
    assert p["risk"] == pytest.approx(-0.05)
    assert p["mean_f1"] == pytest.approx(0.84)
    assert p["savings"] == 0.5


def test_zero_reference_is_undefined_in_csv_data_not_zero_risk():
    data = summary()
    value = data["per_seed"]["13"]["P"]
    value["per_scene"]["literature"].update(i8_f1=0, recovery=None, feasible=False)
    value.update(all_feasible=False, undefined_reference_count=1)
    rows = plots.collect_risk_rows(data, [13, 42, 123], "fixture")
    p = next(row for row in rows if row["seed"] == "13" and row["method"] == "P" and row["metric"] == "entity_set")
    assert p["risk"] is None and p["min_recovery"] is None
    assert p["status"] == "undefined_reference" and not p["all_feasible"]


@pytest.mark.parametrize("dataset", ["crossner", "fewnerd"])
def test_measured_i3_enters_both_risk_panels_but_not_mechanism_tables(dataset):
    data = summary(dataset)
    seeds = data["expected_seeds"]
    before = plots.collect_risk_rows(data, seeds, "fixture")
    core_tables = plots.summary_tables(data, before)
    assert {row["method"] for row in before} == set(plots.POLICIES)
    add_i3(data)
    rows = plots.collect_risk_rows(data, seeds, "fixture")
    independent = [row for row in rows if row["method"] == "I3"]
    assert len(rows) == len(seeds) * 8 * 2
    assert len(independent) == len(seeds) * 2
    for metric in plots.METRICS:
        row = next(row for row in independent if row["seed"] == "13" and row["metric"] == metric)
        assert row["risk"] == pytest.approx(0.0725)
        assert row["savings"] == 0.625 and row["payload_bytes"] == 375
        assert not row["all_feasible"]
    assert plots.summary_tables(data, rows) == core_tables


@pytest.mark.parametrize("missing", ["seed", "scene"])
def test_partial_i3_inventory_is_rejected(missing):
    data = summary()
    add_i3(data)
    if missing == "seed":
        del data["per_seed"]["42"]["I3"]
    else:
        value = data["per_seed"]["42"]["I3"]
        del value["per_scene"]["literature"]
        del value["span_evaluation"]["per_scene"]["literature"]
    with pytest.raises(ValueError, match="I3 must"):
        plots.collect_risk_rows(data, data["expected_seeds"], "fixture")


def test_i3_zero_reference_keeps_undefined_risk():
    data = summary()
    add_i3(data)
    value = data["per_seed"]["42"]["I3"]["span_evaluation"]
    value["per_scene"]["literature"].update(i8_f1=0, recovery=None, feasible=False)
    value.update(all_feasible=False, undefined_reference_count=1)
    rows = plots.collect_risk_rows(data, data["expected_seeds"], "fixture")
    row = next(row for row in rows if row["method"] == "I3" and row["seed"] == "42" and row["metric"] == "span_multiset")
    assert row["risk"] is None and row["min_recovery"] is None
    assert row["status"] == "undefined_reference" and not row["all_feasible"]


@pytest.mark.parametrize("change", ["partial", "seed", "method", "version", "ratio", "bytes"])
def test_incomplete_or_inconsistent_scientific_inputs_are_rejected(change):
    data = summary()
    if change == "partial":
        data["status"] = "running"
    elif change == "seed":
        del data["per_seed"]["123"]
    elif change == "method":
        del data["per_seed"]["13"]["O-P"]
    elif change == "version":
        data["plan_version"] = "stale"
    elif change == "ratio":
        data["per_seed"]["13"]["P"]["per_scene"]["ai"]["recovery"] = 0.5
    else:
        data["per_seed"]["13"]["P"]["cost"]["payload_savings"] = 0.9
    with pytest.raises(ValueError):
        plots.collect_risk_rows(data, [13, 42, 123], "fixture")


def test_tables_copy_raw_counts_and_paired_mechanism_differences():
    data = summary()
    rows = plots.collect_risk_rows(data, [13, 42, 123], "fixture")
    scenes, strategies = plots.summary_tables(data, rows)
    assert len(scenes) == 42 and len(strategies) == 21
    scene = next(row for row in scenes if row["seed"] == "13" and row["method"] == "F2" and row["scene"] == "literature")
    assert scene["entity_tp"] == 720 and scene["span_tp"] == 360
    assert scene["entity_violation"] and scene["span_violation"]
    assert scene["candidate"] == "r2"
    independent = next(row for row in strategies if row["seed"] == "13" and row["method"] == "I8")
    assert independent["target_fallback_count"] is None
    assert independent["independent_target_count"] == 1
    pairs = plots.paired_mechanism_rows(strategies)
    assert len(pairs) == 15
    first = next(row for row in pairs if row["seed"] == "13" and row["left"] == "F2-src0")
    assert first["entity_mean_f1_delta"] == pytest.approx(0.04)
    assert first["span_mean_f1_delta"] == pytest.approx(0.02)
    assert first["entity_violation_count_delta"] == -2
    same = next(row for row in pairs if row["seed"] == "13" and row["left"] == "O-P")
    assert all(value == 0 for key, value in same.items() if key.endswith("_delta"))


def test_b4_group_risk_excludes_source_but_uses_whole_service_savings():
    data = summary("fewnerd")
    risks = plots.collect_risk_rows(data, data["expected_seeds"], "fixture")
    assert len(risks) == 5 * 7 * 2 and all(row["method"] != "I3" for row in risks)
    scenes, strategies = plots.summary_tables(data, risks)
    groups = plots.grouped_risk_rows(scenes, strategies)
    assert len(groups) == 5 * 7 * 3
    h = next(row for row in groups if row["seed"] == "13" and row["method"] == "F2" and row["group"] == "H")
    assert h["scene_count"] == 2 and h["risk"] == pytest.approx(0.1)
    assert h["savings"] == 0.5
    assert h["cost_scope"] == "whole_service_inventory_not_group_cost"
    assert "not independent" in h["dependence_note"]


def test_cost_basis_reads_real_cpu_tensor_packages(campaign):
    import torch
    from scfc_lora.supplement.packages import save_package
    directory = campaign / "crossner/seed_13"
    def package(kind, values):
        return {"format_version": 1, "kind": kind, "metadata": {}, "modules": {"module": values}}
    for rank, name in [(8, "i8"), (2, "r2")]:
        save_package(package("lora", {"A": torch.ones(rank, 8, dtype=torch.bfloat16),
                     "B": torch.ones(8, rank, dtype=torch.bfloat16), "scale": 1.0}), directory / f"ai/{name}/deploy.pt")
    save_package(package("dictionary", {"U": torch.ones(8, 8, dtype=torch.bfloat16),
                 "Vh": torch.ones(8, 8, dtype=torch.bfloat16)}), directory / "dictionary.pt")
    save_package(package("coefficients", {"c": torch.ones(8)}), directory / "ai/coefficients.pt")
    basis = plots.derive_cost_basis(campaign)
    assert basis["B"] == 256 and basis["C"] == 32
    assert basis["kind"] == "actual_tensor_payload_dimensions" and len(basis["source_files"]) == 4


def test_explicit_constants_need_documented_basis(campaign):
    with pytest.raises(ValueError):
        plots.derive_cost_basis(campaign, 1703936, 1024)
    with pytest.raises(ValueError):
        plots.derive_cost_basis(campaign, 1703936, None, "incomplete constants")


@pytest.mark.parametrize("partial", [False, True])
def test_missing_complete_summary_produces_theory_only(campaign, tmp_path, partial):
    if partial:
        write_json(campaign / "crossner/summary.json", {"status": "running"})
    output = tmp_path / "figures"
    manifest = plots.generate(campaign, output, max_n=11, explicit_b=1703936,
                              explicit_c=1024, basis_note="Frozen plan Section 4.5")
    assert manifest["theoretical_only"] is True
    assert not list(output.glob("risk_*.csv")) and not list(output.glob("table_*.csv"))
    for suffix in ["pdf", "svg", "csv"]:
        assert (output / f"cost_theoretical.{suffix}").stat().st_size > 0
    assert "theoretical" in (output / "cost_theoretical.svg").read_text()


@pytest.mark.parametrize("include_i3", [False, True])
def test_complete_summary_exports_exact_tables_and_vector_risk_plot(campaign, tmp_path, include_i3):
    data = summary()
    if include_i3:
        add_i3(data)
    add_selected_inventory(data, campaign)
    before = copy.deepcopy(data)
    write_json(campaign / "crossner/summary.json", data)
    output = tmp_path / "figures"
    manifest = plots.generate(campaign, output, max_n=11, explicit_b=1703936,
                              explicit_c=1024, basis_note="Frozen plan Section 4.5")
    assert not manifest["theoretical_only"]
    assert json.loads((campaign / "crossner/summary.json").read_text()) == before
    for stem, count in [("risk_savings_crossner", 48 if include_i3 else 42), ("table_B_crossner_scenes", 42),
                        ("table_B_crossner_storage_global", 21),
                        ("table_C_crossner_strategies", 21), ("table_C_crossner_mechanism_deltas", 15)]:
        with (output / f"{stem}.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == count
    assert (output / "risk_savings_crossner.pdf").stat().st_size > 0
    assert (output / "risk_savings_crossner.svg").stat().st_size > 0
    svg = (output / "risk_savings_crossner.svg").read_text()
    assert (">I3<" in svg) is include_i3
    assert ("I3" in manifest["datasets"]["crossner"]["risk_methods"]) is include_i3
    assert "P与O-P" in (output / "README.md").read_text()
    assert not (output / "risk_savings_fewnerd.csv").exists()


def test_max_n_two_exports_only_the_deployment_boundary(campaign, tmp_path):
    output = tmp_path / "figures"
    plots.generate(campaign, output, max_n=2, explicit_b=1703936, explicit_c=1024,
                   basis_note="Frozen plan Section 4.5")
    with (output / "cost_theoretical.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 and {row["n"] for row in rows} == {"2"}
    assert (output / "cost_theoretical.pdf").stat().st_size > 0
    assert "N≥2" in (output / "README.md").read_text()


@pytest.mark.parametrize("max_n", [0, 1, True, 2.0])
def test_invalid_max_n_is_rejected_before_output(campaign, tmp_path, max_n):
    output = tmp_path / "figures"
    with pytest.raises(ValueError, match="max_n"):
        plots.generate(campaign, output, max_n=max_n, explicit_b=1703936,
                       explicit_c=1024, basis_note="Frozen plan Section 4.5")
    assert not output.exists()
