"""CPU toy evidence checks; these fixtures are not campaign results."""
import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch
from scipy.stats import ttest_rel

from scfc_lora.review_supplement.reporting import summarize_dare, summarize_rank_sweep
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.supplement.packages import save_package


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(path, rank):
    save_package({"format_version": 1, "kind": "lora", "metadata": {"fixture": True},
                  "modules": {"q": {"A": torch.ones(rank, 2, dtype=torch.bfloat16),
                                      "B": torch.ones(2, rank, dtype=torch.bfloat16), "scale": 16 / rank}}}, path)


def route(path, root, choices, files):
    write(path, {"version": 1, "choices": choices,
                 "files": [str(filename.relative_to(root)) for filename in files]})


def predictions(path, scene, candidate, samples, correct, files, cfg, seed, new_root=None):
    rows = [{"example_id": sample["example_id"], "scene_id": scene, "text": sample["text"],
             "token_count": len(sample["tokens"]), "gold_entities": sample["entities"],
             "parsed_prediction": copy.deepcopy(sample["entities"]) if index < correct else [],
             "json_syntax_valid": True, "json_structure_valid": True}
            for index, sample in enumerate(samples)]
    path.mkdir(parents=True, exist_ok=True)
    (path / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    write(path / "metrics.json", compute_span_metrics(rows, ["person"]))
    identity = {"scene": scene, "candidate": candidate, "split": "test",
                "files": {str(p): digest(p) for p in files}}
    if new_root:
        identity.update(dataset="crossner", seed=int(seed), protocol_sha256=digest(new_root / "protocol.json"))
    write(path / "eval_config.json", {"identity": identity, "batch_size": cfg["eval_batch"],
          "max_length": cfg["max_length"], "max_new_tokens": cfg["max_new_tokens"],
          "example_ids": [sample["example_id"] for sample in samples]})


@pytest.fixture
def campaign(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    cfg = {"crossner_seeds": [13, 42, 123], "rank_sweep": {"crossner": [2, 4, 5]},
           "alpha": 16, "eval_batch": 256, "max_length": 384, "max_new_tokens": 160,
           "dare_output_ranks": [8, 16, 18], "b1_mode": "matched_only"}
    write(new / "protocol.json", cfg)
    scenes = {}
    for scene in ("source", "target"):
        samples = [{"example_id": f"crossner/{scene}/test/{i}", "tokens": ["Alice", "here"],
                    "text": "Alice here", "entities": [{"text": "Alice", "type": "person",
                                                         "start_token": 0, "end_token": 1}]}
                   for i in range(4)]
        scenes[scene] = {"types": ["person"], "test": samples}
    write(old / "m0_data/crossner_manifest.json", {"scenes": scenes})
    frozen = {"source": "source", "expected_seeds": cfg["crossner_seeds"], "schema_types": {
        scene: ["person"] for scene in scenes}, "seeds": {}, "baselines": {}, "test_union": {}}
    dare_frozen = {"protocol_sha256": digest(new / "protocol.json"), "seeds": {}, "deployment_sha256": {}}
    for si, seed in enumerate(map(str, cfg["crossner_seeds"])):
        frozen["seeds"][seed] = {"policies": {}}
        frozen["baselines"][seed] = {"I3": {"choices": dict.fromkeys(scenes, "i3")}}
        frozen["test_union"][seed] = dict.fromkeys(scenes, ["i8", "i3", "r0", "r2"])
        for scene, sample_data in scenes.items():
            for candidate, rank, correct in (("i8", 8, 4), ("i3", 3, 3), ("r0", 1, 4 - si), ("r2", 2, 4 - si)):
                base = old / "crossner" / f"seed_{seed}" / scene / candidate
                package(base / "deploy.pt", rank)
                predictions(base / "test", scene, candidate, sample_data["test"], correct,
                            [base / "deploy.pt"], cfg, seed)
        for method in ("I8", "I3", "P", "V", "V2", "F2-src0", "F2"):
            choices = {scene: "i3" if method == "I3" else "r0" if method == "F2-src0" and scene == "source"
                       else "r2" if method in ("F2-src0", "F2") else "i8" for scene in scenes}
            if method != "I3":
                frozen["seeds"][seed]["policies"][method] = {"choices": choices}
            route(old / "crossner/deployments" / f"seed_{seed}" / method / "manifest.json", old, choices,
                  [old / "crossner" / f"seed_{seed}" / scene / candidate / "deploy.pt"
                   for scene, candidate in choices.items()])
        for rank in cfg["rank_sweep"]["crossner"]:
            base = new / "rank_sweep/crossner" / f"seed_{seed}"
            identity = {"dataset": "crossner", "seed": int(seed), "rank": rank,
                        "protocol_sha256": digest(new / "protocol.json")}
            files = {}
            for scene, sample_data in scenes.items():
                path = base / scene / f"i{rank}" / "deploy.pt"
                package(path, rank)
                predictions(path.parent / "test", scene, f"i{rank}", sample_data["test"], min(rank, 4),
                            [path], cfg, seed, new)
                files[scene] = {"path": str(path), "sha256": digest(path),
                                "example_ids": [sample["example_id"] for sample in sample_data["test"]]}
            write(base / f"i{rank}_test_freeze.json", {"identity": identity,
                  "selection": "fixed_rank_final_checkpoint_no_dev_selection", "files": files})
            route(new / "rank_sweep/crossner/deployments" / f"seed_{seed}" / f"I{rank}" / "manifest.json", new,
                  dict.fromkeys(scenes, f"i{rank}"), [Path(row["path"]) for row in files.values()])
        dare_frozen["seeds"][seed] = {}
        for rank in cfg["dare_output_ranks"]:
            candidate = f"dare_p0p5_l1_r{rank}"
            base = new / "dare" / f"seed_{seed}" / candidate
            package(base / "deploy.pt", rank)
            dare_frozen["seeds"][seed][str(rank)] = {"candidate": candidate, "selection_split": "val"}
            dare_frozen["deployment_sha256"][str(base / "deploy.pt")] = digest(base / "deploy.pt")
            correct = [3, 2, 2][si] if rank == 16 else [1, 2, 3][si]
            for scene, sample_data in scenes.items():
                predictions(base / scene / "test", scene, candidate, sample_data["test"], correct,
                            [base / "deploy.pt"], cfg, seed, new)
            # Repeated shared paths must count only once.
            route(new / "dare/deployments" / f"seed_{seed}" / f"DARE-r{rank}" / "manifest.json", new,
                  dict.fromkeys(scenes, candidate), [base / "deploy.pt", base / "deploy.pt"])
    write(old / "crossner/test_freeze.json", frozen)
    write(new / "dare/test_freeze.json", dare_frozen)
    return old, new, cfg


def test_rank_report_counts_recovery_complete_matrix_and_actual_routes(campaign):
    old, new, cfg = campaign
    report = summarize_rank_sweep(old, new, cfg)
    assert report["status"] == "complete"
    block = report["datasets"]["crossner"]
    assert block["expected_seeds"] == ["13", "42", "123"]
    assert set(block["methods"]) >= {"I2", "I3", "I4", "I5", "I8", "P", "V", "V2", "F2-src0"}
    row = block["per_seed"]["13"]["I2"]
    values = row["metrics"]["entity_set"]["per_scene"]["source"]
    assert (values["counts"]["tp"], values["counts"]["fp"], values["counts"]["fn"]) == (2, 0, 2)
    assert values["recovery"] == pytest.approx(2 / 3)
    assert values["f1_difference"] == pytest.approx(-1 / 3)
    assert row["rank_protocol"]["alpha_over_rank"] == 8
    assert row["rank_protocol"]["theoretical_payload_savings"] == .75
    assert block["aggregate"]["I2"]["metrics"]["entity_set"]["all_services"]["denominator"] == 6
    assert block["aggregate"]["I2"]["metrics"]["entity_set"]["targets"]["denominator"] == 3
    assert block["aggregate"]["I2"]["metrics"]["entity_set"]["all_services"]["violation_count"] == 6
    assert block["aggregate"]["I4"]["metrics"]["entity_set"]["all_services"]["feasible_seed_count"] == 3
    cost = row["cost"]
    assert cost["payload_bytes"] == 2 * 2 * (2 + 2) * 2
    assert cost["package_bytes"] == sum(Path(r["path"]).stat().st_size for r in cost["unique_files"]) + Path(cost["manifest_path"]).stat().st_size
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("missing", ["prediction", "route", "freeze"])
def test_missing_evidence_never_becomes_zero_or_reduces_registered_denominator(campaign, missing):
    old, new, cfg = campaign
    base = new / "rank_sweep/crossner/seed_42"
    path = {"prediction": base / "target/i2/test/predictions.jsonl",
            "route": new / "rank_sweep/crossner/deployments/seed_42/I2/manifest.json",
            "freeze": base / "i2_test_freeze.json"}[missing]
    path.unlink()
    report = summarize_rank_sweep(old, new, cfg)
    block = report["datasets"]["crossner"]
    assert report["status"] == "pending"
    assert set(block["per_seed"]) == {"13", "42", "123"}
    assert block["per_seed"]["42"]["I2"]["cost"]["package_bytes"] is None
    aggregate = block["aggregate"]["I2"]["metrics"]["entity_set"]["all_services"]
    assert aggregate["denominator"] == 6
    if missing != "route":
        assert aggregate["violation_count"] is None
        assert block["paired_descriptive_comparisons"]["I2 minus I8"]["entity_set"]["status"] == "pending"


def test_raw_count_corruption_fails_closed(campaign):
    old, new, cfg = campaign
    path = new / "rank_sweep/crossner/seed_13/source/i2/test/metrics.json"
    stored = json.loads(path.read_text())
    stored["entity_set"]["tp"] = 999
    write(path, stored)
    with pytest.raises(ValueError, match="Raw counts"):
        summarize_rank_sweep(old, new, cfg)


def test_prediction_identity_and_route_inventory_cannot_be_substituted(campaign):
    old, new, cfg = campaign
    path = new / "rank_sweep/crossner/deployments/seed_13/I2/manifest.json"
    stored = json.loads(path.read_text())
    stored["files"] = stored["files"][:1]
    write(path, stored)
    with pytest.raises(ValueError, match="Route file inventory"):
        summarize_rank_sweep(old, new, cfg)


def test_dare_frozen_same_seed_t_holm_and_single_package_accounting(campaign):
    old, new, cfg = campaign
    report = summarize_dare(old, new, cfg)
    assert report["status"] == "complete" and report["holm"]["family_size"] == 2
    cost = report["per_seed"]["13"]["DARE-r16"]["cost"]
    assert cost["unique_package_count"] == 1
    assert cost["payload_bytes"] == 16 * (2 + 2) * 2
    assert cost["package_bytes"] == cost["unique_files"][0]["package_bytes"] + Path(cost["manifest_path"]).stat().st_size
    ps = []
    for comparison in report["primary_comparisons"].values():
        pair = comparison["metrics"]["entity_set"]
        assert pair["n"] == 3
        assert set(pair["per_seed"]) == {"13", "42", "123"}
        left = [methods[comparison["left"]]["metrics"]["entity_set"]["all_services"]["macro_f1"]
                for methods in report["per_seed"].values()]
        right = [methods[comparison["right"]]["metrics"]["entity_set"]["all_services"]["macro_f1"]
                 for methods in report["per_seed"].values()]
        assert pair["p_two_sided"] == pytest.approx(ttest_rel(left, right).pvalue)
        ps.append((pair["p_two_sided"], pair["p_holm_two_primary_entity_tests"]))
    ps.sort()
    assert ps[0][1] == pytest.approx(min(1, 2 * ps[0][0]))
    assert ps[1][1] == pytest.approx(max(ps[0][1], ps[1][0]))
    assert report["per_seed"]["13"]["DARE-r8"]["calibration"] == "fixed_reference_no_full_grid"
    json.dumps(report, allow_nan=False)


def test_missing_dare_primary_keeps_two_test_holm_family_pending(campaign):
    old, new, cfg = campaign
    (new / "dare/seed_42/dare_p0p5_l1_r18/target/test/predictions.jsonl").unlink()
    report = summarize_dare(old, new, cfg)
    assert report["status"] == "pending"
    assert report["holm"]["status"] == "pending" and report["holm"]["family_size"] == 2
    for comparison in report["primary_comparisons"].values():
        assert comparison["metrics"]["entity_set"]["p_holm_two_primary_entity_tests"] is None


def test_zero_reference_span_is_undefined_not_an_admissible_ratio(campaign):
    old, new, cfg = campaign
    for seed in cfg["crossner_seeds"]:
        for scene in ("source", "target"):
            base = old / "crossner" / f"seed_{seed}" / scene / "i8/test"
            path = base / "predictions.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                # Preserve entity-set TP while making each span invalid.
                row["parsed_prediction"][0]["start_token"] = 8
                row["parsed_prediction"][0]["end_token"] = 9
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            write(base / "metrics.json", compute_span_metrics(rows, ["person"]))
    report = summarize_rank_sweep(old, new, cfg)
    row = report["datasets"]["crossner"]["per_seed"]["13"]["I2"]["metrics"]["span_multiset"]
    assert row["per_scene"]["source"]["recovery"] is None
    assert row["per_scene"]["source"]["reference_counts"]["tp"] == 0
    assert row["all_services"]["undefined_count"] == 2
    assert row["all_services"]["violation_count"] == 0
    assert row["all_services"]["all_feasible"] is False
