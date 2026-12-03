"""Synthetic raw-evidence regressions, separate from scientific run artifacts."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from scfc_lora.review_followup import reporting
from scfc_lora.review_followup.alpha import SCENES
from scfc_lora.review_followup.common import context
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.supplement.packages import save_package
from scfc_lora.supplement.runtime import atomic_json, file_hash, stable_seed


def package(path, rank, scale=2):
    save_package({"format_version": 1, "kind": "lora", "metadata": {"toy": True},
                  "modules": {"q": {"A": torch.ones(rank, 4, dtype=torch.bfloat16),
                                      "B": torch.ones(4, rank, dtype=torch.bfloat16), "scale": scale}}}, path)


def route(path, root, paths, candidate):
    atomic_json(path, {"version": 1, "choices": dict.fromkeys(SCENES, candidate),
                       "files": [str(p.relative_to(root)) for p in paths]})


def prediction(directory, scene, candidate, samples, correct, package_path, cfg, identity, split="test"):
    directory.mkdir(parents=True, exist_ok=True)
    rows = [{"example_id": sample["example_id"], "scene_id": scene, "text": sample["text"],
             "token_count": len(sample["tokens"]), "gold_entities": sample["entities"],
             "parsed_prediction": deepcopy(sample["entities"]) if index < correct else [],
             "json_syntax_valid": True, "json_structure_valid": True}
            for index, sample in enumerate(samples)]
    (directory / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    metrics = compute_span_metrics(rows, ["person"])
    atomic_json(directory / "metrics.json", metrics)
    atomic_json(directory / "eval_config.json", {
        "identity": {**identity, "scene": scene, "candidate": candidate, "split": split,
                     "files": {str(package_path.resolve()): file_hash(package_path)}},
        "batch_size": cfg["eval_batch"], "max_length": cfg["max_length"],
        "max_new_tokens": cfg["max_new_tokens"], "schema_types": ["person"],
        "example_ids": [row["example_id"] for row in samples],
    })
    return metrics


@pytest.fixture
def alpha_tree(tmp_path):
    old, previous, new = (tmp_path / name for name in ("old", "previous", "new"))
    cfg = {"old_campaign": str(old), "review_campaign": str(previous), "crossner_seeds": [13, 42, 123],
           "alpha": 16, "eval_batch": 256, "max_length": 384, "max_new_tokens": 160}
    atomic_json(new / "protocol.json", cfg)
    atomic_json(previous / "protocol.json", cfg)
    scenes = {}
    for scene in SCENES:
        samples = [{"example_id": f"{scene}/{i}", "tokens": ["Alice", "here"], "text": "Alice here",
                    "entities": [{"text": "Alice", "type": "person", "start_token": 0, "end_token": 1}]}
                   for i in range(4)]
        scenes[scene] = {"test": samples, "val": samples, "types": ["person"]}
    manifest = old / "m0_data/crossner_manifest.json"
    atomic_json(manifest, {"scenes": scenes})
    frozen = {"source": "ai", "expected_seeds": [13, 42, 123],
              "schema_types": {s: ["person"] for s in SCENES}, "test_union": {}}
    for seed in cfg["crossner_seeds"]:
        frozen["test_union"][str(seed)] = dict.fromkeys(SCENES, ["i8"])
        baseline_paths = []
        for scene in SCENES:
            path = old / "crossner" / f"seed_{seed}" / scene / "i8/deploy.pt"
            package(path, 8)
            baseline_paths.append(path)
            prediction(path.parent / "test", scene, "i8", scenes[scene]["test"], 4, path, cfg, {})
        route(old / "crossner/deployments" / f"seed_{seed}/I8/manifest.json", old, baseline_paths, "i8")
        for rank in (2, 4):
            candidate = f"i{rank}"
            identity = {**context(new, "crossner", seed), "experiment": "crossner_fixed_alpha_over_rank_control",
                        "rank": rank, "alpha": 2.0 * rank, "alpha_over_rank": 2.0,
                        "source_manifest": str(manifest.resolve()), "source_manifest_sha256": file_hash(manifest),
                        "reference_i8_deployment_sha256": {
                            s: {"path": str(p.resolve()), "sha256": file_hash(p)}
                            for s, p in zip(SCENES, baseline_paths)}}
            new_base = new / "alpha_control" / f"seed_{seed}"
            paths, files, hashes = [], {}, {}
            for scaled in (False, True):
                root, base = (new, new_base) if scaled else (
                    previous, previous / "rank_sweep/crossner" / f"seed_{seed}")
                model_paths = []
                for scene in SCENES:
                    directory = base / scene / candidate
                    path = directory / "deploy.pt"
                    package(path, rank, 2 if scaled else 16 / rank)
                    model_paths.append(path)
                    train = {"rank": rank, "alpha": 2 * rank if scaled else 16, "steps": 200,
                             "seed": stable_seed("crossner", scene, candidate, seed), "identity": {"toy": True}}
                    atomic_json(directory / "train_config.json", train)
                    correct = 4
                    if rank == 2 and (not scaled or (seed == 42 and scene == "ai")
                                      or (seed == 123 and scene == "science")):
                        correct = 3
                    if rank == 4 and not scaled and seed == 123 and scene == "music":
                        correct = 3
                    eval_identity = identity if scaled else {"dataset": "crossner", "seed": seed,
                        "protocol_sha256": file_hash(previous / "protocol.json")}
                    prediction(directory / "test", scene, candidate, scenes[scene]["test"],
                               correct, path, cfg, eval_identity)
                    if scaled:
                        paths.append(path)
                        hashes[scene] = file_hash(path)
                        files[scene] = {"path": str(path.resolve()), "sha256": hashes[scene],
                                        "example_ids": [s["example_id"] for s in scenes[scene]["test"]]}
                route((new / "alpha_control" if scaled else previous / "rank_sweep/crossner")
                      / "deployments" / f"seed_{seed}" / (f"I{rank}-scale2" if scaled else f"I{rank}")
                      / "manifest.json", root, model_paths, candidate)
            atomic_json(new_base / f"{candidate}_train_complete.json", {
                "status": "complete", "identity": identity, "models": 5, "steps": 1000,
                "deployment_sha256": hashes})
            atomic_json(new_base / f"{candidate}_test_freeze.json", {"identity": identity,
                "selection": "fixed_rank_final_checkpoint_no_dev_selection", "files": files})
            atomic_json(new_base / f"{candidate}_test_complete.json", {
                "status": "complete", "identity": identity, "samples": 20})
    atomic_json(old / "crossner/test_freeze.json", frozen)
    return new, cfg, scenes


def test_alpha_full_domain_feasibility_and_paired_scope(alpha_tree):
    root, cfg, _ = alpha_tree
    summary = reporting.summarize_alpha(root, cfg)
    entity = summary["aggregate"]["I2-alpha2r"]["metrics"]["entity_set"]["all_services"]
    assert entity["denominator"] == 15 and entity["total_seeds"] == 3
    assert entity["violation_count"] == 2 and entity["feasible_seed_count"] == 1
    assert entity["feasible_by_seed"] == {"13": True, "42": False, "123": False}
    assert summary["aggregate"]["I4-alpha2r"]["metrics"]["span_multiset"]["all_services"]["feasible_seed_count"] == 3
    record = summary["per_seed"]["13"]["I2-alpha2r"]
    assert record["training_protocol"]["alpha"] == 4
    assert record["cost"]["payload_savings"] == .75
    assert record["cost"]["package_bytes"] == sum(
        Path(row["path"]).stat().st_size for row in record["cost"]["unique_files"]
    ) + Path(record["cost"]["manifest_path"]).stat().st_size
    pair = summary["paired_descriptive_comparisons"]["I2-alpha2r minus I2-alpha16"]["entity_set"]
    assert pair["n"] == 3 and pair["ci95"] is not None and pair["equivalence_claim"] is False
    assert "p_two_sided" not in pair
    json.dumps(summary, allow_nan=False)


def test_alpha_raw_metric_corruption_rejected(alpha_tree):
    root, cfg, _ = alpha_tree
    path = root / "alpha_control/seed_13/ai/i2/test/metrics.json"
    current = json.loads(path.read_text())
    current["entity_set"]["tp"] = 99
    atomic_json(path, current)
    with pytest.raises(ValueError, match="Raw counts"):
        reporting.summarize_alpha(root, cfg)


def test_alpha_changed_training_seed_rejected(alpha_tree):
    root, cfg, _ = alpha_tree
    path = root / "alpha_control/seed_13/ai/i2/train_config.json"
    current = json.loads(path.read_text())
    current["seed"] += 1
    atomic_json(path, current)
    with pytest.raises(ValueError, match="other than alpha"):
        reporting.summarize_alpha(root, cfg)


def test_incomplete_alpha_is_not_a_partial_result(alpha_tree):
    root, cfg, _ = alpha_tree
    (root / "alpha_control/seed_42/i2_test_complete.json").unlink()
    with pytest.raises(ValueError, match="Alpha control incomplete"):
        reporting.summarize_alpha(root, cfg)


def test_dev_validator_uses_raw_gold_and_preserves_val_scope(alpha_tree):
    root, cfg, scenes = alpha_tree
    directory, model = root / "toy_dev", root / "toy_dense.pt"
    model.write_bytes(b"test-only dense evidence marker")
    prediction(directory, "ai", "toy_dense", scenes["ai"]["val"], 3, model, cfg, {"scope": "dev"}, "val")
    result = reporting._dev_unit(reporting._Reader(), directory, {"scenes": scenes}, cfg,
                                "ai", "toy_dense", model, {"scope": "dev"})
    assert result["samples"] == 4
    assert result["metrics"]["entity_set"]["tp"] == 3
    path = directory / "predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["gold_entities"] = []
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="ground truth"):
        reporting._dev_unit(reporting._Reader(), directory, {"scenes": scenes}, cfg,
                            "ai", "toy_dense", model, {"scope": "dev"})


def test_numerical_maxima_recomputed_not_trusted():
    def error(value):
        return {"relative_frobenius": value}
    audit = {"module_count": 1, "per_module": {"toy": {
        "p0_dense_vs_independent_ta": error(1e-8), "p0_dense_vs_thin_qr_untruncated": error(2e-7),
        "p0_truncated": {"r2": {"fp32_dense_svd_vs_thin_qr": error(3e-7),
                                   "bf16_dare_p0_vs_ta_packages": error(.001)}}}},
        "max_errors": {"dense_relative": 1e-8, "thin_qr_untruncated_relative": 2e-7,
                       "fp32_truncated_relative": 3e-7, "bf16_deployment_relative": .001},
        "tolerances": {"dense_relative": 1e-6, "fp32_truncated_relative": 1e-4,
                       "bf16_deployment_relative": 1e-2},
        "checks": dict.fromkeys(("dense_relative", "thin_qr_untruncated_relative",
                                  "fp32_truncated_relative", "bf16_deployment_relative"), True),
        "numerical_witness_passed": True}
    assert reporting._numerical_summary(audit)["passed"]
    audit["max_errors"]["dense_relative"] = 0
    with pytest.raises(ValueError, match="maxima"):
        reporting._numerical_summary(audit)


def test_incomplete_dense_is_not_a_partial_result(alpha_tree):
    root, cfg, _ = alpha_tree
    cfg["dense_candidates"] = {str(seed): [{"name": "ta_l1_dense", "drop_rate": 0,
                                           "lambda_value": 1}]
                               for seed in cfg["crossner_seeds"]}
    atomic_json(root / "protocol.json", cfg)
    with pytest.raises(ValueError, match="Dense diagnostics incomplete"):
        reporting.summarize_dense(root, cfg)
