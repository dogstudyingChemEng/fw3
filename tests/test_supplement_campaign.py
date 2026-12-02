import json
from pathlib import Path

import pytest
import torch

from scfc_lora.span_data import SpanEntity, SpanExample, gold_entities
from scfc_lora.span_metrics import compute_span_metrics
from scfc_lora.supplement.campaign import (
    MERGE_RANKS,
    SSR_COUNTS,
    TA_LAMBDAS,
    _paths,
    freeze_block,
    ssr_candidate,
    summarize_block,
    ta_candidate,
    write_campaign_report,
    write_i3_branch,
)
from scfc_lora.supplement.data import write_scene_manifest
from scfc_lora.supplement.packages import save_package
from scfc_lora.supplement.runtime import REPO_ROOT, atomic_json, examples_hash, file_hash


DOMAINS = ("ai", "literature", "music", "politics", "science")


def package(kind, rank=8):
    if kind == "lora":
        modules = {"q": {"A": torch.zeros(rank, 16, dtype=torch.bfloat16),
                          "B": torch.zeros(16, rank, dtype=torch.bfloat16), "scale": 16 / rank}}
    elif kind == "dictionary":
        modules = {"q": {"U": torch.zeros(16, rank, dtype=torch.bfloat16),
                          "Vh": torch.zeros(rank, 16, dtype=torch.bfloat16)}}
    else:
        modules = {"q": {"c": torch.zeros(rank)}}
    return {"format_version": 1, "kind": kind, "modules": modules, "metadata": {}}


def examples(scene, split, n=2):
    return [SpanExample(f"fixture/{split}/{scene}/{i}", ("Alice", "runs"), "Alice runs",
                        (SpanEntity("Alice", "person", 0, 1),), scene) for i in range(n)]


def make_context(root: Path, mode="matched_only", fewnerd_seeds=(13,)):
    config = {"crossner_seeds": [13, 42, 123], "fewnerd_seeds": list(fewnerd_seeds),
              "plan_version": "fixture", "b1_mode": mode,
              "eval_batch": 16, "max_length": 384, "max_new_tokens": 160}
    atomic_json(root / "protocol.json", config)
    scenes = {name: {"types": ["person"], **{split: examples(name, split) for split in ("train", "val", "test")}}
              for name in DOMAINS}
    write_scene_manifest(root / "m0_data" / "crossner_manifest.json", scenes, "crossner")
    manifest = root / "m0_data" / "crossner_manifest.json"
    atomic_json(root / "m0_frozen.json", {"ready_for_formal_runs": True,
                "protocol_sha256": file_hash(root / "protocol.json"),
                "frozen_files": {str(manifest.resolve()): file_hash(manifest)}})
    return config, scenes


def make_eval(seed_dir, scene, candidate, split, scenes, score=1.0):
    directory = seed_dir / scene / candidate / split
    identity = {"scene": scene, "candidate": candidate, "split": split,
                "files": {str(path.resolve()): file_hash(path) for path in _paths(seed_dir, scene, candidate)}}
    config = {"identity": identity, "example_ids": [ex.example_id for ex in scenes[scene][split]],
              "schema_types": scenes[scene]["types"],
              "examples_sha256": examples_hash(scenes[scene][split]),
              "prompt_parser_sha256": file_hash(REPO_ROOT / "scfc_lora/span_prompt.py"),
              "metric_sha256": file_hash(REPO_ROOT / "scfc_lora/span_metrics.py"),
              "batch_size": 16, "max_length": 384, "max_new_tokens": 160}
    rows = [{"example_id": ex.example_id, "gold_entities": gold_entities(ex),
             "parsed_prediction": gold_entities(ex), "text": ex.text, "token_count": len(ex.tokens),
             "json_syntax_valid": True, "json_structure_valid": True, "raw_generation": "fixture"}
            for ex in scenes[scene][split]]
    metrics = compute_span_metrics(rows, scenes[scene]["types"])
    if split == "val":
        # These fixtures test selection, not the evaluator. Test scores are
        # always computed from actual fixture predictions below.
        metrics["entity_set"]["f1"] = score
    atomic_json(directory / "eval_config.json", config)
    atomic_json(directory / "metrics.json", metrics)
    if split == "test":
        (directory / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def prepare_seed(root, dataset, seed, scenes, source, *, b1_mode=None):
    seed_dir = root / dataset / f"seed_{seed}"
    save_package(package("dictionary"), seed_dir / "dictionary.pt")
    atomic_json(seed_dir / "source_gate.json", {"passed": True})
    for scene in scenes:
        save_package(package("coefficients"), seed_dir / scene / "coefficients.pt")
        names = ("i8", "r0", "r2") if scene == source else ("i8", "r1", "r2", "r4")
        if dataset == "crossner":
            names = (*names, "i3")
        for candidate in names:
            if candidate != "r0":
                save_package(package("lora", int(candidate[1:])), seed_dir / scene / candidate / "deploy.pt")
                steps = 150 if candidate.startswith("r") else (200 if dataset == "crossner" else 300)
                atomic_json(seed_dir / scene / candidate / "train_metrics.json",
                            {"steps": steps, "elapsed_seconds": 0.1})
            make_eval(seed_dir, scene, candidate, "val", scenes)
    if b1_mode:
        for rank in MERGE_RANKS:
            calibrated = b1_mode == "full" or rank != 8
            names = [ta_candidate(value, rank) for value in (TA_LAMBDAS if calibrated else (1,))]
            names += [ssr_candidate(value, rank) for value in (SSR_COUNTS if calibrated else (8,))]
            for candidate in [*names, f"ties_r{rank}"]:
                save_package(package("lora", rank), seed_dir / "merges" / candidate / "deploy.pt")
                if not candidate.startswith("ties"):
                    for scene in scenes:
                        make_eval(seed_dir, scene, candidate, "val", scenes)
    return seed_dir


def prepare_crossner(root, mode="matched_only"):
    config, scenes = make_context(root, mode)
    for seed in config["crossner_seeds"]:
        prepare_seed(root, "crossner", seed, scenes, "ai", b1_mode=mode)
    return config, scenes


def execute_frozen_fixture_tests(root, dataset, freeze, scenes):
    for seed, union in freeze["test_union"].items():
        seed_dir = root / dataset / f"seed_{seed}"
        for scene, candidates in union.items():
            for candidate in candidates:
                make_eval(seed_dir, scene, candidate, "test", scenes)


def test_crossner_freeze_registers_branch_default_and_calibrated_union(tmp_path):
    _, _scenes = prepare_crossner(tmp_path)
    frozen = freeze_block(tmp_path, "crossner")
    assert frozen["i3_branch"]["enabled"]
    assert (tmp_path / "i3_branch.json").exists()
    names = frozen["baselines"]["13"]
    assert "TA-r8-calibrated" not in names
    assert names["TA-r16-calibrated"]["choices"]["ai"] == "ta_l0p5_r16"
    assert "ta_l1_r16" in frozen["test_union"]["13"]["ai"]
    assert "ta_l0p5_r16" in frozen["test_union"]["13"]["ai"]
    assert "ties_r18" in frozen["test_union"]["13"]["ai"]
    ties = tmp_path / "crossner" / "seed_13" / "merges" / "ties_r18" / "deploy.pt"
    assert frozen["deployment_file_sha256"][str(ties.resolve())] == file_hash(ties)
    assert freeze_block(tmp_path, "crossner") == frozen


def test_incomplete_val_cannot_freeze_and_source_gate_flag_is_not_enough(tmp_path):
    _, scenes = prepare_crossner(tmp_path)
    path = tmp_path / "crossner" / "seed_123" / "music" / "r4" / "val" / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["samples"] -= 1
    atomic_json(path, metrics)
    with pytest.raises(ValueError, match="Incomplete full-val"):
        freeze_block(tmp_path, "crossner")
    assert not (tmp_path / "crossner" / "test_freeze.json").exists()
    make_eval(tmp_path / "crossner" / "seed_123", "music", "r4", "val", scenes)
    make_eval(tmp_path / "crossner" / "seed_42", "ai", "r0", "val", scenes, score=0.96)
    with pytest.raises(ValueError, match="Source r0 validation failed"):
        freeze_block(tmp_path, "crossner")


def test_i3_branch_cannot_be_created_after_formal_test(tmp_path):
    _, scenes = prepare_crossner(tmp_path)
    make_eval(tmp_path / "crossner" / "seed_13", "ai", "i8", "test", scenes)
    with pytest.raises(ValueError, match="before the first formal test"):
        write_i3_branch(tmp_path)


def test_complete_report_rechecks_gold_counts_cost_and_m3(tmp_path):
    _, scenes = prepare_crossner(tmp_path)
    frozen = freeze_block(tmp_path, "crossner")
    execute_frozen_fixture_tests(tmp_path, "crossner", frozen, scenes)
    report = summarize_block(tmp_path, "crossner")
    assert report["status"] == "complete"
    assert report["aggregate"]["P"]["feasible_seeds"] == 3
    assert report["m3_gate"]["run_b4"]
    assert report["training_cost"]["unique_training_runs"] == 69
    assert report["training_cost"]["steps"] == 11850
    assert report["historical_first400_view"]["aggregate"]["I8"]["mean_f1"]["mean"] == 1.0
    i8 = report["per_seed"]["13"]["I8"]["cost"]
    assert i8["payload_savings"] == 0
    assert i8["package_savings"] == 0
    ta = report["per_seed"]["13"]["TA-r16-default"]["cost"]
    assert len(ta["files"]) == 1
    assert ta["package_bytes"] == sum((tmp_path / path).stat().st_size for path in ta["files"]) + ta["routing_manifest_bytes"]
    summary = write_campaign_report(tmp_path)
    assert summary["datasets"]["fewnerd"]["status"] == "not_completed"
    assert summary["status"] == "incomplete"
    # Missing raw data or altered test metrics cannot be silently summarized.
    path = tmp_path / "crossner" / "seed_13" / "ai" / "i8" / "test" / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["entity_set"]["tp"] += 1
    atomic_json(path, metrics)
    with pytest.raises(ValueError, match="Persisted metric differs"):
        summarize_block(tmp_path, "crossner")


def test_b4_i3_uses_no_val_and_go_gate_is_boolean(tmp_path):
    _, _ = prepare_crossner(tmp_path)
    write_i3_branch(tmp_path)
    scenes = {name: {"types": ["person"], **{split: examples(name, split) for split in ("train", "val", "test")}}
              for name in ("source", "H1", "L1")}
    write_scene_manifest(tmp_path / "m0_data" / "fewnerd_manifest.json", scenes, "fewnerd")
    prepare_seed(tmp_path, "fewnerd", 13, scenes, "source")
    atomic_json(tmp_path / "m3_go.json", {"run_b4": False})
    with pytest.raises(ValueError, match="positive M3"):
        freeze_block(tmp_path, "fewnerd")
    atomic_json(tmp_path / "m3_go.json", {"run_b4": True})
    with pytest.raises(FileNotFoundError, match="Selected deployment package missing"):
        freeze_block(tmp_path, "fewnerd")
    # Fixed I3 training happens before the immutable test list, without val.
    for scene in scenes:
        save_package(package("lora", 3), tmp_path / "fewnerd" / "seed_13" / scene / "i3" / "deploy.pt")
        atomic_json(tmp_path / "fewnerd" / "seed_13" / scene / "i3" / "train_metrics.json",
                    {"steps": 300, "elapsed_seconds": 0.1})
    frozen = freeze_block(tmp_path, "fewnerd")
    for scene in scenes:
        assert "i3" in frozen["test_union"]["13"][scene]
        assert not (tmp_path / "fewnerd" / "seed_13" / scene / "i3" / "val").exists()
        path = tmp_path / "fewnerd" / "seed_13" / scene / "i3" / "deploy.pt"
        assert frozen["deployment_file_sha256"][str(path.resolve())] == file_hash(path)
    execute_frozen_fixture_tests(tmp_path, "fewnerd", frozen, scenes)
    report = summarize_block(tmp_path, "fewnerd")
    assert report["aggregate"]["I3"]["mean_f1"]["mean"] == 1
    assert "historical_first400_view" not in report


def test_freeze_rejects_predictions_for_different_saved_weights(tmp_path):
    _, _ = prepare_crossner(tmp_path)
    path = tmp_path / "crossner" / "seed_13" / "music" / "i8" / "deploy.pt"
    save_package(package("lora", 3), path, overwrite=True)
    with pytest.raises(ValueError, match="current deployment files"):
        freeze_block(tmp_path, "crossner")


def test_post_freeze_weight_change_cannot_be_hidden_by_new_test_cache(tmp_path):
    _, scenes = prepare_crossner(tmp_path)
    frozen = freeze_block(tmp_path, "crossner")
    path = tmp_path / "crossner" / "seed_13" / "music" / "i8" / "deploy.pt"
    save_package(package("lora", 3), path, overwrite=True)
    execute_frozen_fixture_tests(tmp_path, "crossner", frozen, scenes)
    with pytest.raises(ValueError, match="changed after decision freeze"):
        summarize_block(tmp_path, "crossner")


@pytest.mark.parametrize("field,bad_value", [
    ("examples_sha256", "old-content-with-same-ids"),
    ("prompt_parser_sha256", "old-prompt-or-parser"),
    ("metric_sha256", "old-metric"),
    ("batch_size", 32),
    ("max_length", 512),
    ("max_new_tokens", 128),
])
def test_freeze_rejects_stale_content_or_generation_identity(tmp_path, field, bad_value):
    _, _ = prepare_crossner(tmp_path)
    path = tmp_path / "crossner" / "seed_13" / "music" / "i8" / "val" / "eval_config.json"
    config = json.loads(path.read_text())
    config[field] = bad_value
    atomic_json(path, config)
    with pytest.raises(ValueError, match="content/generation identity differs"):
        freeze_block(tmp_path, "crossner")


def test_fixed_ties_must_exist_at_freeze_and_is_protected_afterwards(tmp_path):
    _, scenes = prepare_crossner(tmp_path)
    path = tmp_path / "crossner" / "seed_13" / "merges" / "ties_r16" / "deploy.pt"
    path.unlink()
    with pytest.raises(FileNotFoundError, match="Selected deployment package missing"):
        freeze_block(tmp_path, "crossner")
    save_package(package("lora", 16), path)
    frozen = freeze_block(tmp_path, "crossner")
    save_package(package("lora", 8), path, overwrite=True)
    execute_frozen_fixture_tests(tmp_path, "crossner", frozen, scenes)
    with pytest.raises(ValueError, match="changed after decision freeze"):
        summarize_block(tmp_path, "crossner")
