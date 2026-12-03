"""Synthetic alpha-control regressions; no local dataset/model or GPU required."""
from copy import deepcopy

import pytest
import torch

from scfc_lora.review_followup import alpha
from scfc_lora.span_data import SpanExample
from scfc_lora.supplement.packages import load_package, save_package
from scfc_lora.supplement.runtime import atomic_json, file_hash, stable_seed


@pytest.fixture
def environment(tmp_path, monkeypatch):
    old, campaign = tmp_path / "old", tmp_path / "new"
    cfg = dict(old_campaign=str(old), model_path="synthetic", alpha=16.0,
               dropout=.05, lr=.0002, train_batch=8, max_length=384,
               max_new_tokens=160, eval_batch=256, crossner_steps=200,
               crossner_seeds=[13, 42, 123])
    atomic_json(campaign / "protocol.json", cfg)
    atomic_json(old / "m0_data/crossner_manifest.json", {"synthetic": True})
    scenes = {}
    for scene in alpha.SCENES:
        example = SpanExample(f"{scene}/toy", ("Toy",), "Toy", (), scene)
        scenes[scene] = dict(train=[example], val=[example], test=[example], types=["toy"])
        for seed in cfg["crossner_seeds"]:
            path = old / "crossner" / f"seed_{seed}" / scene / "i8/deploy.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic I8 reference only")
    monkeypatch.setattr(alpha, "scene_data", lambda *args: scenes)
    monkeypatch.setattr(alpha, "context", lambda c, dataset, seed: {
        "protocol_sha256": file_hash(c / "protocol.json"), "dataset": dataset, "seed": seed})
    calls, evaluation = [], []
    monkeypatch.setattr(alpha, "build_model", lambda *args: object())

    def fake_train(model, base, scene, candidate, data, local, dataset, seed):
        rank = int(candidate[1:])
        out = base / scene / candidate
        calls.append(dict(scene=scene, candidate=candidate, cfg=dict(local),
                          seed=stable_seed(dataset, scene, candidate, seed)))
        expected = alpha._expected_training(local, scene, rank, seed, data)
        atomic_json(out / "train_config.json", expected)
        atomic_json(out / "train_metrics.json", {"steps": 200, "seed": expected["seed"]})
        package = {"format_version": 1, "kind": "lora", "metadata": {}, "modules": {
            "toy": {"A": torch.ones(rank, 3, dtype=torch.bfloat16),
                    "B": torch.ones(4, rank, dtype=torch.bfloat16), "scale": local["alpha"] / rank}}}
        atomic_json(out / "deployment.json", save_package(package, out / "deploy.pt"))

    def fake_eval(model, examples, types, output, **kwargs):
        assert (output.parents[2] / f"{output.parent.name}_test_freeze.json").exists()
        evaluation.append(dict(examples=examples, output=output, **kwargs))
        return {"samples": len(examples), "entity_set": {"f1": .5}, "span_multiset": {"f1": .1}}

    monkeypatch.setattr(alpha, "train_candidate", fake_train)
    monkeypatch.setattr(alpha, "clear_slots", lambda model: None)
    monkeypatch.setattr(alpha, "install_lora", lambda *args: None)
    monkeypatch.setattr(alpha, "evaluate", fake_eval)
    return campaign, cfg, scenes, calls, evaluation


@pytest.mark.parametrize("rank, expected_alpha", [(2, 4), (4, 8)])
def test_fixed_scale_preserves_candidate_seed_and_reloads_test(environment, rank, expected_alpha):
    campaign, cfg, scenes, calls, evaluations = environment
    original_cfg = deepcopy(cfg)
    result = alpha.train_run(campaign, cfg, 13, rank)
    assert result["models"] == 5 and result["steps"] == 1000
    assert len(calls) == 5 and cfg == original_cfg
    for call in calls:
        assert call["candidate"] == f"i{rank}"
        assert call["cfg"]["alpha"] == expected_alpha
        assert call["seed"] == stable_seed("crossner", call["scene"], f"i{rank}", 13)
        assert {k: v for k, v in call["cfg"].items() if k != "alpha"} == {
            k: v for k, v in cfg.items() if k != "alpha"}
    second = alpha.train_run(campaign, cfg, 13, rank)
    assert second == result and len(calls) == 5
    tested = alpha.test_run(campaign, cfg, 13, rank)
    assert tested["samples"] == 5 and len(evaluations) == 5
    assert tested["identity"]["alpha_over_rank"] == 2
    for evaluation in evaluations:
        identity = evaluation["identity"]
        assert identity["split"] == "test" and identity["alpha"] == expected_alpha
        assert evaluation["examples"] is scenes[identity["scene"]]["test"]
        assert evaluation["batch_size"] == 256
        assert len(identity["files"]) == 1


def test_old_fixed_alpha_cache_rejected_before_model_loading(environment, monkeypatch):
    campaign, cfg, scenes, _, _ = environment
    old = alpha._expected_training(cfg, "ai", 2, 13, scenes)
    path = campaign / "alpha_control/seed_13/ai/i2/train_config.json"
    atomic_json(path, old)
    monkeypatch.setattr(alpha, "build_model", lambda *args: pytest.fail("Must reject cache first"))
    with pytest.raises(ValueError, match="mixed cache"):
        alpha.train_run(campaign, cfg, 13, 2)


def test_changed_package_scale_rejected_before_test(environment):
    campaign, cfg, _, _, evaluations = environment
    alpha.train_run(campaign, cfg, 13, 2)
    out = campaign / "alpha_control/seed_13/ai/i2"
    package = load_package(out / "deploy.pt")
    package["modules"]["toy"]["scale"] = 8
    atomic_json(out / "deployment.json", save_package(package, out / "deploy.pt", overwrite=True))
    with pytest.raises(ValueError, match="Alpha/r"):
        alpha.test_run(campaign, cfg, 13, 2)
    assert not evaluations


def test_reference_hash_change_invalidates_alpha_receipt(environment):
    campaign, cfg, _, _, evaluations = environment
    alpha.train_run(campaign, cfg, 13, 4)
    from pathlib import Path
    (Path(cfg["old_campaign"]) / "crossner/seed_13/ai/i8/deploy.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="completion identity"):
        alpha.test_run(campaign, cfg, 13, 4)
    assert not evaluations


@pytest.mark.parametrize("seed, rank", [(999, 2), (13, 3), (13, 8), (True, 2)])
def test_unregistered_control_rejected(environment, seed, rank):
    campaign, cfg, _, calls, _ = environment
    with pytest.raises(ValueError):
        alpha.train_run(campaign, cfg, seed, rank)
    assert not calls
