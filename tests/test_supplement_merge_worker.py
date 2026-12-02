"""Frozen-grid, identity and resume checks without loading the base model."""

from types import SimpleNamespace

import pytest
import torch

from scfc_lora.supplement import merge_worker as worker
from scfc_lora.supplement.packages import save_package
from scfc_lora.supplement.runtime import atomic_json, file_hash, stable_seed


def fixture_campaign(tmp_path, mode="full"):
    cfg = {"crossner_seeds": [13, 42, 123], "b1_mode": mode, "crossner_steps": 200,
           "alpha": 16, "dropout": 0.05, "lr": 2e-4, "train_batch": 8,
           "max_length": 384, "model_path": "local-model", "eval_batch": 16,
           "max_new_tokens": 160, "allowed_gpus": [0, 1, 2, 3]}
    atomic_json(tmp_path / "protocol.json", cfg)
    digest = file_hash(tmp_path / "protocol.json")
    atomic_json(tmp_path / "m0_frozen.json", {"ready_for_formal_runs": True, "protocol_sha256": digest,
                                                   "frozen_files": {str(tmp_path / "protocol.json"): digest}})
    atomic_json(tmp_path / "m0_data" / "crossner_manifest.json", {"data": "frozen"})
    seed_dir = tmp_path / "crossner" / "seed_13"
    atomic_json(seed_dir / "source_gate.json", {"passed": True, "recovery": 1.0})
    for scene in worker.DOMAINS:
        directory = seed_dir / scene / "i8"
        atomic_json(directory / "train_config.json", dict(cfg, rank=8, steps=200,
                                                          seed=stable_seed("crossner", scene, "i8", 13)))
        atomic_json(directory / "train_metrics.json", {"steps": 200})
        package = {"format_version": 1, "kind": "lora", "metadata": {},
                   "modules": {"q_proj": {"A": torch.ones(8, 20), "B": torch.ones(20, 8), "scale": 2.0}}}
        save_package(package, directory / "train_fp32.pt")
    return cfg, digest, seed_dir


def fake_package():
    return {"format_version": 1, "kind": "lora", "metadata": {},
            "modules": {"q_proj": {"A": torch.ones(8, 20, dtype=torch.bfloat16),
                                    "B": torch.ones(20, 8, dtype=torch.bfloat16), "scale": 1.0}}}


def test_full_and_matched_only_grids_match_registered_generation_counts():
    full, compact = worker.candidate_grid("full"), worker.candidate_grid("matched_only")
    assert len(full) == 24 and sum(row["evaluate_val"] for row in full) == 21
    assert len(compact) == 19 and sum(row["evaluate_val"] for row in compact) == 16
    assert 21 * 3 * 2121 == 133623
    assert 16 * 3 * 2121 == 101808
    assert {row["candidate"] for row in compact if row["rank"] == 8} == {"ta_l1_r8", "ssr_n8_r8", "ties_r8"}
    assert "ta_l0p5_r16" in {row["candidate"] for row in compact}
    assert len({row["candidate"] for row in full}) == len(full)


def test_freeze_hash_and_source_gate_are_required(tmp_path):
    cfg, digest, seed_dir = fixture_campaign(tmp_path)
    assert worker.check_frozen_campaign(tmp_path, 13) == (cfg, digest)
    worker.source_identity(tmp_path, 13, cfg, digest, "cpu")
    atomic_json(seed_dir / "source_gate.json", {"passed": False})
    with pytest.raises(ValueError, match="gate"):
        worker.source_identity(tmp_path, 13, cfg, digest, "cpu")
    atomic_json(tmp_path / "protocol.json", dict(cfg, b1_mode="matched_only"))
    with pytest.raises(ValueError, match="hash|protocol differs"):
        worker.check_frozen_campaign(tmp_path, 13)


def test_wrong_training_seed_is_not_reused(tmp_path):
    cfg, digest, seed_dir = fixture_campaign(tmp_path)
    atomic_json(seed_dir / "ai" / "i8" / "train_config.json", dict(cfg, rank=8, steps=200, seed=123))
    with pytest.raises(ValueError, match="training identity"):
        worker.source_identity(tmp_path, 13, cfg, digest, "cpu")


def test_complete_build_resumes_existing_packages_without_recomputing(tmp_path, monkeypatch):
    cfg, digest, seed_dir = fixture_campaign(tmp_path)
    _, identity = worker.source_identity(tmp_path, 13, cfg, digest, "cpu")
    for spec in worker.candidate_grid("full"):
        package = fake_package()
        package["metadata"]["candidate_identity"] = {"sources": identity, "spec": spec}
        save_package(package, seed_dir / "merges" / spec["candidate"] / "deploy.pt")

    def forbidden(*args, **kwargs):
        pytest.fail("resuming complete packages must not recompute TA")

    monkeypatch.setattr(worker, "ta_packages", forbidden)
    result = worker.build_merges(SimpleNamespace(device="cpu"), tmp_path, 13, {}, cfg, digest, svd_device="cpu")
    assert result["build_complete"]
    assert len(result["candidates"]) == 24
    first = seed_dir / "merges" / "ta_l0p5_r8" / "deploy.pt"
    bad = torch.load(first, weights_only=True)
    bad["metadata"]["candidate_identity"]["spec"]["lambda"] = 99
    save_package(bad, first, overwrite=True)
    with pytest.raises(ValueError, match="incompatible"):
        worker.build_merges(SimpleNamespace(device="cpu"), tmp_path, 13, {}, cfg, digest, svd_device="cpu")


def test_val_evaluates_every_domain_for_grid_but_never_ties(tmp_path, monkeypatch):
    cfg, digest, seed_dir = fixture_campaign(tmp_path, mode="matched_only")
    _, identity = worker.source_identity(tmp_path, 13, cfg, digest, "cpu")
    manifest = {"identity": identity, "candidates": {}}
    for spec in worker.candidate_grid("matched_only"):
        package = fake_package()
        package["metadata"]["candidate_identity"] = {"sources": identity, "spec": spec}
        path = seed_dir / "merges" / spec["candidate"] / "deploy.pt"
        receipt = save_package(package, path)
        manifest["candidates"][spec["candidate"]] = {"spec": spec, "deployment": receipt}
    atomic_json(seed_dir / "merges" / "merge_manifest.json", manifest)
    calls = []

    def installed(composed, seed_dir, scene, candidate):
        return [seed_dir / "merges" / candidate / "deploy.pt"]

    def evaluated(composed, examples, types, output, **kwargs):
        calls.append((str(output), kwargs))
        return {"entity_set": {"f1": 0.5}}

    monkeypatch.setattr(worker, "install_candidate", installed)
    monkeypatch.setattr(worker, "evaluate", evaluated)
    scenes = {scene: {"val": [], "types": ["person"]} for scene in worker.DOMAINS}
    report = worker.evaluate_merges(None, tmp_path, 13, scenes, cfg, digest, svd_device="cpu")
    assert len(calls) == 16 * 5
    assert all("ties_" not in path for path, _ in calls)
    assert all(kwargs["batch_size"] == 16 for _, kwargs in calls)
    assert report["complete"]
    assert report["candidates"]["ties_r8"]["val_status"] == "not_evaluated"
    assert report["candidates"]["ta_l1_r8"]["macro_entity_f1"] == 0.5
