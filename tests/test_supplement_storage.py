from pathlib import Path

import pytest

from scripts import inventory_supplement_storage as storage


def put(root, relative, size):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def test_classification_and_exact_partition(tmp_path):
    fixtures = {
        "crossner/seed_13/ai/i8/deploy.pt": (3, "formal_deployment_candidate_pool"),
        "crossner/seed_13/dictionary.pt": (5, "formal_deployment_candidate_pool"),
        "fewnerd/seed_42/source/coefficients.pt": (7, "formal_deployment_candidate_pool"),
        "crossner/seed_13/ai/i8/train_fp32.pt": (11, "formal_training_fp32_snapshots"),
        "crossner/seed_13/ai/i8/optimizer.pt": (13, "formal_optimizer_state_files"),
        "crossner/seed_13/merges/base_calibration.pt": (17, "formal_merge_activation_cache"),
        "crossner/seed_13/ai/i8/test/predictions.jsonl": (19, "formal_prediction_evaluation_cache"),
        "crossner/seed_13/ai/i8/train.jsonl": (23, "formal_training_candidate_metadata"),
        "crossner/seed_13/ai/i8/deploy.pt.tmp": (29, "formal_transient_io_files"),
        "crossner/deployments/seed_13/P/manifest.json": (31, "strategy_routing_manifests"),
        "crossner/summary.json": (37, "scientific_summaries_selection_records"),
        "engineering_clone/runs/crossner/seed_13/ai/i8/train_fp32.pt": (41, "engineering_probe_clone"),
        "jobs/crossner_ties_dev_smoke_attempt1/receipt.json": (43, "engineering_probe_clone"),
        "jobs/crossner_core_seed13_attempt1/receipt.json": (47, "job_control_logs"),
        "m0_data/data_manifest.json": (53, "frozen_data_manifests"),
        "integrity_audit/raw_evidence.json": (59, "audit_documentation_figures"),
        "protocol.json": (61, "protocol_environment_records"),
        "mystery.bin": (67, "unclassified"),
        "crossner/seed_13/unknown_weights.pt": (71, "unclassified"),
    }
    for relative, (size, _) in fixtures.items():
        put(tmp_path, relative, size)
    report = storage.inventory(tmp_path)
    assert report["totals"]["apparent_file_bytes"] == sum(size for size, _ in fixtures.values())
    assert report["totals"]["regular_file_count"] == len(fixtures)
    assert sum(row["apparent_bytes"] for row in report["categories"].values()) == report["totals"]["apparent_file_bytes"]
    assert sum(row["file_count"] for row in report["categories"].values()) == len(fixtures)
    for row in report["files"]:
        assert (row["apparent_bytes"], row["category"]) == fixtures[row["path"]]
        assert row["hash_status"] == "stable_during_read"
        assert len(row["sha256"]) == 64
    assert report["categories"]["unclassified"]["file_count"] == 2


def test_self_reports_excluded_without_hiding_other_inventory(tmp_path):
    put(tmp_path, "protocol.json", 10)
    report = storage.inventory(tmp_path)
    report["source_evidence"] = storage.source_evidence(Path(__file__).resolve().parents[1])
    storage.write_reports(tmp_path, report)
    put(tmp_path, ".storage_inventory.json.tmp", 7)
    put(tmp_path, "documentation_history/storage_inventory.json", 3)
    observed = storage.inventory(tmp_path)
    assert observed["totals"]["apparent_file_bytes"] == 13
    assert observed["totals"]["regular_file_count"] == 2
    assert {row["path"] for row in observed["excluded_outputs"]} == {
        "storage_inventory.json", "storage_inventory.md", ".storage_inventory.json.tmp"}
    assert "不是某策略的最终在服清单" in (tmp_path / "storage_inventory.md").read_text()


def test_symlinks_never_followed_and_hardlinks_counted_per_path(tmp_path):
    root = tmp_path / "campaign"
    root.mkdir()
    external = put(tmp_path, "outside/secret.bin", 100)
    original = put(root, "protocol.json", 11)
    (root / "outside_dir").symlink_to(external.parent, target_is_directory=True)
    (root / "outside_file").symlink_to(external)
    (root / "inside_link").symlink_to(original)
    (root / "alias.json").hardlink_to(original)
    report = storage.inventory(root)
    assert report["totals"]["symlink_count"] == 3
    assert report["totals"]["regular_file_count"] == 2
    assert report["totals"]["apparent_file_bytes"] == 22
    assert report["totals"]["unique_observed_inode_bytes"] == 11
    assert all(not row["followed"] for row in report["unfollowed_symlinks"])
    assert not any("secret.bin" in row["path"] for row in report["files"])


def test_file_changed_while_hashing_is_not_assigned_stable_digest(tmp_path, monkeypatch):
    path = put(tmp_path, "protocol.json", 8)
    original_read = storage.os.read
    mutated = False

    def read_and_grow(fd, count):
        nonlocal mutated
        value = original_read(fd, count)
        if not mutated:
            with path.open("ab") as stream:
                stream.write(b"new")
            mutated = True
        return value

    monkeypatch.setattr(storage.os, "read", read_and_grow)
    report = storage.inventory(tmp_path)
    row = report["files"][0]
    assert row["apparent_bytes"] == 8
    assert row["bytes_hashed"] == 8
    assert row["sha256"] is None
    assert row["hash_status"] == "changed_during_read"
    assert report["totals"]["unstable_or_unreadable_file_count"] == 1


def test_source_review_is_not_asserted_after_hash_changes(tmp_path):
    for relative in storage.REVIEWED_SOURCES:
        put(tmp_path, relative, 2)
    evidence = storage.source_evidence(tmp_path)
    assert evidence["status"] == "requires_source_review_refresh"
    assert evidence["optimizer_persistence"] == "not_asserted"
    assert evidence["isolated_optimizer_vram_bytes"] is None


@pytest.mark.parametrize("relative", ["benchmark_large/runs/seed_13/i8/deploy.pt",
                                     "sanity/seed_13/ai/train_fp32.pt",
                                     "merge_build_memory_probe.json",
                                     "jobs/inference_capacity_gpu2_attempt1/receipt.json",
                                     "engineering_core_capacity_gpu2_v1/runs/seed_13/i8/test/metrics.json"])
def test_engineering_provenance_takes_precedence(relative):
    assert storage.classify(relative) == "engineering_probe_clone"
