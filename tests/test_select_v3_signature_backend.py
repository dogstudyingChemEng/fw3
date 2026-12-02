"""Backend provenance must not silently relabel old response experiments."""
from pathlib import Path
import hashlib
import json
from types import SimpleNamespace

import pytest

from scfc_select_v3.run import RunConfig, _signature_provenance


def config(**kwargs):
    return RunConfig(order=(), seed=13, temp_adapters={}, output_root="unused", **kwargs)


def bank(source_hash):
    return SimpleNamespace(provenance=lambda: {"backend": "jvp", "semantics": "strict_jvp", "source_sha256": source_hash,
                                               "base_state_sha256": "base", "local_linearization_dtype": "torch.float32"})


def test_default_backend_is_jvp_and_legacy_stays_explicit():
    assert config().signature_backend == "jvp"
    legacy = _signature_provenance(config(signature_backend="legacy_response"), object(), {})
    assert legacy["strict_jvp"] is False
    assert legacy["semantics"] == "absolute_attention_response"


def test_numerical_evidence_must_match_current_backend_source(tmp_path: Path):
    path = tmp_path / "validation.json"
    evidence = {"status": "passed", "source_sha256": {"jvp_signatures.py": "validated"},
                "provenance": {"base_state_sha256": "base", "local_linearization_dtype": "torch.float32"}}
    path.write_text(json.dumps(evidence))
    cfg = config(signature_validation_path=path)
    with pytest.raises(ValueError, match="different implementation"):
        _signature_provenance(cfg, bank("changed"), {"jvp_signatures.py": "changed"})
    provenance = _signature_provenance(cfg, bank("validated"), {"jvp_signatures.py": "validated"})
    assert provenance["validation_evidence"] == {
        "path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_failed_validation_cannot_certify_backend(tmp_path: Path):
    path = tmp_path / "validation.json"
    path.write_text(json.dumps({"status": "failed", "source_sha256": {"jvp_signatures.py": "same"}}))
    with pytest.raises(ValueError, match="has not passed"):
        _signature_provenance(config(signature_validation_path=path), bank("same"), {"jvp_signatures.py": "same"})


def test_bank_snapshot_mismatch_and_missing_semantics_are_rejected():
    with pytest.raises(ValueError, match="frozen source snapshot"):
        _signature_provenance(config(), bank("old"), {"jvp_signatures.py": "new"})
    with pytest.raises(ValueError, match="does not declare"):
        _signature_provenance(config(), object(), {"jvp_signatures.py": "same"})


def test_validation_of_different_base_cannot_certify_production(tmp_path: Path):
    path = tmp_path / "validation.json"
    path.write_text(json.dumps({"status": "passed", "source_sha256": {"jvp_signatures.py": "same"},
                                "provenance": {"base_state_sha256": "other", "local_linearization_dtype": "torch.float32"}}))
    with pytest.raises(ValueError, match="production base_state_sha256"):
        _signature_provenance(config(signature_validation_path=path), bank("same"), {"jvp_signatures.py": "same"})
