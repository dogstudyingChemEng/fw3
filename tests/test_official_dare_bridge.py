"""Small CPU tests that import and execute the actual pinned author checkout."""

import json
import os
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch

from scfc_lora.official_dare.bridge import (
    DEFAULT_UPSTREAM, OFFICIAL_COMMIT, load_official, merge_deltas,
)


@pytest.fixture
def upstream():
    path = Path(os.environ.get("OFFICIAL_DARE_SOURCE", str(DEFAULT_UPSTREAM)))
    if not path.is_dir():
        pytest.skip(f"Real pinned MergeLM checkout unavailable; set OFFICIAL_DARE_SOURCE: {path}")
    return path


def _sources():
    generator = torch.Generator(device="cpu").manual_seed(123)
    return [{"layer.10.v_proj": torch.randn(3, 7, generator=generator),
             "layer.0.q_proj": torch.randn(8, 9, generator=generator)} for _ in range(5)]


def _merge(source, p, upstream, **kwargs):
    return merge_deltas(source, p, upstream_path=upstream, **kwargs)


def test_real_official_import_identity(upstream):
    identity = load_official(upstream, OFFICIAL_COMMIT)
    assert identity["commit"] == OFFICIAL_COMMIT
    assert identity["git_clean"] is True
    assert len(identity["file_sha256"]) == 4
    for module, path in identity["imported_module_paths"].items():
        assert Path(path).resolve() == upstream.resolve() / (module.replace(".", "/") + ".py")
    json.dumps(identity)


def test_p0_matches_official_ta_and_scaled_mean_without_mutating_inputs(upstream):
    sources = _sources()
    copies = [{name: value.clone() for name, value in source.items()} for source in sources]
    state = torch.random.get_rng_state().clone()
    outputs, audit = _merge(sources, 0.0, upstream, lambda_mean=2.0)
    assert torch.equal(state, torch.random.get_rng_state())
    for before, after in zip(copies, sources):
        for name in before:
            assert torch.equal(before[name], after[name])
    for name, output in outputs.items():
        torch.testing.assert_close(output, torch.stack([source[name] for source in sources]).mean(0) * 2)
        assert output.dtype == torch.float32 and output.device.type == "cpu"
    assert audit["scaling_coefficient"] == 0.4
    assert audit["source_count"] == 5 and audit["module_count"] == 2
    assert audit["module_order"] == sorted(sources[0])
    assert audit["p0_task_arithmetic"]["passed"]
    assert audit["p0_task_arithmetic"]["max_absolute"] == 0
    assert audit["same_mask_reference"]["passed"]
    assert audit["mask_counts"]["dropped"] == 0
    json.dumps(audit)


def test_native_nonzero_masks_match_replay_and_are_repeatable(upstream):
    sources = _sources()
    before = [{name: value.clone() for name, value in source.items()} for source in sources]
    state = torch.random.get_rng_state().clone()
    first, audit = _merge(sources, 0.3, upstream, mask_seed=42)
    second, repeated = _merge(sources, 0.3, upstream, mask_seed=42)
    other, _ = _merge(sources, 0.3, upstream, mask_seed=123)
    assert torch.equal(state, torch.random.get_rng_state())
    assert audit == repeated
    assert audit["rng_replay_matches"]
    assert audit["native_rng_after_sha256"] == audit["replay_rng_after_sha256"]
    assert audit["same_mask_reference"]["max_absolute"] == 0
    assert audit["same_mask_reference"]["source_masking_passed"]
    assert audit["p0_task_arithmetic"] is None
    assert 0 < audit["mask_counts"]["dropped"] < audit["mask_counts"]["total"]
    for name in first:
        assert torch.equal(first[name], second[name])
    assert any(not torch.equal(first[name], other[name]) for name in first)
    for original, current in zip(before, sources):
        assert all(torch.equal(original[name], current[name]) for name in original)


def test_sum_coefficient_is_divided_by_source_count(upstream):
    sources = [{"weight": torch.full((2, 3), float(index))} for index in range(1, 6)]
    result, audit = _merge(sources, 0.0, upstream)
    assert torch.equal(result["weight"], torch.full((2, 3), 3.0))
    assert audit["lambda_mean"] == 1.0 and audit["scaling_coefficient"] == 0.2


def test_fake_cached_official_modules_are_never_used(upstream, monkeypatch):
    fake = ModuleType("model_merging_methods.merging_methods")
    fake.__file__ = "/tmp/not-the-author/merging_methods.py"
    fake.MergingMethod = lambda *args, **kwargs: pytest.fail("Fake official module was called")
    monkeypatch.setitem(sys.modules, "model_merging_methods.merging_methods", fake)
    result, audit = _merge(_sources(), 0.1, upstream)
    assert result and audit["status"] == "passed"
    assert audit["upstream"]["imported_module_paths"][fake.__name__] != fake.__file__
    assert sys.modules[fake.__name__] is fake


def test_wrong_commit_is_rejected(upstream):
    with pytest.raises(ValueError, match="commit mismatch"):
        load_official(upstream, "0" * 40)


@pytest.mark.parametrize("p", [-0.1, 1.0, float("nan"), True])
def test_invalid_drop_rate_rejected_before_import(p):
    with pytest.raises(ValueError, match="p must"):
        merge_deltas(_sources(), p, upstream_path="/does/not/exist")


def test_low_precision_or_mismatched_sources_rejected_before_import():
    sources = _sources()
    sources[0]["layer.0.q_proj"] = sources[0]["layer.0.q_proj"].bfloat16()
    with pytest.raises(ValueError, match="CPU FP32"):
        merge_deltas(sources, 0.1, upstream_path="/does/not/exist")
    sources = _sources()
    sources[0].pop("layer.0.q_proj")
    with pytest.raises(ValueError, match="same modules"):
        merge_deltas(sources, 0.1, upstream_path="/does/not/exist")
