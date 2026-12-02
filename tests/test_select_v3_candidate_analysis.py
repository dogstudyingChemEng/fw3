from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch

from scfc_select_v2.state import LowRankResidual
from scfc_select_v3.candidate_analysis import analyze_residual_candidates
from scfc_select_v3.candidates import Candidate


class CachedBank:
    def __init__(self, root):
        self.root = root
        self.composed = SimpleNamespace(device="cpu")

    def _cache_path(self, key, delta):
        digest = hashlib.sha256(key.encode() + delta.float().numpy().tobytes()).hexdigest()
        return self.root / (digest + ".pt")

    def signature_for_delta(self, *args, **kwargs):
        raise AssertionError("analysis must never trigger new model work")


def candidate(name, family, score, eta=1e-5, scale=1.0):
    residual = LowRankResidual({"m": (torch.ones(16, 1).bfloat16(), torch.tensor([scale]).bfloat16(), torch.ones(1, 16).bfloat16())}) if family in {"B", "C"} else None
    return Candidate(name, family, "g", parameters={"eta": eta, "rank": 1}, residual=residual,
                     evaluation={"new_scene_f1": score, "evaluation_stage": "screen", "subset": True, "subset_size": 2048})


def test_three_rankings_use_cached_signatures_and_same_eta_baseline(tmp_path):
    bank = CachedBank(tmp_path)
    a = candidate("a", "A", .4)
    different_eta = candidate("wrong_eta", "A", .95, eta=1e-3)
    b = candidate("b", "B", .7, scale=2)
    c = candidate("c", "C", .6, scale=1)
    for item, response in ((b, [3.0, 4.0]), (c, [9.0, 12.0])):
        torch.save(torch.tensor([response]), bank._cache_path("m", item.residual.delta("m").unsqueeze(0)))
    result = analyze_residual_candidates([a, different_eta, b, c], bank)
    assert [row["candidate_id"] for row in result["parameter_frobenius"]] == ["b", "c"]
    assert [row["candidate_id"] for row in result["function_response"]] == ["c", "b"]
    assert [row["score"] for row in result["function_response"]] == [15, 5]
    assert result["actual_dev_gain"][0]["score"] == pytest.approx(.3)
    assert result["actual_dev_gain"][0]["baseline_candidate_id"] == "a"
    assert all(row["new_signature_evaluations"] == 0 for row in result["function_response"])


def test_missing_cache_and_same_eta_are_explicit(tmp_path):
    result = analyze_residual_candidates([candidate("b", "B", .5)], CachedBank(tmp_path))
    assert result["function_response"][0]["score"] is None
    assert result["function_response"][0]["cached_modules_missing"] == ["m"]
    assert result["actual_dev_gain"][0]["status"] == "same_eta_A_missing"


def test_policy_mismatch_does_not_claim_dev_gain(tmp_path):
    a, b = candidate("a", "A", .4), candidate("b", "B", .5)
    a.evaluation["subset"] = False
    result = analyze_residual_candidates([a, b], CachedBank(tmp_path))
    assert result["actual_dev_gain"][0]["score"] is None
    assert result["actual_dev_gain"][0]["status"] == "evaluation_policy_mismatch"


def test_requires_completed_evaluation(tmp_path):
    item = candidate("b", "B", .5)
    item.evaluation = None
    with pytest.raises(ValueError, match="evaluate candidate"):
        analyze_residual_candidates([item], CachedBank(tmp_path))


def test_enveloped_backend_uses_its_read_only_cache_api(tmp_path):
    class EnvelopedBank(CachedBank):
        def cached_signature_for_delta(self, key, delta):
            assert key == "m"
            return torch.tensor([3.0, 4.0])

        def _cache_path(self, *args):
            raise AssertionError("backend must validate its own cache envelope")

    result = analyze_residual_candidates([candidate("b", "B", .5)], EnvelopedBank(tmp_path))
    assert result["function_response"][0]["score"] == 5.0
    assert result["function_response"][0]["new_signature_evaluations"] == 0
