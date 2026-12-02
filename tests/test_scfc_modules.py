import pytest
import torch

from scfc_lora.dictionary_consolidation import ConsolidationCandidate, select_candidate
from scfc_lora.function_signature import build_signatures, sparse_project
from scfc_lora.history_protocol import stratified_history
from scfc_lora.router_confidence_topk import ConfidenceStats, choose_candidate, zscore
from scfc_lora.scene_router import SceneRouter, masked_mean
from scfc_lora.scfc_projection import fista_lasso, project_eta_grid


def test_scene_router_register_route_save_replay(tmp_path):
    router = SceneRouter()
    router.register("a", torch.tensor([[1., 0.], [1., 0.]]))
    router.register("b", torch.tensor([[0., 1.]]))
    assert router.route(torch.tensor([.9, .1]))[0][0] == "a"
    path = tmp_path / "router.json"; router.save(path)
    assert SceneRouter.load(path).route(torch.tensor([.9, .1]))[0][0] == "a"


def test_masked_mean_drops_bos_and_padding():
    hidden = torch.tensor([[[10., 10.], [1., 3.], [3., 1.], [0., 0.]]])
    mask = torch.tensor([[1, 1, 1, 0]])
    assert torch.allclose(masked_mean(hidden, mask), torch.tensor([[2., 2.]]))


def test_sparse_signature_shape_reproducible_and_linear():
    import numpy as np

    x, y = torch.arange(256.).reshape(4, 64), torch.ones(4, 64)
    a = sparse_project(x, 2, 4)
    b = sparse_project(y, 2, 4)
    assert a.shape == (256,) and a.dtype == np.float32
    assert np.array_equal(a, sparse_project(x, 2, 4))
    combined = sparse_project(2 * x + 3 * y, 2, 4)
    assert np.linalg.norm(combined - (2 * a + 3 * b)) / max(1e-12, np.linalg.norm(combined)) < 1e-5
    signatures = build_signatures([x for _ in range(256)], 2)
    assert signatures.shape == (256, 256)


def test_fista_eta_grid_and_relative_stop():
    D = torch.eye(3); y = torch.tensor([1., 0., -2.])
    result = fista_lasso(y, D, 1e-6, max_iter=100)
    assert result.converged and torch.allclose(result.coefficients, y, atol=1e-4)
    assert set(project_eta_grid(y, D)) == {1e-6, 1e-5, 1e-4, 1e-3}


def test_consolidation_hard_constraints_and_confidence():
    candidate = ConsolidationCandidate("x", .6, [.0, .002], 100, 80)
    assert select_candidate([candidate], .5) is not None
    assert zscore(2, 1, 0) == 1
    chosen = choose_candidate([{"rank": 1, "route_logprob": 0., "extract_confidence": 0., "valid": False}, {"rank": 2, "route_logprob": 1., "extract_confidence": 0., "valid": True}], ConfidenceStats(0., 1., 0., 1.), .5, 1.)
    assert chosen["rank"] == 2


def test_history_split_is_deterministic():
    a, b, manifest = stratified_history(list(range(300)), seed=13)
    c, d, manifest2 = stratified_history(list(range(300)), seed=13)
    assert a == c and b == d and len(a) == 204 and len(b) == 52
    assert manifest == manifest2



def test_residual_decomposition_order_and_acceptance():
    import numpy as np
    from scfc_lora.scfc_residual import (
        ResidualAtom,
        acceptance_decision,
        decompose_residual_atoms,
        fixed_rank_candidates,
        full_lora_bytes,
        global_candidate_order,
        reduced_target_signatures,
        residual_deltas,
    )

    residual = torch.tensor([[3.0, 0.0], [0.0, 2.0]])
    atoms = decompose_residual_atoms({"m": residual}, scene_id="s", r_max=4)
    assert [round(atom.sigma, 4) for atom in atoms["m"]] == [3.0, 2.0]
    rebuilt = residual_deltas(atoms["m"], ["m"])["m"]
    assert torch.allclose(rebuilt, residual, atol=1e-5)
    for index, atom in enumerate(atoms["m"]):
        atom.signature = np.ones(65536, dtype=np.float32)
        atom.signature_norm = float(np.linalg.norm(atom.signature))
    ordered = global_candidate_order(atoms)
    assert ordered[0].sigma == 3.0
    assert [atom.atom_id for atom in fixed_rank_candidates(atoms, per_module=1)] == [atoms["m"][0].atom_id]
    decision = acceptance_decision(0.5, 0.45, 0.49, candidate_bytes=100, full_lora_bytes=10000)
    assert decision.accepted and decision.rule in {"A", "B"}
    rejected = acceptance_decision(0.451, 0.45, 0.60, 100, 10000)
    assert not rejected.accepted
    subtracted = reduced_target_signatures({"m": np.full(65536, 5.0, dtype=np.float32)}, atoms["m"][:1], ["m"])
    assert np.allclose(subtracted["m"], 2.0)
    assert full_lora_bytes({"m": torch.zeros(8, 16)}) == 4 * 8 * (8 + 16)


def test_consolidation_trigger_alignment_joint_fit_and_rollback():
    import numpy as np
    from scfc_lora.dictionary_consolidation import (
        ConsolidationCandidate,
        ResidualRef,
        aligned_atom,
        find_consolidation_candidates,
        hard_constraints_pass,
        joint_rank1_fit,
        rollback,
        select_candidate,
        signature_cosine,
    )

    sig = np.zeros(65536, dtype=np.float32); sig[0] = 1.0
    sig_neg = -sig
    assert signature_cosine(sig, sig_neg) == pytest.approx(-1.0)
    u = torch.tensor([1.0, 0.0]); v = torch.tensor([1.0, 0.0])
    a = ResidualRef("s1", "m", "s1|m|0", u, v, 2.0, sig)
    b = ResidualRef("s2", "m", "s2|m|0", u, v, 1.0, sig_neg)
    aligned_u, aligned_v, aligned_sigma = aligned_atom(b, a.signature)
    assert torch.allclose(aligned_u, -u) and aligned_sigma == -1.0
    groups = find_consolidation_candidates([a, b], threshold=0.95)
    assert len(groups) == 1 and groups[0]["scenes"] == ["s1", "s2"]
    fit = joint_rank1_fit(groups[0]["atoms"])
    assert fit["net_byte_change"] < 0
    assert fit["sign_flips"]["s2|m|0"] is True
    assert fit["coefficients"]["s1|m|0"] > 0
    passed, _ = hard_constraints_pass(
        ConsolidationCandidate("c", 0.6, [0.0, 0.002], 1000, 900), target_new=0.5
    )
    assert passed
    failed, reason = hard_constraints_pass(
        ConsolidationCandidate("c", 0.6, [0.0, 0.002, 0.012], 1000, 900), target_new=0.5
    )
    assert not failed and reason == "old_worst_drop"
    chosen = select_candidate(
        [
            ConsolidationCandidate("b", 0.6, [0.0], 1000, 900),
            ConsolidationCandidate("a", 0.6, [0.0], 1000, 950),
        ],
        0.5,
        target_new=0.5,
    )
    assert chosen.candidate_id == "b"  # lower deployment cost gives higher utility
    assert rollback("D0", "c", "constraint")["kept_version"] == "D0"


def test_topk_confidence_grid_and_dev_freeze():
    import math
    from scfc_lora.router_confidence_topk import (
        ConfidenceStats,
        choose_candidate,
        pooled_stats,
        select_configuration,
        stats_for_k,
        zscore,
    )

    assert pooled_stats([0.0, 0.0]) == (0.0, 1.0)
    candidates = [
        [
            {"rank": 1, "route_logprob": -0.1, "extract_confidence": -1.0, "valid": True},
            {"rank": 2, "route_logprob": -2.0, "extract_confidence": -0.5, "valid": True},
        ],
        [
            {"rank": 1, "route_logprob": -0.2, "extract_confidence": -0.9, "valid": True},
            {"rank": 2, "route_logprob": -1.5, "extract_confidence": -0.4, "valid": False},
        ],
    ]
    stats = stats_for_k(candidates, 2)
    assert stats.route_std > 0 and stats.extract_std > 0
    chosen = choose_candidate(candidates[0], ConfidenceStats(0.0, 1.0, 0.0, 1.0), 0.5, 1.0)
    assert chosen["rank"] in {1, 2}
    best = select_configuration(
        [
            {"k": 2, "alpha": 0.5, "beta": 1.0, "dev_f1": 0.4},
            {"k": 1, "alpha": 0.0, "beta": 0.0, "dev_f1": 0.4},
            {"k": 1, "alpha": 0.75, "beta": 0.5, "dev_f1": 0.3},
        ]
    )
    assert best["k"] == 1 and best["alpha"] == 0.0
    assert zscore(3.0, 1.0, 1e-13) == 2.0


def test_history_stratification_teacher_consistency_and_constraints():
    from scfc_lora.history_protocol import (
        CONDITIONS,
        consistency_constraint,
        exact_span_f1,
        teacher_consistency,
        stratified_history,
    )

    class Item:
        def __init__(self, index, types):
            self.example_id = str(index)
            self.types = types

    items = [Item(i, ["A"]) for i in range(200)] + [Item(i + 200, ["B"]) for i in range(100)]
    update, validation, manifest = stratified_history(items, lambda item: item.types, n=256, seed=13)
    assert len(update) == 204 and len(validation) == 52
    assert manifest["available"] == 300 and manifest["selected"] == 256
    assert exact_span_f1([{"start_token": 0, "end_token": 1, "type": "A"}], [{"start_token": 0, "end_token": 1, "type": "A"}]) == 1.0
    students = {"s": [{"example_id": "1", "parsed_prediction": [{"start_token": 0, "end_token": 1, "type": "A"}]}]}
    teachers = {"s": [{"example_id": "1", "parsed_prediction": [{"start_token": 0, "end_token": 2, "type": "A"}]}]}
    losses = teacher_consistency(students, teachers)
    assert losses["s"] == 1.0
    assert consistency_constraint({"s": 0.04, "t": 0.05})["passed"]
    assert not consistency_constraint({"s": 0.04, "t": 0.12})["passed"]
    assert CONDITIONS["no_history"].allow_consolidation is False
    assert CONDITIONS["finite_teacher_no_gold"].lambda_cons == 1.0
