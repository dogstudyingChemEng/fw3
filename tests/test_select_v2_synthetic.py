"""Synthetic unit tests for the frozen v2 state/candidate/acceptance rules."""

from __future__ import annotations

import copy
import math

import torch

from scfc_select_v2.candidates import (
    BLOCK_BUDGETS,
    block_sparse_residual,
    fit_coefficients,
    joint_low_rank_residual,
)
from scfc_select_v2.lora_io import write_delta_adapter
from scfc_select_v2.search import SearchConfig, _acceptance, _attempt_merge
from scfc_select_v2.state import (
    AtomDictionary,
    BlockSparseResidual,
    GroupState,
    LowRankResidual,
    SceneState,
    SystemState,
)


def _group(k: int = 4, dim: int = 32) -> GroupState:
    torch.manual_seed(1)
    u = torch.linalg.qr(torch.randn(dim, k))[0].to(torch.bfloat16)
    vh = torch.linalg.qr(torch.randn(dim, k))[0].T.to(torch.bfloat16)
    signatures = torch.randn(k, 65536)
    module = AtomDictionary("m", u, vh, signatures=signatures)
    return GroupState("g0", "seed", "seed_adapter", {"m": module}, seed_adapter_bytes=1000)


def test_state_and_coefficient_bytes() -> None:
    group = _group()
    c = torch.tensor([1.0, 0.0, 2.0, 0.0], dtype=torch.bfloat16)
    delta = group.modules["m"].delta(c)
    assert delta.shape == (32, 32)
    assert torch.linalg.matrix_rank(delta.float()) == 2
    scene = SceneState("s", "g0", "shared", 0.5, added_bytes=10, coefficients={"m": c})
    assert scene.coefficient_bytes() == 4 * 2 + 4
    state = SystemState("m", "A", 13, groups={"g0": group}, scenes={"s": scene})
    assert state.method_bytes() == 1000 + 10
    assert state.total_bytes(router_bytes=7, schema_bytes=11) == 1028


def test_joint_rank_r_is_one_shot_not_greedy() -> None:
    torch.manual_seed(2)
    error = torch.randn(32, 32)
    residual = joint_low_rank_residual({"m": error}, 4)
    assert residual.ranks() == {"m": 4}
    # One-shot rank-r reconstruction error must not exceed the sum of the top-r
    # singular values discarded; and rank must be exactly r.
    u, s, vh = torch.linalg.svd(error, full_matrices=False)
    best = (u[:, :4] * s[:4]) @ vh[:4, :]
    relative = float(torch.linalg.norm(residual.delta("m") - best) / torch.linalg.norm(best))
    assert relative < 0.01


def test_block_sparse_budget_and_bytes() -> None:
    torch.manual_seed(3)
    error = torch.randn(64, 64)
    residual = block_sparse_residual({"m": error}, 0.25)
    # 4 x 4 = 16 blocks; 25% -> exactly 4 blocks.
    assert residual.block_counts() == {"m": 4}
    expected = 4 * 4 + 2 * 4 * 16 * 16 + 4
    assert residual.deployment_bytes() == expected
    dense = residual.delta("m")
    # Reconstruction is exactly zero outside selected blocks.
    zero_blocks = 0
    for row in range(0, 64, 16):
        for col in range(0, 64, 16):
            block = dense[row : row + 16, col : col + 16]
            if float(block.abs().max()) == 0.0:
                zero_blocks += 1
    assert zero_blocks == 12


def test_fista_recovers_synthetic_coefficients() -> None:
    group = _group(k=4)
    module = group.modules["m"]
    true = torch.tensor([0.5, -1.0, 0.25, 2.0])
    phi = (module.signature_matrix().float().T @ true).reshape(1, -1)
    phi = phi.reshape(65536)
    recovered = fit_coefficients(group, {"m": phi}, 1e-8)
    assert torch.allclose(recovered["m"].float(), true, atol=2e-3)


def test_acceptance_is_strict_and_not_relaxed() -> None:
    full_t = 100_000
    reject_floor = _acceptance(
        new_f1=0.88, independent_f1=0.90, added_bytes=10_000,
        full_t_bytes=full_t, old_drops=[0.0], enforce_quality=True,
    )
    assert not reject_floor["accepted"]
    reject_bytes = _acceptance(
        new_f1=0.90, independent_f1=0.90, added_bytes=99_500,
        full_t_bytes=full_t, old_drops=[0.0], enforce_quality=True,
    )
    assert not reject_bytes["accepted"]
    accept = _acceptance(
        new_f1=0.90, independent_f1=0.90, added_bytes=98_000,
        full_t_bytes=full_t, old_drops=[0.0], enforce_quality=True,
    )
    assert accept["accepted"]
    reject_old_mean = _acceptance(
        new_f1=0.90, independent_f1=0.90, added_bytes=10_000,
        full_t_bytes=full_t, old_drops=[0.006], enforce_quality=True,
    )
    assert not reject_old_mean["accepted"]
    reject_old_worst = _acceptance(
        new_f1=0.90, independent_f1=0.90, added_bytes=10_000,
        full_t_bytes=full_t, old_drops=[0.0, 0.011], enforce_quality=True,
    )
    assert not reject_old_worst["accepted"]
    gate_off = _acceptance(
        new_f1=0.0, independent_f1=0.90, added_bytes=10_000,
        full_t_bytes=full_t, old_drops=[0.5], enforce_quality=False,
    )
    assert gate_off["accepted"]


class _DummyEvaluator:
    def __init__(self, f1: float = 0.0) -> None:
        self.f1 = f1

    def evaluate_deltas(self, scene, deltas, *, subset, cache_key, tag):
        return {"span_multiset": {"f1": self.f1}}


class _DummyBank:
    def atom_signatures(self, module_key, u, vh):
        return torch.ones(int(u.shape[1]), 65536)

    def signature_for_delta(self, module_key, delta):
        return torch.zeros(65536)


def _merge_state() -> SystemState:
    group = _group(k=1, dim=16)
    torch.manual_seed(4)
    shared_residual = torch.randn(16, 16)
    residual = LowRankResidual(
        {"m": (
            torch.linalg.svd(shared_residual, full_matrices=False)[0][:, :2].to(torch.bfloat16),
            torch.linalg.svd(shared_residual, full_matrices=False)[1][:2].to(torch.bfloat16),
            torch.linalg.svd(shared_residual, full_matrices=False)[2][:2, :].to(torch.bfloat16),
        )}
    )
    scenes = {}
    for scene in ("a", "b"):
        scenes[scene] = SceneState(
            scene, "g0", "shared", 0.8, added_bytes=100,
            coefficients={"m": torch.ones(1, dtype=torch.bfloat16)},
            residual=copy.deepcopy(residual), eta=1e-5,
        )
    return SystemState(
        "test", "A", 13, groups={"g0": group}, scenes=scenes,
        rollback_bytes=0,
    )


def test_merge_failure_rolls_back_to_parent() -> None:
    state = _merge_state()
    before = state.method_bytes()
    cfg = SearchConfig(
        method="test", order=["a", "b"], seed=13, temp_adapters={},
        independent_dev_f1={"a": 0.9, "b": 0.9},
    )
    after, record = _attempt_merge(
        state, "g0", new_scene="b", cfg=cfg,
        evaluator=_DummyEvaluator(f1=0.0), bank=_DummyBank(),
        phi_by_scene={"a": {"m": torch.zeros(65536)}, "b": {"m": torch.zeros(65536)}},
        parent_dev={"a": 0.8, "b": 0.8},
        full_t_bytes_by_scene={"a": 1000, "b": 1000},
    )
    assert record["event"] == "merge_attempt"
    assert record["action"] == "rollback"
    assert after.method_bytes() == before
    assert after is state


def test_no_merge_trigger_when_residuals_orthogonal() -> None:
    state = _merge_state()
    # Make the second residual orthogonal to the first.
    residual_a = state.scenes["a"].residual
    residual_a.modules["m"] = (
        torch.tensor([[1.0]] + [[0.0]] * 15).to(torch.bfloat16),
        torch.tensor([1.0]).to(torch.bfloat16),
        torch.tensor([[1.0] + [0.0] * 15]).to(torch.bfloat16),
    )
    residual_b = state.scenes["b"].residual
    residual_b.modules["m"] = (
        torch.tensor([[0.0] + [1.0] + [0.0] * 14]).reshape(16, 1).to(torch.bfloat16),
        torch.tensor([1.0]).to(torch.bfloat16),
        torch.tensor([[1.0] + [0.0] * 15]).to(torch.bfloat16),
    )
    cfg = SearchConfig(
        method="test", order=["a", "b"], seed=13, temp_adapters={},
        independent_dev_f1={"a": 0.9, "b": 0.9},
    )
    after, record = _attempt_merge(
        state, "g0", new_scene="b", cfg=cfg,
        evaluator=_DummyEvaluator(), bank=_DummyBank(),
        phi_by_scene={"a": {"m": torch.zeros(65536)}, "b": {"m": torch.zeros(65536)}},
        parent_dev={"a": 0.8, "b": 0.8},
        full_t_bytes_by_scene={"a": 1000, "b": 1000},
    )
    assert record["event"] == "merge_not_triggered"
    assert after is state


class _LinearBank:
    """Signature oracle for synthetic tests: linear in the dictionary atoms."""

    def __init__(self, signatures: torch.Tensor) -> None:
        self.signatures = signatures

    def atom_signatures(self, module_key, u, vh):
        return self.signatures

    def signature_for_delta(self, module_key, delta):
        # Zero residual signature; B/C still exercise refit and materialization.
        return torch.zeros(65536)


def test_candidate_families_and_byte_order() -> None:
    from scfc_select_v2.candidates import make_candidates

    group = _group(k=4)
    module = group.modules["m"]
    true = torch.tensor([0.5, -1.0, 0.25, 2.0])
    phi = (module.signature_matrix().float().T @ true).reshape(65536)
    temporary = {"m": module.delta(true.to(torch.bfloat16))}
    bank = _LinearBank(module.signature_matrix())
    a = make_candidates(group, temporary, {"m": phi}, bank, include_families=("A",))
    assert len(a) == 4
    assert all(candidate.family == "A" and candidate.residual is None for candidate in a)
    bc = make_candidates(group, temporary, {"m": phi}, bank,
                         include_families=("B", "C"), selected_eta=a[0].eta)
    assert sum(candidate.family == "B" for candidate in bc) == 3
    assert sum(candidate.family == "C" for candidate in bc) == 5
    for candidate in a + bc:
        assert candidate.added_bytes > 0
        assert candidate.materialized["m"].shape == (32, 32)
        candidate.to_record()


def test_state_save_load_roundtrip(tmp_path) -> None:
    from scfc_select_v2.state import load_system_state

    group = _group(k=4)
    group.seed_adapter_bytes = 1000
    coefficients = {"m": torch.tensor([0.5, -1.0, 0.25, 2.0], dtype=torch.bfloat16)}
    residual = joint_low_rank_residual({"m": torch.randn(32, 32)}, 2)
    shared = SceneState("s", "g0", "shared", 0.5, added_bytes=10,
                        coefficients=coefficients, residual=residual, eta=1e-5,
                        residual_meta={"family": "B", "parameters": {"rank": 2}})
    seed = SceneState("seed", "g0", "seed", 0.7, added_bytes=0,
                      full_adapter="/tmp/does-not-exist")
    state = SystemState("m", "A", 13, groups={"g0": group}, scenes={"s": shared, "seed": seed})
    state.save(tmp_path)
    loaded = load_system_state(tmp_path)
    assert loaded.method_bytes() == state.method_bytes()
    assert loaded.scenes["s"].coefficient_bytes() == shared.coefficient_bytes()
    assert loaded.scenes["s"].residual_bytes() == shared.residual_bytes()
    before = state.materialize_scene("s")
    after = loaded.materialize_scene("s")
    for key in before:
        assert torch.allclose(before[key], after[key], atol=1e-2)


def test_written_adapter_preserves_delta_scale(tmp_path) -> None:
    from scfc_select_v2.evaluate import install_adapter_exact
    from types import SimpleNamespace

    template = tmp_path / "template"
    template.mkdir()
    (template / "adapter_config.json").write_text(
        '{"base_model_name_or_path": "/home/kanghouyu/models/Llama-3.2-1B", "r": 8, "lora_alpha": 16}'
    )
    deltas = {"model.layers.0.self_attn.q_proj": torch.randn(32, 16)}
    out = write_delta_adapter(deltas, template, tmp_path / "written")
    module = SimpleNamespace(in_features=16, out_features=32, slots={})
    fake = SimpleNamespace(modules={"model.layers.0.self_attn.q_proj": module},
                           device=torch.device("cpu"), clear_gates=lambda: None,
                           set_gate=lambda name, value: None)
    install_adapter_exact(fake, "s", out)
    loaded = module.slots["s"].delta()
    assert torch.allclose(loaded, deltas["model.layers.0.self_attn.q_proj"], atol=2e-2)


def test_state_save_load_block_sparse(tmp_path) -> None:
    from scfc_select_v2.state import load_system_state

    group = _group(k=4)
    group.seed_adapter_bytes = 1000
    residual = block_sparse_residual({"m": torch.randn(32, 32)}, 0.25)
    scene = SceneState("s", "g0", "shared", 0.5, added_bytes=10,
                       coefficients={"m": torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.bfloat16)},
                       residual=residual, eta=1e-5,
                       residual_meta={"family": "C", "parameters": {"budget": 0.25}})
    state = SystemState("m", "A", 13, groups={"g0": group}, scenes={"s": scene})
    state.save(tmp_path)
    loaded = load_system_state(tmp_path)
    assert loaded.scenes["s"].residual_bytes() == scene.residual_bytes()
    assert torch.allclose(loaded.materialize_scene("s")["m"], state.materialize_scene("s")["m"], atol=1e-2)
