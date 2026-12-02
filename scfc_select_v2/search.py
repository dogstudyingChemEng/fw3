"""Streaming SCFC-Select v2 search with frozen acceptance and rollback."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from scfc_lora.span_metrics import compute_span_metrics

from .candidates import (
    Candidate,
    ensure_group_signatures,
    fit_coefficients,
    make_candidates,
    materialize_candidate,
    residuals_cosine,
)
from .evaluate import Evaluator, load_scene_examples, router_bytes, schema_bytes
from .lora_io import adapter_deltas, copy_adapter, full_temporary_lora_bytes, write_delta_adapter
from .paths import CACHE_DIR, SCENES, append_run_event, ensure_empty, write_json
from .signatures import SignatureBank
from .state import (
    BlockSparseResidual,
    GroupState,
    LowRankResidual,
    SceneState,
    SystemState,
    build_group_from_seed,
    coefficient_deployment_bytes,
)

FAMILY_ORDER = {"A": 0, "B": 1, "C": 2}
NEW_DEV_MARGIN = 0.01
OLD_MEAN_LIMIT = 0.005
OLD_WORST_LIMIT = 0.01
BYTE_SAVING_FRACTION = 0.01


@dataclass
class SearchConfig:
    method: str
    order: str
    seed: int
    temp_adapters: dict[str, str]
    independent_dev_f1: dict[str, float]
    history_mode: str = "full"
    screening_size: int = 512
    include_families: tuple[str, ...] = ("A", "B", "C")
    single_global_dict: bool = False
    no_compat_gate: bool = False
    no_isolation: bool = False
    allow_test: bool = False
    device: str = "cuda"
    dtype: str = "bfloat16"


def _f1(metrics: Mapping[str, Any]) -> float:
    return float(metrics.get("span_multiset", {}).get("f1", 0.0))


def _subset_key(scene: str, candidate: Candidate, group: GroupState) -> str:
    return f"{scene}|subset|{candidate.candidate_id}|gv{group.version}"


def _full_key(scene: str, candidate: Candidate, group: GroupState) -> str:
    return f"{scene}|full|{candidate.candidate_id}|gv{group.version}"


def _acceptance(
    *,
    new_f1: float,
    independent_f1: float,
    added_bytes: int,
    full_t_bytes: int,
    old_drops: Sequence[float],
    enforce_quality: bool,
) -> dict[str, Any]:
    saving = int(full_t_bytes) - int(added_bytes)
    saving_required = BYTE_SAVING_FRACTION * float(full_t_bytes)
    checks = {
        "new_dev_floor": new_f1 >= independent_f1 - NEW_DEV_MARGIN,
        "old_mean_drop": (sum(old_drops) / len(old_drops) if old_drops else 0.0) <= OLD_MEAN_LIMIT,
        "old_worst_drop": (max(old_drops) if old_drops else 0.0) <= OLD_WORST_LIMIT,
        "byte_saving": saving >= saving_required,
    }
    if not enforce_quality:
        checks["new_dev_floor"] = True
        checks["old_mean_drop"] = True
        checks["old_worst_drop"] = True
    return {
        "checks": checks,
        "accepted": all(checks.values()),
        "saving_bytes": saving,
        "saving_required_bytes": saving_required,
        "old_drops": list(old_drops),
        "new_f1": new_f1,
        "independent_f1": independent_f1,
    }


def _candidate_sort_key(candidate: Candidate) -> tuple[Any, ...]:
    return (int(candidate.added_bytes), FAMILY_ORDER[candidate.family], candidate.candidate_id)


def _screen_candidates(
    evaluator: Evaluator,
    scene: str,
    group: GroupState,
    candidates: Sequence[Candidate],
) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        metrics[candidate.candidate_id] = evaluator.evaluate_deltas(
            scene,
            candidate.materialized,
            subset=True,
            cache_key=_subset_key(scene, candidate, group),
            tag="screen",
        )
    return metrics


def _select_eta(
    candidates: Sequence[Candidate],
    screening: Mapping[str, Mapping[str, Any]],
) -> float:
    best = None
    for candidate in candidates:
        if candidate.family != "A":
            continue
        key = (
            _f1(screening[candidate.candidate_id]),
            -int(candidate.added_bytes),
            -float(candidate.eta),
        )
        if best is None or key > best[0]:
            best = (key, float(candidate.eta))
    if best is None:
        raise ValueError("no coefficient-only candidates")
    return best[1]


def _full_dev(
    evaluator: Evaluator, scene: str, candidate: Candidate, group: GroupState
) -> dict[str, Any]:
    return evaluator.evaluate_deltas(
        scene,
        candidate.materialized,
        subset=False,
        cache_key=_full_key(scene, candidate, group),
        tag="full",
    )


def _old_scene_drops(state: SystemState, parent_dev: Mapping[str, float]) -> list[float]:
    return [max(0.0, float(parent_dev[scene]) - float(state.scenes[scene].dev_f1))
            for scene in parent_dev if scene in state.scenes]


def _seed_group(state: SystemState, scene: str, temp_adapter: str, kind: str) -> GroupState:
    group_id = f"g{len(state.groups)}"
    group = build_group_from_seed(group_id, scene, temp_adapter)
    state.groups[group_id] = group
    return group


def _refit_shared_scene(
    state: SystemState,
    scene_id: str,
    phi_temporary: Mapping[str, torch.Tensor],
    bank: SignatureBank,
) -> dict[str, torch.Tensor]:
    scene = state.scenes[scene_id]
    group = state.groups[scene.group_id]
    ensure_group_signatures(group, bank)
    if scene.residual is None:
        reduced = {key: value.float() for key, value in phi_temporary.items()}
    else:
        reduced = {
            key: phi_temporary[key].float() - bank.signature_for_delta(key, scene.residual.delta(key)).float()
            for key in group.modules
        }
    coefficients = fit_coefficients(group, reduced, float(scene.eta or 1e-5))
    scene.coefficients = coefficients
    scene.added_bytes = coefficient_deployment_bytes(coefficients) + scene.residual_bytes()
    return materialize_candidate(group, coefficients, scene.residual)


def _reduce_residual_after_merge(
    residual: LowRankResidual | BlockSparseResidual,
    module_key: str,
    atom_u: torch.Tensor,
    atom_v: torch.Tensor,
    *,
    threshold: float = 1e-6,
) -> LowRankResidual | BlockSparseResidual:
    atom = torch.outer(atom_u.float(), atom_v.float())
    dense = residual.delta(module_key).float()
    dense = dense - torch.sum(dense * atom) * atom
    if isinstance(residual, LowRankResidual):
        u, s, vh = torch.linalg.svd(dense, full_matrices=False)
        keep = int(residual.modules[module_key][1].numel())
        cutoff = threshold * float(s[0].item()) if s.numel() else 0.0
        keep = max(1, min(keep, int((s > cutoff).sum().item()) or 1))
        modules = dict(residual.modules)
        modules[module_key] = (
            u[:, :keep].to(torch.bfloat16).contiguous(),
            s[:keep].to(torch.bfloat16).contiguous(),
            vh[:keep, :].to(torch.bfloat16).contiguous(),
        )
        return LowRankResidual(modules)
    entry = residual.modules[module_key]
    n_cols = dense.shape[1] // residual.block_size
    indices = entry["indices"]
    values = entry["values"].float().clone()
    norms = []
    for position, flat_index in enumerate(indices.tolist()):
        row = (flat_index // n_cols) * residual.block_size
        col = (flat_index % n_cols) * residual.block_size
        block = dense[row : row + residual.block_size, col : col + residual.block_size]
        values[position] = block
        norms.append(float(block.norm().item()))
    cutoff = threshold * max(norms, default=0.0)
    keep_positions = [index for index, value in enumerate(norms) if value > cutoff]
    modules = dict(residual.modules)
    modules[module_key] = {
        "shape": entry["shape"],
        "indices": indices[keep_positions],
        "values": values[keep_positions].to(torch.bfloat16).contiguous(),
    }
    return BlockSparseResidual(modules, block_size=residual.block_size)


def _attempt_merge(
    state: SystemState,
    group_id: str,
    *,
    new_scene: str,
    cfg: SearchConfig,
    evaluator: Evaluator,
    bank: SignatureBank,
    phi_by_scene: Mapping[str, Mapping[str, torch.Tensor]],
    parent_dev: Mapping[str, float],
    full_t_bytes_by_scene: Mapping[str, int],
) -> tuple[SystemState, dict[str, Any]]:
    """Attempt a triggered merge on a clone; return the committed state or rollback."""
    if cfg.history_mode == "none":
        return state, {"event": "merge_skipped", "reason": "history_mode=none forbids old-scene refit and dictionary merge"}
    group = state.groups[group_id]
    shared = [scene_id for scene_id, scene in state.scenes.items()
              if scene.group_id == group_id and scene.kind == "shared"]
    if len(shared) < 2:
        return state, {"event": "merge_not_triggered", "reason": "fewer than two shared members"}
    triggers = residuals_cosine(group, state.scenes, threshold=0.95)
    if not triggers:
        return state, {"event": "merge_not_triggered", "reason": "no same-module residual pair reached |cos|>=0.95"}
    parent = state.clone()
    parent_bytes = state.method_bytes()
    parent_f1 = dict(parent_dev)
    candidate = state.clone()
    candidate_group = candidate.groups[group_id]
    applied: list[dict[str, Any]] = []
    for trigger in triggers:
        module_key = trigger["module_key"]
        scene_a, scene_b = trigger["scenes"]
        residual_a = candidate.scenes[scene_a].residual
        residual_b = candidate.scenes[scene_b].residual
        if residual_a is None or residual_b is None:
            continue
        matrix_a = residual_a.delta(module_key).float()
        matrix_b = residual_b.delta(module_key).float()
        sign = 1.0 if torch.sum(matrix_a * matrix_b) >= 0 else -1.0
        joined = (matrix_a + sign * matrix_b) / 2.0
        u, s, vh = torch.linalg.svd(joined, full_matrices=False)
        atom_u, atom_v = u[:, 0].contiguous(), vh[0, :].contiguous()
        candidate_group.add_merged_atoms([(module_key, atom_u, atom_v)])
        for scene_id in (scene_a, scene_b):
            current = candidate.scenes[scene_id].residual
            candidate.scenes[scene_id].residual = _reduce_residual_after_merge(
                current, module_key, atom_u, atom_v
            )
        applied.append({"module_key": module_key, "scenes": [scene_a, scene_b],
                        "cosine": trigger["cosine"], "sigma": float(s[0].item())})
    if not applied:
        return state, {"event": "merge_not_triggered", "reason": "no usable residual pairs"}
    candidate_group.version += 1
    ensure_group_signatures(candidate_group, bank)
    # Refit coefficients for every shared member of the group, then evaluate full dev.
    for scene_id in shared:
        scene = candidate.scenes[scene_id]
        phi = phi_by_scene[scene_id]
        reduced = {
            key: phi[key].float() - bank.signature_for_delta(key, scene.residual.delta(key)).float()
            for key in candidate_group.modules
        } if scene.residual is not None else {key: value.float() for key, value in phi.items()}
        coefficients = fit_coefficients(candidate_group, reduced, float(scene.eta or 1e-5))
        scene.coefficients = coefficients
        scene.added_bytes = coefficient_deployment_bytes(coefficients) + scene.residual_bytes()
        deltas = materialize_candidate(candidate_group, coefficients, scene.residual)
        metrics = evaluator.evaluate_deltas(
            scene_id, deltas, subset=False,
            cache_key=f"{scene_id}|full|merge|gv{candidate_group.version}|v{candidate.version}",
            tag="merge",
        )
        scene.dev_f1 = _f1(metrics)
    drops: list[float] = []
    for scene_id in parent_f1:
        if scene_id not in candidate.scenes:
            continue
        new_f1_scene = (candidate.scenes[scene_id].dev_f1 if scene_id in shared else parent_f1[scene_id])
        drops.append(max(0.0, float(parent_f1[scene_id]) - float(new_f1_scene)))
    new_f1 = candidate.scenes[new_scene].dev_f1
    full_t = full_t_bytes_by_scene[new_scene]
    old_mean = sum(drops) / len(drops) if drops else 0.0
    old_worst = max(drops) if drops else 0.0
    checks = {
        "new_dev_floor": (new_f1 >= cfg.independent_dev_f1[new_scene] - NEW_DEV_MARGIN) if not cfg.no_compat_gate else True,
        "old_mean_drop": old_mean <= OLD_MEAN_LIMIT,
        "old_worst_drop": old_worst <= OLD_WORST_LIMIT,
        "bytes_not_increased": candidate.method_bytes() <= parent_bytes,
    }
    acceptance = {
        "checks": checks,
        "accepted": all(checks.values()),
        "new_f1": new_f1,
        "old_drops": drops,
        "old_mean_drop": old_mean,
        "old_worst_drop": old_worst,
        "parent_bytes": parent_bytes,
        "candidate_bytes": candidate.method_bytes(),
    }
    record = {
        "event": "merge_attempt",
        "group_id": group_id,
        "applied": applied,
        "parent_bytes": parent_bytes,
        "candidate_bytes": candidate.method_bytes(),
        "byte_delta": candidate.method_bytes() - parent_bytes,
        "old_drops": drops,
        "acceptance": acceptance,
        "committed": bool(acceptance["accepted"]),
    }
    if not acceptance["accepted"]:
        record["action"] = "rollback"
        record["kept_version"] = state.version
        return state, record
    candidate.commit(record, parent_bytes=parent_bytes)
    return candidate, record


def run_stream(cfg: SearchConfig, output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(output_dir)
    ensure_empty(output_dir)
    started = time.time()
    evaluator = Evaluator(output_dir, device=cfg.device, dtype=cfg.dtype, allow_test=cfg.allow_test)
    bank = SignatureBank(evaluator.composed, CACHE_DIR / "signatures")
    state = SystemState(method=cfg.method, order=cfg.order, seed=cfg.seed, history_mode=cfg.history_mode)
    phi_by_scene: dict[str, Mapping[str, torch.Tensor]] = {}
    full_t_bytes_by_scene: dict[str, int] = {}
    steps: list[dict[str, Any]] = []
    merge_records: list[dict[str, Any]] = []
    dev_metrics_cache: dict[str, dict[str, Any]] = {}
    independent_dev = dict(cfg.independent_dev_f1)
    try:
        for step_index, scene in enumerate(cfg.order):
            step_start = time.time()
            temp_adapter = cfg.temp_adapters[scene]
            full_t = full_temporary_lora_bytes(temp_adapter)
            full_t_bytes_by_scene[scene] = full_t
            temporary_deltas = adapter_deltas(temp_adapter)
            phi_temporary = bank.delta_signatures(temporary_deltas)
            phi_by_scene[scene] = phi_temporary
            parent_bytes = state.method_bytes()
            parent_dev = {scene_id: state.scenes[scene_id].dev_f1 for scene_id in state.scenes}
            group_ids = list(state.groups)
            if cfg.single_global_dict and group_ids:
                group_ids = group_ids[:1]
            accepted_options: list[dict[str, Any]] = []
            group_records: list[dict[str, Any]] = []
            for group_id in group_ids:
                group = state.groups[group_id]
                t_group = time.time()
                a_candidates = make_candidates(
                    group, temporary_deltas, phi_temporary, bank,
                    include_families=("A",), selected_eta=None,
                )
                screening = _screen_candidates(evaluator, scene, group, a_candidates)
                selected_eta = _select_eta(a_candidates, screening)
                bc_candidates = make_candidates(
                    group, temporary_deltas, phi_temporary, bank,
                    include_families=tuple(f for f in cfg.include_families if f in ("B", "C")),
                    selected_eta=selected_eta,
                )
                if any(f in cfg.include_families for f in ("B", "C")):
                    screening.update(_screen_candidates(evaluator, scene, group, bc_candidates))
                candidates = a_candidates + bc_candidates
                candidates.sort(key=_candidate_sort_key)
                group_record = {
                    "group_id": group_id,
                    "selected_eta": selected_eta,
                    "candidates": [],
                }
                for candidate in candidates:
                    if (full_t - int(candidate.added_bytes)) < BYTE_SAVING_FRACTION * full_t:
                        group_record["candidates"].append({
                            **candidate.to_record(),
                            "screening_f1": _f1(screening[candidate.candidate_id]),
                            "full_dev_f1": None,
                            "full_dev_skipped": "byte_saving_impossible",
                            "acceptance": {"accepted": False, "byte_saving": False},
                        })
                        continue
                    subset_f1 = _f1(screening[candidate.candidate_id])
                    if (not cfg.no_compat_gate) and subset_f1 < independent_dev[scene] - NEW_DEV_MARGIN - 0.02:
                        group_record["candidates"].append({
                            **candidate.to_record(),
                            "screening_f1": subset_f1,
                            "full_dev_f1": None,
                            "full_dev_skipped": "subset_f1_below_screen_margin",
                            "acceptance": {"accepted": False, "skipped": True},
                        })
                        continue
                    old_drops = [0.0] * len(state.scenes)
                    if cfg.no_compat_gate:
                        accept_metrics = None
                        acceptance = _acceptance(
                            new_f1=0.0, independent_f1=independent_dev[scene],
                            added_bytes=candidate.added_bytes, full_t_bytes=full_t,
                            old_drops=old_drops, enforce_quality=False,
                        )
                    else:
                        accept_metrics = evaluator.evaluate_deltas(
                            scene, candidate.materialized, subset=True, subset_size=2048,
                            cache_key=f"{scene}|accept2048|{candidate.candidate_id}|gv{group.version}",
                            tag="accept",
                        )
                        acceptance = _acceptance(
                            new_f1=_f1(accept_metrics), independent_f1=independent_dev[scene],
                            added_bytes=candidate.added_bytes, full_t_bytes=full_t,
                            old_drops=old_drops, enforce_quality=True,
                        )
                    record = {
                        **candidate.to_record(),
                        "screening_f1": _f1(screening[candidate.candidate_id]),
                        "acceptance_subset_f1": None if accept_metrics is None else _f1(accept_metrics),
                        "full_dev_f1": None,
                        "acceptance": acceptance,
                    }
                    group_record["candidates"].append(record)
                    if not acceptance["accepted"]:
                        continue
                    accepted_options.append(
                        {
                            "group_id": group_id,
                            "candidate": candidate,
                            "subset_metrics": accept_metrics,
                            "acceptance": acceptance,
                            "record": record,
                            "update_seconds": time.time() - t_group,
                        }
                    )
                    break
                group_records.append(group_record)
            chosen: dict[str, Any] | None = None
            if accepted_options:
                accepted_options.sort(
                    key=lambda item: (
                        state.method_bytes() + item["candidate"].added_bytes,
                        -_f1(item.get("subset_metrics") or {"span_multiset": {"f1": 0.0}}),
                        item["update_seconds"],
                    )
                )
                for option in list(accepted_options):
                    candidate = option["candidate"]
                    full_metrics = _full_dev(evaluator, scene, candidate, state.groups[option["group_id"]])
                    full_f1 = _f1(full_metrics)
                    option["record"]["full_dev_f1"] = full_f1
                    if (not cfg.no_compat_gate) and full_f1 < independent_dev[scene] - NEW_DEV_MARGIN:
                        option["acceptance"]["full_dev_floor_failed"] = True
                        continue
                    option["acceptance"]["full_dev_verified"] = True
                    option["full_metrics"] = full_metrics
                    chosen = option
                    break
            forced = False
            forced_reason = None
            if chosen is None:
                # Isolation fallback, or a forced non-compliant candidate for ablations.
                if cfg.no_isolation or cfg.single_global_dict:
                    fallback_pool: list[tuple[Any, Any, Any]] = []
                    for group_record in group_records:
                        group = state.groups[group_record["group_id"]]
                        for record in group_record["candidates"]:
                            if record.get("full_dev_f1") is None:
                                fallback_pool.append((record, group, group_record))
                    if fallback_pool:
                        record = min(fallback_pool, key=lambda item: (item[0]["added_bytes"], FAMILY_ORDER[item[0]["family"]], item[0]["candidate_id"]))[0]
                        group = state.groups[record["group_id"]]
                        candidates = make_candidates(
                            group, temporary_deltas, phi_temporary, bank,
                            include_families=(record["family"],),
                            selected_eta=float(record["eta"]),
                        )
                        match = [candidate for candidate in candidates if candidate.candidate_id == record["candidate_id"]]
                        if match:
                            candidate = match[0]
                            full_metrics = _full_dev(evaluator, scene, candidate, group)
                            chosen = {
                                "group_id": record["group_id"],
                                "candidate": candidate,
                                "full_metrics": full_metrics,
                                "acceptance": record.get("acceptance", {"accepted": False, "forced": True}),
                                "update_seconds": 0.0,
                            }
                            forced = True
                            forced_reason = "no_isolation_or_single_global_dict"
            step_record: dict[str, Any] = {
                "scene": scene,
                "step": step_index,
                "parent_method_bytes": parent_bytes,
                "full_temporary_lora_bytes": full_t,
                "group_records": group_records,
                "decision": None,
            }
            if chosen is not None:
                group = state.groups[chosen["group_id"]]
                candidate: Candidate = chosen["candidate"]
                state.scenes[scene] = SceneState(
                    scene_id=scene,
                    group_id=chosen["group_id"],
                    kind="shared",
                    dev_f1=_f1(chosen["full_metrics"]),
                    added_bytes=int(candidate.added_bytes),
                    coefficients=candidate.coefficients,
                    residual=candidate.residual,
                    eta=candidate.eta,
                    residual_meta={"family": candidate.family, "parameters": candidate.parameters},
                )
                dev_metrics_cache[scene] = chosen["full_metrics"]
                decision = {
                    "kind": "shared",
                    "group_id": chosen["group_id"],
                    "candidate": candidate.to_record(),
                    "full_dev_f1": _f1(chosen["full_metrics"]),
                    "acceptance": chosen["acceptance"],
                    "forced_non_compliant": forced,
                    "forced_reason": forced_reason,
                }
            else:
                kind = "seed" if step_index == 0 else "isolated"
                group = _seed_group(state, scene, temp_adapter, kind)
                metrics = evaluator.evaluate_adapter(
                    scene, temp_adapter, subset=False,
                    cache_key=f"{scene}|full|seed|{temp_adapter}",
                    tag="seed",
                )
                dev_metrics_cache[scene] = metrics
                state.scenes[scene] = SceneState(
                    scene_id=scene,
                    group_id=group.group_id,
                    kind=kind,
                    dev_f1=_f1(metrics),
                    added_bytes=0,
                    full_adapter=temp_adapter,
                )
                decision = {
                    "kind": kind,
                    "group_id": group.group_id,
                    "full_dev_f1": _f1(metrics),
                    "reason": "no shared candidate satisfied all frozen constraints",
                }
            step_record["decision"] = decision
            state.commit(
                {"step": step_index, "scene": scene, "decision": decision},
                parent_bytes=parent_bytes,
            )
            # Merge attempt only after a scene joined an existing shared group.
            if decision["kind"] == "shared" and len(state.groups[decision["group_id"]].modules) > 0:
                state, merge_record = _attempt_merge(
                    state,
                    decision["group_id"],
                    new_scene=scene,
                    cfg=cfg,
                    evaluator=evaluator,
                    bank=bank,
                    phi_by_scene=phi_by_scene,
                    parent_dev=parent_dev,
                    full_t_bytes_by_scene=full_t_bytes_by_scene,
                )
                merge_record["scene_added"] = scene
                merge_records.append(merge_record)
                if merge_record.get("committed"):
                    for sid in list(dev_metrics_cache):
                        if state.scenes[sid].group_id == merge_record.get("group_id"):
                            dev_metrics_cache.pop(sid, None)
            step_record["method_bytes_after"] = state.method_bytes()
            step_record["rollback_bytes"] = state.rollback_bytes
            step_record["dev_f1_seen"] = {sid: state.scenes[sid].dev_f1 for sid in state.scenes}
            step_record["forgetting"] = {
                sid: max(0.0, float(parent_dev[sid]) - float(state.scenes[sid].dev_f1))
                for sid in parent_dev
            }
            step_record["groups"] = {
                group_id: {
                    "seed_scene": group.seed_scene,
                    "members": [sid for sid, scene_state in state.scenes.items() if scene_state.group_id == group_id],
                    "dictionary_bytes": group.dictionary_bytes(),
                }
                for group_id, group in state.groups.items()
            }
            step_record["elapsed_seconds"] = time.time() - step_start
            steps.append(step_record)
            write_json(output_dir / f"step{step_index}_{scene}.json", step_record)
            state.save(output_dir / f"state_step{step_index}")
        # Final dev evaluation of every committed scene state (dev only; test is deferred).
        final_dev: dict[str, Any] = {}
        for scene_id, scene_state in state.scenes.items():
            if scene_id in dev_metrics_cache:
                scene_state.dev_f1 = _f1(dev_metrics_cache[scene_id])
                final_dev[scene_id] = dev_metrics_cache[scene_id]
                continue
            if scene_state.kind in {"seed", "isolated"}:
                metrics = evaluator.evaluate_adapter(
                    scene_id, scene_state.full_adapter, subset=False,
                    cache_key=f"{scene_id}|final|seed|{scene_state.full_adapter}", tag="final",
                )
            else:
                deltas = state.materialize_scene(scene_id)
                metrics = evaluator.evaluate_deltas(
                    scene_id, deltas, subset=False,
                    cache_key=f"{scene_id}|final|state|v{state.version}", tag="final",
                )
            scene_state.dev_f1 = _f1(metrics)
            final_dev[scene_id] = metrics
        write_json(output_dir / "final_dev.json", final_dev)
    finally:
        evaluator.close()

    # Deployment adapters and final state.
    deployment_dir = output_dir / "deployment"
    deployment_bytes: dict[str, int] = {}
    for scene_id, scene_state in state.scenes.items():
        if scene_state.kind in {"seed", "isolated"} and scene_state.full_adapter:
            adapter_dir = copy_adapter(scene_state.full_adapter, deployment_dir / scene_id)
        else:
            deltas = state.materialize_scene(scene_id)
            template = cfg.temp_adapters.get(scene_id) or next(iter(cfg.temp_adapters.values()))
            adapter_dir = write_delta_adapter(deltas, template, deployment_dir / scene_id)
        deployment_bytes[scene_id] = sum(
            path.stat().st_size for path in adapter_dir.glob("*") if path.is_file() and path.name != "README.md"
        )
    # Llama-3.2-1B hidden width; the router stores one BF16 prototype per seen scene.
    hidden_dim = 2048
    rb = router_bytes({scene: torch.zeros(hidden_dim) for scene in state.scenes})
    sb = schema_bytes()
    method_bytes = state.method_bytes()
    total = state.total_bytes(router_bytes=rb, schema_bytes=sb)
    summary = {
        "run_id": cfg.method,
        "method": cfg.method,
        "order": cfg.order,
        "seed": cfg.seed,
        "history_mode": cfg.history_mode,
        "status": "complete",
        "steps": steps,
        "merge_records": merge_records,
        "groups": {
            group_id: {
                "seed_scene": group.seed_scene,
                "members": [sid for sid, scene_state in state.scenes.items() if scene_state.group_id == group_id],
                "dictionary_bytes": group.dictionary_bytes(),
                "dictionary_modules": {key: module.k for key, module in group.modules.items()},
            }
            for group_id, group in state.groups.items()
        },
        "scene_states": {
            scene_id: {
                "group_id": scene.group_id,
                "kind": scene.kind,
                "dev_f1": scene.dev_f1,
                "added_bytes": scene.added_bytes,
                "coefficient_bytes": scene.coefficient_bytes(),
                "residual_bytes": scene.residual_bytes(),
                "eta": scene.eta,
                "residual_meta": scene.residual_meta,
            }
            for scene_id, scene in state.scenes.items()
        },
        "cost": {
            "method_bytes": method_bytes,
            "router_bytes": rb,
            "schema_bytes": sb,
            "rollback_bytes": state.rollback_bytes,
            "deployment_total_bytes": total,
            "per_scene_deployment_adapter_bytes": deployment_bytes,
            "excluded_from_online": ["training checkpoints", "dev predictions", "logs", "audit files"],
        },
        "final_dev": final_dev,
        "elapsed_seconds": time.time() - started,
    }
    state.save(output_dir / "state_final")
    write_json(output_dir / "stream_state.json", summary)
    append_run_event(
        "run_complete",
        run_id=cfg.method,
        method=cfg.method,
        order=cfg.order,
        seed=cfg.seed,
        output_dir=str(output_dir),
        status="complete",
        deployment_total_bytes=total,
    )
    return summary
