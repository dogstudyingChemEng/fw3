"""Optional explicit consolidation transactions; streaming admission never calls this.

Inherited similarity search and parameter-space rank-1 SVD produce proposals
only, not a function-metric refit or evidence of actual byte savings. Usage::

    manager = ConsolidationManager("new_consolidation/versions.json")
    manager.register_parent("parent", "existing_run/step3/deployment")

    def refit_affected(*, parent_state, proposal, affected_scenes, next_version):
        # Build a complete state from this detached parent copy. Preserve every
        # unaffected binding and any dictionary it still uses. affected_scenes
        # includes ALL users of contributor groups, even without residuals.
        # Incorporate proposal["fit"]'s rank-1 direction into each contributor
        # dictionary and refit/extend every affected user's coefficients.
        new_state = ...
        new_state.version = next_version
        return RefitResult(new_state, list(affected_scenes),
                           {scene: {"refit_artifact": "..."} for scene in affected_scenes})

    def evaluate_state(*, state, router, scenes, split, subset, subset_size,
                       stage, output_dir):
        # Actually evaluate ALL supplied bindings on full dev; return per-scene
        # span_multiset counts/F1, samples, split/dev and subset=False metadata.
        return {"split": "dev", "subset": False, "subset_size": None,
                "metrics": {scene: ... for scene in scenes}}

    result = consolidate_optional(
        manager=manager, parent_version="parent", version_prefix="merge1",
        residuals=refs, refit_affected=refit_affected, evaluate_state=evaluate_state,
        output_dir="new_consolidation/transaction1", policy="storage_first")
    active_state, router = result["state"], result["router"]
    # If a child was committed, restore its registered parent:
    restored = manager.rollback(result["active_version"], reason="operator request")

No policy leaves the parent active and persists the frontier. Existing
storage_first/accuracy_first policies introduce no F1/compression gates.
Registry writes are atomic; one caller owns a registry at a time. Source
bundles are read-only and each transaction output must be new or empty.
Steady bytes cover the independently loadable inference bundle, including its
version.json. The optional controller catalog is reported separately; its old
and new serialized copies both count in the atomic-publication peak.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping, Sequence

import torch

from scfc_lora.dictionary_consolidation import find_consolidation_candidates, joint_rank1_fit
from .deployment import deployment_files, load_bundle, write_bundle
from .gpu_evaluate import content_digest
from .pareto import EvaluationVector, pareto_frontier, select_from_frontier
from .state import ParameterOrganizationState
from .storage import StorageAccounting, serialize_actual


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    payload = _json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".consolidation-", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _bundle_record(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory).resolve()
    state, router = load_bundle(directory)
    expected = set(deployment_files(state, router=router))
    files = {str(path.relative_to(directory)): path for path in directory.rglob("*") if path.is_file()}
    _require(set(files) == expected, f"unexpected or missing deployment files: {directory}")
    components, hashes = {}, {}
    for name, path in sorted(files.items()):
        payload = path.read_bytes()
        components[name] = len(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    return {"bundle_path": str(directory), "components": components, "steady_bytes": sum(components.values()),
            "file_sha256": hashes, "state_version": state.version}


@dataclass
class RefitResult:
    state: ParameterOrganizationState
    refitted_scenes: Sequence[str]
    evidence: Mapping[str, Any]


class ConsolidationManager:
    """Durable version catalog with verified bundles and an active pointer."""

    def __init__(self, registry_path: str | Path):
        self.registry_path = Path(registry_path).resolve()
        if self.registry_path.exists():
            saved = json.loads(self.registry_path.read_text(encoding="utf-8"))
            _require(saved.get("format_version") == 3, "unsupported consolidation registry")
            self.versions = saved["versions"]
            self.current_version = saved["current_version"]
            self.events = saved.get("events", [])
            _require(self.current_version in self.versions, "registry active version is not registered")
        else:
            self.versions: dict[str, dict[str, Any]] = {}
            self.current_version: str | None = None
            self.events: list[dict[str, Any]] = []

    def require_new(self, version_id: str) -> None:
        _require(isinstance(version_id, str) and bool(version_id.strip()), "version id must be nonempty")
        _require(version_id not in self.versions, f"version already registered: {version_id}")

    def verify(self, version_id: str) -> dict[str, Any]:
        _require(version_id in self.versions, f"unregistered version: {version_id}")
        record = self.versions[version_id]
        actual = _bundle_record(record["bundle_path"])
        for key in ("file_sha256", "components", "steady_bytes", "state_version"):
            _require(record[key] == actual[key], f"registered deployment changed: {version_id}/{key}")
        return record

    def load(self, version_id: str | None = None) -> tuple[ParameterOrganizationState, Any]:
        record = self.verify(version_id if version_id is not None else self.current_version)
        return load_bundle(record["bundle_path"])

    def register_parent(self, version_id: str, bundle_path: str | Path) -> dict[str, Any]:
        self.require_new(version_id)
        _require(self.current_version is None, "an active parent is already registered")
        record = _bundle_record(bundle_path)
        _require(not self.registry_path.is_relative_to(Path(record["bundle_path"])), "registry must be outside source bundle")
        record.update(version_id=version_id, parent_version=None, status="parent", affected_scenes=[], refit_evidence={})
        _write_json(self.registry_path, {"format_version": 3, "current_version": version_id,
                                         "versions": {version_id: record}, "events": self.events})
        self.versions, self.current_version = {version_id: record}, version_id
        return dict(record)

    def _publication_payload(self, records: Sequence[dict[str, Any]], parent_version: str, selected: str | None,
                             transaction_path: Path) -> dict[str, Any]:
        _require(self.current_version == parent_version, "active parent changed during consolidation")
        self.verify(parent_version)
        state_versions = {record["state_version"] for record in self.versions.values()}
        for record in records:
            self.require_new(record["version_id"])
            _require(record["parent_version"] == parent_version, "candidate parent differs")
            _require(_bundle_record(record["bundle_path"])["file_sha256"] == record["file_sha256"], "candidate deployment changed")
            _require(record["state_version"] not in state_versions, "candidate state version already registered")
            state_versions.add(record["state_version"])
        new_versions = {**self.versions, **{record["version_id"]: record for record in records}}
        if selected is not None and selected != parent_version:
            _require(selected in {record["version_id"] for record in records}, "selected child is not staged")
            new_versions[selected] = {**new_versions[selected], "status": "committed"}
        active = selected or parent_version
        event = {"action": "commit" if active != parent_version else "retain_parent", "parent_version": parent_version,
                 "active_version": active, "transaction": str(transaction_path)}
        return {"format_version": 3, "current_version": active, "versions": new_versions, "events": [*self.events, event]}

    def _publish(self, payload: Mapping[str, Any]) -> None:
        _write_json(self.registry_path, payload)
        self.versions, self.current_version, self.events = payload["versions"], payload["current_version"], payload["events"]

    def rollback(self, version_id: str, reason: str) -> dict[str, Any]:
        _require(self.current_version == version_id, "rollback requires the currently active version")
        _require(version_id in self.versions, "active version is not registered")
        # Recovery must not depend on the damaged deployment being readable.
        # The catalog supplies the parent link; only the restored bundle must
        # pass integrity verification before the active pointer is changed.
        child = self.versions[version_id]
        parent = child["parent_version"]
        _require(parent is not None and parent in self.versions, "rollback requires a registered parent")
        state, router = self.load(parent)
        try:
            self.verify(version_id)
            child_validation = {"status": "passed"}
        except Exception as error:
            child_validation = {"status": "failed", "error": type(error).__name__, "message": str(error)}
        event = {"action": "rollback", "rejected_version": version_id, "active_version": parent,
                 "reason": str(reason), "child_validation": child_validation}
        payload = {"format_version": 3, "current_version": parent, "versions": self.versions, "events": [*self.events, event]}
        controller = {"before_bytes": self.registry_path.stat().st_size, "after_bytes": len(_json_bytes(payload))}
        controller["publication_overlap_bytes"] = controller["before_bytes"] + controller["after_bytes"]
        _write_json(self.registry_path, payload)
        self.current_version, self.events = parent, [*self.events, event]
        return {**event, "bundle_path": self.versions[parent]["bundle_path"], "state": state, "router": router,
                "controller_catalog": controller}


def analyze_residual_similarity(residuals: Sequence[Any], *, threshold: float = 0.95) -> list[dict[str, Any]]:
    """Inherited direction proposals; threshold is not an F1/cost gate."""
    return find_consolidation_candidates(residuals, threshold=threshold, min_scenes=2)


def _affected_closure(parent: ParameterOrganizationState, contributors: Sequence[str]) -> list[str]:
    _require(set(contributors) <= set(parent.bindings), "proposal references an unregistered scene")
    group_ids = {parent.bindings[scene].group_id for scene in contributors if parent.bindings[scene].family != "D"}
    return sorted(set(contributors) | {scene for scene, binding in parent.bindings.items() if binding.group_id in group_ids})


def _validate_proposal_atom(state: ParameterOrganizationState, contributors: Sequence[str], module_key: str,
                           fit: Mapping[str, Any]) -> dict[str, Any]:
    """Check stored rank-1 factors, allowing sign and reciprocal factor scaling.

    Tolerance is four storage/fit dtype epsilons for factor rounding, not a
    quality or consolidation acceptance threshold. Every contributor must use
    a dictionary containing the proposed direction.
    """
    reference_u, reference_v = fit["u"].detach().cpu().double(), fit["v"].detach().cpu().double()
    _require(bool(torch.isfinite(reference_u).all() and torch.isfinite(reference_v).all())
             and float(reference_u.norm()) > 0 and float(reference_v.norm()) > 0, "invalid rank-1 proposal factors")
    groups = set()
    for scene in contributors:
        binding = state.bindings[scene]
        _require(binding.family != "D" and binding.group_id in state.groups, f"{scene}: proposal not incorporated into a shared dictionary")
        groups.add(binding.group_id)
    matches = {}
    for group_id in sorted(groups):
        modules = state.groups[group_id].modules
        _require(module_key in modules, f"{group_id}: proposed module absent from dictionary")
        module = modules[module_key]
        _require(module.u.shape[0] == reference_u.numel() and module.vh.shape[1] == reference_v.numel(), "rank-1 proposal shape mismatch")
        tolerance = 4 * max(torch.finfo(value.dtype).eps for value in (module.u, module.vh, fit["u"], fit["v"]))
        for index in range(module.k):
            u, v = module.u[:, index].detach().cpu().double(), module.vh[index].detach().cpu().double()
            scale = float(u.dot(reference_u) / reference_u.dot(reference_u))
            if scale == 0 or not math.isfinite(scale) or float(u.norm()) == 0 or float(v.norm()) == 0:
                continue
            expected_v = reference_v / scale
            error_u = float((u - scale * reference_u).norm() / u.norm())
            error_v = float(torch.minimum((v - expected_v).norm(), (v + expected_v).norm()) / torch.maximum(v.norm(), expected_v.norm()))
            if error_u <= tolerance and error_v <= tolerance:
                matches[group_id] = {"atom_index": index, "factor_rounding_relative_tolerance": tolerance,
                                     "u_relative_error": error_u, "v_relative_error": error_v}
                break
        _require(group_id in matches, f"{group_id}: proposed rank-1 atom was not incorporated")
    return {"matched_groups": matches, "sign_equivalent_factors_allowed": True}


def _scene_identity(state: ParameterOrganizationState, scene: str) -> str:
    binding = state.bindings[scene]
    record = asdict(binding)
    if binding.family == "D":
        record["full_adapter"] = {name: hashlib.sha256((Path(binding.full_adapter) / name).read_bytes()).hexdigest()
                                  for name in ("adapter_model.safetensors", "adapter_config.json")}
    else:
        _require(binding.group_id in state.groups, f"missing group for {scene}")
        group = asdict(state.groups[binding.group_id])
        group["seed_adapter"] = ""
        for module in group["modules"].values():
            module.pop("signatures", None)
        record["group"] = group
    return content_digest(record)


def _validate_refit(result: Any, parent: ParameterOrganizationState, affected: Sequence[str], next_version: int) -> RefitResult:
    _require(isinstance(result, RefitResult), "refit callback must return RefitResult with explicit refit evidence")
    state = result.state
    _require(isinstance(state, ParameterOrganizationState), "refit must return a complete parameter state")
    _require(set(state.bindings) == set(parent.bindings), "refit state must retain every old/new scene")
    _require(state.version == next_version and next_version > parent.version, "refit must create the assigned new state version")
    _require(content_digest(state.schema_registry) == content_digest(parent.schema_registry), "refit changed schemas")
    _require(len(result.refitted_scenes) == len(set(result.refitted_scenes))
             and set(result.refitted_scenes) == set(affected), "explicit refitted scenes must match every affected scene")
    _require(isinstance(result.evidence, Mapping) and set(result.evidence) == set(affected)
             and all(result.evidence[scene] for scene in affected), "refit evidence is required for every affected scene")
    json.dumps(result.evidence, allow_nan=False)
    changed = []
    for scene in parent.bindings:
        binding = state.bindings[scene]
        _require(binding.family in {"A", "B", "C", "D"}, f"unknown binding family for {scene}")
        if binding.family != "D":
            _require(binding.group_id in state.groups and isinstance(binding.coefficients, Mapping), f"incomplete shared binding for {scene}")
            modules = state.groups[binding.group_id].modules
            _require(set(binding.coefficients) == set(modules), f"incomplete module coefficients for {scene}")
            _require(all(binding.coefficients[name].numel() == module.k for name, module in modules.items()), f"coefficient size mismatch for {scene}")
        if _scene_identity(state, scene) != _scene_identity(parent, scene):
            changed.append(scene)
    _require(set(changed) <= set(affected), "refit changed an unaffected binding or its dictionary")
    _require(bool(changed), "refit returned no changed parameter organization")
    return result


def _evaluate(bundle: Path, callback: Callable[..., Mapping[str, Any]], scenes: Sequence[str], output: Path,
              parent_f1: Mapping[str, float] | None = None,
              parent_samples: Mapping[str, int] | None = None) -> dict[str, Any]:
    state, router = load_bundle(bundle)
    before = content_digest({"state": state, "router": router})
    result = callback(state=state, router=router, scenes=tuple(scenes), split="dev", subset=False,
                      subset_size=None, stage="consolidation_full_dev", output_dir=output)
    _require(content_digest({"state": state, "router": router}) == before, "evaluation mutated supplied state/router")
    _require(result.get("split") == "dev" and result.get("subset") is False
             and "subset_size" in result and result["subset_size"] is None, "evaluation must explicitly use complete dev")
    metrics = result.get("metrics", {})
    _require(set(metrics) == set(scenes), "full-dev evaluation must include all old/new scenes")
    scores, samples = {}, {}
    tp = fp = fn = 0
    for scene in scenes:
        metric = metrics[scene]
        _require(metric.get("split") == "dev" and metric.get("subset") is False
                 and "subset_size" in metric and metric["subset_size"] is None, f"{scene}: per-scene full-dev policy missing")
        counts = metric["span_multiset"]
        for name in ("tp", "fp", "fn"):
            _require(isinstance(counts[name], int) and not isinstance(counts[name], bool) and counts[name] >= 0, f"{scene}: invalid {name}")
        denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
        score = 2 * counts["tp"] / denominator if denominator else 0.0
        _require(isinstance(counts["f1"], (int, float)) and math.isfinite(counts["f1"])
                 and math.isclose(counts["f1"], score, rel_tol=1e-10, abs_tol=1e-12), f"{scene}: F1 differs from counts")
        count = metric.get("evaluated_samples", metric.get("samples"))
        _require(isinstance(count, int) and not isinstance(count, bool) and count > 0, f"{scene}: sample count missing/invalid")
        if "samples" in metric:
            _require(metric["samples"] == count, f"{scene}: inconsistent sample counts")
        if parent_samples is not None:
            _require(count == parent_samples[scene], f"{scene}: parent/proposal sample policies differ")
        samples[scene], scores[scene] = count, score
        tp, fp, fn = tp + counts["tp"], fp + counts["fp"], fn + counts["fn"]
    denominator = 2 * tp + fp + fn
    evaluation = {"evaluation_stage": "consolidation_full_dev", "split": "dev", "subset": False, "subset_size": None,
                  "metrics": dict(metrics), "scene_f1": scores, "samples_by_scene": samples,
                  "macro_f1": sum(scores.values()) / len(scores), "micro_f1": 2 * tp / denominator if denominator else 0.0,
                  "worst_f1": min(scores.values()), "old_scene_f1": scores,
                  "old_scene_delta": {scene: score - (parent_f1 or scores)[scene] for scene, score in scores.items()}}
    json.dumps(evaluation, allow_nan=False)
    return evaluation


def consolidate_optional(*, manager: ConsolidationManager, residuals: Sequence[Any], parent_version: str,
                         version_prefix: str, refit_affected: Callable[..., RefitResult],
                         evaluate_state: Callable[..., Mapping[str, Any]], output_dir: str | Path,
                         policy: str | None = None, threshold: float = 0.95) -> dict[str, Any]:
    """Stage and score complete states; publish only the explicit policy's choice.

    refit_affected receives a separately loaded parent copy and must return a
    RefitResult with per-scene evidence. evaluate_state receives only reloads of
    actual bundles. Returned state/router are a fresh load of the active version.
    The version catalog is authoritative if interrupted while writing the final
    transaction.json; prepared artifacts alone never activate a deployment.
    """
    _require(callable(refit_affected) and callable(evaluate_state), "refit and full-dev evaluation callbacks are mandatory")
    _require(policy in (None, "frontier", "storage_first", "accuracy_first"), "unknown deployment policy")
    _require(isinstance(version_prefix, str) and bool(version_prefix.strip()), "version_prefix must be nonempty")
    parent_record = manager.verify(parent_version)
    _require(manager.current_version == parent_version, "consolidation requires the registered active parent")
    root = Path(output_dir).resolve()
    for version in manager.versions.values():
        _require(not root.is_relative_to(Path(version["bundle_path"])), "transaction output must be outside source bundles")
    _require(not manager.registry_path.is_relative_to(root), "transaction output must not contain the version registry")
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"transaction output must be new or empty: {root}")
    parent_state, router = manager.load(parent_version)
    scenes = sorted(parent_state.bindings)
    _require(bool(scenes), "consolidation requires a nonempty parent state")
    proposals = analyze_residual_similarity(residuals, threshold=threshold)
    ids = [f"{version_prefix}:{hashlib.sha256(item['candidate_id'].encode()).hexdigest()[:20]}" for item in proposals]
    _require(len(ids) == len(set(ids)), "duplicate consolidation proposals")
    for version_id in ids:
        manager.require_new(version_id)
    first_state_version = max(record["state_version"] for record in manager.versions.values()) + 1
    root.mkdir(parents=True, exist_ok=True)
    staged, candidates, proposal_costs = [], [], {}
    try:
        parent_eval = _evaluate(Path(parent_record["bundle_path"]), evaluate_state, scenes, root / "evaluation" / "parent")

        def row(version_id: str, measured: Mapping[str, Any], evaluation: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
            vector = EvaluationVector(measured["steady_bytes"], evaluation["macro_f1"], evaluation["micro_f1"],
                                      evaluation["worst_f1"], evaluation["old_scene_f1"], evaluation["old_scene_delta"])
            return {"candidate_id": version_id, "vector": vector.to_record(), "evaluation": evaluation,
                    "bundle_path": measured["bundle_path"], **extra}

        candidates.append(row(parent_version, parent_record, parent_eval, kind="parent"))
        _write_json(root / "candidate_results.json", {"candidates": candidates})
        for offset, (version_id, proposal) in enumerate(zip(ids, proposals)):
            contributors = sorted(proposal["scenes"])
            affected = _affected_closure(parent_state, contributors)
            fit = joint_rank1_fit(proposal["atoms"])
            index = hashlib.sha256(version_id.encode()).hexdigest()[:20]
            proposal_path = root / "update_staging" / f"{index}.pt"
            proposal_path.parent.mkdir(parents=True, exist_ok=True)
            proposal_path.write_bytes(serialize_actual({"candidate_id": proposal["candidate_id"], "module_key": proposal["module_key"], "fit": fit}))
            proposal_costs[f"proposal:{version_id}"] = proposal_path.stat().st_size
            callback_parent, _ = manager.load(parent_version)
            next_version = first_state_version + offset
            proposed = _validate_refit(refit_affected(parent_state=callback_parent, proposal={**proposal, "fit": fit},
                                                     affected_scenes=tuple(affected), next_version=next_version),
                                       parent_state, affected, next_version)
            atom_validation = _validate_proposal_atom(proposed.state, contributors, proposal["module_key"], fit)
            bundle = root / "candidate_deployments" / index
            write_bundle(bundle, deployment_files(proposed.state, router=router, schemas=parent_state.schema_registry))
            measured = _bundle_record(bundle)
            evaluation = _evaluate(bundle, evaluate_state, scenes, root / "evaluation" / index,
                                   parent_eval["scene_f1"], parent_eval["samples_by_scene"])
            _require(_bundle_record(bundle)["file_sha256"] == measured["file_sha256"], "evaluation changed candidate bundle")
            record = {**measured, "version_id": version_id, "parent_version": parent_version, "status": "candidate",
                      "residual_contributors": contributors, "affected_scenes": affected,
                      "proposal_atom_validation": atom_validation,
                      "refit_evidence": dict(proposed.evidence), "performance": evaluation}
            staged.append(record)
            candidates.append(row(version_id, measured, evaluation, kind="proposal", affected_scenes=affected,
                                  residual_contributors=contributors, proposal_atom_validation=atom_validation,
                                  refit_evidence=dict(proposed.evidence), proposal_path=str(proposal_path),
                                  theoretical_net_byte_change_diagnostic_only=int(fit["net_byte_change"])))
            _write_json(root / "candidate_results.json", {"candidates": candidates})
        frontier = pareto_frontier(candidates)
        selected = select_from_frontier(frontier, policy)
        active = selected["candidate_id"] if selected is not None else parent_version
        active_record = parent_record if active == parent_version else next(record for record in staged if record["version_id"] == active)
        publication = manager._publication_payload(staged, parent_version, active if selected is not None else None,
                                                   root / "transaction.json")
        catalog_before = manager.registry_path.stat().st_size
        catalog_after = len(_json_bytes(publication))
        controller = {"path": str(manager.registry_path), "before_bytes": catalog_before, "after_bytes": catalog_after,
                      "retained_after_bytes": catalog_after, "publication_overlap_bytes": catalog_before + catalog_after,
                      "scope": "optional version/rollback controller; excluded from inference bundle steady bytes",
                      "publication": "one atomic replacement after all candidate bundles are staged"}
        peak_components = {"parent_deployment": parent_record["steady_bytes"], **proposal_costs,
                           **{f"candidate:{record['version_id']}": record["steady_bytes"] for record in staged},
                           "controller_catalog_before": catalog_before, "controller_catalog_publication": catalog_after}
        before, after = parent_record["steady_bytes"], active_record["steady_bytes"]
        accounting = StorageAccounting(steady_bytes=after, before_bytes=before, after_bytes=after,
                                       incremental_bytes=after - before, peak_bytes=sum(peak_components.values()),
                                       components=dict(active_record["components"]), peak_components=peak_components,
                                       notes=["actual portable bundle files; fixed router and schemas",
                                              "peak includes parent, each staged child once, serialized rank-1 proposals, and old/new catalog copies during atomic publication",
                                              "active version.json is included in bundle steady bytes; optional controller catalog retained bytes are reported separately",
                                              "retired parent retained for rollback; historical archives/evaluation logs excluded from active steady bytes"])
        status = "frontier_pending" if selected is None else ("retained_parent" if active == parent_version else "committed")
        report = {"status": status, "parent_version": parent_version, "active_version": active, "policy": policy,
                  "selected_candidate": selected, "candidates": candidates, "frontier": frontier,
                  "storage_accounting": accounting.to_record(), "same_router": True, "same_schema_registry": True,
                  "controller_catalog": controller,
                  "proposal_semantics": "inherited parameter-space rank-1 fit only; explicit callback performs affected-scene refit",
                  "registry_path": str(manager.registry_path)}
        _write_json(root / "candidate_results.json", {"candidates": candidates})
        _write_json(root / "pareto_frontier.json", {"frontier": frontier})
        _write_json(root / "storage_accounting.json", accounting.to_record())
        _write_json(root / "transaction.json", {**report, "status": "prepared", "intended_status": status})
        manager._publish(publication)
        _require(manager.registry_path.stat().st_size == catalog_after, "published catalog byte count differs")
        _write_json(root / "transaction.json", report)
        state, active_router = manager.load()
        return {**report, "state": state, "router": active_router, "bundle_path": active_record["bundle_path"]}
    except Exception as error:
        _write_json(root / "failure.json", {"status": "failed", "error": type(error).__name__, "message": str(error),
                                           "active_version": manager.current_version, "parent_version": parent_version})
        raise
