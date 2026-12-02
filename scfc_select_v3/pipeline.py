"""Dependency-injected v3 admission pipeline usable with GPU or synthetic evaluators."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import shutil
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .audit import write_artifacts
from .candidates import Candidate, generate_candidates, generate_all_group_candidates
from .evaluation import evaluate_candidate, f1, vector_from_evaluation
from .pareto import pareto_frontier, select_from_frontier
from .state import ParameterBinding, ParameterOrganizationState
from .storage import StorageAccounting
from .deployment import byte_count, deployment_files, write_bundle
from .candidate_analysis import analyze_residual_candidates


@dataclass
class V3Config:
    deployment_policy: str | None = None
    include_families: tuple[str, ...] = ("A", "B", "C", "D")
    consolidate: bool = False
    evaluation_policy: str = "screen_2048_then_full_selected"
    screening_size: int = 2048


@dataclass
class V3Selector:
    state: ParameterOrganizationState = field(default_factory=ParameterOrganizationState)
    config: V3Config = field(default_factory=V3Config)
    history: list[dict[str, Any]] = field(default_factory=list)
    router_parameters: Any = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Convenient ``V3Selector(V3Config(...))`` form while retaining an
        # explicit state/config pair for long-running deployments.
        if isinstance(self.state, V3Config):
            supplied = self.state
            self.state = ParameterOrganizationState()
            self.config = supplied

    def admit_scene(self, *, scene_id: str, group: Any = None, temporary_deltas: Mapping[str, Any] | None = None, phi_temporary: Mapping[str, Any] | None = None, bank: Any = None,
                    isolation_adapter: str, old_scenes: Sequence[str], evaluator: Any, output_dir: str | Path,
                    router_results: Mapping[str, Any] | None = None, schema_registry: Any = None,
                    candidates: Sequence[Candidate] | None = None, groups: Mapping[str, Any] | None = None,
                    old_scene_metrics: Mapping[str, Mapping[str, Any]] | None = None,
                    before_router_results: Mapping[str, Any] | None = None,
                    before_schema_registry: Any = None,
                    router_parameters: Any = None,
                    old_full_scene_metrics: Mapping[str, Mapping[str, Any]] | None = None,
                    compatibility: Mapping[str, Any] | None = None,
                    residual_ranking: Mapping[str, Any] | None = None) -> dict[str, Any]:
        root = Path(output_dir)
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"non-empty admission directory: {root}")
        before_files = deployment_files(self.state, router=self.router_parameters)
        before_bytes = byte_count(before_files)
        next_router = self.router_parameters if router_parameters is None else router_parameters
        next_schemas = self.state.schema_registry if schema_registry is None else schema_registry
        evaluate_old = getattr(evaluator, "evaluate_old", None)
        if old_scenes and evaluate_old is None:
            raise ValueError("real old-scene evaluation requires a binding-aware evaluate_old callback")
        available_groups = dict(groups or {})
        if group is not None and hasattr(group, "group_id"):
            available_groups.setdefault(str(group.group_id), group)
        candidates = list(candidates) if candidates is not None else (
            generate_all_group_candidates(groups, temporary_deltas or {}, phi_temporary or {}, bank,
                                           scene_id=scene_id, isolation_adapter=isolation_adapter,
                                           include_families=self.config.include_families,
                                           selected_eta_by_group=self._select_group_etas(
                                               scene_id=scene_id, groups=groups or {}, temporary_deltas=temporary_deltas or {},
                                               phi_temporary=phi_temporary or {}, bank=bank, evaluator=evaluator))
            if groups is not None else generate_candidates(
                group, temporary_deltas or {}, phi_temporary or {}, bank, scene_id=scene_id,
                isolation_adapter=isolation_adapter,
                include_families=self.config.include_families if group is not None else ("D",)))
        rows = []
        prospective_states = {}
        bundle_paths = {}
        bundle_components = {}
        for filename in ("adapter_model.safetensors", "adapter_config.json"):
            destination = root / "update_staging" / "temporary_adapter" / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(isolation_adapter) / filename, destination)
        temporary_bytes = sum(p.stat().st_size for p in (root / "update_staging" / "temporary_adapter").iterdir())
        for candidate in candidates:
            candidate_started = time.monotonic()
            print(json.dumps({"event": "candidate_evaluate", "scene": scene_id,
                              "candidate": candidate.candidate_id, "candidate_count": len(candidates)}), flush=True)
            proposed = ParameterOrganizationState(groups=dict(self.state.groups), bindings=dict(self.state.bindings),
                                                 schema_registry=next_schemas, version=self.state.version + 1)
            if candidate.family != "D" and candidate.group_id in available_groups:
                proposed.groups.setdefault(str(candidate.group_id), available_groups[candidate.group_id])
            proposed.bind(ParameterBinding(scene_id, candidate.family, candidate.group_id, candidate.coefficients,
                                           candidate.residual, candidate.full_adapter, schema_id=scene_id))
            payloads = deployment_files(proposed, router=next_router)
            global_bytes = byte_count(payloads)
            bundle_dir = root / "candidate_deployments" / hashlib.sha256(candidate.candidate_id.encode()).hexdigest()[:20]
            bundle_components[candidate.candidate_id] = write_bundle(bundle_dir, payloads)
            bundle_paths[candidate.candidate_id] = bundle_dir
            prospective_states[candidate.candidate_id] = proposed
            del payloads
            evaluation = evaluate_candidate(candidate, new_scene=scene_id, old_scenes=old_scenes,
                                            evaluate_deltas=evaluator.evaluate_deltas, evaluate_adapter=getattr(evaluator, "evaluate_adapter", None),
                                            evaluate_old=evaluate_old,
                                            cache_prefix=f"v3|{scene_id}", subset=True,
                                            subset_size=self.config.screening_size, stage="screen",
                                            independent_old_f1={key: f1(value) for key, value in (old_scene_metrics or {}).items()})
            candidate.evaluation = evaluation
            candidate.parameters["global_deployment_bytes"] = global_bytes
            candidate.vector = vector_from_evaluation(evaluation, global_bytes)
            rows.append({"candidate_id": candidate.candidate_id, "family": candidate.family, "vector": candidate.vector.to_record(),
                         "evaluation": evaluation, "parameters": candidate.parameters})
            print(json.dumps({"event": "candidate_complete", "scene": scene_id, "candidate": candidate.candidate_id,
                              "new_scene_f1": evaluation["new_scene_f1"], "deployment_bytes": global_bytes,
                              "elapsed_seconds": time.monotonic() - candidate_started}), flush=True)
        if residual_ranking is None and bank is not None:
            residual_ranking = analyze_residual_candidates(candidates, bank)
        frontier = pareto_frontier(rows)
        selected = select_from_frontier(frontier, self.config.deployment_policy)
        full_evaluation = None
        if selected is not None:
            chosen = next(candidate for candidate in candidates if candidate.candidate_id == selected["candidate_id"])
            full_evaluation = evaluate_candidate(
                chosen, new_scene=scene_id, old_scenes=old_scenes,
                evaluate_deltas=evaluator.evaluate_deltas,
                evaluate_adapter=getattr(evaluator, "evaluate_adapter", None),
                evaluate_old=evaluate_old, cache_prefix=f"v3|{scene_id}",
                subset=False, subset_size=None, stage="full_dev_selected",
                independent_old_f1={key: f1(value) for key, value in (old_full_scene_metrics or {}).items()},
            )
            selected["full_dev_evaluation"] = full_evaluation
            selected["screening_vector"] = dict(selected["vector"])
            selected["full_dev_recheck"] = True
            chosen.full_evaluation = full_evaluation
            for row in rows:
                if row["candidate_id"] == chosen.candidate_id:
                    row["full_dev_evaluation"] = full_evaluation
                    row["full_dev_recheck"] = True
                    break
            self.state = prospective_states[chosen.candidate_id]
            self.router_parameters = next_router
            # A rename activates the chosen version without another physical
            # copy. It is already included among staged candidates in peak.
            bundle_paths[chosen.candidate_id].rename(root / "deployment")
        after_files = deployment_files(self.state, router=self.router_parameters)
        steady_bytes = byte_count(after_files)
        peak_components = {"parent_deployment": before_bytes, "temporary_adapter": temporary_bytes,
                           **{f"candidate:{key}": sum(parts.values()) for key, parts in bundle_components.items()}}
        accounting = StorageAccounting(
            steady_bytes=steady_bytes, before_bytes=before_bytes, after_bytes=steady_bytes,
            incremental_bytes=steady_bytes - before_bytes,
            peak_bytes=max(steady_bytes, sum(peak_components.values())),
            components={name: len(value) for name, value in after_files.items()}, peak_components=peak_components,
            notes=["actual files written to candidate deployment bundles, including adapter weights, router and schemas",
                   "peak: parent + temporary adapter + all staged candidates; chosen new version counted once",
                   "prior audit archives, predictions and reusable analysis caches excluded from deployment lifecycle"],
        )
        update = {"scene_id": scene_id, "before_bytes": accounting.before_bytes, "after_bytes": accounting.after_bytes,
                  "incremental_bytes": accounting.incremental_bytes, "steady_bytes": accounting.steady_bytes,
                  "peak_bytes": accounting.peak_bytes, "selected_candidate": selected,
                  "frontier_size": len(frontier)}
        audit = {"version": self.state.version, "scene_id": scene_id,
                 "evaluation_policy": self.config.evaluation_policy,
                 "all_candidates_screened_on_uniform_dev_subset": True,
                 "selected_candidate_full_dev_recheck": full_evaluation is not None,
                 "thresholds": None, "dictionary_consolidation": "optional_and_external", "frontier_size": len(frontier),
                 "compatibility": compatibility or {}, "residual_ranking": residual_ranking or {}}
        isolation_f1 = next((row["evaluation"]["new_scene_f1"] for row in rows if row["family"] == "D"), None)
        audit["shared_f1_change_vs_independent"] = {
            row["candidate_id"]: row["evaluation"]["new_scene_f1"] - isolation_f1
            for row in rows if isolation_f1 is not None and row["family"] != "D"}
        audit["old_scene_evaluation"] = "actual binding evaluated on matching split/subset; content-identical cache reuse allowed"
        audit["deployment_format"] = "portable files with actual copied adapter payloads"
        paths = write_artifacts(output_dir, candidates=candidates, frontier=frontier,
                                scene_performance={row["candidate_id"]: row["evaluation"] for row in rows},
                                storage_accounting=accounting.to_record(), routing_results=router_results or {},
                                update_cost=update, audit=audit)
        record = {"scene_id": scene_id, "selected": selected, "frontier": frontier,
                  "candidate_results": rows, "storage_accounting": accounting.to_record(), "paths": {k: str(v) for k, v in paths.items()}}
        self.history.append(record)
        return record

    def _select_group_etas(self, *, scene_id: str, groups: Mapping[str, Any], temporary_deltas: Mapping[str, Any],
                           phi_temporary: Mapping[str, Any], bank: Any, evaluator: Any) -> dict[str, float]:
        """Screen four A candidates per group, then freeze one eta for B/C."""
        shared = tuple(family for family in self.config.include_families if family in {"A", "B", "C"})
        if not groups or "A" not in shared:
            return {}
        preliminary = generate_all_group_candidates(
            groups, temporary_deltas, phi_temporary, bank, scene_id=scene_id,
            isolation_adapter="", include_families=("A",), selected_eta_by_group=None,
        )
        best: dict[str, tuple[float, int, str]] = {}
        for candidate in preliminary:
            metrics = evaluator.evaluate_deltas(
                scene_id, candidate.materialized, split="dev", subset=True,
                subset_size=self.config.screening_size,
                cache_key=f"v3|{scene_id}|{candidate.candidate_id}|{scene_id}|dev|screen|subset={self.config.screening_size}",
                tag="v3_screen",
            )
            score = f1(metrics)
            key = (score, -int(candidate.deployment_bytes), candidate.candidate_id)
            if candidate.group_id not in best or key > best[candidate.group_id]:
                best[candidate.group_id] = key
        return {group_id: float(next(candidate.parameters["eta"] for candidate in preliminary
                                     if candidate.group_id == group_id and candidate.candidate_id == row[2]))
                for group_id, row in best.items()}
