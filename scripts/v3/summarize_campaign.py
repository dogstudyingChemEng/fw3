#!/usr/bin/env python3
"""Read-only evidence report for completed SCFC-Select v3 campaigns.

Source run directories are never modified. Exact Independent-only deployment
references and reports are written under a new, empty output directory.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import pickle
import shlex
import stat
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence
from collections import Counter
from dataclasses import fields, is_dataclass

import torch
from safetensors import SafetensorError, safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scfc_select_v3.audit import OUTPUT_NAMES  # noqa: E402
from scfc_select_v3.deployment import byte_count, deployment_files, load_bundle, write_bundle  # noqa: E402
from scfc_select_v3.pareto import pareto_frontier  # noqa: E402
from scfc_select_v3.state import ParameterBinding, ParameterOrganizationState  # noqa: E402


class EvidenceError(ValueError):
    """A completed run is not yet safe to use as scientific evidence."""


def _read(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise EvidenceError(f"expected object: {path}")
    return payload


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _disk_bytes(path: Path) -> int:
    if not path.is_dir():
        raise EvidenceError(f"missing portable deployment: {path}")
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise EvidenceError(reason)


def _number(value: Any, label: str) -> float:
    _require(isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value), f"invalid {label}")
    return float(value)


def _metric_summary(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    return {key: evaluation.get(key) for key in ("evaluation_stage", "subset", "subset_size", "scene_f1",
                                                 "new_scene_f1", "macro_f1", "micro_f1", "worst_f1",
                                                 "old_scene_f1", "old_scene_delta")}


def _validate_routing(routing: Mapping[str, Any], label: str) -> None:
    _require(routing.get("status") == "complete", f"{label}: routing pending/placeholder")
    _require(routing.get("split") == "dev", f"{label}: report expects declared dev routing")
    conditions = routing.get("conditions", {})
    for name in ("prompt_free", "same_router", "same_schema_registry", "same_examples", "parameter_binding_separate"):
        _require(conditions.get(name) is True, f"{label}: routing condition missing: {name}")
    _require(routing.get("top2_policy", {}).get("uses_gold_for_selection") is False,
             f"{label}: Top-2 must not select by gold score")
    counts = set()
    for method in ("selected", "independent"):
        for mode in ("oracle", "routed_top1", "routed_top2"):
            metrics = routing.get("methods", {}).get(method, {}).get(mode, {})
            _number(metrics.get("macro_span_f1"), f"{label}/{method}/{mode}/macro")
            _number(metrics.get("micro_span", {}).get("f1"), f"{label}/{method}/{mode}/micro")
            counts.add(metrics.get("samples"))
    _require(counts == {routing.get("samples")} and routing.get("samples", 0) > 0,
             f"{label}: routing methods do not use equal sample counts")


def _hashed_source(path: Path) -> tuple[str, str]:
    data = path.read_bytes()
    return data.decode("utf-8"), hashlib.sha256(data).hexdigest()


def _signature_imports(source: str) -> tuple[set[str], set[str]]:
    """Inspect executable imports/calls, never a comment mentioning a backend."""
    tree = ast.parse(source)
    imports: dict[str, str] = {}
    calls = set()
    referenced = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                imports[alias.asname or alias.name] = f"{module}.{alias.name}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.add(node.func.id)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            referenced.add(node.id)
    legacy = {name for alias, name in imports.items() if alias in calls and name == "scfc_select_v2.signatures.SignatureBank"}
    jvp = {name for alias, name in imports.items()
           if alias in referenced and name in {"jvp_signatures.JVPSignatureBank", "scfc_select_v3.jvp_signatures.JVPSignatureBank",
                       "jvp_signatures.SignatureBank", "scfc_select_v3.jvp_signatures.SignatureBank"}}
    return legacy, jvp


def _validation_evidence(root: Path, metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve optional numerical evidence provenance and verify its file hash."""
    supplied = metadata.get("validation_evidence")
    if not isinstance(supplied, Mapping):
        path = metadata.get("validation_evidence_path") or metadata.get("evidence_path")
        expected_hash = metadata.get("validation_evidence_sha256") or metadata.get("evidence_sha256") or metadata.get("evidence_hash")
        supplied = {"path": path, "sha256": expected_hash} if path else {}
    if not supplied:
        return {"supplied": False, "hash_verified": False}
    path = Path(str(supplied.get("path", "")))
    possibilities = [path] if path.is_absolute() else [root / path, root.parent / path, Path(__file__).resolve().parents[2] / path]
    resolved = next((candidate for candidate in possibilities if candidate.is_file()), None)
    result: dict[str, Any] = {"supplied": True, "declared": dict(supplied), "hash_verified": False}
    if resolved is None:
        result["reason"] = "numerical validation evidence file missing"
        return result
    actual = hashlib.sha256(resolved.read_bytes()).hexdigest()
    result.update({"path": str(resolved.resolve()), "sha256": actual,
                   "hash_verified": bool(supplied.get("sha256")) and supplied["sha256"] == actual})
    if result["hash_verified"]:
        try:
            result["record"] = _read(resolved)
        except (OSError, ValueError):
            result["record_readable"] = False
    return result


def signature_semantics(root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    """Classify frozen run provenance without upgrading legacy measurements.

    Config alone is not proof of a backend. A future JVP declaration needs a
    matching saved implementation hash and its import in the run snapshot.
    Optional numerical audit provenance is retained, never invented.
    """
    declared = config.get("signature_backend")
    snapshot = root / "source_snapshot" / "run.py"
    result: dict[str, Any] = {
        "classification": "unknown", "method_fidelity": "unknown", "declared_backend": declared,
        "strict_jvp_claim_supported": False, "complete_method_claim_supported": False,
        "method_efficacy_established": False,
        "complete_method_claim_scope": "execution and signature provenance alone do not establish every original-method requirement or efficacy",
        "evidence": [],
    }
    if not snapshot.is_file():
        result["reason"] = "saved run.py snapshot missing; backend is not inferred from current workspace code"
        return result
    try:
        source, digest = _hashed_source(snapshot)
        legacy_imports, jvp_imports = _signature_imports(source)
    except (OSError, ValueError, SyntaxError) as error:
        result["reason"] = f"cannot inspect frozen run snapshot: {error}"
        return result
    source_hashes = config.get("source_sha256", {})
    expected_run_hash = source_hashes.get("run.py") if isinstance(source_hashes, Mapping) else None
    result["evidence"].append({"path": str(snapshot), "sha256": digest,
                               "config_sha256": expected_run_hash,
                               "config_hash_matches": digest == expected_run_hash if expected_run_hash else None})
    if expected_run_hash and digest != expected_run_hash:
        result["reason"] = "saved run.py does not match its recorded source hash"
        return result
    metadata = config.get("signature_provenance", {})
    if declared == "jvp" and isinstance(metadata, Mapping) and jvp_imports:
        source_name = str(metadata.get("source_file", ""))
        candidate = root / "source_snapshot" / source_name
        valid_source_name = source_name == Path(source_name).name and source_name.endswith(".py")
        source_matches = False
        if valid_source_name and candidate.is_file():
            _, backend_hash = _hashed_source(candidate)
            source_matches = bool(metadata.get("source_sha256")) and metadata["source_sha256"] == backend_hash
            result["evidence"].append({"path": str(candidate), "sha256": backend_hash,
                                       "declared_sha256": metadata.get("source_sha256"), "hash_matches": source_matches})
        numerical = _validation_evidence(root, metadata)
        result["numerical_validation_evidence"] = numerical
        metadata_matches = metadata.get("backend") == "jvp" and (
            metadata.get("semantics") == "strict_jvp" or metadata.get("signature_kind") == "jvp_attention_output_at_frozen_base")
        if source_matches and metadata_matches and (not numerical["supplied"] or numerical["hash_verified"]):
            result.update({"classification": "jvp", "method_fidelity": "strict_local_attention_jvp_provenance_supported",
                           "derivative_scope": "local_attention_output_at_frozen_base_inputs",
                           "end_to_end_logit_derivative": False,
                           "strict_jvp_claim_supported": True, "signature_provenance": dict(metadata),
                           "reason": "explicit local-attention JVP backend has matching saved implementation and import provenance; this is not an end-to-end logit derivative and efficacy remains a separate empirical question"})
            return result
        result["reason"] = "explicit JVP backend lacks matching implementation/semantics or supplied numerical-audit hash"
        # If both imports appear in a backend switch, do not mistake the unused
        # legacy branch for the explicitly requested but unverified JVP branch.
        return result
    if legacy_imports and (not jvp_imports or declared == "legacy_response"):
        result.update({"classification": "legacy_absolute_response", "method_fidelity": "not_strict_jvp",
                       "backend": "scfc_select_v2.signatures.SignatureBank",
                       "reason": "frozen v2 bank projects absolute post-injection attention activations; it performs no baseline subtraction or Jacobian-vector operation"})
        if declared == "jvp":
            result["declaration_conflict"] = "config declares JVP but frozen run imports and constructs only the v2 absolute-response bank"
        audit_path = root.parent / "validation" / "inherited_signature_semantics.json"
        if audit_path.is_file():
            try:
                record = _read(audit_path)
                matches = record.get("matches", [])
                nonzero = [row for row in matches if isinstance(row, Mapping) and row.get("signature_norm_for_zero_update", 0) > 0]
                result["legacy_zero_update_audit"] = {
                    "path": str(audit_path), "sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                    "source": record.get("source"), "observation": record.get("observation"),
                    "matched_modules": len(matches), "nonzero_zero_update_modules": len(nonzero),
                    "examples": nonzero[:3],
                }
            except (OSError, ValueError, TypeError):
                result["legacy_zero_update_audit"] = {"path": str(audit_path), "readable": False}
        return result
    result["reason"] = "backend not established by matching explicit configuration and frozen source provenance"
    return result


def campaign_signature_semantics(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter(run["signature_semantics"]["classification"] for run in runs)
    classification = next(iter(counts)) if len(counts) == 1 else ("mixed" if counts else "unknown")
    return {"classification": classification, "run_counts": dict(counts),
            "method_fidelity": "not_strict_jvp" if classification == "legacy_absolute_response" else
                               ("strict_local_attention_jvp_provenance_supported" if classification == "jvp" else "unresolved_or_mixed"),
            "strict_jvp_claim_supported": bool(runs) and all(run["signature_semantics"]["strict_jvp_claim_supported"] for run in runs),
            "complete_method_claim_supported": False, "method_efficacy_established": False,
            "scope": "completed execution and valid Frontier measurements are separate from strict Jacobian method fidelity and efficacy"}


def inspect_completed_run(root: Path) -> dict[str, Any]:
    """Read and validate complete evidence; no source writes or partial metrics."""
    root = root.resolve()
    summary = _read(root / "run_summary.json")
    _require(summary.get("status") == "complete", "run is incomplete")
    config = _read(root / "run_config.json")
    order = list(config.get("order", []))
    _require(order and len(set(order)) == len(order), "invalid scene order")
    _require(summary.get("order") == order, "config/summary scene orders differ")
    policy = config.get("deployment_policy")
    _require(policy in ("storage_first", "accuracy_first"), "explicit deployment policy missing")
    decisions = summary.get("decisions", [])
    _require(len(decisions) == len(order), "incomplete admission decisions")
    steps = []
    previous_after = None
    for index, scene in enumerate(order):
        directory = root / f"step{index}_{scene}"
        for name in OUTPUT_NAMES:
            _require((directory / name).is_file(), f"missing {directory.name}/{name}")
        candidates = _read(directory / "candidate_results.json")["candidates"]
        frontier = _read(directory / "pareto_frontier.json")["frontier"]
        storage = _read(directory / "storage_accounting.json")
        update = _read(directory / "update_cost.json")
        audit = _read(directory / "audit.json")
        routing = _read(directory / "routing_results.json")
        selected = decisions[index].get("selected")
        _require(decisions[index].get("scene_id") == scene and selected is not None, f"{directory.name}: selected state missing")
        ids = [row["candidate_id"] for row in candidates]
        _require(len(ids) == len(set(ids)), f"{directory.name}: duplicated candidates")
        _require(any(row["family"] == "D" for row in candidates), f"{directory.name}: formal isolation candidate missing")
        actual_frontier = {row["candidate_id"] for row in pareto_frontier(candidates)}
        _require(actual_frontier == {row["candidate_id"] for row in frontier}, f"{directory.name}: Pareto frontier inconsistent")
        selected_id = selected["candidate_id"]
        _require(selected_id in actual_frontier, f"{directory.name}: selected candidate is dominated/absent")
        _require(update.get("selected_candidate", {}).get("candidate_id") == selected_id,
                 f"{directory.name}: update/summary selected candidates differ")
        selected_candidate = next(row for row in candidates if row["candidate_id"] == selected_id)
        _require(selected_candidate["vector"] == selected["vector"], f"{directory.name}: selected vector differs across artifacts")
        full = selected.get("full_dev_evaluation")
        _require(isinstance(full, dict) and full.get("subset") is False and full.get("subset_size") is None,
                 f"{directory.name}: selected full-dev recheck absent")
        _require(full.get("evaluation_stage") == "full_dev_selected", f"{directory.name}: incorrect full-dev stage")
        _require(set(full.get("scene_f1", {})) == set(order[:index + 1]), f"{directory.name}: full-dev recheck lacks an old/new scene")
        for metric in ("macro_f1", "micro_f1", "worst_f1", "new_scene_f1"):
            _number(full.get(metric), f"{directory.name}/full/{metric}")
        for row in candidates:
            ev = row.get("evaluation", {})
            _require(ev.get("evaluation_stage") == "screen" and ev.get("subset") is True and ev.get("subset_size") == 2048,
                     f"{directory.name}: candidate screen policy differs from uniform 2048")
            _require(set(ev.get("scene_f1", {})) == set(order[:index + 1]), f"{directory.name}: candidate lacks an old/new scene")
            _number(ev.get("new_scene_f1"), f"{directory.name}/{row['candidate_id']}/F1")
            candidate_directory = (directory / "deployment" if row["candidate_id"] == selected_id else
                                   directory / "candidate_deployments" / hashlib.sha256(row["candidate_id"].encode()).hexdigest()[:20])
            _require(int(row["vector"]["deployment_bytes"]) == _disk_bytes(candidate_directory),
                     f"{directory.name}/{row['candidate_id']}: candidate B(c) differs from portable file bytes")
        after = int(storage["after_bytes"])
        before = int(storage["before_bytes"])
        measured = _disk_bytes(directory / "deployment")
        _require(int(selected["vector"]["deployment_bytes"]) == int(storage["steady_bytes"]) == after == measured,
                 f"{directory.name}: selected B(c), steady, after and actual deployment bytes differ")
        _require(after - before == int(storage["incremental_bytes"]), f"{directory.name}: incremental cost inconsistent")
        _require(sum(storage["components"].values()) == after, f"{directory.name}: component byte sum differs")
        _require(sum(storage["peak_components"].values()) == int(storage["peak_bytes"]) >= after,
                 f"{directory.name}: peak accounting inconsistent")
        if previous_after is not None:
            _require(before == previous_after, f"{directory.name}: prior deployment cost differs")
        previous_after = after
        for key in ("before_bytes", "after_bytes", "incremental_bytes", "steady_bytes", "peak_bytes"):
            _require(int(update[key]) == int(storage[key]), f"{directory.name}: update cost differs: {key}")
        _validate_routing(routing, directory.name)
        isolation = next(row for row in candidates if row["family"] == "D")
        points = []
        for row in frontier:
            vector = row["vector"]
            points.append({"candidate_id": row["candidate_id"], "family": row["family"],
                           "group_id": next(item.get("group_id") for item in candidates if item["candidate_id"] == row["candidate_id"]),
                           "vector": vector, "new_scene_screen_f1": row["evaluation"]["new_scene_f1"],
                           "bytes_delta_vs_isolation": int(vector["deployment_bytes"]) - int(isolation["vector"]["deployment_bytes"]),
                           "new_scene_screen_f1_delta_vs_isolation": row["evaluation"]["new_scene_f1"] - isolation["evaluation"]["new_scene_f1"],
                           "selected": row["candidate_id"] == selected_id})
        steps.append({"index": index, "scene_id": scene, "source": str(directory),
                      "candidate_count": len(candidates), "frontier_size": len(frontier), "frontier": points,
                      "selected_candidate_id": selected_id, "selected_family": selected["family"],
                      "selected_screen": _metric_summary(selected["evaluation"]),
                      "selected_full_dev": _metric_summary(full),
                      "isolation_screen_f1": isolation["evaluation"]["new_scene_f1"],
                      "isolation_in_frontier": isolation["candidate_id"] in actual_frontier,
                      "storage": storage, "routing": routing,
                      "compatibility": audit.get("compatibility", {}),
                      "residual_ranking": audit.get("residual_ranking", {})})
    return {"run_id": root.name, "source": str(root), "order": order, "seed": config["seed"],
            "policy": policy, "config": config, "steps": steps,
            "elapsed_seconds": summary.get("elapsed_seconds"), "validation": "passed",
            "signature_semantics": signature_semantics(root, config),
            "complete_method_claim_supported": False}


def _adapter_path(value: str, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    repo = Path(__file__).resolve().parents[2]
    for base in (repo, root):
        if (base / path).is_dir():
            return (base / path).resolve()
    raise EvidenceError(f"cannot resolve Independent adapter path: {value}")


def _verified_sha256(path: Path, expected: Any) -> str:
    _require(isinstance(expected, str) and len(expected) == 64 and
             all(c in "0123456789abcdef" for c in expected), f"invalid SHA256: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    _require(actual == expected, f"SHA256 mismatch: {path}")
    return actual


def _precision_difference(actual: float, reference: float) -> dict[str, Any]:
    return {"actual_minus_reference": actual - reference, "absolute_difference": abs(actual - reference),
            "relative_difference_to_abs_reference": abs(actual - reference) / abs(reference) if reference else None,
            "signed_relative_difference_to_reference": (actual - reference) / reference if reference else None}


def _precision_close(actual: Any, expected: float, label: str) -> None:
    _require(math.isclose(_number(actual, label), expected, rel_tol=1e-12, abs_tol=1e-15),
             f"parameter precision reference inconsistent {label}")


def parameter_precision_reference(path: Path, expected_sha256: str,
                                  runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate an explicitly pinned, descriptive reference without changing audits.

    Schema 1 covers reductions of identical float32 dense deltas only. This reads
    scalar evidence and file hashes, and never executes the embedded analysis.
    Future admissions must match its complete adapter-pair table exactly, even
    when they were not yet available at the reference's historical snapshot.
    """
    path = path.resolve()
    try:
        digest = _verified_sha256(path, expected_sha256)
        raw = path.read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == digest, "parameter precision reference changed while reading")
        record = json.loads(raw)
        _require(isinstance(record, dict), "parameter precision reference must be a JSON object")
        _require(record.get("schema_version") == 1 and
                 record.get("analysis") == "parameter_similarity_precision_reference" and
                 record.get("status") == "completed_with_documented_float32_sensitivity",
                 "unsupported parameter precision reference schema/status")
        target = ("Cosine of identical CPU float32 dense LoRA deltas produced by the production adapter_deltas path, "
                  "concatenating the sorted common module keys. The float64 reference changes reduction precision only; "
                  "it does not redensify LoRA factors in double precision.")
        _require(record.get("mathematical_target") == target, "unsupported parameter precision reference scope")
        environment = record["environment"]
        _require(environment["torch_cuda_initialized_at_start"] is False and
                 environment["torch_cuda_initialized_at_end"] is False, "parameter precision reference is not CPU-only")
        script = record["analysis_script"]
        _require(hashlib.sha256(script["source_text"].encode("utf-8")).hexdigest() == script["sha256"],
                 "parameter precision reference analysis script hash mismatch")
        inputs = record["inputs"]
        scenes = set(inputs)
        _require(len(scenes) >= 2 and bool(runs), "parameter precision reference lacks scene/run coverage")
        for scene, source in inputs.items():
            adapter = Path(source["adapter_dir"]).resolve()
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                item = source["source_files"][name]
                _require(Path(item["path"]).resolve() == adapter / name, f"{scene}: adapter source path mismatch")
                _verified_sha256(adapter / name, item["sha256"])
                _require((adapter / name).stat().st_size == item["size_bytes"], f"{scene}: adapter size mismatch")
        repo = Path(__file__).resolve().parents[2]
        code = record["production_code_sha256"]
        # Only the compatibility implementation is required to match each run's
        # frozen v3 source; unrelated run.py revisions can legitimately differ.
        verified_code = {}
        for name in ("scfc_select_v3/compatibility.py", "scfc_select_v2/lora_io.py",
                     "scfc_lora/shared_baseline.py", "scfc_lora/parameter_ops.py", "scfc_lora/lora_composition.py"):
            source_path = repo / name
            verified_code[str(source_path)] = _verified_sha256(source_path, code[str(source_path)])
        compatibility_hash = code[str(repo / "scfc_select_v3/compatibility.py")]
        for run in runs:
            root, config = Path(run["source"]), run["config"]
            _require(set(run["order"]) == scenes, f"{root.name}: precision reference scene scope mismatch")
            _verified_sha256(root / "run_config.json", record["run_config_sha256"][str(root / "run_config.json")])
            _require(config["cpu_threads"] == environment["torch_threads_production_and_densification"],
                     f"{root.name}: parameter precision CPU reduction configuration differs")
            snapshot = root / "source_snapshot" / "compatibility.py"
            _verified_sha256(snapshot, compatibility_hash)
            _require(config["source_sha256"]["compatibility.py"] == compatibility_hash and
                     record["production_compatibility_snapshot_checks"][str(snapshot)]["sha256"] == compatibility_hash,
                     f"{root.name}: compatibility snapshot provenance mismatch")
            for scene in scenes:
                _require(_adapter_path(config["temp_adapters"][scene], root).resolve() ==
                         Path(inputs[scene]["adapter_dir"]).resolve(), f"{root.name}/{scene}: wrong adapter source")

        pairs: dict[frozenset[str], dict[str, Any]] = {}
        for item in record["pairs"]:
            pair = frozenset(item["pair"])
            _require(len(item["pair"]) == len(pair) == 2 and pair <= scenes and pair not in pairs,
                     "parameter precision reference has invalid/duplicate scene pair")
            _require(item["source_adapters"] == {scene: inputs[scene] for scene in pair},
                     "parameter precision pair adapter provenance mismatch")
            production = _number(item["production_float32"]["cosine"], "production cosine")
            reference = item["reference_float64_module_streaming"]
            independent = item["independent_float64_numpy_chunked"]
            values = [production, _number(reference["cosine"], "reference cosine"),
                      _number(independent["cosine"], "independent cosine")]
            _require(all(-1 <= value <= 1 for value in values), "parameter precision cosine outside [-1, 1]")
            modules = item["modules"]
            _require(modules and len(modules) == item["module_count"] and
                     len({module["module"] for module in modules}) == len(modules) and
                     all(type(module["dimension"]) is int and module["dimension"] > 0 and
                         all(type(size) is int and size > 0 for size in module["shape"]) and
                         math.prod(module["shape"]) == module["dimension"] for module in modules) and
                     sum(module["dimension"] for module in modules) == item["dimension"],
                     "parameter precision module dimensions inconsistent")
            for stats, module_key in ((reference, "torch_float64"), (independent, "numpy_chunked_float64")):
                for component in ("dot", "norm_squared_a", "norm_squared_b"):
                    total = math.fsum(_number(module[module_key][component], component) for module in modules)
                    _precision_close(stats[component], total, component)
                _require(stats["norm_squared_a"] > 0 and stats["norm_squared_b"] > 0,
                         "parameter precision reference requires positive norms")
                for suffix in ("a", "b"):
                    _precision_close(stats[f"norm_{suffix}"], math.sqrt(stats[f"norm_squared_{suffix}"]), "norm")
                denominator = stats["norm_a"] * stats["norm_b"]
                _precision_close(stats["denominator"], denominator, "denominator")
                _precision_close(stats["cosine"], stats["dot"] / denominator, "cosine")
            check = item["independent_sum_validation"]
            unit = 2.0 ** -53
            chunk_size = independent["chunk_elements"]
            _require(type(chunk_size) is int and chunk_size > 0 and
                     type(independent["chunks_total"]) is int and
                     independent["chunks_total"] == sum((module["dimension"] + chunk_size - 1) // chunk_size for module in modules),
                     "parameter precision independent chunk dimensions inconsistent")
            dimensions = (max(module["dimension"] for module in modules) + len(modules),
                          chunk_size + independent["chunks_total"])
            _require(all(isinstance(n, int) and 0 < n * unit < 1 for n in dimensions), "invalid reduction dimensions")
            factor = sum(n * unit / (1 - n * unit) for n in dimensions) + 8 * unit
            _precision_close(check["unit_roundoff"], unit, "unit roundoff")
            _precision_close(check["bound_factor"], factor, "dimension-derived bound factor")
            for component in ("dot", "norm_squared_a", "norm_squared_b"):
                scale = _number(independent["sum_absolute_products"] if component == "dot" else independent[component], component)
                difference = abs(reference[component] - independent[component])
                bound = factor * scale
                declared = check["components"][component]
                _precision_close(declared["absolute_difference"], difference, "independent component difference")
                _precision_close(declared["conservative_forward_error_bound"], bound, "independent component bound")
                _require(scale >= abs(independent[component]) and difference <= bound and declared["within_bound"] is True,
                         "parameter precision independent component cross-check failed")
            _require(check["passed"] is True, "parameter precision independent cross-check failed")
            difference = _precision_difference(production, values[1])
            _require(item["production_vs_reference"]["cosine"] == difference and
                     item["reference_vs_independent"]["cosine"] == _precision_difference(values[1], values[2]),
                     "parameter precision cosine differences inconsistent")
            pairs[pair] = {"pair": item["pair"], "dimension": item["dimension"], "production_float32": production,
                           "reference_float64": values[1], "independent_float64": values[2], "difference": difference,
                           "independent_absolute_difference": abs(values[1] - values[2]), "run_occurrences": []}
        _require(set(pairs) == {frozenset(pair) for pair in combinations(scenes, 2)} and
                 record["pair_count"] == len(pairs), "parameter precision reference pair coverage incomplete")

        rankings = {}
        for scene in sorted(scenes):
            rows = {other: pairs[frozenset((scene, other))] for other in scenes - {scene}}
            original = sorted(rows, key=lambda name: (-rows[name]["production_float32"], name))
            reference = sorted(rows, key=lambda name: (-rows[name]["reference_float64"], name))
            declared = record["all_target_seed_rankings"][scene]
            _require(declared["production_rank_descending"] == original and declared["reference_rank_descending"] == reference and
                     declared["ranking_changed"] is (original != reference), "parameter precision ranking declaration inconsistent")
            rankings[scene] = {"production_rank_descending": original, "reference_rank_descending": reference,
                               "ranking_changed": original != reference}
        for pair in pairs.values():
            left, right = pair["pair"]
            pair["rank_checks"] = {
                target: {"seed_scene": seed,
                         "production_rank": rankings[target]["production_rank_descending"].index(seed) + 1,
                         "reference_rank": rankings[target]["reference_rank_descending"].index(seed) + 1,
                         "target_ranking_changed": rankings[target]["ranking_changed"]}
                for target, seed in ((left, right), (right, left))}
        group_rankings = []
        for run in runs:
            for step in run["steps"]:
                groups = step["compatibility"]
                checked = {}
                for group_id, group in groups.items():
                    seed = group["seed_scene"]
                    _require(seed in run["order"][:step["index"]], "parameter precision group seed is not an earlier scene")
                    pair = pairs[frozenset((step["scene_id"], seed))]
                    _require(_number(group["parameter_space_similarity"], "recorded parameter similarity") == pair["production_float32"],
                             f"{run['run_id']}/{step['scene_id']}/{group_id}: original parameter_space_similarity mismatch")
                    occurrence = {"run_id": run["run_id"], "source": step["source"], "group_id": group_id,
                                  "target_scene": step["scene_id"], "seed_scene": seed, "exact_production_match": True}
                    pair["run_occurrences"].append(occurrence)
                    checked[group_id] = pair
                if checked:
                    original = sorted(checked, key=lambda name: (-checked[name]["production_float32"], name))
                    reference = sorted(checked, key=lambda name: (-checked[name]["reference_float64"], name))
                    group_rankings.append({"run_id": run["run_id"], "source": step["source"],
                                           "production_groups_descending": original, "reference_groups_descending": reference,
                                           "ranking_changed": original != reference})
        # Historical evidence is frozen; later steps are checked above against
        # the complete pair table rather than required to exist in this snapshot.
        for source, source_hash in record["historical_input_snapshot_sha256"].items():
            _verified_sha256(Path(source), source_hash)
        _require(any(pair["run_occurrences"] for pair in pairs.values()), "parameter precision reference has no matching observations")
        return {"path": str(path), "sha256": digest, "hash_verified": True, "schema_version": 1,
                "mathematical_target": target, "reference_algorithm": record["reference_algorithm"],
                "independent_reference_algorithm": record["independent_reference_algorithm"],
                "analysis_script_sha256": script["sha256"], "inputs": inputs,
                "recorded_production_code_sha256": code, "verified_production_code_sha256": verified_code,
                "run_config_sha256": record["run_config_sha256"],
                "pairs": list(pairs.values()), "all_target_seed_rankings": rankings, "current_group_rankings": group_rankings,
                "any_ranking_changed": any(row["ranking_changed"] for row in [*rankings.values(), *group_rankings]),
                "scope": "descriptive only; original compatibility, selected candidates, F1, bytes and Frontiers are unchanged",
                "limitations": record["limitations"]}
    except (KeyError, TypeError, AttributeError, OSError, ValueError, ArithmeticError) as error:
        raise EvidenceError(f"invalid parameter precision reference: {error}") from error


def add_independent_reference(run: dict[str, Any], output: Path) -> None:
    final = run["steps"][-1]
    final_dir = Path(final["source"]) / "deployment"
    state, router = load_bundle(final_dir)
    adapters = run["config"].get("temp_adapters", {})
    _require(set(state.bindings) <= set(adapters), "run_config lacks Independent adapter sources")
    reference = ParameterOrganizationState(schema_registry=state.schema_registry, version=state.version)
    independent_tensor_bytes: Counter[str] = Counter()
    for scene, binding in sorted(state.bindings.items()):
        path = _adapter_path(adapters[scene], Path(run["source"]))
        reference.bind(ParameterBinding(scene, "D", full_adapter=str(path), schema_id=binding.schema_id))
        with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensor = handle.get_tensor(key)
                independent_tensor_bytes[str(tensor.dtype)] += tensor.numel() * tensor.element_size()
    key = hashlib.sha256(run["source"].encode()).hexdigest()[:10]
    directory = output / "independent_references" / f"{run['run_id']}_{key}"
    files = deployment_files(reference, router=router, schemas=state.schema_registry)
    measured = write_bundle(directory, files)
    independent_bytes = byte_count(files)
    _require(independent_bytes == _disk_bytes(directory), "Independent reference measurement mismatch")
    selected_bytes = final["storage"]["steady_bytes"]
    run["independent_reference"] = {
        "deployment_path": str(directory), "steady_bytes": independent_bytes, "components": measured,
        "same_router": True, "same_schema_registry": True, "same_version": True,
        "selected_minus_independent_bytes": selected_bytes - independent_bytes,
        "bytes_saved": independent_bytes - selected_bytes,
        "storage_saving_fraction": (independent_bytes - selected_bytes) / independent_bytes if independent_bytes else 0.0,
        "full_dev_f1": None,
        "performance_comparison_source": "matched dev routing subset; full-dev Independent was not separately evaluated by report writer",
        "independent_tensor_payload_bytes_by_dtype": dict(independent_tensor_bytes),
        "precision_scope": "Independent and D preserve original adapter serialization; shared v2 tensors use BF16. Storage differences reflect both organization and representation precision, not sharing alone.",
    }
    run["final"] = {"steady_bytes": selected_bytes, "peak_bytes": final["storage"]["peak_bytes"],
                    "full_dev": final["selected_full_dev"],
                    "screen": final["selected_screen"],
                    "bindings": {scene: {"family": binding.family, "group_id": binding.group_id,
                                          "schema_id": binding.schema_id} for scene, binding in sorted(state.bindings.items())},
                    "routing": final["routing"]}
    shared_tensor_bytes: Counter[str] = Counter()
    def count(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            shared_tensor_bytes[str(item.dtype)] += item.numel() * item.element_size()
        elif isinstance(item, Mapping):
            for value in item.values():
                count(value)
        elif isinstance(item, (list, tuple)):
            for value in item:
                count(value)
        elif is_dataclass(item):
            for field in fields(item):
                count(getattr(item, field.name))
    count({"groups": state.groups, "bindings": state.bindings})
    run["final"]["shared_tensor_payload_bytes_by_dtype"] = dict(shared_tensor_bytes)


def order_comparisons(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    comparisons = []
    for left, right in combinations(runs, 2):
        left_sig, right_sig = left.get("signature_semantics", {}), right.get("signature_semantics", {})
        if left_sig.get("classification") != right_sig.get("classification"):
            continue
        if left_sig.get("classification") in (None, "unknown"):
            continue
        if left_sig.get("classification") == "jvp" and (
                left_sig.get("signature_provenance", {}).get("source_sha256") !=
                right_sig.get("signature_provenance", {}).get("source_sha256")):
            continue
        if left["policy"] != right["policy"] or left["seed"] != right["seed"]:
            continue
        if set(left["order"]) != set(right["order"]) or left["order"] == right["order"]:
            continue
        lf, rf = left["final"], right["final"]
        scenes = sorted(set(left["order"]))
        full_deltas = {scene: rf["full_dev"]["scene_f1"][scene] - lf["full_dev"]["scene_f1"][scene] for scene in scenes}
        comparisons.append({"left": left["run_id"], "right": right["run_id"], "policy": left["policy"],
                            "seed": left["seed"], "signature_semantics": left_sig["classification"],
                            "signature_semantics_controlled": True, "right_minus_left_steady_bytes": rf["steady_bytes"] - lf["steady_bytes"],
                            "right_minus_left_full_dev_scene_f1": full_deltas,
                            "binding_changes": {scene: {"left": lf["bindings"][scene], "right": rf["bindings"][scene]}
                                                for scene in scenes if lf["bindings"][scene] != rf["bindings"][scene]},
                            "observed_order_effect": bool(lf["bindings"] != rf["bindings"] or lf["steady_bytes"] != rf["steady_bytes"]
                                                          or any(value != 0.0 for value in full_deltas.values())),
                            "scope": "one measured seed and the evaluated admission orders, not a claim over every possible order"})
    return comparisons


def research_answers(runs: Sequence[Mapping[str, Any]], comparisons: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scene_evidence = []
    for run in runs:
        for step in run["steps"]:
            scene_evidence.append({"run_id": run["run_id"], "policy": run["policy"], "scene": step["scene_id"],
                                   "selected_family": step["selected_family"], "isolation_in_frontier": step["isolation_in_frontier"],
                                   "selected_full_dev_scene_f1": step["selected_full_dev"]["new_scene_f1"],
                                   "shared_frontier": [p for p in step["frontier"] if p["family"] in ("A", "B", "C")],
                                   "residual_frontier": [p for p in step["frontier"] if p["family"] in ("B", "C")],
                                   "source": step["source"]})
    return {
        "1_sharing": {"answer": "共享候选是否值得采用由逐场景 Frontier 与明确业务偏好决定；共享点非支配不等于其准确率对业务足够。", "evidence": scene_evidence},
        "2_residuals": {"answer": "B/C 只在实测 Frontier 上保留时提供残差折中证据；不能由参数相似度宣称某场景必需残差。",
                        "evidence": [row for row in scene_evidence if row["residual_frontier"]]},
        "3_isolation": {"answer": "D 是正式候选。下表列出 D 留在 Frontier 或被明确策略选中的场景；首场景没有已有共享组，单独保存不能解释为场景不兼容。",
                        "evidence": [row for row in scene_evidence if row["isolation_in_frontier"] or row["selected_family"] == "D"]},
        "4_tradeoff": {"answer": "没有脱离业务偏好的唯一最优点。storage_first 优先字节；accuracy_first 优先最差场景 F1，再看 Micro F1。完整 Frontier 保存在每个接入步骤。",
                       "evidence": [{"run_id": run["run_id"], "policy": run["policy"], "final": run["final"]} for run in runs]},
        "5_overheads": {"answer": "对照相同 router、Schema 与版本号的全独立部署包；bytes_saved>0 才表示实际稳定部署节省。F1 差异用相同 routing dev 子集比较，选中完整 dev 指标另列。",
                        "evidence": [{"run_id": run["run_id"], **run["independent_reference"]} for run in runs]},
        "6_order": {"answer": "以下比较固定同一 seed、同一部署偏好与已确认的同一签名语义。签名来源未知或实现变化的运行不用于单独归因顺序影响；空表表示证据尚不足。",
                    "evidence": list(comparisons)},
    }


def _f(value: Any) -> str:
    return "未测" if value is None else f"{float(value):.6f}"


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _cache_inventory(roots: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Metadata only: no tensor deserialization or file-content scan."""
    inventory = {}

    def fail(error: OSError) -> None:
        raise EvidenceError(f"cannot inventory auxiliary cache: {error}") from error

    for root in roots:
        _require(root.is_dir(), f"declared auxiliary cache missing: {root}")
        for directory, directories, files in os.walk(root, followlinks=False, onerror=fail):
            for path in [Path(directory), *(Path(directory) / name for name in directories + files)]:
                info = path.lstat()
                _require(stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode),
                         f"unsupported symlink or special file in auxiliary cache: {path}")
                inventory[str(path)] = {"kind": "file" if stat.S_ISREG(info.st_mode) else "directory",
                                        "size_bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
                                        "ctime_ns": info.st_ctime_ns, "device": info.st_dev, "inode": info.st_ino}
    return dict(sorted(inventory.items()))


def auxiliary_cache_storage(runs: Sequence[Mapping[str, Any]], output: Path) -> dict[str, Any]:
    """Post-completion footprint of declared shared caches, never a peak."""
    started = datetime.now(timezone.utc).isoformat()
    declarations: dict[Path, dict[str, Any]] = {}
    projections: dict[Path, Mapping[str, Any]] = {}
    repo = Path(__file__).resolve().parents[2]
    for run in runs:
        config = run["config"]
        for kind, value in (("signature", config.get("signature_cache_root")),
                            ("projection", config.get("signature_provenance", {}).get("projection_precomputation"))):
            if value is None:
                continue
            supplied = value["path"] if kind == "projection" else value
            _require(isinstance(supplied, str) and bool(supplied), "invalid declared auxiliary cache path")
            path = Path(supplied)
            if not path.is_absolute():
                path = next((base / path for base in (repo, Path(run["source"])) if (base / path).is_dir()), repo / path)
            path = path.resolve()
            _require(path.is_dir(), f"declared auxiliary cache missing: {path}")
            _require(not output.is_relative_to(path) and
                     not any(Path(item["source"]).is_relative_to(path) for item in runs),
                     f"auxiliary cache directory includes report or run audit files: {path}")
            declaration = declarations.setdefault(path, {"consumer_runs": set(), "kinds": set()})
            declaration["consumer_runs"].add(run["run_id"])
            declaration["kinds"].add(kind)
            if kind == "projection":
                if path in projections:
                    _require(all(projections[path][key] == value[key] for key in ("manifest_sha256", "actual_serialized_bytes")),
                             f"conflicting projection cache declarations: {path}")
                projections[path] = value
    _require(not any(left != right and left.is_relative_to(right) for left in projections for right in projections),
             "overlapping projection cache declarations")
    # Collapse nested declarations as well as repeated/shared resolved paths.
    roots = sorted(path for path in declarations if not any(path != other and path.is_relative_to(other) for other in declarations))
    before = _cache_inventory(roots)
    files = {path: item for path, item in before.items() if item["kind"] == "file"}
    for path in declarations:
        _require(any(Path(name).is_relative_to(path) for name in files), f"declared auxiliary cache is empty: {path}")
    projection_records = []
    for path, declared in sorted(projections.items()):
        manifest_hash = _verified_sha256(path / "manifest.json", declared["manifest_sha256"])
        measured = sum(item["size_bytes"] for name, item in files.items() if Path(name).is_relative_to(path))
        _require(measured == declared["actual_serialized_bytes"], f"projection cache actual bytes differ from declaration: {path}")
        projection_records.append({"path": str(path), "manifest_sha256": manifest_hash,
                                   "actual_serialized_bytes": measured,
                                   "consumer_runs": sorted(declarations[path]["consumer_runs"])})
    _require(before == _cache_inventory(roots), "auxiliary cache directory listing or file metadata changed during snapshot")
    categories = ("jvp_signatures", "projections", "other_cache_files")
    groups = []
    for root in roots:
        evidence = []
        for name, info in files.items():
            path = Path(name)
            if path.is_relative_to(root):
                kind = ("projections" if any(path.is_relative_to(projection) for projection in projections) else
                        "jvp_signatures" if path.match("jvp_*.pt") else "other_cache_files")
                evidence.append({"path": name, **info, "category": kind})
        parts = {kind: {"file_count": sum(item["category"] == kind for item in evidence),
                        "actual_serialized_bytes": sum(item["size_bytes"] for item in evidence if item["category"] == kind)}
                 for kind in categories}
        members = [path for path in declarations if path.is_relative_to(root)]
        groups.append({"path": str(root), "consumer_runs": sorted(set().union(*(declarations[path]["consumer_runs"] for path in members))),
                       "declared_paths": [{"path": str(path), "kinds": sorted(declarations[path]["kinds"]),
                                           "consumer_runs": sorted(declarations[path]["consumer_runs"])} for path in sorted(members)],
                       **parts, "file_count": len(evidence), "actual_serialized_bytes": sum(item["size_bytes"] for item in evidence),
                       "files": evidence})
    return {"snapshot_started_utc": started, "snapshot_finished_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "post-completion auxiliary footprint; not minimum required storage, admission-time usage, or measured historical peak",
            "accounting": "sum of st_size of regular files, deduplicated by resolved path; not allocated filesystem blocks",
            "directory_listing_and_metadata_stable": True,
            "inventory_sha256": hashlib.sha256(json.dumps(before, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "directories": [{"path": path, **item} for path, item in before.items() if item["kind"] == "directory"],
            "caches": groups, "projection_caches": projection_records,
            "totals": {**{kind: {"file_count": sum(group[kind]["file_count"] for group in groups),
                                  "actual_serialized_bytes": sum(group[kind]["actual_serialized_bytes"] for group in groups)}
                           for kind in categories},
                       "file_count": len(files), "actual_serialized_bytes": sum(item["size_bytes"] for item in files.values())},
            "deployment_metrics_modified": False, "prediction_audit_files_included": False}


def _render_auxiliary_cache_storage(snapshot: Mapping[str, Any]) -> list[str]:
    lines = ["", "## 完成后辅助缓存占用", "",
             f"快照时间（UTC）：{snapshot['snapshot_started_utc']} 至 {snapshot['snapshot_finished_utc']}；目录清单与文件元数据前后稳定，按实际路径去重。这里只统计配置声明缓存目录内现存的可复用/预计算文件，不代表最小必需量、各次接入时占用或历史峰值；不能称为 measured peak。", "",
             "| 共享目录 | 使用运行 | JVP 文件数 | JVP 字节 | Projection 字节 | 其他缓存字节 | 去重合计字节 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for cache in snapshot["caches"]:
        lines.append(f"| {_cell(cache['path'])} | {_cell(', '.join(cache['consumer_runs']))} | {cache['jvp_signatures']['file_count']} | {cache['jvp_signatures']['actual_serialized_bytes']} | {cache['projections']['actual_serialized_bytes']} | {cache['other_cache_files']['actual_serialized_bytes']} | {cache['actual_serialized_bytes']} |")
    lines.extend(["", f"辅助缓存去重合计：{snapshot['totals']['actual_serialized_bytes']:,} 字节。Projection 已包含在该合计中，不与旧配置中的 optional_projection_caches 重复相加。逐文件路径、类别、大小及时间戳证据见 campaign_report.json。", "",
                  "该完成后辅助占用独立于 Steady、已声明的 deployment-lifecycle Peak、候选向量与 Pareto 判定；不包含运行目录里的预测及审计文件，不改写任何部署指标。", ""])
    return lines


def _render_parameter_precision(reference: Mapping[str, Any]) -> list[str]:
    lines = ["", "## 参数相似度精度参考（描述性补充）", "",
             f"显式参考：`{reference['path']}`；SHA256 `{reference['sha256']}`（已核验）。原始 compatibility 中的 float32 描述量保留，下表另列同一 dense 向量的 float64 参考。", "",
             "这是大向量 float32 点积/范数归约的精度敏感性，不能笼统视为一般噪声。参考先沿用原始 CPU float32 LoRA dense 转换，再以 float64 分模块归约，并用独立 NumPy 分块归约复核；没有用 float64 重新计算 LoRA 因子乘积。", "",
             "| 场景对 | 原 float32 | 同一 dense 的 float64 参考 | 原值−参考 | 相对差异（以参考绝对值为分母） | NumPy 复核绝对差 | 已匹配 group 数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for pair in reference["pairs"]:
        difference = pair["difference"]
        relative = difference["relative_difference_to_abs_reference"]
        percent = "参考为零，不定义" if relative is None else f"{relative:.4%}"
        lines.append(f"| {_cell(' / '.join(pair['pair']))} | {pair['production_float32']:.9f} | {pair['reference_float64']:.9f} | {difference['actual_minus_reference']:+.9f} | {percent} | {pair['independent_absolute_difference']:.3e} | {len(pair['run_occurrences'])} |")
    changed = reference["any_ranking_changed"]
    lines.extend(["", f"排序复核：全部冻结种子比较与当前已完成步骤的 group 排序{'存在变化，详见 JSON；不能宣称排序不变' if changed else '均未改变'}。逐场景的双排序及逐 group 原值匹配记录保存在 campaign_report.json。未在接入中出现的场景对仅为描述性参考，不新增部署候选。", "",
                  "参数相似度仅作描述性比较，不进入 Pareto 接受判定；本补充未改变原始选中候选、F1、部署 bytes 或任何 Frontier，也不改写原审计。来源限定于已核验的冻结 Adapter 与对应 run 配置，不能外推为跨训练 seed 的统计结论。", ""])
    return lines


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# SCFC-Select v3 实测报告", "", f"执行/产物状态：{report['status']}；有效完成运行：{len(report['runs'])}。", "",
             "所有候选以每场景确定性 2048 dev 子集筛选（不足 2048 使用全部）；完整 Frontier 基于该筛选政策。仅策略选中的参数组织做完整 dev 复核。路由比较使用同一 dev 子集，不将其标为完整 dev 或 test。", "",
             "以下数值均来自通过产物一致性校验的完成运行。旧运行、候选结果与原始审计文件均未改写。", "",
             "## 完成运行与独立部署对照", "",
             "| Run | 顺序 | 偏好 | Steady 字节 | 独立对照字节 | 节省字节 | 最终完整 dev Macro | Micro | Worst |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    auxiliary = report.get("optional_projection_caches", [])
    if auxiliary and not report.get("auxiliary_cache_storage"):
        total = sum(row["actual_serialized_bytes"] for row in auxiliary)
        lines[8:8] = [f"部署表中的 Steady/Peak 计量部署文件及更新暂存版本。另有 {len(auxiliary)} 份可选投影分析缓存，按实际路径去重共 {total:,} 字节；该更新端缓存不进入推理部署 B(c)，也未包含在部署生命周期 Peak 中，应另外计入所需磁盘空间。这里不把 Peak 称为包含所有实验文件的磁盘峰值。", ""]
    for run in report["runs"]:
        final, reference = run["final"], run["independent_reference"]
        full = final["full_dev"]
        lines.append(f"| {run['run_id']} | {' → '.join(run['order'])} | {run['policy']} | {final['steady_bytes']} | {reference['steady_bytes']} | {reference['bytes_saved']} | {_f(full['macro_f1'])} | {_f(full['micro_f1'])} | {_f(full['worst_f1'])} |")
    signature_info = report["signature_semantics"]
    limitation = ["", "## 函数响应语义与结论边界", "",
                  f"签名来源分类：`{signature_info['classification']}`；完整方法已验证声明：`false`。执行完成和产物校验不等于严格 Jacobian 方法已得到验证。", ""]
    if signature_info["run_counts"].get("legacy_absolute_response"):
        limitation.append("这些标记为 legacy_absolute_response 的实测 Frontier 检验的是继承 v2 的绝对注意力响应拟合。该路径没有减去零更新基线，也没有计算 Jacobian-vector product（JVP），因此不能据此建立严格 Jacobian 方法的有效性结论。响应相似度高可能包含共同基线贡献，不能作为共享成功的证据；共享收益仍须依据实际抽取 F1 与部署字节判断。")
    if signature_info["run_counts"].get("unknown") or not report["runs"]:
        limitation.append("unknown 表示已保存的配置/代码证据不足；报告不会从当前工作区代码或单独的 jvp 配置名称推断历史运行使用了严格 JVP。")
    if signature_info["run_counts"].get("jvp"):
        limitation.append("标记为 jvp 的运行具有显式 backend、保存的实现哈希和导入来源证据；具体数值验证文件及其哈希另列。其导数作用域为冻结基座输入处的局部 attention 输出，不声称它是端到端 logit 导数。实现来源确认不替代方法有效性对照实验。")
    limitation.extend(["", "| Run | 签名分类 | 方法语义 | 严格 JVP 来源支持 |", "|---|---|---|---|"])
    audit_notes = []
    for run in report["runs"]:
        semantics = run["signature_semantics"]
        limitation.append(f"| {_cell(run['run_id'])} | {semantics['classification']} | {semantics['method_fidelity']} | {semantics['strict_jvp_claim_supported']} |")
        zero_audit = semantics.get("legacy_zero_update_audit", {})
        if zero_audit.get("nonzero_zero_update_modules"):
            audit_notes.append(f"- {_cell(run['run_id'])} 零更新审计：`{zero_audit['path']}`（SHA256 `{zero_audit['sha256']}`），{zero_audit['nonzero_zero_update_modules']} 个模块的零更新响应非零。")
    if audit_notes:
        limitation.extend(["", *audit_notes])
    # Put the method-fidelity caveat before the first results table, rather
    # than letting execution-complete status imply the intended math was run.
    insertion = lines.index("## 完成运行与独立部署对照")
    lines[insertion:insertion] = limitation + [""]
    if report.get("parameter_precision_reference"):
        lines.extend(_render_parameter_precision(report["parameter_precision_reference"]))
    if report.get("auxiliary_cache_storage"):
        lines.extend(_render_auxiliary_cache_storage(report["auxiliary_cache_storage"]))
    labels = [("1_sharing", "1. 哪些场景适合共享？"), ("2_residuals", "2. 哪些场景需要残差？"),
              ("3_isolation", "3. 哪些场景应独立保存？"), ("4_tradeoff", "4. 哪种组织方式提供最好的折中？"),
              ("5_overheads", "5. 共享收益是否抵消管理成本？"), ("6_order", "6. 场景接入顺序是否影响结果？")]
    for key, title in labels:
        lines.extend(["", f"## {title}", "", report["research_answers"][key]["answer"], ""])
        if key in ("1_sharing", "2_residuals", "3_isolation"):
            lines.extend(["| Run | 场景 | 选中 family | 选中完整 dev 场景 F1 | 相关 Frontier 候选 |", "|---|---|---|---:|---|"])
            for row in report["research_answers"][key]["evidence"]:
                points = row["residual_frontier"] if key == "2_residuals" else row["shared_frontier"]
                names = "; ".join(f"{p['candidate_id']} ({p['vector']['deployment_bytes']} B, screen F1={_f(p['new_scene_screen_f1'])})" for p in points) or "无共享非支配点"
                if key == "3_isolation":
                    names = f"D 在 Frontier：{row['isolation_in_frontier']}；" + names
                lines.append(f"| {row['run_id']} | {row['scene']} | {row['selected_family']} | {_f(row['selected_full_dev_scene_f1'])} | {_cell(names)} |")
        elif key == "4_tradeoff":
            lines.append("每步所有非支配点及其实际字节、场景 F1、Macro/Micro/Worst 见下方完整表与 campaign_report.json。不同父状态的候选集均有明确来源。")
        elif key == "5_overheads":
            lines.append("精度范围：D 与 Independent 保留原始 Adapter 序列化；共享基、系数与残差沿用 v2 的 BF16 表示。因此字节差异同时包含参数组织与表示精度的贡献，不能全部归因于跨场景共享。")
            for run in report["runs"]:
                reference = run["independent_reference"]
                lines.append(f"- {run['run_id']}：实际稳定部署节省 {reference['bytes_saved']} 字节；独立参考包位于 `{reference['deployment_path']}`。选中组织与独立对照使用相同 router、Schema 和版本号。")
        else:
            if not report["order_comparisons"]:
                lines.append("尚无满足相同 seed/偏好且不同顺序的有效完成运行对，不能回答顺序影响。")
            for row in report["order_comparisons"]:
                deltas = ", ".join(f"{scene}: {delta:+.6f}" for scene, delta in row["right_minus_left_full_dev_scene_f1"].items())
                lines.append(f"- {row['left']} → {row['right']}（{row['policy']}）：观察到顺序差异={row['observed_order_effect']}；字节差 {row['right_minus_left_steady_bytes']:+d}；完整 dev 场景 F1 差：{deltas}。绑定变化：{json.dumps(row['binding_changes'], ensure_ascii=False)}")
    lines.extend(["", "## 各步完整 Frontier（screen 政策）", "",
                  "| Run / 场景 | 候选 | 选中 | Bytes | 新场景 F1 | Macro | Micro | Worst | 相对 D 字节差 | 相对 D 场景 F1 差 |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for run in report["runs"]:
        for step in run["steps"]:
            for point in step["frontier"]:
                vector = point["vector"]
                lines.append(f"| {run['run_id']} / {step['scene_id']} | {_cell(point['candidate_id'])} | {point['selected']} | {vector['deployment_bytes']} | {_f(point['new_scene_screen_f1'])} | {_f(vector['macro_f1'])} | {_f(vector['micro_f1'])} | {_f(vector['worst_f1'])} | {point['bytes_delta_vs_isolation']:+d} | {point['new_scene_screen_f1_delta_vs_isolation']:+.6f} |")
    lines.extend(["", "## 接入成本与完整 dev 旧场景变化", "",
                  "| Run / 场景 | Before | After=Steady | Incremental | Peak | Full-dev 旧场景 F1 / 变化 |",
                  "|---|---:|---:|---:|---:|---|"])
    for run in report["runs"]:
        for step in run["steps"]:
            cost, full = step["storage"], step["selected_full_dev"]
            values = "; ".join(f"{scene}: {_f(score)} ({full['old_scene_delta'].get(scene, 0):+.6f})" for scene, score in full["old_scene_f1"].items()) or "首次接入，无旧场景"
            lines.append(f"| {run['run_id']} / {step['scene_id']} | {cost['before_bytes']} | {cost['after_bytes']} | {cost['incremental_bytes']:+d} | {cost['peak_bytes']} | {values} |")
    lines.extend(["", "## 最终路由对照（同一 dev 子集）", "",
                  "| Run | 方法 | 路由模式 | Macro F1 | Micro F1 | 路由准确率 | 样本数 |",
                  "|---|---|---|---:|---:|---:|---:|"])
    for run in report["runs"]:
        for method, modes in run["final"]["routing"]["methods"].items():
            for mode, metrics in modes.items():
                lines.append(f"| {run['run_id']} | {method} | {mode} | {_f(metrics['macro_span_f1'])} | {_f(metrics['micro_span']['f1'])} | {_f(metrics.get('scene_routing_accuracy'))} | {metrics['samples']} |")
    lines.extend(["", "Top-2 政策：在两个候选各自参数组织下计算生成 token 的平均 log probability，选择较高者；并列按路由排名。没有使用 gold F1 或真实场景标签选择。", "",
                  "## 未完成或未通过验证的运行", ""])
    excluded = report["incomplete_runs"] + report["rejected_completed_runs"]
    if not excluded:
        lines.append("无。")
    for item in excluded:
        lines.append(f"- `{item['source']}`：{item['reason']}；未纳入科学结论。")
    lines.extend(["", "## 复现", ""])
    for run in report["runs"]:
        config = run["config"]
        backend = config.get("signature_backend")
        if backend is None and run["signature_semantics"]["classification"] == "legacy_absolute_response":
            backend = "legacy_response"
        if backend is None:
            lines.extend([f"{run['run_id']}：签名 backend 来源未确认，不能提供保证方法一致的复现命令；请先核实该运行保存的代码与配置。", ""])
            continue
        args = ["python", "scripts/v3/run_select.py", "--artifact-dir", f"artifacts/v3_real/{run['run_id']}_reproduce_NEW",
                "--order", ",".join(run["order"]), "--seed", str(run["seed"]), "--policy", run["policy"],
                "--device", str(config.get("device", "cuda")), "--signature-backend", str(backend)]
        if config.get("signature_validation_path"):
            validation = Path(config["signature_validation_path"])
            if not validation.is_absolute():
                bases = (Path(__file__).resolve().parents[2], Path(run["source"]), Path(run["source"]).parent)
                validation = next((base / validation for base in bases if (base / validation).is_file()), bases[0] / validation)
            args.extend(["--signature-validation", str(validation.resolve())])
        if config.get("batch_size"):
            args.extend(["--batch-size", str(config["batch_size"])])
        if config.get("cpu_threads"):
            args.extend(["--cpu-threads", str(config["cpu_threads"])])
        for key, flag in (("memory_fraction", "--memory-fraction"), ("signature_probe_bytes", "--signature-probe-bytes"),
                          ("signature_text_batch_size", "--signature-text-batch-size"),
                          ("signature_direction_batch_size", "--signature-direction-batch-size"),
                          ("prototype_source", "--prototype-source"), ("signature_cache_root", "--signature-cache")):
            if config.get(key) is not None:
                args.extend([flag, str(config[key])])
        for source in config.get("independent_cache_sources", []):
            args.extend(["--reuse-independent-cache", str(Path(source).resolve())])
        for source in config.get("dense_cache_sources", []):
            args.extend(["--reuse-dense-cache", str(Path(source).resolve())])
        for scene, adapter in config["temp_adapters"].items():
            args.extend(["--temp-adapter", f"{scene}={adapter}"])
        lines.extend([f"{run['run_id']}：", "", "```bash", shlex.join(args), "```", ""])
    lines.append("输出目录必须是新的空目录。--reuse-independent-cache 复用完全匹配的独立 Adapter 评价；--reuse-dense-cache 复用匹配 JVP 运行中完全相同参数更新的抽取评价，两者均核验配置、预测哈希和行数。去掉这些选项可重新计算，但更新用时不能直接与复用缓存的运行比较。原始 run_config.json 保存代码快照哈希和设备信息；本报告不替代跨 seed 的不确定性分析。")
    return "\n".join(lines) + "\n"


def summarize_campaign(run_dirs: Sequence[str | Path], output_dir: str | Path, *,
                       parameter_precision_reference_path: str | Path | None = None,
                       parameter_precision_reference_sha256: str | None = None) -> dict[str, Any]:
    _require((parameter_precision_reference_path is None) == (parameter_precision_reference_sha256 is None),
             "provide both parameter precision reference path and expected SHA256")
    output = Path(output_dir).resolve()
    roots = sorted({Path(path).resolve() for path in run_dirs})
    for root in roots:
        _require(not output.is_relative_to(root), "report output must not be inside a source run")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"report directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    completed, incomplete, rejected = [], [], []
    for root in roots:
        summary_path = root / "run_summary.json"
        if not summary_path.exists():
            incomplete.append({"source": str(root), "reason": "run_summary.json absent; partial step metrics were not read"})
            continue
        try:
            summary = _read(summary_path)
            if summary.get("status") != "complete":
                incomplete.append({"source": str(root), "reason": f"status={summary.get('status')}; partial step metrics were not read"})
                continue
            run = inspect_completed_run(root)
            completed.append(run)
        except (EvidenceError, OSError, KeyError, TypeError, ValueError, RuntimeError, pickle.UnpicklingError, SafetensorError) as error:
            rejected.append({"source": str(root), "reason": str(error)})
    precision = None
    if parameter_precision_reference_path is not None:
        _require(completed and not incomplete and not rejected,
                 "parameter precision report requires all requested runs to be complete and valid")
        precision = parameter_precision_reference(Path(parameter_precision_reference_path),
                                                   parameter_precision_reference_sha256, completed)
    validated = []
    for run in completed:
        try:
            add_independent_reference(run, output)
            validated.append(run)
        except (EvidenceError, OSError, KeyError, TypeError, ValueError, RuntimeError, pickle.UnpicklingError, SafetensorError) as error:
            if precision is not None:
                raise EvidenceError(f"parameter precision report requires valid Independent references: {error}") from error
            rejected.append({"source": run["source"], "reason": str(error)})
    completed = validated
    comparisons = order_comparisons(completed)
    grids: dict[tuple[Any, ...], dict[str, set[tuple[str, ...]]]] = {}
    for run in completed:
        semantics = run["signature_semantics"]
        backend_hash = semantics.get("signature_provenance", {}).get("source_sha256")
        group = grids.setdefault((run["seed"], tuple(sorted(run["order"])), semantics["classification"], backend_hash), {})
        group.setdefault(run["policy"], set()).add(tuple(run["order"]))
    complete_grid = bool(grids) and all(run["signature_semantics"]["classification"] != "unknown" for run in completed) and all(
        len(group.get("storage_first", set()) & group.get("accuracy_first", set())) >= 2 for group in grids.values())
    status = "complete_order_policy_grid" if complete_grid and not incomplete and not rejected else ("partial_valid_evidence" if completed else "no_valid_completed_runs")
    auxiliary = {}
    for run in completed:
        cache = run["config"].get("signature_provenance", {}).get("projection_precomputation")
        if cache:
            key = (cache["path"], cache["manifest_sha256"])
            row = auxiliary.setdefault(key, {**cache, "consumer_runs": []})
            _require(row["actual_serialized_bytes"] == cache["actual_serialized_bytes"], "same projection cache reports inconsistent byte counts")
            row["consumer_runs"].append(run["run_id"])
    report = {"format_version": 3, "created_at": datetime.now(timezone.utc).isoformat(), "status": status,
              "evaluation_policy": "uniform deterministic dev subset2048 for every candidate; selected complete-dev recheck reported separately",
              "full_frontier_scope": "all evaluated candidates of each committed parent state; not exhaustive all possible streams",
              "execution_status": status, "signature_semantics": campaign_signature_semantics(completed),
              "complete_method_claim_supported": False,
              "optional_projection_caches": list(auxiliary.values()),
              "runs": completed, "incomplete_runs": incomplete, "rejected_completed_runs": rejected,
              "order_comparisons": comparisons, "research_answers": research_answers(completed, comparisons),
              "sources_modified": False}
    if status == "complete_order_policy_grid" and any(run["config"].get("signature_cache_root") is not None for run in completed):
        report["auxiliary_cache_storage"] = auxiliary_cache_storage(completed, output)
    if precision is not None:
        raw = Path(parameter_precision_reference_path).read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == precision["sha256"], "parameter precision reference changed before copying")
        copy_path = output / "parameter_precision_reference.json"
        copy_path.write_bytes(raw)
        precision["copied_path"] = str(copy_path)
        precision["copied_sha256"] = _verified_sha256(copy_path, precision["sha256"])
        report["parameter_precision_reference"] = precision
    _write(output / "campaign_report.json", report)
    (output / "REPORT.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=Path, default=[], help="completed or pending run directory; repeat for every campaign run")
    parser.add_argument("--root", type=Path, help="discover immediate child run directories")
    parser.add_argument("--output-dir", type=Path, required=True, help="new empty directory; source runs are read-only")
    parser.add_argument("--parameter-precision-reference", type=Path,
                        help="explicit descriptive float64 reference JSON; never discovered automatically")
    parser.add_argument("--parameter-precision-reference-sha256",
                        help="expected SHA256 of the explicit parameter precision reference (required with its path)")
    args = parser.parse_args()
    runs = list(args.run)
    if args.root is not None:
        runs.extend(path for path in args.root.iterdir() if path.is_dir() and path.resolve() != args.output_dir.resolve()
                    and ((path / "run_config.json").exists() or (path / "run_summary.json").exists()))
    if not runs:
        parser.error("provide --run or --root")
    if (args.parameter_precision_reference is None) != (args.parameter_precision_reference_sha256 is None):
        parser.error("provide both --parameter-precision-reference and --parameter-precision-reference-sha256")
    report = summarize_campaign(runs, args.output_dir,
                                parameter_precision_reference_path=args.parameter_precision_reference,
                                parameter_precision_reference_sha256=args.parameter_precision_reference_sha256)
    print(json.dumps({"status": report["status"], "completed": len(report["runs"]), "incomplete": len(report["incomplete_runs"]),
                      "rejected": len(report["rejected_completed_runs"]), "report": str(args.output_dir / "REPORT.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
