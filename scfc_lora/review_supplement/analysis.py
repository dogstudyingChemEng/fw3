"""CPU-only, post-review decisions and statistics; frozen source artifacts are read-only.

No function trains a model, generates predictions, or silently substitutes missing
predictions. Callers write returned JSON artifacts after the protocol is frozen.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Mapping, Sequence

import numpy as np

from scfc_lora.span_metrics import _key, _prf, _text_key, _valid
from scfc_lora.supplement.data import normalized_text
from scfc_lora.supplement.decisions import paired_summary, schema_jaccard

METRICS = ("entity_set", "span_multiset")
TAUS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
DELTAS = (0.00, 0.01, 0.02, 0.03, 0.05)
OLD_POLICIES = ("I8", "F2", "F2-src0", "V", "V2", "P", "O-P", "I3")
DATASETS = ("crossner", "fewnerd")
TEST_THRESHOLD = 0.95
SOURCE_THRESHOLD = 0.97


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _score(value: Any) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("F1 must be finite and in [0, 1]")
    return value


def recovery(candidate: float, reference: float) -> float | None:
    candidate, reference = _score(candidate), _score(reference)
    return candidate / reference if reference > 0 else None


def _passes(value: float | None, threshold: float) -> bool:
    return value is not None and value >= threshold


def select_counterfactual(
    val: Mapping[str, Mapping[str, Mapping[str, Any]]],
    source: str,
    schema_types: Mapping[str, Sequence[str]],
    *,
    delta: float = 0.02,
    tau: float | None = None,
    joint: bool = False,
) -> dict[str, Any]:
    """Select from validation only. Failed source => all-independent, never drop seed."""
    if set(val) != set(schema_types) or source not in val or len(val) < 2:
        raise ValueError("Validation scenes and schemas must match, including source")
    if delta not in DELTAS or (tau is not None and tau not in TAUS):
        raise ValueError("Counterfactual must use the registered one-dimensional grids")
    if joint and (tau is not None or delta != 0.02):
        raise ValueError("J has no schema filter and fixes the joint threshold at .97")
    if tau is not None and delta != 0.02:
        raise ValueError("No delta-by-tau grid is registered")
    scenes = sorted(val)
    relevant = METRICS if joint else ("entity_set",)
    for scene in scenes:
        for candidate in (("i8", "r0") if scene == source else ("i8", "r2", "r4")):
            for metric in METRICS:
                _score(val[scene][candidate][metric]["f1"])
    source_ratios = {
        metric: recovery(val[source]["r0"][metric]["f1"], val[source]["i8"][metric]["f1"])
        for metric in METRICS
    }
    source_passed = all(_passes(source_ratios[metric], SOURCE_THRESHOLD) for metric in relevant)
    source_metric_gates = {
        metric: {"passed": _passes(ratio, SOURCE_THRESHOLD),
                 "reason": "zero_reference" if ratio is None else (
                     "passed" if ratio >= SOURCE_THRESHOLD else "recovery_below_threshold")}
        for metric, ratio in source_ratios.items()
    }
    choices = dict.fromkeys(scenes, "i8")
    overlaps = {scene: schema_jaccard(schema_types[source], schema_types[scene])
                for scene in scenes if scene != source}
    threshold = 0.95 + delta
    targets = {}
    for scene in scenes:
        if scene == source:
            continue
        permitted = tau is None or overlaps[scene] >= tau
        ratios = {
            candidate: {metric: recovery(val[scene][candidate][metric]["f1"],
                                          val[scene]["i8"][metric]["f1"])
                        for metric in METRICS}
            for candidate in ("r2", "r4")
        }
        reason = "source_gate_failed" if not source_passed else (
            "schema_rejected" if not permitted else "no_candidate_passed")
        if source_passed and permitted:
            for candidate in ("r2", "r4"):
                if all(_passes(ratios[candidate][metric], threshold) for metric in relevant):
                    choices[scene] = candidate
                    reason = "admitted"
                    break
        targets[scene] = {"jaccard": overlaps[scene], "schema_permitted": permitted,
                          "candidate_recovery": ratios, "reason": reason}
    shared = [scene for scene in scenes if scene != source and choices[scene] != "i8"]
    if source_passed and shared:
        choices[source] = "r0"
    reason = ("source_gate_failed" if not source_passed else
              "no_target_admitted" if not shared else "shared_targets")
    return {
        "choices": choices, "delta": delta, "tau": tau, "joint": joint,
        "source_recovery": source_ratios, "source_gate_passed": source_passed,
        "source_gate_metrics": list(relevant), "source_threshold": SOURCE_THRESHOLD,
        "source_metric_gates": source_metric_gates,
        "target_threshold": threshold, "test_threshold": TEST_THRESHOLD,
        "deployment_reason": reason, "dictionary_open": bool(shared),
        "shared_targets": shared, "schema_passed_targets": sum(v["schema_permitted"] for v in targets.values()),
        "targets": targets,
    }


def build_analysis_decisions(old_root: str | Path) -> dict[str, Any]:
    """Build the full val-only selection matrix, without reading any test scores."""
    old_root = Path(old_root)
    result: dict[str, Any] = {
        "kind": "postreview_validation_only_decisions", "version": 1, "split_used": "val",
        "tau_grid": list(TAUS), "delta_grid": list(DELTAS), "joint_policy": "J",
        "not_independent_confirmation": True, "datasets": {}, "input_sha256": {},
    }
    for dataset in DATASETS:
        frozen_path = old_root / dataset / "test_freeze.json"
        frozen = read_json(frozen_path)
        result["input_sha256"][str(frozen_path)] = sha256(frozen_path)
        source, schemas = frozen["source"], frozen["schema_types"]
        record = {"source": source, "expected_seeds": [str(s) for s in frozen["expected_seeds"]],
                  "schema_types": schemas, "seeds": {}}
        for seed in record["expected_seeds"]:
            val = {}
            for scene in sorted(schemas):
                val[scene] = {}
                for candidate in (("i8", "r0") if scene == source else ("i8", "r2", "r4")):
                    path = old_root / dataset / f"seed_{seed}" / scene / candidate / "val/metrics.json"
                    val[scene][candidate] = read_json(path)
                    result["input_sha256"][str(path)] = sha256(path)
            policies = {f"tau_{tau:.2f}": select_counterfactual(val, source, schemas, tau=tau) for tau in TAUS}
            policies.update({f"delta_{delta:.2f}": select_counterfactual(val, source, schemas, delta=delta)
                             for delta in DELTAS})
            policies["J"] = select_counterfactual(val, source, schemas, joint=True)
            equivalents = {}
            primary_choices = policies["delta_0.02"]["choices"]
            for policy_id, policy in policies.items():
                key = tuple(sorted(policy["choices"].items()))
                policy["same_decision_as"] = equivalents.setdefault(key, policy_id)
                policy["changed_scene_count_vs_P"] = sum(
                    choice != primary_choices[scene] for scene, choice in policy["choices"].items())
            record["seeds"][seed] = {"source_recovery": policies["J"]["source_recovery"], "policies": policies}
        result["datasets"][dataset] = record
    return result


def _old_unit(old_root: Path, dataset: str, seed: str, scene: str, candidate: str, split: str) -> Path:
    return old_root / dataset / f"seed_{seed}" / scene / candidate / split


def _new_unit(new_root: Path, dataset: str, seed: str, scene: str, candidate: str, split: str) -> Path:
    return new_root / "postreview_predictions" / dataset / f"seed_{seed}" / scene / candidate / split


def build_cache_coverage(
    old_root: str | Path, decisions: Mapping[str, Any], new_root: str | Path | None = None,
) -> dict[str, Any]:
    """Check freeze membership AND real files; explicitly preserve zero-missing datasets."""
    old_root = Path(old_root)
    new_root = Path(new_root) if new_root is not None else None
    result = {"kind": "postreview_cache_coverage", "datasets": {}, "missing_units": []}
    for dataset, block in decisions["datasets"].items():
        frozen = read_json(old_root / dataset / "test_freeze.json")
        dataset_record = {"per_seed": {}, "required_units": [], "delta_joint_units": [], "missing_units": []}
        for seed in block["expected_seeds"]:
            rules = block["seeds"][seed]["policies"]
            needed = {(scene, "i8") for scene in block["schema_types"]}
            delta_joint = set(needed)
            for policy_id, rule in rules.items():
                needed.update(rule["choices"].items())
                if policy_id == "J" or policy_id.startswith("delta_"):
                    delta_joint.update(rule["choices"].items())
            dataset_record["per_seed"][seed] = {
                "source_recovery": block["seeds"][seed]["source_recovery"], "policies": {}}
            units = {}
            for scene, candidate in sorted(needed):
                original = _old_unit(old_root, dataset, seed, scene, candidate, "test")
                overlay = _new_unit(new_root, dataset, seed, scene, candidate, "test") if new_root else None
                old_present = all((original / name).is_file() for name in ("metrics.json", "predictions.jsonl"))
                new_present = overlay is not None and all((overlay / name).is_file() for name in ("metrics.json", "predictions.jsonl"))
                registered = candidate in frozen["test_union"][seed][scene]
                entry = {
                    "dataset": dataset, "seed": seed, "scene": scene, "candidate": candidate,
                    "old_freeze_registered": registered, "old_metrics_exists": (original / "metrics.json").is_file(),
                    "old_predictions_exists": (original / "predictions.jsonl").is_file(),
                    "old_usable": old_present and registered, "new_complete": bool(new_present),
                    "available": bool(old_present and registered or new_present),
                    "weight_path": str(original.parent / "deploy.pt"),
                    "weight_exists": (original.parent / "deploy.pt").is_file(),
                    "old_path": str(original), "new_path": str(overlay) if overlay else None,
                }
                units[(scene, candidate)] = entry
                dataset_record["required_units"].append(entry)
                if (scene, candidate) in delta_joint:
                    dataset_record["delta_joint_units"].append(entry)
                if not entry["available"]:
                    dataset_record["missing_units"].append(entry)
                    result["missing_units"].append(entry)
            for policy_id, rule in rules.items():
                dataset_record["per_seed"][seed]["policies"][policy_id] = {
                    "source_recovery": rule["source_recovery"], "source_gate_passed": rule["source_gate_passed"],
                    "source_metric_gates": rule["source_metric_gates"],
                    "deployment_reason": rule["deployment_reason"], "choices": rule["choices"],
                    "missing_units": [units[(scene, candidate)] for scene, candidate in rule["choices"].items()
                                      if not units[(scene, candidate)]["available"]],
                }
        dataset_record["required_unit_count"] = len(dataset_record["required_units"])
        dataset_record["delta_joint_unit_count"] = len(dataset_record["delta_joint_units"])
        dataset_record["missing_unit_count"] = len(dataset_record["missing_units"])
        result["datasets"][dataset] = dataset_record
    result["missing_unit_count"] = len(result["missing_units"])
    return result


def row_counts(row: Mapping[str, Any], schema_types: Sequence[str]) -> np.ndarray:
    """Exact sufficient counts, using the frozen evaluator's key/validity semantics."""
    gold = list(row.get("gold_entities") or [])
    parsed = row.get("parsed_prediction")
    prediction = parsed if isinstance(parsed, list) else []
    gold_set, pred_set = set(map(_text_key, gold)), set(map(_text_key, prediction))
    gold_spans = Counter(map(_key, gold))
    valid = [_valid(item, int(row.get("token_count", 0)), schema_types) for item in prediction]
    pred_spans = Counter(_key(item) for item, ok in zip(prediction, valid) if ok)
    return np.array([
        [len(gold_set & pred_set), len(pred_set - gold_set), len(gold_set - pred_set)],
        [sum((gold_spans & pred_spans).values()), sum((pred_spans - gold_spans).values()) + valid.count(False),
         sum((gold_spans - pred_spans).values())],
    ], dtype=np.int64)


def _gold_signature(items: Sequence[Mapping[str, Any]]) -> tuple:
    return tuple(sorted((str(item["text"]), str(item["type"]), int(item["start_token"]), int(item["end_token"]))
                        for item in items))


@dataclass
class PredictionUnit:
    path: Path
    example_ids: tuple[str, ...]
    text_keys: tuple[str, ...]
    counts: np.ndarray  # sample, metric, (tp, fp, fn)
    metrics: dict[str, Any]
    file_sha256: dict[str, str]


class PredictionLibrary:
    """Validated compact caches: never retain generated text or model tensors in memory."""

    def __init__(self, old_root: str | Path, new_root: str | Path | None = None):
        self.old_root = Path(old_root)
        self.new_root = Path(new_root) if new_root is not None else None
        self.manifests = {dataset: read_json(self.old_root / f"m0_data/{dataset}_manifest.json") for dataset in DATASETS}
        self.frozen = {dataset: read_json(self.old_root / dataset / "test_freeze.json") for dataset in DATASETS}
        self.cache: dict[tuple, PredictionUnit] = {}
        self.hashes: dict[str, str] = {}
        self.old_protocol = read_json(self.old_root / "protocol.json")
        old_m0 = read_json(self.old_root / "m0_frozen.json")
        if (old_m0["ready_for_formal_runs"] is not True
                or old_m0["protocol_sha256"] != self.digest(self.old_root / "protocol.json")):
            raise ValueError("Old protocol does not match its M0 freeze")
        if self.old_protocol["eval_batch"] != 256 or not self.old_protocol["model_path"]:
            raise ValueError("Unexpected frozen model/batch configuration")
        for dataset in DATASETS:
            if (self.frozen[dataset]["protocol"] != self.old_protocol
                    or self.frozen[dataset]["manifest_sha256"] != self.digest(
                        self.old_root / f"m0_data/{dataset}_manifest.json")):
                raise ValueError(f"Old test freeze protocol/manifest mismatch: {dataset}")

    def digest(self, path: str | Path) -> str:
        path = str(Path(path).resolve())
        if path not in self.hashes:
            self.hashes[path] = sha256(path)
        return self.hashes[path]

    def _evaluation_identity(self, path: Path, dataset: str, seed: str, scene: str,
                             candidate: str, split: str, *, overlay: bool) -> dict[str, str]:
        evaluation_path = path / "eval_config.json"
        evaluation = read_json(evaluation_path)
        identity = evaluation["identity"]
        if any(identity.get(k) != v for k, v in {"scene": scene, "candidate": candidate, "split": split}.items()):
            raise ValueError(f"Evaluation identity mismatch: {path}")
        seed_root = self.old_root / dataset / f"seed_{seed}"
        if candidate in {"i8", "i3"}:
            files = [seed_root / scene / candidate / "deploy.pt"]
        elif candidate in {"r0", "r1", "r2", "r4"}:
            files = [seed_root / "dictionary.pt", seed_root / scene / "coefficients.pt"]
            if candidate != "r0":
                files.append(seed_root / scene / candidate / "deploy.pt")
        else:
            raise ValueError(f"Unregistered analysis candidate: {candidate}")
        expected_files = {str(p.resolve()) for p in files}
        if set(identity["files"]) != expected_files:
            raise ValueError(f"Evaluation package inventory mismatch: {path}")
        hashes = {str(evaluation_path.resolve()): self.digest(evaluation_path)}
        for filename, digest in identity["files"].items():
            if (not Path(filename).is_absolute() or self.digest(filename) != digest
                    or self.frozen[dataset]["deployment_file_sha256"].get(filename) != digest):
                raise ValueError(f"Evaluation package hash/frozen inventory mismatch: {filename}")
            hashes[filename] = digest
        protocol = self.old_protocol
        if overlay:
            if self.new_root is None or split != "test":
                raise ValueError("Only frozen new test overlays are permitted")
            protocol_path = self.new_root / "protocol.json"
            protocol = read_json(protocol_path)
            digest = self.digest(protocol_path)
            m0 = read_json(self.new_root / "m0_frozen.json")
            frozen_path = self.new_root / "counterfactual/test_freeze.json"
            frozen = read_json(frozen_path)
            if (m0["ready_for_formal_runs"] is not True or m0["protocol_sha256"] != digest
                    or frozen["protocol_sha256"] != digest or identity.get("protocol_sha256") != digest
                    or identity.get("dataset") != dataset or str(identity.get("seed")) != seed
                    or identity.get("plan_version") != protocol["plan_version"]
                    or identity.get("selection") != "frozen_postreview_counterfactual"):
                raise ValueError(f"New evaluation protocol/identity mismatch: {path}")
            units = [u for u in frozen["missing_units"] if u["dataset"] == dataset
                     and str(u["seed"]) == seed and u["scene"] == scene and u["candidate"] == candidate]
            if (len(units) != 1 or units[0]["deployment_sha256"] != identity["files"]
                    or units[0]["example_ids"] != evaluation["example_ids"]):
                raise ValueError(f"New test cache absent or incompatible with its freeze: {path}")
            for filename in (protocol_path, self.new_root / "m0_frozen.json", frozen_path):
                hashes[str(filename.resolve())] = self.digest(filename)
        for key in ("model_path", "eval_batch", "max_length", "max_new_tokens"):
            if protocol[key] != self.old_protocol[key]:
                raise ValueError(f"New and old frozen {key} differ")
        for field, key in (("batch_size", "eval_batch"), ("max_length", "max_length"),
                           ("max_new_tokens", "max_new_tokens")):
            if evaluation[field] != protocol[key]:
                raise ValueError(f"Evaluation {field} differs from protocol: {path}")
        expected = self.manifests[dataset]["scenes"][scene][split]
        expected_ids = [row["example_id"] for row in expected]
        schemas = self.manifests[dataset]["scenes"][scene]["types"]
        payload = [{"id": row["example_id"], "tokens": row["tokens"], "text": row["text"],
                    "entities": [{key: entity[key] for key in ("text", "type", "start_token", "end_token")}
                                 for entity in row["entities"]]} for row in expected]
        examples_digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if (evaluation["example_ids"] != expected_ids or evaluation["schema_types"] != schemas
                or evaluation["examples_sha256"] != examples_digest):
            raise ValueError(f"Evaluation sample/schema inventory mismatch: {path}")
        for field, filename in (("prompt_parser_sha256", "span_prompt.py"), ("metric_sha256", "span_metrics.py")):
            code = Path(__file__).parents[1] / filename
            if evaluation[field] != self.digest(code):
                raise ValueError(f"Evaluation parser/metric version mismatch: {path}")
            hashes[str(code.resolve())] = self.digest(code)
        precision = evaluation["precision"]
        if (precision["matmul_precision"] != "highest" or precision["matmul_allow_tf32"] is not False
                or precision["cudnn_allow_tf32"] is not False or precision["autocast_enabled"] is not False):
            raise ValueError(f"Evaluation numerical precision mismatch: {path}")
        return hashes

    def unit(self, dataset: str, seed: str | int, scene: str, candidate: str, split: str = "test") -> PredictionUnit:
        seed = str(seed)
        key = dataset, seed, scene, candidate, split
        if key in self.cache:
            return self.cache[key]
        if split not in ("test", "val"):
            raise ValueError("Only val and test caches are accepted")
        original = _old_unit(self.old_root, dataset, seed, scene, candidate, split)
        old_files = [(original / name).is_file() for name in ("metrics.json", "predictions.jsonl")]
        if any(old_files) and not all(old_files):
            raise ValueError(f"Incomplete old cache must not be silently replaced: {original}")
        if all(old_files):
            if split == "test" and candidate not in self.frozen[dataset]["test_union"][seed][scene]:
                raise ValueError(f"Old test unit is not registered in its freeze: {original}")
            path = original
            overlay = False
        elif self.new_root is not None:
            path = _new_unit(self.new_root, dataset, seed, scene, candidate, split)
            overlay = True
        else:
            raise FileNotFoundError(original)
        metrics_path, rows_path = path / "metrics.json", path / "predictions.jsonl"
        identity_hashes = self._evaluation_identity(path, dataset, seed, scene, candidate, split, overlay=overlay)
        stored = read_json(metrics_path)
        expected = self.manifests[dataset]["scenes"][scene][split]
        schemas = self.manifests[dataset]["scenes"][scene]["types"]
        counts, keys, ids = [], [], []
        with rows_path.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index >= len(expected):
                    raise ValueError(f"Extra prediction row: {rows_path}")
                row, sample = json.loads(line), expected[index]
                if (row["example_id"] != sample["example_id"] or row["scene_id"] != scene
                        or row["text"] != sample["text"] or row["token_count"] != len(sample["tokens"])
                        or _gold_signature(row["gold_entities"]) != _gold_signature(sample["entities"])):
                    raise ValueError(f"Prediction/manifest identity mismatch at {rows_path}:{index + 1}")
                counts.append(row_counts(row, schemas))
                keys.append(normalized_text(row["text"]))
                ids.append(row["example_id"])
        if len(counts) != len(expected) or len(set(ids)) != len(ids) or stored["samples"] != len(counts):
            raise ValueError(f"Prediction count/unique ID mismatch: {rows_path}")
        array = np.asarray(counts, dtype=np.int64).reshape(-1, 2, 3)
        totals = array.sum(axis=0)
        recomputed = {}
        for index, metric in enumerate(METRICS):
            computed = _prf(*(int(n) for n in totals[index]))
            if any(computed[k] != stored[metric][k] for k in ("tp", "fp", "fn")) or abs(computed["f1"] - stored[metric]["f1"]) > 1e-12:
                raise ValueError(f"Prediction counts differ from stored metric: {path}/{metric}")
            recomputed[metric] = computed
        unit = PredictionUnit(path, tuple(ids), tuple(keys), array, recomputed,
                              {**identity_hashes, str(metrics_path): self.digest(metrics_path),
                               str(rows_path): self.digest(rows_path)})
        self.cache[key] = unit
        return unit


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    values = list(values)
    return {"n": len(values), "mean": mean(values) if values else None,
            "std_ddof1": stdev(values) if len(values) > 1 else None}


def summarize_choices(
    library: PredictionLibrary, dataset: str, seed: str, choices: Mapping[str, str], source: str,
) -> dict[str, Any]:
    """Recompute two metrics and both populations from validated prediction counts."""
    expected = set(library.manifests[dataset]["scenes"])
    if set(choices) != expected or source not in choices or len(expected) < 2:
        raise ValueError("Evaluation requires every registered scene, including source and targets")
    result = {"choices": dict(choices), "metrics": {}, "prediction_sha256": {}}
    for metric in METRICS:
        scenes = {}
        for scene, candidate in choices.items():
            selected, reference = library.unit(dataset, seed, scene, candidate), library.unit(dataset, seed, scene, "i8")
            result["prediction_sha256"].update(selected.file_sha256)
            result["prediction_sha256"].update(reference.file_sha256)
            scores, baseline = selected.metrics[metric], reference.metrics[metric]
            ratio = recovery(scores["f1"], baseline["f1"])
            scenes[scene] = {
                "candidate": candidate, "counts": scores, "reference_counts": baseline,
                "recovery": ratio, "absolute_loss": baseline["f1"] - scores["f1"],
                "relative_loss": 1 - ratio if ratio is not None else None,
                "violation": ratio is not None and ratio < TEST_THRESHOLD,
                "undefined_reference": ratio is None,
            }
        metric_record = {"per_scene": scenes}
        for population, names in (("all_services", list(scenes)), ("targets", [s for s in scenes if s != source])):
            ratios = [scenes[s]["recovery"] for s in names if scenes[s]["recovery"] is not None]
            violations = [s for s in names if scenes[s]["violation"]]
            undefined = [s for s in names if scenes[s]["undefined_reference"]]
            metric_record[population] = {
                "denominator": len(names), "macro_f1": mean(scenes[s]["counts"]["f1"] for s in names),
                "reference_macro_f1": mean(scenes[s]["reference_counts"]["f1"] for s in names),
                "violation_count": len(violations), "violation_scenes": violations,
                "undefined_count": len(undefined), "undefined_scenes": undefined,
                "all_feasible": not violations and not undefined,
                "minimum_recovery": min(ratios) if ratios else None,
                "max_absolute_loss": max(scenes[s]["absolute_loss"] for s in names),
            }
        result["metrics"][metric] = metric_record
    return result


def _validate_storage(storage: Mapping[str, Any], choices: Mapping[str, str]) -> dict[str, Any]:
    if dict(storage.get("choices", {})) != dict(choices):
        raise ValueError("Storage choices must exactly match the frozen strategy")
    for field in ("payload_bytes", "package_bytes", "reference_payload_bytes", "reference_package_bytes"):
        if not isinstance(storage[field], int) or isinstance(storage[field], bool) or storage[field] <= 0:
            raise ValueError(f"Invalid byte count: {field}")
    for metric in ("payload", "package"):
        expected = 1 - storage[f"{metric}_bytes"] / storage[f"reference_{metric}_bytes"]
        provided = float(storage[f"{metric}_savings"])
        if not math.isfinite(provided) or abs(provided - expected) > 1e-12:
            raise ValueError("Storage savings must derive from measured bytes")
    if not storage.get("manifest_path"):
        raise ValueError("Storage records must identify their actual deployment manifest")
    return dict(storage)


def _aggregate_strategies(per_seed: Mapping[str, Any]) -> dict[str, Any]:
    policies = list(next(iter(per_seed.values())))
    if any(set(rows) != set(policies) for rows in per_seed.values()):
        raise ValueError("Every registered seed must have every policy")
    aggregate = {}
    for policy in policies:
        record: dict[str, Any] = {"metrics": {}}
        for metric in METRICS:
            record["metrics"][metric] = {}
            for population in ("all_services", "targets"):
                rows = {seed: rec[policy]["metrics"][metric][population] for seed, rec in per_seed.items()}
                record["metrics"][metric][population] = {
                    "denominator": sum(row["denominator"] for row in rows.values()),
                    "violation_count": sum(row["violation_count"] for row in rows.values()),
                    "violation_count_by_seed": {seed: row["violation_count"] for seed, row in rows.items()},
                    "undefined_count": sum(row["undefined_count"] for row in rows.values()),
                    "feasible_seeds": sum(row["all_feasible"] for row in rows.values()),
                    "total_seeds": len(rows), "macro_f1": _distribution([row["macro_f1"] for row in rows.values()]),
                    "minimum_recovery_by_seed": {seed: row["minimum_recovery"] for seed, row in rows.items()},
                }
        if all("storage" in records[policy] for records in per_seed.values()):
            record["storage"] = {field: _distribution([row[policy]["storage"][field] for row in per_seed.values()])
                                 for field in ("payload_bytes", "package_bytes", "payload_savings", "package_savings")}
            for metric in METRICS:
                record["metrics"][metric]["all_services"]["positive_saving_feasible_seeds"] = sum(
                    row[policy]["metrics"][metric]["all_services"]["all_feasible"]
                    and row[policy]["storage"]["payload_savings"] > 0 for row in per_seed.values())
        if all("decision" in records[policy] for records in per_seed.values()):
            decisions = {seed: rows[policy]["decision"] for seed, rows in per_seed.items()}
            record["selection"] = {
                "schema_passed_targets": sum(row["schema_passed_targets"] for row in decisions.values()),
                "shared_targets": sum(len(row["shared_targets"]) for row in decisions.values()),
                "source_gate_failed_seeds": [seed for seed, row in decisions.items() if not row["source_gate_passed"]],
                "no_target_admitted_seeds": [seed for seed, row in decisions.items()
                                             if row["deployment_reason"] == "no_target_admitted"],
                "changed_scene_count_vs_P": sum(row["changed_scene_count_vs_P"] for row in decisions.values()),
                "same_decision_as_by_seed": {seed: row["same_decision_as"] for seed, row in decisions.items()},
            }
        aggregate[policy] = record
    return aggregate


def evaluate_counterfactuals(
    old_root: str | Path, new_root: str | Path, decisions: Mapping[str, Any],
    storage_records: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Use exported storage records, never invent actual package cost from payload alone."""
    library = PredictionLibrary(old_root, new_root)
    for path, expected_hash in decisions["input_sha256"].items():
        if sha256(path) != expected_hash:
            raise ValueError(f"Decision input changed after validation selection: {path}")
    result = {"kind": "postreview_counterfactual_results", "datasets": {},
              "scope": "post-review sensitivity, not an independently confirmed new main policy"}
    for dataset, block in decisions["datasets"].items():
        frozen = library.frozen[dataset]
        if (block["source"] != frozen["source"] or block["schema_types"] != frozen["schema_types"]
                or block["expected_seeds"] != [str(seed) for seed in frozen["expected_seeds"]]):
            raise ValueError("Counterfactual population must match the original freeze")
        summary = read_json(library.old_root / dataset / "summary.json")
        per_seed = {}
        for seed in block["expected_seeds"]:
            per_seed[seed] = {}
            evaluated_choices = {}
            primary = summarize_choices(library, dataset, seed, _old_choices(frozen, seed, "P"), block["source"])
            primary_storage = summary["per_seed"][seed]["P"]["cost"]
            for policy, decision in block["seeds"][seed]["policies"].items():
                identity = tuple(sorted(decision["choices"].items()))
                if identity not in evaluated_choices:
                    evaluated_choices[identity] = summarize_choices(
                        library, dataset, seed, decision["choices"], block["source"])
                record = deepcopy(evaluated_choices[identity])
                record["storage"] = _validate_storage(storage_records[dataset][seed][policy], decision["choices"])
                record["decision"] = decision
                record["comparison_to_frozen_P"] = {
                    "metric_differences": {
                        metric: {pop: {
                            "macro_f1_difference": record["metrics"][metric][pop]["macro_f1"] - primary["metrics"][metric][pop]["macro_f1"],
                            "violation_count_difference": record["metrics"][metric][pop]["violation_count"] - primary["metrics"][metric][pop]["violation_count"],
                        } for pop in ("all_services", "targets")} for metric in METRICS
                    },
                    "storage_differences": {
                        field: record["storage"][field] - primary_storage[field]
                        for field in ("payload_bytes", "package_bytes", "payload_savings", "package_savings")
                    },
                    "reference_scope": "original frozen P deployment and original serialized routing manifest",
                }
                per_seed[seed][policy] = record
        result["datasets"][dataset] = {"source": block["source"], "expected_seeds": block["expected_seeds"],
                                        "per_seed": per_seed, "aggregate": _aggregate_strategies(per_seed)}
    return result


def _old_choices(frozen: Mapping[str, Any], seed: str, policy: str) -> dict[str, str]:
    if policy == "I3":
        return dict(frozen["baselines"][seed][policy]["choices"])
    return dict(frozen["seeds"][seed]["policies"][policy]["choices"])


def old_policy_ledger(old_root: str | Path) -> dict[str, Any]:
    """Recompute all eight old policies from raw predictions; regress counts and files."""
    old_root = Path(old_root)
    library = PredictionLibrary(old_root)
    result: dict[str, Any] = {"kind": "old_policy_raw_prediction_regression", "datasets": {},
                              "checks": 0, "input_sha256": {}}
    for dataset in DATASETS:
        frozen, summary = library.frozen[dataset], read_json(old_root / dataset / "summary.json")
        for path in (old_root / dataset / "summary.json", old_root / dataset / "test_freeze.json",
                     old_root / f"m0_data/{dataset}_manifest.json"):
            result["input_sha256"][str(path)] = sha256(path)
        per_seed = {}
        for seed in map(str, frozen["expected_seeds"]):
            per_seed[seed] = {}
            for policy in OLD_POLICIES:
                choices = _old_choices(frozen, seed, policy)
                record = summarize_choices(library, dataset, seed, choices, frozen["source"])
                prior = summary["per_seed"][seed][policy]
                for scene in choices:
                    for metric in METRICS:
                        actual = record["metrics"][metric]["per_scene"][scene]["counts"]
                        expected = prior["per_scene"][scene]["metric_counts"][metric]
                        if any(actual[k] != expected[k] for k in ("tp", "fp", "fn")) or abs(actual["f1"] - expected["f1"]) > 1e-12:
                            raise ValueError(f"Old summary regression: {dataset}/{seed}/{policy}/{scene}/{metric}")
                        result["checks"] += 4
                storage = dict(prior["cost"])
                # Validate every physical file and add route metadata once.
                inventory_paths = set()
                for path, receipt in storage["inventory"].items():
                    paths = [Path(item) for item in path.split(" + ")]
                    if inventory_paths.intersection(paths):
                        raise ValueError(f"Old inventory double-counts a physical file: {path}")
                    inventory_paths.update(paths)
                    if sum(f.stat().st_size for f in paths) != receipt["package_bytes"]:
                        raise ValueError(f"Old storage file size changed: {path}")
                    result["checks"] += 1
                manifest_path = old_root / dataset / f"deployments/seed_{seed}/{policy}/manifest.json"
                manifest = read_json(manifest_path)
                if manifest["choices"] != choices:
                    raise ValueError(f"Old deployment choice mismatch: {manifest_path}")
                if inventory_paths != {old_root / path for path in manifest["files"]}:
                    # Artifact inventories store absolute paths; resolve both representations.
                    if {p.resolve() for p in inventory_paths} != {(old_root / p).resolve() for p in manifest["files"]}:
                        raise ValueError(f"Inventory and deployment files differ: {manifest_path}")
                if sum(item["payload_bytes"] for item in storage["inventory"].values()) != storage["payload_bytes"]:
                    raise ValueError(f"Old payload inventory sum mismatch: {manifest_path}")
                route_bytes = manifest_path.stat().st_size
                if (route_bytes != storage["routing_manifest_bytes"]
                        or sum(path.stat().st_size for path in inventory_paths) + route_bytes != storage["package_bytes"]):
                    raise ValueError(f"Old serialized package sum mismatch: {manifest_path}")
                reference = summary["per_seed"][seed]["I8"]["cost"]
                if (storage["reference_payload_bytes"] != reference["payload_bytes"]
                        or storage["reference_package_bytes"] != reference["package_bytes"]
                        or storage["reference_routing_manifest_bytes"] != reference["routing_manifest_bytes"]):
                    raise ValueError(f"Old I8 reference accounting mismatch: {manifest_path}")
                result["input_sha256"][str(manifest_path)] = sha256(manifest_path)
                result["checks"] += 6
                storage.update(choices=choices, manifest_path=str(manifest_path))
                record["storage"] = _validate_storage(storage, choices)
                per_seed[seed][policy] = record
        result["datasets"][dataset] = {"source": frozen["source"], "expected_seeds": list(per_seed),
                                        "per_seed": per_seed, "aggregate": _aggregate_strategies(per_seed)}
    result["status"] = "passed"
    return result


@dataclass
class ClusterCube:
    matrix: Any  # scipy CSR, flattened (seed, method, scene, 7 channels) x text cluster
    seeds: list[str]
    methods: list[str]
    scenes: list[str]
    text_keys: list[str]
    shape: tuple[int, int, int, int]
    file_sha256: dict[str, str]

    def sum_counts(self) -> np.ndarray:
        return np.asarray(self.matrix.sum(axis=1)).ravel().reshape(self.shape)


def _cluster_cube(
    library: PredictionLibrary,
    dataset: str,
    choices_by_seed: Mapping[str, Mapping[str, Mapping[str, str]]],
    split: str,
) -> ClusterCube:
    from scipy.sparse import coo_matrix

    seeds = list(choices_by_seed)
    if not seeds:
        raise ValueError("At least one registered seed is required")
    methods = list(choices_by_seed[seeds[0]])
    scenes = sorted(library.manifests[dataset]["scenes"])
    if any(set(choices_by_seed[seed]) != set(methods) for seed in seeds):
        raise ValueError("Bootstrap methods must align across seeds")
    all_keys = sorted({normalized_text(sample["text"])
                       for scene in scenes for sample in library.manifests[dataset]["scenes"][scene][split]})
    key_index = {key: index for index, key in enumerate(all_keys)}
    shape = (len(seeds), len(methods), len(scenes), 7)
    rows, columns, data = [], [], []
    provenance = {str(path): sha256(path) for path in (
        library.old_root / f"m0_data/{dataset}_manifest.json",
        library.old_root / dataset / "test_freeze.json",
        Path(__file__).parents[1] / "supplement/data.py",
        Path(__file__).parents[1] / "span_metrics.py")}
    for si, seed in enumerate(seeds):
        for mi, method in enumerate(methods):
            choices = choices_by_seed[seed][method]
            if set(choices) != set(scenes):
                raise ValueError("Bootstrap choices must cover all scenes")
            for ci, scene in enumerate(scenes):
                unit = library.unit(dataset, seed, scene, choices[scene], split)
                provenance.update(unit.file_sha256)
                values = np.column_stack((unit.counts.reshape(len(unit.counts), 6), np.ones(len(unit.counts), dtype=np.int64)))
                features = np.arange(7) + ((si * len(methods) + mi) * len(scenes) + ci) * 7
                row_indices = np.tile(features, len(values))
                column_indices = np.repeat([key_index[key] for key in unit.text_keys], 7)
                flat = values.ravel()
                nonzero = flat != 0
                rows.append(row_indices[nonzero])
                columns.append(column_indices[nonzero])
                data.append(flat[nonzero].astype(np.float64))
    matrix = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(columns))),
                        shape=(int(np.prod(shape)), len(all_keys))).tocsr()
    return ClusterCube(matrix, seeds, methods, scenes, all_keys, shape, provenance)


def _f1_array(counts: np.ndarray) -> np.ndarray:
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=tp + fp > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=tp + fn > 0)
    return np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp, dtype=float),
                     where=precision + recall > 0)


def _cube_metrics(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _f1_array(counts[..., :6].reshape(*counts.shape[:-1], 2, 3)), counts[..., 6]


def _finite_stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float).ravel()
    finite = values[np.isfinite(values)]
    return {
        "requested_replicates": int(values.size), "valid_replicates": int(finite.size),
        "invalid_replicates": int(values.size - finite.size),
        "mean": float(finite.mean()) if finite.size else None,
        "std_ddof1": float(finite.std(ddof=1)) if finite.size > 1 else None,
        "percentile_ci95": np.quantile(finite, [.025, .975]).tolist() if finite.size else None,
        "min": float(finite.min()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
    }


def _bootstrap_batches(cube: ClusterCube, reps: int, seed: int, batch_size: int):
    if reps < 2 or batch_size < 1:
        raise ValueError("At least two replicates and a positive batch size required")
    rng = np.random.default_rng(seed)
    groups = len(cube.text_keys)
    if groups < 1:
        raise ValueError("No text clusters")
    probabilities = np.full(groups, 1.0 / groups)
    for offset in range(0, reps, batch_size):
        n = min(batch_size, reps - offset)
        # A shared global multinomial draw is used in every method, seed, scene.
        weights = rng.multinomial(groups, probabilities, size=n)
        counts = np.asarray(cube.matrix @ weights.T).T.reshape(n, *cube.shape)
        yield offset, counts


def bootstrap_test_cube(
    cube: ClusterCube, source: str, *, reps: int = 10000, seed: int = 20261202,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Paired cluster bootstrap conditional on trained models and frozen choices."""
    required = {"I8", "P", "O-P", "I3"}
    if not required.issubset(cube.methods) or source not in cube.scenes:
        raise ValueError("Test cube must include I8/P/O-P/I3 and source")
    method_index = {method: cube.methods.index(method) for method in cube.methods}
    observed_f1, observed_rows = _cube_metrics(cube.sum_counts())
    if np.any(observed_rows <= 0):
        raise ValueError("Observed test cube has an empty scene")
    populations = {"all_services": np.arange(len(cube.scenes)),
                   "targets": np.array([i for i, scene in enumerate(cube.scenes) if scene != source])}
    comparisons = (("P", "I3"), ("O-P", "P"))
    distributions = {(left, right, pop): np.full((reps, 2), np.nan)
                     for left, right in comparisons for pop in populations}
    risk = {(method, pop): {name: np.full((reps, 2), np.nan)
                           for name in ("violation_count", "feasible_seed_count", "minimum_recovery",
                                        "maximum_relative_loss", "maximum_absolute_loss")}
            for method in cube.methods for pop in populations}
    undefined = {(method, pop): np.zeros((reps, 2), dtype=np.int64)
                 for method in cube.methods for pop in populations}
    empty = {pop: np.zeros(reps, dtype=np.int64) for pop in populations}
    for offset, counts in _bootstrap_batches(cube, reps, seed, batch_size):
        f1, samples = _cube_metrics(counts)
        n = len(counts)
        for pop, indexes in populations.items():
            selected_f1 = np.take(f1, indexes, axis=3)
            selected_rows = np.take(samples, indexes, axis=3)
            valid_rows = (selected_rows > 0).all(axis=(1, 2, 3))
            empty[pop][offset:offset+n] = (selected_rows[:, :, 0] <= 0).sum(axis=(1, 2))
            macros = selected_f1.mean(axis=3).mean(axis=1)  # batch, method, metric
            for left, right in comparisons:
                delta = macros[:, method_index[left]] - macros[:, method_index[right]]
                delta[~valid_rows] = np.nan
                distributions[(left, right, pop)][offset:offset+n] = delta
            baseline = selected_f1[:, :, method_index["I8"]]  # batch, seed, scene, metric
            for method in cube.methods:
                actual = selected_f1[:, :, method_index[method]]
                ratios = np.divide(actual, baseline, out=np.full_like(actual, np.nan), where=baseline > 0)
                undefined[(method, pop)][offset:offset+n] = (~np.isfinite(ratios)).sum(axis=(1, 2))
                valid_ratio = np.isfinite(ratios).all(axis=(1, 2)) & valid_rows[:, None]
                violations = (ratios < TEST_THRESHOLD).sum(axis=(1, 2)).astype(float)
                passed = ((ratios >= TEST_THRESHOLD).all(axis=2)).sum(axis=1).astype(float)
                minimum = np.min(ratios, axis=(1, 2))
                relative_loss = np.max(1 - ratios, axis=(1, 2))
                absolute_loss = np.max(baseline - actual, axis=(1, 2))
                values = {"violation_count": violations, "feasible_seed_count": passed,
                          "minimum_recovery": minimum, "maximum_relative_loss": relative_loss,
                          "maximum_absolute_loss": absolute_loss}
                for name, array in values.items():
                    valid = valid_rows[:, None] if name == "maximum_absolute_loss" else valid_ratio
                    array[~np.broadcast_to(valid, array.shape)] = np.nan
                    risk[(method, pop)][name][offset:offset+n] = array
    result: dict[str, Any] = {
        "method": "paired_normalized_text_cluster_percentile_bootstrap", "replicates": reps,
        "rng_seed": seed, "rng": "numpy.default_rng / multinomial", "unique_text_clusters": len(cube.text_keys),
        "seeds": cube.seeds, "scenes": cube.scenes, "methods": cube.methods,
        "conditioning": "trained models, training seeds and validation-selected decisions held fixed",
        "weight_sharing": "one cluster draw shared across every scene, method and seed; scene-specific gold retained",
        "independent_confirmation": False, "comparisons": {}, "risk": {},
        "invalid_resample_policy": "record undefined ratios/empty scenes; do not add epsilon or resample until favorable",
        "empty_scene_resamples": {pop: {"replicates_with_empty_scene": int(np.count_nonzero(v)),
                                         "total_empty_seed_scene_cells": int(v.sum())} for pop, v in empty.items()},
        "input_sha256": cube.file_sha256,
    }
    for left, right in comparisons:
        comparison = {}
        for pop, indexes in populations.items():
            observed = np.take(observed_f1, indexes, axis=2).mean(axis=2)
            comparison[pop] = {}
            for mi, metric in enumerate(METRICS):
                left_seed = {s: float(observed[i, method_index[left], mi]) for i, s in enumerate(cube.seeds)}
                right_seed = {s: float(observed[i, method_index[right], mi]) for i, s in enumerate(cube.seeds)}
                comparison[pop][metric] = {
                    "observed_mean_difference": mean(left_seed[s] - right_seed[s] for s in cube.seeds),
                    "seed_paired_ci": paired_summary(left_seed, right_seed),
                    "conditional_text_cluster_ci": _finite_stats(distributions[(left, right, pop)][:, mi]),
                    "equivalence_claim": False,
                }
        result["comparisons"][f"{left} minus {right}"] = comparison
    for method in cube.methods:
        result["risk"][method] = {}
        for pop in populations:
            result["risk"][method][pop] = {
                metric: {**{name: _finite_stats(array[:, mi]) for name, array in risk[(method, pop)].items()},
                         "undefined_ratio_cells_over_replicates": int(undefined[(method, pop)][:, mi].sum()),
                         "replicates_with_undefined_ratio": int(np.count_nonzero(undefined[(method, pop)][:, mi]))}
                for mi, metric in enumerate(METRICS)
            }
    return result


def cluster_bootstrap_test(
    old_root: str | Path, *, reps: int = 10000, seed: int = 20261202, batch_size: int = 64,
) -> dict[str, Any]:
    library = PredictionLibrary(old_root)
    frozen = library.frozen["fewnerd"]
    choices = {str(s): {method: _old_choices(frozen, str(s), method) for method in ("I8", "P", "O-P", "I3")}
               for s in frozen["expected_seeds"]}
    cube = _cluster_cube(library, "fewnerd", choices, "test")
    result = bootstrap_test_cube(cube, frozen["source"], reps=reps, seed=seed, batch_size=batch_size)
    result["dataset"] = "fewnerd"
    result["normalization"] = "frozen normalized_text: NFKC/casefold/whitespace-collapse; key only"
    result["normalization_sha256"] = sha256(Path(__file__).parents[1] / "supplement/data.py")
    result["scene_instance_count"] = sum(len(samples["test"]) for samples in library.manifests["fewnerd"]["scenes"].values())
    result["extra_duplicate_instances"] = result["scene_instance_count"] - len(cube.text_keys)
    return result


def validation_noise_cube(
    cube: ClusterCube, *, reps: int = 10000, seed: int = 20261202, batch_size: int = 64,
) -> dict[str, Any]:
    """Estimate paired validation-recovery SE; delta/.SE is descriptive, not a test."""
    if "I8" not in cube.methods:
        raise ValueError("Validation noise requires I8 reference")
    ref_index = cube.methods.index("I8")
    candidates = [method for method in cube.methods if method != "I8"]
    observed, samples = _cube_metrics(cube.sum_counts())
    if np.any(samples <= 0):
        raise ValueError("Observed validation cube has empty scenes")
    shape = (reps, len(cube.seeds), len(candidates), len(cube.scenes), len(METRICS))
    values = np.full(shape, np.nan)
    empty_cells = np.zeros(shape[1:-1], dtype=np.int64)
    for offset, counts in _bootstrap_batches(cube, reps, seed, batch_size):
        f1, row_counts_ = _cube_metrics(counts)
        baseline = f1[:, :, ref_index]
        for ci, candidate in enumerate(candidates):
            mi = cube.methods.index(candidate)
            valid_rows = (row_counts_[:, :, mi] > 0) & (row_counts_[:, :, ref_index] > 0)
            ratios = np.divide(f1[:, :, mi], baseline, out=np.full_like(baseline, np.nan), where=baseline > 0)
            ratios[~np.broadcast_to(valid_rows[..., None], ratios.shape)] = np.nan
            values[offset:offset+len(counts), :, ci] = ratios
            empty_cells[:, ci] += (~valid_rows).sum(axis=0)
    records = []
    for si, training_seed in enumerate(cube.seeds):
        for ci, candidate in enumerate(candidates):
            mi = cube.methods.index(candidate)
            for scene_index, scene in enumerate(cube.scenes):
                for metric_index, metric in enumerate(METRICS):
                    statistics = _finite_stats(values[:, si, ci, scene_index, metric_index])
                    se = statistics["std_ddof1"]
                    baseline = float(observed[si, ref_index, scene_index, metric_index])
                    actual = float(observed[si, mi, scene_index, metric_index])
                    records.append({
                        "seed": training_seed, "candidate_family": candidate, "scene": scene, "metric": metric,
                        "observed_f1": actual, "reference_f1": baseline, "observed_recovery": recovery(actual, baseline),
                        "recovery_bootstrap": statistics, "se_recovery": se,
                        "delta_0p02_over_se": 0.02 / se if se is not None and se > 0 else None,
                        "zero_se": se == 0.0, "empty_scene_replicates": int(empty_cells[si, ci, scene_index]),
                    })
    return {
        "method": "paired_text_cluster_bootstrap_validation_ratio_standard_error", "replicates": reps,
        "rng_seed": seed, "unique_text_clusters": len(cube.text_keys), "training_seeds": cube.seeds,
        "records": records, "input_sha256": cube.file_sha256,
        "scope": "empirical ratio-noise description; not retrospective independent calibration or a fixed confidence guarantee",
        "summary_delta_over_se": {metric: _finite_stats(np.array([r["delta_0p02_over_se"] for r in records
                                                                 if r["metric"] == metric and r["delta_0p02_over_se"] is not None]))
                                  for metric in METRICS},
    }


def validation_noise(
    old_root: str | Path, dataset: str, *, reps: int = 10000, seed: int = 20261202, batch_size: int = 64,
) -> dict[str, Any]:
    if dataset not in DATASETS:
        raise ValueError("Unknown dataset")
    library = PredictionLibrary(old_root)
    frozen = library.frozen[dataset]
    source = frozen["source"]
    # Source r0 appears in both target-rank panels intentionally; deduplicate in output.
    choices = {str(s): {
        "I8": {scene: "i8" for scene in frozen["schema_types"]},
        "r2": {scene: "r0" if scene == source else "r2" for scene in frozen["schema_types"]},
        "r4": {scene: "r0" if scene == source else "r4" for scene in frozen["schema_types"]},
    } for s in frozen["expected_seeds"]}
    cube = _cluster_cube(library, dataset, choices, "val")
    result = validation_noise_cube(cube, reps=reps, seed=seed, batch_size=batch_size)
    result["dataset"] = dataset
    result["source"] = source
    records = []
    for row in result["records"]:
        if row["scene"] == source:
            if row["candidate_family"] == "r4":
                continue
            row["candidate_family"] = "r0"
        records.append(row)
    result["records"] = records
    result["summary_delta_over_se"] = {
        metric: _finite_stats(np.asarray([row["delta_0p02_over_se"] for row in records
                                         if row["metric"] == metric and row["delta_0p02_over_se"] is not None]))
        for metric in METRICS
    }
    return result
