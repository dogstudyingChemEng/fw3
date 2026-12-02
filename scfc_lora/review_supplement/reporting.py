"""Read-only B2/B3 reports from raw predictions and real deployment files.

Public APIs return JSON-compatible dictionaries and never write artifacts.
Missing evidence remains pending/None; malformed evidence raises ValueError.
New route manifests use the old ``{choices, files, version}`` format and live at
``rank_sweep/<dataset>/deployments/seed_<seed>/I<rank>/manifest.json`` or
``dare/deployments/seed_<seed>/DARE-r<rank>/manifest.json``. Their file paths are
relative to NEW (absolute paths are also accepted). Only CPU tensor packages,
never a model, are loaded for exact payload accounting.
"""
from __future__ import annotations

import math
from pathlib import Path
from statistics import mean
from typing import Any, Mapping

import numpy as np

from scfc_lora.span_metrics import _prf
from scfc_lora.supplement.decisions import paired_summary
from .analysis import METRICS, _gold_signature, read_json, recovery, row_counts, sha256


THRESHOLD = 0.95
SHARED_POLICIES = {
    "crossner": ("P", "V", "V2", "F2-src0", "F2"),
    "fewnerd": ("P", "O-P", "V", "V2"),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _registered(values, label: str) -> list[str]:
    result = list(map(str, values))
    _require(bool(result) and len(result) == len(set(result)), f"Invalid {label}")
    return result


class _Evidence:
    def __init__(self, old_root: Path, new_root: Path, cfg: Mapping[str, Any], dataset: str):
        self.old, self.new, self.cfg, self.dataset = old_root, new_root, cfg, dataset
        self.hashes: dict[str, str] = {}
        self.manifest = self.json(old_root / "m0_data" / f"{dataset}_manifest.json")
        self.frozen = self.json(old_root / dataset / "test_freeze.json")
        self.scenes = sorted(self.manifest["scenes"])
        self.source = self.frozen["source"]
        self.seeds = _registered(cfg[f"{dataset}_seeds"], "registered seeds")
        _require(self.source in self.scenes and len(self.scenes) > 1, "Missing source or targets")
        _require(self.seeds == list(map(str, self.frozen["expected_seeds"])), "Old/new seeds differ")
        _require(set(self.frozen["schema_types"]) == set(self.scenes), "Old scenes differ")
        for scene in self.scenes:
            _require(self.frozen["schema_types"][scene] == self.manifest["scenes"][scene]["types"],
                     f"Schema differs: {scene}")
        self.units: dict[Path, dict] = {}
        self.packages: dict[Path, dict] = {}

    def digest(self, path: Path) -> str:
        path = path.resolve()
        if str(path) not in self.hashes:
            self.hashes[str(path)] = sha256(path)
        return self.hashes[str(path)]

    def json(self, path: Path):
        value = read_json(path)
        self.digest(path)
        return value

    def protocol(self, digest: str) -> None:
        path = self.new / "protocol.json"
        _require(digest == self.digest(path), "New test freeze protocol hash differs")
        _require(self.json(path) == dict(self.cfg), "Supplied config differs from frozen protocol")

    def unit(self, path: Path, scene: str, candidate: str, seed: str,
             *, new: bool = False, expected_files: set[Path] | None = None) -> dict:
        path = path.resolve()
        if path in self.units:
            return self.units[path]
        stored = self.json(path / "metrics.json")
        evaluation = self.json(path / "eval_config.json")
        identity = evaluation["identity"]
        _require(identity["scene"] == scene and identity["candidate"] == candidate
                 and identity["split"] == "test", f"Evaluation identity differs: {path}")
        for field, config_key in (("batch_size", "eval_batch"), ("max_length", "max_length"),
                                  ("max_new_tokens", "max_new_tokens")):
            _require(evaluation[field] == self.cfg[config_key], f"Evaluation {field} differs: {path}")
        if new:
            _require(str(identity["seed"]) == seed and identity["dataset"] == self.dataset,
                     f"Evaluation seed/dataset differs: {path}")
            self.protocol(identity["protocol_sha256"])
        files = {Path(p).resolve() for p in identity["files"]}
        _require(bool(files), f"Evaluation has no deployed files: {path}")
        if expected_files is not None:
            _require(files == {p.resolve() for p in expected_files}, f"Evaluated package differs: {path}")
        for filename, digest in identity["files"].items():
            _require(self.digest(Path(filename)) == digest, f"Evaluation package hash differs: {filename}")
        expected = self.manifest["scenes"][scene]["test"]
        _require(bool(expected), f"Empty registered scene: {scene}")
        expected_ids = [sample["example_id"] for sample in expected]
        _require(len(set(expected_ids)) == len(expected_ids) and evaluation["example_ids"] == expected_ids,
                 f"Evaluation sample inventory differs: {path}")
        schemas = self.manifest["scenes"][scene]["types"]
        totals = np.zeros((2, 3), dtype=np.int64)
        rows_path = path / "predictions.jsonl"
        count = 0
        import json
        with rows_path.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                _require(index < len(expected), f"Extra prediction row: {rows_path}")
                row, sample = json.loads(line), expected[index]
                _require("parsed_prediction" in row, f"Missing parsed prediction: {rows_path}:{index + 1}")
                _require(row["example_id"] == sample["example_id"] and row["scene_id"] == scene
                         and row["text"] == sample["text"] and row["token_count"] == len(sample["tokens"])
                         and _gold_signature(row["gold_entities"]) == _gold_signature(sample["entities"]),
                         f"Prediction/manifest identity differs: {rows_path}:{index + 1}")
                totals += row_counts(row, schemas)
                count += 1
        _require(count == len(expected) == stored["samples"], f"Incomplete prediction rows: {rows_path}")
        metrics = {}
        for index, metric in enumerate(METRICS):
            computed = _prf(*(int(value) for value in totals[index]))
            _require(all(computed[k] == stored[metric][k] for k in ("tp", "fp", "fn"))
                     and math.isclose(computed["f1"], stored[metric]["f1"], rel_tol=0, abs_tol=1e-12),
                     f"Raw counts disagree with stored metrics: {path}/{metric}")
            metrics[metric] = computed
        self.digest(rows_path)
        self.units[path] = {"samples": count, "metrics": metrics, "files": files,
                            "predictions_path": str(rows_path), "predictions_sha256": self.digest(rows_path)}
        return self.units[path]

    def storage(self, root: Path, manifest_path: Path, choices: Mapping[str, str],
                expected_files: set[Path]) -> dict:
        manifest = self.json(manifest_path)
        _require(manifest["choices"] == dict(choices), f"Route choices differ: {manifest_path}")
        files = {(root / filename).resolve() for filename in manifest["files"]}
        _require(files == {p.resolve() for p in expected_files}, f"Route file inventory differs: {manifest_path}")
        _require(manifest_path.resolve() not in files, "Route manifest cannot contain itself")
        from scfc_lora.supplement.packages import load_package, payload_bytes
        for path in sorted(files):
            if path not in self.packages:
                self.packages[path] = {"path": str(path), "sha256": self.digest(path),
                                       "package_bytes": path.stat().st_size,
                                       "payload_bytes": payload_bytes(load_package(path))}
        inventory = [self.packages[path] for path in sorted(files)]
        file_bytes = sum(row["package_bytes"] for row in inventory)
        routes = manifest_path.stat().st_size
        return {"status": "complete", "manifest_path": str(manifest_path.resolve()),
                "manifest_sha256": self.digest(manifest_path), "choices": dict(choices),
                "unique_files": inventory, "unique_package_count": len(files),
                "payload_bytes": sum(row["payload_bytes"] for row in inventory),
                "package_file_bytes": file_bytes, "routing_manifest_bytes": routes,
                "package_bytes": file_bytes + routes,
                "accounting": "unique resolved deployment files plus actual routing manifest bytes"}


def _population(rows: Mapping[str, dict], names: list[str]) -> dict:
    available = {name: rows[name] for name in names if rows[name]["status"] == "complete"}
    complete = len(available) == len(names)
    ratios = {name: row["recovery"] for name, row in available.items() if row["recovery"] is not None}
    violations = [name for name, ratio in ratios.items() if ratio < THRESHOLD]
    undefined = [name for name, row in available.items() if row["recovery"] is None]
    return {"status": "complete" if complete else "pending", "denominator": len(names),
            "observed_count": len(available), "missing_scenes": [s for s in names if s not in available],
            "macro_f1": mean(row["counts"]["f1"] for row in available.values()) if complete else None,
            "reference_macro_f1": mean(row["reference_counts"]["f1"] for row in available.values()) if complete else None,
            "violation_count": len(violations) if complete else None, "observed_violation_scenes": violations,
            "undefined_count": len(undefined) if complete else None, "observed_undefined_scenes": undefined,
            "all_feasible": not violations and not undefined if complete else None,
            "minimum_recovery": min(ratios.values()) if complete and ratios else None,
            "worst_scenes": [name for name, ratio in ratios.items() if ratio == min(ratios.values())]
                            if complete and ratios else []}


def _record(evidence: _Evidence, seed: str, choices: Mapping[str, str], paths: Mapping[str, Path],
            manifest_path: Path, *, new: bool, references: Mapping[str, dict] | None = None,
            expected_files: Mapping[str, set[Path]] | None = None, blocked: list[str] | None = None) -> dict:
    _require(set(choices) == set(evidence.scenes), "Method omits a registered scene")
    units, missing = {}, list(blocked or [])
    for scene in evidence.scenes:
        if blocked:
            units[scene] = None
            continue
        try:
            units[scene] = evidence.unit(paths[scene], scene, choices[scene], seed, new=new,
                                         expected_files=expected_files[scene] if expected_files else None)
        except FileNotFoundError as error:
            units[scene] = None
            missing.append(str(error.filename))
    refs = references if references is not None else units
    result = {"origin": "postreview_new" if new else "historical_recomputed", "choices": dict(choices),
              "metrics": {}, "prediction_evidence": {scene: {k: unit[k] for k in
              ("samples", "predictions_path", "predictions_sha256")} if unit else None
              for scene, unit in units.items()}, "missing_evidence": missing}
    for metric in METRICS:
        rows = {}
        for scene in evidence.scenes:
            selected, reference = units[scene], refs[scene]
            if selected is None or reference is None:
                rows[scene] = {"status": "pending", "candidate": choices[scene], "counts": None,
                               "reference_counts": reference["metrics"][metric] if reference else None,
                               "recovery": None, "f1_difference": None, "violation": None}
                continue
            scores, baseline = selected["metrics"][metric], reference["metrics"][metric]
            ratio = recovery(scores["f1"], baseline["f1"])
            rows[scene] = {"status": "complete", "candidate": choices[scene], "counts": scores,
                           "reference_counts": baseline, "recovery": ratio,
                           "f1_difference": scores["f1"] - baseline["f1"],
                           "violation": ratio < THRESHOLD if ratio is not None else None,
                           "reference_status": "defined" if ratio is not None else "zero_reference"}
        result["metrics"][metric] = {"per_scene": rows,
            "all_services": _population(rows, evidence.scenes),
            "targets": _population(rows, [s for s in evidence.scenes if s != evidence.source])}
    try:
        if blocked or any(unit is None for unit in units.values()):
            raise FileNotFoundError("Deployment cannot be linked to all evaluated scenes")
        files = set().union(*(unit["files"] for unit in units.values()))
        result["cost"] = evidence.storage(evidence.new if new else evidence.old, manifest_path, choices, files)
    except FileNotFoundError as error:
        result["cost"] = {"status": "pending", "reason": str(error), "manifest_path": str(manifest_path),
                          "payload_bytes": None, "package_bytes": None, "routing_manifest_bytes": None}
        missing.append(str(error.filename or error))
    result["status"] = "pending" if missing else "complete"
    return result


def _with_reference_cost(record: dict, reference: dict) -> None:
    for label in ("payload", "package"):
        value, base = record["cost"][f"{label}_bytes"], reference["cost"][f"{label}_bytes"]
        record["cost"][f"reference_{label}_bytes"] = base
        record["cost"][f"{label}_savings"] = 1 - value / base if value is not None and base else None
    for metric in METRICS:
        passed = record["metrics"][metric]["all_services"]["all_feasible"]
        for label in ("payload", "package"):
            saving = record["cost"][f"{label}_savings"]
            record["metrics"][metric]["all_services"][f"passes_with_positive_{label}_saving"] = (
                passed and saving > 0 if passed is not None and saving is not None else None)


def _old_records(evidence: _Evidence, seed: str, policies: tuple[str, ...]) -> tuple[dict, dict]:
    records = {}
    reference_choices = dict.fromkeys(evidence.scenes, "i8")
    base = evidence.old / evidence.dataset / f"seed_{seed}"
    references = {scene: evidence.unit(base / scene / "i8" / "test", scene, "i8", seed)
                  for scene in evidence.scenes}
    for policy in ("I8", *[p for p in policies if p != "I8"]):
        if policy == "I8":
            choices = reference_choices
        elif policy == "I3":
            choices = evidence.frozen["baselines"][seed][policy]["choices"]
        else:
            choices = evidence.frozen["seeds"][seed]["policies"][policy]["choices"]
        for scene, candidate in choices.items():
            _require(candidate in evidence.frozen["test_union"][seed][scene], "Old test choice is not frozen")
        record = _record(evidence, seed, choices,
                         {scene: base / scene / candidate / "test" for scene, candidate in choices.items()},
                         evidence.old / evidence.dataset / "deployments" / f"seed_{seed}" / policy / "manifest.json",
                         new=False, references=references)
        _with_reference_cost(record, record if policy == "I8" else records["I8"])
        records[policy] = record
    return records, references


def _aggregate(per_seed: Mapping[str, dict], methods: list[str]) -> dict:
    result = {}
    for method in methods:
        records = {seed: values[method] for seed, values in per_seed.items()}
        entry = {"status": "complete" if all(r["status"] == "complete" for r in records.values()) else "pending",
                 "metrics": {}, "cost": {}}
        for metric in METRICS:
            entry["metrics"][metric] = {}
            for population in ("all_services", "targets"):
                rows = {seed: row["metrics"][metric][population] for seed, row in records.items()}
                complete = all(row["status"] == "complete" for row in rows.values())
                entry["metrics"][metric][population] = {
                    "denominator": sum(row["denominator"] for row in rows.values()),
                    "total_seeds": len(rows), "observed_count": sum(row["observed_count"] for row in rows.values()),
                    "violation_count": sum(row["violation_count"] for row in rows.values()) if complete else None,
                    "violation_count_by_seed": {seed: row["violation_count"] for seed, row in rows.items()},
                    "undefined_count": sum(row["undefined_count"] for row in rows.values()) if complete else None,
                    "feasible_seed_count": sum(row["all_feasible"] for row in rows.values()) if complete else None,
                    "feasible_by_seed": {seed: row["all_feasible"] for seed, row in rows.items()},
                    "macro_f1": mean(row["macro_f1"] for row in rows.values()) if complete else None,
                    "macro_f1_by_seed": {seed: row["macro_f1"] for seed, row in rows.items()},
                    "minimum_recovery_by_seed": {seed: row["minimum_recovery"] for seed, row in rows.items()}}
                if population == "all_services":
                    for label in ("payload", "package"):
                        passed = [row[f"passes_with_positive_{label}_saving"] for row in rows.values()]
                        entry["metrics"][metric][population][f"positive_{label}_saving_feasible_seeds"] = (
                            sum(passed) if all(value is not None for value in passed) else None)
        for field in ("payload_bytes", "package_bytes", "payload_savings", "package_savings"):
            values = {seed: row["cost"][field] for seed, row in records.items()}
            entry["cost"][field] = {"per_seed": values, "mean": mean(values.values())
                                    if all(value is not None for value in values.values()) else None}
        result[method] = entry
    return result


def _paired(per_seed: Mapping[str, dict], left: str, right: str, metric: str) -> dict:
    lhs = {seed: methods[left]["metrics"][metric]["all_services"]["macro_f1"] for seed, methods in per_seed.items()}
    rhs = {seed: methods[right]["metrics"][metric]["all_services"]["macro_f1"] for seed, methods in per_seed.items()}
    missing = [seed for seed in lhs if lhs[seed] is None or rhs[seed] is None]
    if missing:
        return {"status": "pending", "expected_n": len(lhs), "missing_seeds": missing,
                "mean": None, "ci95": None, "p_two_sided": None}
    result = dict(paired_summary(lhs, rhs), status="complete", expected_n=len(lhs),
                  sampling_unit="seed; within-seed all-scene macro F1")
    sd, average = result["std_ddof1"], result["mean"]
    if sd is None:
        result.update(t_statistic=None, p_two_sided=None, test_status="insufficient_seeds")
    elif sd == 0:
        result.update(t_statistic=0.0 if average == 0 else None,
                      p_two_sided=1.0 if average == 0 else 0.0,
                      test_status="degenerate_zero_variance")
    else:
        from scipy.stats import t
        statistic = average / (sd / math.sqrt(result["n"]))
        result.update(t_statistic=statistic, p_two_sided=float(2 * t.sf(abs(statistic), result["n"] - 1)),
                      test_status="student_t")
    return result


def summarize_rank_sweep(old_root: str | Path, new_root: str | Path, cfg: Mapping[str, Any]) -> dict:
    """B2: every registered rank/seed, I3/I8, and the prescribed shared controls.

    New predictions require their per-rank test freeze; missing units or routes
    remain explicit pending rows. Corrupt counts, identities, hashes, or routes
    fail closed. The caller owns writing the returned report under NEW.
    """
    old_root, new_root = Path(old_root).resolve(), Path(new_root).resolve()
    result = {"kind": "postreview_rank_sweep_raw_report", "datasets": {}, "input_sha256": {},
              "threshold": THRESHOLD, "split": "test", "rank_selection": "none; all registered ranks reported",
              "interpretation": "empirical tested discrete ranks; no monotonicity or optimal-rank claim"}
    for dataset, ranks in cfg["rank_sweep"].items():
        _require(dataset in SHARED_POLICIES, f"Unknown dataset: {dataset}")
        _registered(ranks, "ranks")
        _require(all(isinstance(r, int) and not isinstance(r, bool) and r > 0 and r not in (3, 8) for r in ranks),
                 "New scan ranks must be positive distinct nonhistorical integers")
        evidence = _Evidence(old_root, new_root, cfg, dataset)
        methods = [f"I{rank}" for rank in sorted([3, 8, *ranks])] + list(SHARED_POLICIES[dataset])
        per_seed = {}
        for seed in evidence.seeds:
            records, references = _old_records(evidence, seed, ("I3", *SHARED_POLICIES[dataset]))
            for rank in ranks:
                candidate = f"i{rank}"
                base = new_root / "rank_sweep" / dataset / f"seed_{seed}"
                paths = {scene: base / scene / candidate / "test" for scene in evidence.scenes}
                files = {scene: {base / scene / candidate / "deploy.pt"} for scene in evidence.scenes}
                freeze_path = base / f"{candidate}_test_freeze.json"
                blocked = []
                try:
                    frozen = evidence.json(freeze_path)
                    evidence.protocol(frozen["identity"]["protocol_sha256"])
                    _require(str(frozen["identity"]["seed"]) == seed and frozen["identity"]["rank"] == rank
                             and frozen["identity"]["dataset"] == dataset, "Rank test freeze identity differs")
                    _require(frozen["selection"] == "fixed_rank_final_checkpoint_no_dev_selection",
                             "Independent rank was not fixed before test")
                    _require(set(frozen["files"]) == set(evidence.scenes), "Rank freeze omits scenes")
                    for scene in evidence.scenes:
                        path = next(iter(files[scene])).resolve()
                        row = frozen["files"][scene]
                        _require(Path(row["path"]).resolve() == path and row["sha256"] == evidence.digest(path),
                                 "Rank package differs from freeze")
                        _require(row["example_ids"] == [x["example_id"] for x in evidence.manifest["scenes"][scene]["test"]],
                                 "Rank test freeze example IDs differ")
                except FileNotFoundError as error:
                    blocked.append(str(error.filename))
                record = _record(evidence, seed, dict.fromkeys(evidence.scenes, candidate), paths,
                    new_root / "rank_sweep" / dataset / "deployments" / f"seed_{seed}" / f"I{rank}" / "manifest.json",
                    new=True, references=references, expected_files=files, blocked=blocked)
                _with_reference_cost(record, records["I8"])
                records[f"I{rank}"] = record
            for rank in [3, 8, *ranks]:
                records[f"I{rank}"]["rank_protocol"] = {
                    "rank": rank, "alpha": cfg["alpha"], "alpha_over_rank": cfg["alpha"] / rank,
                    "theoretical_payload_savings": 1 - rank / 8,
                    "training": "independent final checkpoint; not SVD of I8"}
            per_seed[seed] = records
        comparisons = {f"I{rank} minus {right}": {metric: _paired(per_seed, f"I{rank}", right, metric)
                       for metric in METRICS} for rank in ranks for right in ("I8", "I3", *SHARED_POLICIES[dataset])}
        aggregate = _aggregate(per_seed, methods)
        result["datasets"][dataset] = {"expected_seeds": evidence.seeds, "source": evidence.source,
            "scenes": evidence.scenes, "registered_new_ranks": list(ranks), "methods": methods,
            "per_seed": per_seed, "aggregate": aggregate, "paired_descriptive_comparisons": comparisons,
            "status": "complete" if all(row["status"] == "complete" for row in aggregate.values()) else "pending"}
        result["input_sha256"].update(evidence.hashes)
    _require(bool(result["datasets"]), "No registered rank-sweep datasets")
    result["status"] = "complete" if all(d["status"] == "complete" for d in result["datasets"].values()) else "pending"
    return result


def summarize_dare(old_root: str | Path, new_root: str | Path, cfg: Mapping[str, Any]) -> dict:
    """B3 frozen test selections, same-seed comparisons, and two-test entity Holm.

    Exactly the three registered seeds and ranks 8/16/18 are retained. This
    reporting function never selects configurations or inspects unselected test
    predictions. A missing primary comparison leaves the entire Holm family
    pending rather than reducing its multiplicity.
    """
    old_root, new_root = Path(old_root).resolve(), Path(new_root).resolve()
    evidence = _Evidence(old_root, new_root, cfg, "crossner")
    _require(len(evidence.seeds) == 3, "B3 inference requires the three registered paired seeds")
    ranks = cfg["dare_output_ranks"]
    _require(sorted(ranks) == [8, 16, 18], "B3 must retain ranks 8, 16, and 18")
    freeze_path = new_root / "dare" / "test_freeze.json"
    frozen, blocked = None, []
    try:
        frozen = evidence.json(freeze_path)
        evidence.protocol(frozen["protocol_sha256"])
        _require(set(frozen["seeds"]) == set(evidence.seeds), "DARE freeze seed inventory differs")
        for seed in evidence.seeds:
            _require(set(frozen["seeds"][seed]) == set(map(str, ranks)), "DARE freeze rank inventory differs")
    except FileNotFoundError as error:
        blocked.append(str(error.filename))
    methods = ["I8", "F2-src0", "F2", *[f"DARE-r{rank}" for rank in ranks]]
    per_seed = {}
    for seed in evidence.seeds:
        records, references = _old_records(evidence, seed, ("F2-src0", "F2"))
        for rank in ranks:
            selection = frozen["seeds"][seed][str(rank)] if frozen is not None and not blocked else None
            candidate = selection["candidate"] if selection else f"unfrozen-r{rank}"
            base = new_root / "dare" / f"seed_{seed}" / candidate
            package = base / "deploy.pt"
            local_blocked = list(blocked)
            if not blocked:
                _require(candidate.endswith(f"_r{rank}"), "DARE selection output rank differs")
                try:
                    _require(frozen["deployment_sha256"][str(package.resolve())] == evidence.digest(package),
                             "DARE selected deployment hash differs")
                except FileNotFoundError as error:
                    local_blocked.append(str(error.filename))
            record = _record(evidence, seed, dict.fromkeys(evidence.scenes, candidate),
                {scene: base / scene / "test" for scene in evidence.scenes},
                new_root / "dare" / "deployments" / f"seed_{seed}" / f"DARE-r{rank}" / "manifest.json",
                new=True, references=references, expected_files={scene: {package} for scene in evidence.scenes},
                blocked=local_blocked)
            record["frozen_selection"] = selection
            record["calibration"] = "fixed_reference_no_full_grid" if rank == 8 and cfg["b1_mode"] == "matched_only" else "full_registered_dev_grid"
            _with_reference_cost(record, records["I8"])
            records[f"DARE-r{rank}"] = record
        per_seed[seed] = records
    comparisons = {}
    for left, right in (("F2-src0", "DARE-r16"), ("F2", "DARE-r18")):
        differences = {}
        for seed, records in per_seed.items():
            a, b = records[left]["cost"], records[right]["cost"]
            differences[seed] = {f"{label}_bytes_left_minus_right": a[f"{label}_bytes"] - b[f"{label}_bytes"]
                                 if a[f"{label}_bytes"] is not None and b[f"{label}_bytes"] is not None else None
                                 for label in ("payload", "package")}
        comparisons[f"{left} minus {right}"] = {
            "left": left, "right": right, "metrics": {metric: _paired(per_seed, left, right, metric) for metric in METRICS},
            "cost_differences_by_seed": differences}
    primary = [(name, row["metrics"]["entity_set"]) for name, row in comparisons.items()]
    holm_complete = all(row["p_two_sided"] is not None for _, row in primary)
    adjusted, running = {}, 0.0
    if holm_complete:
        for index, (name, row) in enumerate(sorted(primary, key=lambda item: item[1]["p_two_sided"])):
            running = max(running, min(1.0, (2 - index) * row["p_two_sided"]))
            adjusted[name] = running
    for name, row in primary:
        row["p_holm_two_primary_entity_tests"] = adjusted.get(name)
        row["holm_reject_at_0_05"] = adjusted[name] <= 0.05 if holm_complete else None
    aggregate = _aggregate(per_seed, methods)
    return {"kind": "postreview_dare_frozen_test_raw_report", "threshold": THRESHOLD, "split": "test",
            "status": "complete" if all(row["status"] == "complete" for row in aggregate.values()) else "pending",
            "expected_seeds": evidence.seeds, "scenes": evidence.scenes, "source": evidence.source,
            "output_ranks": list(ranks), "mode": cfg["b1_mode"], "per_seed": per_seed,
            "aggregate": aggregate, "primary_comparisons": comparisons,
            "holm": {"status": "complete" if holm_complete else "pending", "family_size": 2,
                     "family": list(comparisons), "metric": "entity_set", "alpha": 0.05,
                     "span_tests": "descriptive; outside the two-primary-entity-test Holm family"},
            "test_freeze": str(freeze_path), "input_sha256": evidence.hashes,
            "limitations": ["n=3 paired seeds; t intervals and tests are unstable; crossing zero is not equivalence",
                            "near tensor payload does not imply equal representation, training, or calibration budget",
                            "scope is this frozen DARE-TA low-rank adaptation, not all merge methods",
                            "post-review test evidence has historical exposure; no rank or hyperparameter selected from test"]}
