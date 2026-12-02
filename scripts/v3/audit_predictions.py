#!/usr/bin/env python3
"""CPU-only numeric crosscheck of v3 candidate and routing prediction files.

Completed and still-running runs are accepted. Only ready admission artifacts
are checked; unfinished steps/routing remain pending. Source files are read-only.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scfc_lora.evaluation_engine import aggregate_metrics  # noqa: E402
from scfc_lora.span_metrics import compute_span_metrics  # noqa: E402
from scfc_select_v2.evaluate import scene_types  # noqa: E402


class AuditError(ValueError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(result, dict), f"expected JSON object: {path}")
    return result


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def compare(expected: Any, actual: Any, label: str) -> None:
    if isinstance(actual, Mapping):
        require(isinstance(expected, Mapping) and set(expected) == set(actual), f"{label}: keys differ")
        for key in actual:
            compare(expected[key], actual[key], f"{label}/{key}")
    elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
        require(isinstance(expected, (int, float)) and not isinstance(expected, bool)
                and math.isfinite(expected), f"{label}: invalid stored number")
        equal = expected == actual if isinstance(actual, int) else math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-12)
        require(equal, f"{label}: stored={expected!r}, recomputed={actual!r}")
    else:
        require(expected == actual, f"{label}: stored={expected!r}, recomputed={actual!r}")


def check_metric(expected: Mapping[str, Any], actual: Mapping[str, Any], label: str) -> None:
    for name in ("span_multiset", "entity_set"):
        if name == "entity_set" and name not in expected:
            continue
        recorded = expected[name]
        for key in ("tp", "fp", "fn", "f1"):
            compare(recorded[key], actual[name][key], f"{label}/{name}/{key}")
        for key in ("precision", "recall"):
            if key in recorded:
                compare(recorded[key], actual[name][key], f"{label}/{name}/{key}")
    require("samples" in expected or "evaluated_samples" in expected, f"{label}: sample count missing")
    for key in ("samples", "evaluated_samples"):
        if key in expected:
            compare(expected[key], actual["samples"], f"{label}/{key}")
    if "f1" in expected:
        compare(expected["f1"], actual["span_multiset"]["f1"], f"{label}/f1")


class Predictions:
    """Parse each unique prediction once; retain compact summaries for reuse."""

    def __init__(self) -> None:
        self.files: dict[str, dict[str, Any]] = {}
        self.details: dict[str, dict[str, Any]] = {}
        self.examples: dict[tuple[str, str, str], str] = {}

    def resolve(self, value: str, run: Path) -> Path:
        path = Path(value)
        choices = [path] if path.is_absolute() else [ROOT / path, run / path]
        for choice in choices:
            if choice.is_file():
                return choice.resolve()
        raise AuditError(f"missing prediction file: {value}")

    def inspect(self, value: str, run: Path, *, retain_details: bool = False) -> dict[str, Any]:
        path = self.resolve(value, run)
        key = str(path)
        if key not in self.files or retain_details and key not in self.details:
            before = path.stat()
            sha = hashlib.sha256()
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            details = {}
            with path.open("rb") as handle:
                for number, line in enumerate(handle, 1):
                    sha.update(line)
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    scene, example = row["scene_id"], row["example_id"]
                    uid = f"{scene}:{example}"
                    require(row.get("uid") == uid and uid not in details, f"{path}:{number}: invalid/duplicated uid")
                    identity = digest({name: row[name] for name in ("scene_id", "example_id", "text", "tokens", "token_count", "gold_entities")})
                    prediction = digest({name: row.get(name) for name in
                                         ("raw_generation", "parsed_prediction", "json_syntax_valid", "json_structure_valid", "parse_error", "generated_tokens", "hit_max_new_tokens")})
                    details[uid] = {"scene_id": scene, "example_identity": identity,
                                    "prediction_identity": prediction, **{name: row.get(name) for name in
                                    ("routed_scene", "route_rank", "route_probability", "mean_self_logprob")}}
                    grouped[scene].append(row)
            after = path.stat()
            require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f"prediction changed during audit: {path}")
            require(bool(details), f"empty prediction file: {path}")
            record = {"path": key, "sha256": sha.hexdigest(), "samples": len(details), "references_checked": 0,
                      "scenes": {scene: compute_span_metrics(rows, scene_types(scene)) for scene, rows in grouped.items()},
                      "example_digests": {scene: digest(sorted((uid, row["example_identity"]) for uid, row in details.items() if row["scene_id"] == scene))
                                          for scene in grouped}}
            if key in self.files:
                compare(self.files[key]["sha256"], record["sha256"], f"{key}/stable_sha256")
                record["references_checked"] = self.files[key]["references_checked"]
            self.files[key] = record
            if retain_details:
                self.details[key] = details
        self.files[key]["references_checked"] += 1
        return self.files[key]

    def same_examples(self, run: Path, scene: str, stage: str, record: Mapping[str, Any]) -> None:
        key = (str(run), scene, stage)
        value = record["example_digests"][scene]
        if key in self.examples:
            compare(self.examples[key], value, f"{run.name}/{scene}/{stage}/same_examples")
        else:
            self.examples[key] = value

    def evaluation(self, evaluation: Mapping[str, Any], *, run: Path, scene: str,
                   seen: list[str], stage: str, previous: Mapping[str, float], label: str) -> dict[str, Any]:
        screen = stage == "screen"
        compare(evaluation["evaluation_stage"], stage, f"{label}/stage")
        compare(evaluation["subset"], screen, f"{label}/subset")
        compare(evaluation["subset_size"], 2048 if screen else None, f"{label}/subset_size")
        require(set(evaluation["metrics"]) == set(seen), f"{label}: missing/extra old or new scene")
        actual = {}
        for name, expected in evaluation["metrics"].items():
            record = self.inspect(expected["prediction_path"], run)
            require(set(record["scenes"]) == {name}, f"{label}/{name}: wrong true scene in predictions")
            if expected.get("prediction_sha256") is not None:
                compare(expected["prediction_sha256"], record["sha256"], f"{label}/{name}/sha256")
            check_metric(expected, record["scenes"][name], f"{label}/{name}")
            for key, value in (("subset", screen), ("subset_size", 2048 if screen else None)):
                if key in expected:
                    compare(expected[key], value, f"{label}/{name}/{key}")
            if screen:
                require(record["samples"] <= 2048, f"{label}/{name}: screen exceeds 2048 examples")
            self.same_examples(run, name, stage, record)
            actual[name] = record["scenes"][name]
        values = {name: metric["span_multiset"]["f1"] for name, metric in actual.items()}
        pooled = aggregate_metrics(actual)
        result = {"scene_f1": values, "macro_f1": sum(values.values()) / len(values),
                  "micro_f1": pooled["micro_span"]["f1"], "worst_f1": min(values.values()),
                  "new_scene_f1": values[scene], "old_scene_f1": {name: value for name, value in values.items() if name != scene}}
        require(set(previous) == set(seen) - {scene}, f"{label}: preceding selected baseline missing")
        result["old_scene_delta"] = {name: values[name] - previous[name] for name in previous}
        for key, value in result.items():
            compare(evaluation[key], value, f"{label}/{key}")
        return result


def audit_routes(path: Path, run: Path, seen: list[str], predictions: Predictions) -> dict[str, Any]:
    routing = read_json(path)
    require(routing["scenes"] == sorted(seen), f"{path}: routing scenes differ")
    compare(routing["split"], "dev", f"{path}/split")
    compare(routing["subset_size"], 2048, f"{path}/subset_size")
    routes_path = predictions.resolve(routing["routes_path"], run)
    routes = {}
    for line in routes_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        require(entry["uid"] not in routes, f"{routes_path}: duplicated route uid")
        top = entry["top"]
        require(len(top) == min(2, len(seen)) and len({item["scene"] for item in top}) == len(top), f"{routes_path}: invalid Top-2 size")
        for index, item in enumerate(top, 1):
            require(item["scene"] in seen and item["rank"] == index, f"{routes_path}: invalid route label/rank")
        routes[entry["uid"]] = top
    compare(routing["samples"], len(routes), f"{path}/samples")
    require(bool(routes), f"{path}: empty routes")
    baseline, method_rows = None, {}
    mode_count = 0
    try:
        for method in ("selected", "independent"):
            method_rows[method] = {}
            for mode in ("oracle", "routed_top1", "routed_top2"):
                label = f"{path}/{method}/{mode}"
                expected = routing["methods"][method][mode]
                record = predictions.inspect(expected["prediction_path"], run, retain_details=True)
                rows = predictions.details[record["path"]]
                require(set(rows) == set(routes), f"{label}: routes/prediction examples differ")
                identity = {uid: row["example_identity"] for uid, row in rows.items()}
                if baseline is None:
                    baseline = identity
                compare(identity, baseline, f"{label}/same_examples")
                require(set(record["scenes"]) == set(seen), f"{label}: true-scene coverage differs")
                for scene in seen:
                    predictions.same_examples(run, scene, "screen", record)
                    check_metric(expected["scenes"][scene], record["scenes"][scene], f"{label}/{scene}")
                actual = aggregate_metrics(record["scenes"])
                for key in ("macro_span_f1", "macro_entity_set_f1", "micro_span", "micro_entity_set"):
                    compare(expected[key], actual[key], f"{label}/{key}")
                compare(expected["samples"], record["samples"], f"{label}/samples")
                compare(expected["worst_span_f1"], min(value["span_multiset"]["f1"] for value in record["scenes"].values()), f"{label}/worst")
                compare(expected["scene_routing_accuracy"], sum(row["scene_id"] == row["routed_scene"] for row in rows.values()) / len(rows), f"{label}/routing_accuracy")
                if expected.get("prediction_sha256") is not None:
                    compare(expected["prediction_sha256"], record["sha256"], f"{label}/sha256")
                for uid, row in rows.items():
                    if mode == "oracle":
                        compare(row["routed_scene"], row["scene_id"], f"{label}/{uid}/oracle_scene")
                    else:
                        matching = [item for item in routes[uid] if item["scene"] == row["routed_scene"]]
                        require(bool(matching), f"{label}/{uid}: selected label absent from Top-2 routes")
                        route = matching[0]
                        compare(row["route_rank"], route["rank"], f"{label}/{uid}/rank")
                        compare(row["route_probability"], route["probability"], f"{label}/{uid}/probability")
                        if mode == "routed_top1":
                            compare(row["routed_scene"], routes[uid][0]["scene"], f"{label}/{uid}/top1_scene")
                    score = row["mean_self_logprob"]
                    require(isinstance(score, (int, float)) and math.isfinite(score), f"{label}/{uid}: invalid self likelihood")
                method_rows[method][mode] = rows
                mode_count += 1
        # Modes that retain the same routed completion must agree exactly.
        fully_reconstructed = 0
        for method, modes in method_rows.items():
            retained = {}
            for rows in modes.values():
                for uid, row in rows.items():
                    key = (uid, row["routed_scene"])
                    value = (row["prediction_identity"], row["mean_self_logprob"])
                    if key in retained:
                        compare(value, retained[key], f"{path}/{method}/{uid}/same_completion")
                    retained[key] = value
            for uid, top in routes.items():
                available = [item for item in top if (uid, item["scene"]) in retained]
                winner = min(available, key=lambda item: (-retained[(uid, item["scene"])][1], item["rank"], item["scene"]))
                compare(modes["routed_top2"][uid]["routed_scene"], winner["scene"], f"{path}/{method}/{uid}/top2_known_options")
                fully_reconstructed += int(len(available) == len(top))
        return {"status": "passed", "modes_checked": mode_count, "examples": len(routes),
                "fully_reconstructed_top2_decisions": fully_reconstructed,
                "total_top2_decisions": len(routes) * 2,
                "top2_scope": "winner label/rank/probability and argmax over retained options checked; unselected Top-2 alternatives are not all saved"}
    finally:
        predictions.details.clear()


def audit_run(run: Path, predictions: Predictions) -> dict[str, Any]:
    config = read_json(run / "run_config.json")
    summary = read_json(run / "run_summary.json") if (run / "run_summary.json").is_file() else {}
    complete = summary.get("status") == "complete"
    result = {"source": str(run), "status": "passed", "steps": [], "pending": []}
    previous_screen, previous_full = {}, {}
    for index, scene in enumerate(config["order"]):
        directory = run / f"step{index}_{scene}"
        candidate_file = directory / "candidate_results.json"
        if not candidate_file.is_file():
            require(not complete, f"completed run lacks {candidate_file}")
            result["pending"].append(f"step{index}_{scene}: candidate results not ready")
            break
        candidates = read_json(candidate_file)["candidates"]
        require(bool(candidates), f"{candidate_file}: empty candidates")
        ids = [row["candidate_id"] for row in candidates]
        require(len(ids) == len(set(ids)), f"{candidate_file}: duplicated candidate")
        selected = [row for row in candidates if row.get("full_dev_evaluation") is not None]
        require(len(selected) == 1, f"{candidate_file}: expected one selected full-dev recheck")
        seen = list(config["order"][:index + 1])
        screens = {}
        for candidate in candidates:
            label = f"{directory.name}/{candidate['candidate_id']}"
            actual = predictions.evaluation(candidate["evaluation"], run=run, scene=scene, seen=seen,
                                            stage="screen", previous=previous_screen, label=label)
            for key in ("macro_f1", "micro_f1", "worst_f1", "old_scene_f1", "old_scene_delta"):
                compare(candidate["vector"][key], actual[key], f"{label}/vector/{key}")
            screens[candidate["candidate_id"]] = actual
        chosen = selected[0]
        full = predictions.evaluation(chosen["full_dev_evaluation"], run=run, scene=scene, seen=seen,
                                       stage="full_dev_selected", previous=previous_full,
                                       label=f"{directory.name}/{chosen['candidate_id']}/full")
        previous_screen, previous_full = screens[chosen["candidate_id"]]["scene_f1"], full["scene_f1"]
        routing_path = directory / "routing_results.json"
        ready = routing_path.is_file() and read_json(routing_path).get("status") == "complete"
        if ready:
            routing = audit_routes(routing_path, run, seen, predictions)
        else:
            require(not complete, f"completed run lacks completed routing: {routing_path}")
            routing = {"status": "pending", "reason": "routing results still in progress"}
            result["pending"].append(f"{directory.name}: routing results still in progress")
        result["steps"].append({"scene": scene, "candidates_checked": len(candidates),
                                "full_dev_checked": True, "selected_candidate": chosen["candidate_id"], "routing": routing})
    if not complete:
        result["pending"].append("run_summary.json does not yet declare the run complete")
    if result["pending"]:
        result["status"] = "pending"
    return result


def audit_predictions(run_dirs: list[str | Path], output_path: str | Path) -> dict[str, Any]:
    runs, output = sorted({Path(path).resolve() for path in run_dirs}), Path(output_path).resolve()
    require(bool(runs), "at least one --run is required")
    require(not output.exists(), f"audit output already exists: {output}")
    for run in runs:
        require(not output.is_relative_to(run), "audit output must be outside every source run")
    predictions = Predictions()
    results = []
    for run in runs:
        try:
            results.append(audit_run(run, predictions))
        except (AuditError, OSError, KeyError, TypeError, ValueError) as error:
            results.append({"source": str(run), "status": "failed", "error": str(error)})
    status = "failed" if any(row["status"] == "failed" for row in results) else ("pending" if any(row["status"] == "pending" for row in results) else "passed")
    report = {"status": status, "created_at": datetime.now(timezone.utc).isoformat(), "runs": results,
              "unique_prediction_files": len(predictions.files), "files": list(predictions.files.values()),
              "sources_modified": False,
              "scope": "raw prediction JSONL numeric consistency using frozen span scoring; no GPU or new inference; saved gold annotations are not independently relabeled"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=Path, required=True, help="run directory; repeat for all campaign runs")
    parser.add_argument("--output", type=Path, required=True, help="new JSON audit file outside source runs")
    args = parser.parse_args()
    try:
        report = audit_predictions(args.run, args.output)
    except (AuditError, OSError) as error:
        parser.exit(1, f"audit_predictions: {error}\n")
    print(json.dumps({"status": report["status"], "unique_prediction_files": report["unique_prediction_files"], "output": str(args.output)}))
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
