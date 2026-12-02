#!/usr/bin/env python3
"""Post-freeze test evaluation for one scene/method, with an independent audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scfc_lora.span_metrics import compute_span_metrics
from scfc_select_v2.evaluate import Evaluator, scene_types
from scfc_select_v2.paths import SCENES, append_run_event, ensure_empty, write_json
from scfc_select_v2.state import load_system_state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--state-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--freeze-marker", type=Path,
                        default=Path("artifacts/scfc_select_v2/specs/final_freeze.json"))
    parser.add_argument("--source-run-id", default=None)
    args = parser.parse_args()
    if not args.freeze_marker.exists():
        raise RuntimeError("test evaluation is blocked: final freeze marker is absent")
    if (args.adapter_dir is None) == (args.state_dir is None):
        parser.error("exactly one of --adapter-dir/--state-dir is required")
    ensure_empty(args.output_dir)
    evaluator = Evaluator(args.output_dir, allow_test=True)
    try:
        if args.adapter_dir is not None:
            metrics = evaluator.evaluate_adapter(
                args.scene, args.adapter_dir, split="test", subset=False,
                cache_key=f"{args.scene}|test|{args.run_id}", tag="test",
            )
            source = {"adapter_dir": str(args.adapter_dir)}
        else:
            state = load_system_state(args.state_dir)
            deltas = state.materialize_scene(args.scene)
            metrics = evaluator.evaluate_deltas(
                args.scene, deltas, split="test", subset=False,
                cache_key=f"{args.scene}|test|{args.run_id}", tag="test",
            )
            source = {"state_dir": str(args.state_dir), "kind": state.scenes[args.scene].kind}
    finally:
        evaluator.close()
    prediction = Path(metrics["prediction_path"])
    rows = [json.loads(line) for line in prediction.read_text(encoding="utf-8").splitlines() if line.strip()]
    recomputed = compute_span_metrics(rows, scene_types(args.scene))
    matches = all(metrics.get(key) == recomputed.get(key) for key in (
        "span_multiset", "entity_set", "per_type", "invalid_entity_count",
    ))
    summary = {
        "run_id": args.run_id,
        "phase": 8,
        "method": "post_freeze_test",
        "scene": args.scene,
        "source_run_id": args.source_run_id,
        "status": "complete_test_after_freeze",
        "test": metrics,
        "test_samples": len(rows),
        "expected_test_samples": sum(1 for line in Path(SCENES[args.scene]["test"]).read_text(encoding="utf-8").splitlines() if line.strip()),
        "test_sample_count_matches": len(rows) == sum(1 for line in Path(SCENES[args.scene]["test"]).read_text(encoding="utf-8").splitlines() if line.strip()),
        "audit": {
            "samples": len(rows),
            "sample_count_matches": int(metrics.get("evaluated_samples", -1)) == len(rows),
            "metric_matches": matches,
            "recomputed": recomputed,
        },
        "selection_policy": "no test metric was used for any selection decision",
        "source": source,
    }
    write_json(args.output_dir / "test_evaluation.json", summary)
    append_run_event("run_finished", run_id=args.run_id, phase=8, method="post_freeze_test",
                     scene=args.scene, status=summary["status"], output_dir=str(args.output_dir))
    print(json.dumps({"run_id": args.run_id, "scene": args.scene,
                      "test_micro_f1": metrics["span_multiset"]["f1"],
                      "audit_matches": matches}, ensure_ascii=False))


if __name__ == "__main__":
    main()
