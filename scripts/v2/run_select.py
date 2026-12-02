#!/usr/bin/env python3
"""Run SCFC-Select v2 streaming search or one of its frozen ablations (dev only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scfc_select_v2.paths import ORDER, append_run_event
from scfc_select_v2.registry import lock_modules
from scfc_select_v2.search import SearchConfig, run_stream


DEPENDENCY = {
    "span_data": "1.0.0",
    "span_prompt": "1.0.0",
    "generative_core": "1.0.0",
    "span_metrics": "1.0.0",
    "function_signature": "1.0.0",
    "scfc_projection": "1.0.0",
    "lora_composition": "1.0.0",
    "v2_train": "1.0.0",
    "v2_state": "1.0.0",
    "v2_ops": "1.0.0",
    "v2_signatures": "1.0.0",
    "v2_eval": "1.0.0",
    "v2_search": "1.0.0",
    "v2_cost": "1.0.0",
}


def _temp_bank(root: Path, seed: int) -> dict[str, str]:
    return {
        scene: str(root / scene / f"seed{seed}" / "best_adapter")
        for scene in ("conll2003", "scierc", "wnut17", "fewnerd")
    }


def _independent_dev(root: Path, seed: int) -> dict[str, float]:
    values = {}
    for scene in ("conll2003", "scierc", "wnut17", "fewnerd"):
        path = root / scene / f"seed{seed}" / "evaluation.json"
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        values[scene] = float(evaluation["dev"]["span_multiset"]["f1"])
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=[
        "select", "single_global_dict", "no_compat_gate", "no_sparse_residual", "no_isolation",
        "history_full", "history_finite256", "history_none",
    ])
    parser.add_argument("--order", required=True, choices=["A", "B"])
    parser.add_argument("--seed", type=int, required=True, choices=[13, 42, 123])
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--temp-bank-root", type=Path,
                        default=Path("artifacts/scfc_select_v2/runs/phase2/independent"))
    parser.add_argument("--independent-root", type=Path,
                        default=Path("artifacts/scfc_select_v2/runs/phase2/independent"))
    parser.add_argument("--screening-size", type=int, default=512)
    args = parser.parse_args()

    lock_modules(
        ["v2_state", "v2_signatures", "v2_candidates", "v2_eval", "v2_search", "v2_cost"],
        tests="tests/test_select_v2_synthetic.py + GPU signature equivalence",
        dependency_closure=DEPENDENCY,
    )
    temp_adapters = _temp_bank(args.temp_bank_root, args.seed)
    for scene, path in temp_adapters.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"missing Phase-2 adapter for {scene}: {path}")
    independent = _independent_dev(args.independent_root, args.seed)
    config = SearchConfig(
        method=args.method,
        order=ORDER[args.order],
        seed=args.seed,
        temp_adapters=temp_adapters,
        independent_dev_f1=independent,
        screening_size=args.screening_size,
    )
    if args.method == "single_global_dict":
        config.single_global_dict = True
    elif args.method == "no_compat_gate":
        config.no_compat_gate = True
    elif args.method == "no_sparse_residual":
        config.include_families = ("A", "B")
    elif args.method == "no_isolation":
        config.no_isolation = True
    elif args.method.startswith("history_"):
        config.history_mode = args.method.replace("history_", "")
    append_run_event(
        "run_started", run_id=args.run_id, phase=5 if args.method in {
            "select", "single_global_dict", "no_compat_gate", "no_sparse_residual", "no_isolation"
        } else 7,
        method=args.method, order=args.order, seed=args.seed, output_dir=str(args.artifact_dir),
    )
    summary = run_stream(config, args.artifact_dir)
    append_run_event(
        "run_finished", run_id=args.run_id, method=args.method, order=args.order, seed=args.seed,
        status=summary["status"], deployment_total_bytes=summary["cost"]["deployment_total_bytes"],
        dev_f1={scene: summary["scene_states"][scene]["dev_f1"] for scene in summary["scene_states"]},
        output_dir=str(args.artifact_dir),
    )
    print(json.dumps({
        "run_id": args.run_id,
        "status": summary["status"],
        "groups": list(summary["groups"]),
        "dev_f1": {scene: summary["scene_states"][scene]["dev_f1"] for scene in summary["scene_states"]},
        "deployment_total_bytes": summary["cost"]["deployment_total_bytes"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
