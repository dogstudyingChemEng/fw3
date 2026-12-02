"""SCFC-Select v3 entry point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

OUTPUTS = (
    "candidate_results.json", "pareto_frontier.json", "scene_performance.json",
    "storage_accounting.json", "routing_results.json", "update_cost.json", "audit.json",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", type=Path)
    args = parser.parse_args()
    if args.describe:
        with args.describe.open("x", encoding="utf-8") as handle:
            json.dump({"version": 3, "artifact_type": "interface_smoke", "outputs": OUTPUTS}, handle, indent=2)
    else:
        parser.error("provide --describe OUTPUT")


if __name__ == "__main__":
    main()
