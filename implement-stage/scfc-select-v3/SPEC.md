# SCFC-Select v3 implementation

Base commit: none (the workspace has no usable Git repository).

Extend the verified v2 numerical and extraction implementations through a separate v3 entry point. Preserve historical code, runs and v1 results. Inputs: ordered scenes, independently trained temporary adapters (or a training request), common response signatures, registered schemas and raw-text router prototypes. Outputs per admission: candidate_results.json, pareto_frontier.json, scene_performance.json, storage_accounting.json, routing_results.json, update_cost.json and audit.json, plus reloadable deployment states.

The four candidate families are coefficient-only, shared plus joint low-rank residual, shared plus block-sparse residual, and isolation. Evaluate every candidate under one deterministic 2048-example dev screening policy, then re-evaluate the explicitly selected candidate on complete dev; retain exact nondominated screening vectors of actual deployment bytes, macro/micro/worst F1 and each old scene's F1, with the selected full-dev result recorded separately. Keep dictionary consolidation separately callable. Report measured storage phases, compatibility diagnostics and routing under common conditions.

Success command: `python -m pytest -q tests/test_select_v3*.py` plus real seed13 order/reverse GPU runs with explicit policies and measured routing. Synthetic fixtures verify plumbing, not scientific performance. The current goal includes the real GPU campaign and a six-question report; no research superiority claim follows from tests alone.
