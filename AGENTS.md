# Repository Guidelines

## Project Structure & Module Organization

This Python research project studies LoRA parameter sharing for multi-scene entity extraction.

- `scfc_lora/` contains data adapters, training, routing, and extraction baselines.
- `scfc_select_v2/` preserves the earlier selector; `scfc_select_v3/` implements candidate selection, JVP signatures, deployment, and storage accounting.
- `scripts/`, including `scripts/v2/` and `scripts/v3/`, contains experiment launchers, audits, and reporting utilities.
- `tests/` holds pytest tests. `configs/` holds scene settings and external schema registries.
- `data/` and `data_repaired/` hold datasets; `artifacts/`, `logs/`, and `profile_output/` hold generated outputs. Research context lives in `AGENT.md`, `implement-stage/`, `specs/`, and `papers/`.

## Build, Test, and Development Commands

Run commands from the repository root. Install the recorded dependencies with `python -m pip install -r requirements.txt`; CUDA wheel selection and local data/model prerequisites are explained in `docs/USAGE.md`. No package build configuration is provided.

- `python -m pytest -q tests` — run the test suite.
- `python -m pytest -q tests/test_select_v3_core.py` — check core selection, storage, and routing behavior.
- `python -m scfc_lora.smoke_test --train --infer --out /tmp/scfc-level0-smoke` — exercise offline training and inference; this command recreates its output directory.
- `python -m scfc_select_v3.cli --describe /tmp/scfc-v3-interface.json` — write the interface artifact; choose an unused output path.
- `ruff check scfc_select_v3 scripts/v3 tests/test_select_v3_core.py` — run the documented v3 lint check.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` for functions/modules, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for constants. Follow nearby type annotations, dataclasses, and `pathlib.Path` usage. Keep changes focused; Ruff is used, but no formatter configuration is provided.

## Testing Guidelines

Name files `tests/test_<module>.py` and functions `test_<behavior>`. Use small deterministic fixtures and `tmp_path` for generated files. Add regression tests for changed numerical, serialization, or selection behavior. CUDA/model integration tests need suitable hardware and local checkpoints; report skipped checks. No coverage threshold is configured.

## Commit & Pull Request Guidelines

This repository starts with a research snapshot and has no established commit convention. Use concise imperative subjects, such as `Fix v3 deployment byte accounting`. PRs should describe the change, link relevant issues or specifications, list validation commands and skips, and identify affected experiment outputs.

## Experiment Reproducibility

Preserve existing datasets and run artifacts; never commit them. Share selected aggregate records through `records/`. Use a fresh output directory for each v3 run, and record seeds, configuration, model paths, and data splits. Distinguish smoke checks from scientific results; document screening versus full-dev evaluation explicitly.
