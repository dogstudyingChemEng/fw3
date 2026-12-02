"""Module locking and dependency-closure registry updates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

from .paths import REGISTRY_DIR, write_json


def lock_modules(
    names: Sequence[str],
    *,
    version: str = "1.0.0",
    tests: str,
    dependency_closure: Mapping[str, str],
) -> dict:
    path = REGISTRY_DIR / "module_registry.json"
    registry = json.loads(path.read_text(encoding="utf-8"))
    modules = registry.setdefault("modules", {})
    closures = registry.setdefault("dependency_closures", {})
    for name in names:
        modules[name] = {
            "version": version,
            "status": "locked",
            "tests": tests,
            "dependency_closure": dict(dependency_closure),
        }
        closures[name] = dict(dependency_closure)
    registry["registry_version"] = "v2-modules-1.0.0"
    write_json(path, registry)
    return registry
