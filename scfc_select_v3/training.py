"""Safe temporary independent-LoRA preparation for v3 admission."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping


def prepare_independent_lora(*, scene_id: str, output_root: str | Path, train: Callable[..., Any] | None = None,
                             supplied_adapter: str | Path | None = None, **train_kwargs: Any) -> Path:
    """Return an isolated adapter path without touching historical v1/v2 runs."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    if supplied_adapter is not None:
        source = Path(supplied_adapter).resolve()
        if not source.exists():
            raise FileNotFoundError(source)
        return source
    if train is None:
        raise ValueError("train callback or supplied_adapter is required")
    with tempfile.TemporaryDirectory(prefix=f"scfc_v3_{scene_id}_", dir=str(root)) as temporary:
        result = train(scene_id=scene_id, artifact_dir=temporary, **train_kwargs)
        if isinstance(result, Mapping) and result.get("best_adapter"):
            result_path = Path(str(result["best_adapter"]))
        else:
            result_path = Path(result) if result is not None else Path(temporary)
        if not result_path.is_absolute():
            result_path = Path(temporary) / result_path
        if (result_path / "best_adapter").is_dir():
            result_path = result_path / "best_adapter"
        persistent = root / f"{scene_id}_independent"
        if persistent.exists():
            raise FileExistsError(f"refusing to overwrite existing v3 adapter: {persistent}")
        import shutil
        shutil.copytree(result_path, persistent)
    return persistent
