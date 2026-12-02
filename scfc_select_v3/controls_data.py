"""Immutable train-only holdout construction for the controlled v3 campaign.

All previous official test data is used only to exclude historically evaluated
texts from new holdout eligibility. No labels or metric values affect grouping
or assignment. Training must restart from the base model after this split.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scfc_select_v2.paths import ROOT, SCENES

SOURCE_SCENES = copy.deepcopy(SCENES)
CALIBRATION_COUNT = 256


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_text(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def _text_key(row: dict[str, Any]) -> str:
    return hashlib.sha256(normalized_text(str(row["text"])).encode()).hexdigest()


def _document_key(scene: str, source_split: str, row: dict[str, Any]) -> str | None:
    if row.get("doc_key") is not None:
        return f"{scene}:doc_key:{row['doc_key']}"
    if row.get("document_id") is not None:
        # CoNLL numeric document identifiers restart at 1 in each source split.
        return f"{scene}:{source_split}:document_id:{row['document_id']}"
    return None


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare_control_splits(output_dir: str | Path, split_seed: int = 20261113,
                           holdout_fraction: float = .2) -> dict[str, Any]:
    """Make new train/dev/test files without editing historical source files.

    Whole original-train document/text connected components get a fixed hash
    assignment. Components matching historical dev/test text or global doc_key
    are ineligible for holdout and remain in train. The threshold is not tuned
    to force an exact row fraction. Old dev components overlapping any original
    train component are removed, preserving document-level dev independence.
    """
    if not math.isfinite(holdout_fraction) or not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be strictly between zero and one")
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty split directory: {output}")
    # Avoid an output nested inside any source dataset directory.
    source_paths = {s: {k: (ROOT / str(v[k])).resolve() for k in ("train", "dev", "test")}
                    for s, v in SOURCE_SCENES.items()}
    for paths in source_paths.values():
        for path in paths.values():
            if output == path.parent or path.parent in output.parents:
                raise ValueError("split output must not be inside a historical data directory")
    output.mkdir(parents=True, exist_ok=True)
    sources: dict[str, Any] = {}
    raw: dict[str, dict[str, list[dict[str, Any]]]] = {}
    history_texts: set[str] = set()
    history_docs: set[str] = set()
    for scene, paths in sorted(source_paths.items()):
        sources[scene] = {}
        raw[scene] = {}
        for split, path in paths.items():
            rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
            if not rows:
                raise ValueError(f"empty source split: {scene}/{split}")
            raw[scene][split] = rows
            sources[scene][split] = {"path": str(path), "sha256": _sha(path), "rows": len(rows)}
            if split != "train":
                history_texts.update(_text_key(row) for row in rows)
                history_docs.update(key for row in rows
                                    if (key := _document_key(scene, split, row)) is not None)

    # Include original dev in connectivity so duplicate text/document overlap
    # removes a whole dev component instead of leaving a correlated fragment.
    nodes: list[tuple[str, str, int, dict[str, Any]]] = []
    for scene in sorted(raw):
        for split in ("train", "dev"):
            nodes.extend((scene, split, i, row) for i, row in enumerate(raw[scene][split]))
    parent = list(range(len(nodes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    text_first: dict[str, int] = {}
    doc_first: dict[str, int] = {}
    for i, (scene, split, _, row) in enumerate(nodes):
        key = _text_key(row)
        if key in text_first:
            union(i, text_first[key])
        else:
            text_first[key] = i
        doc = _document_key(scene, split, row)
        if doc is not None:
            if doc in doc_first:
                union(i, doc_first[doc])
            else:
                doc_first[doc] = i
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(nodes)):
        groups[find(i)].append(i)

    result = {s: {k: [] for k in ("train", "dev", "test")} for s in raw}
    component_records = []
    counters = {s: {"train_components": 0, "eligible_train_components": 0,
                    "historical_overlap_ineligible_components": 0, "holdout_components": 0,
                    "removed_dev_rows": 0, "missing_train_document_id_rows": 0} for s in raw}
    threshold = int(holdout_fraction * (1 << 256))
    for indices in groups.values():
        training = [i for i in indices if nodes[i][1] == "train"]
        identity = sorted(f"{nodes[i][0]}:{nodes[i][1]}:{nodes[i][2]}:{_text_key(nodes[i][3])}"
                          for i in indices)
        group_id = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
        score = hashlib.sha256(f"scfc-controls:{split_seed}:{group_id}".encode()).hexdigest()
        blocked = bool(training) and any(
            _text_key(nodes[i][3]) in history_texts
            or _document_key(nodes[i][0], "train", nodes[i][3]) in history_docs
            for i in training)
        holdout = bool(training) and not blocked and int(score, 16) < threshold
        train_scenes = {nodes[i][0] for i in training}
        for scene in train_scenes:
            counters[scene]["train_components"] += 1
            counters[scene]["eligible_train_components"] += int(not blocked)
            counters[scene]["historical_overlap_ineligible_components"] += int(blocked)
            counters[scene]["holdout_components"] += int(holdout)
        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for i in indices:
            scene, split, row_index, row = nodes[i]
            if split == "dev" and training:
                counters[scene]["removed_dev_rows"] += 1
                counts[scene]["removed_dev"] += 1
                continue
            assigned = ("test" if holdout else "train") if split == "train" else "dev"
            new_row = dict(row)
            new_row.update({"split": assigned, "_control_group_id": group_id,
                            "_control_source_split": split, "_control_source_row": row_index})
            result[scene][assigned].append(new_row)
            counts[scene][assigned] += 1
            if split == "train" and _document_key(scene, split, row) is None:
                counters[scene]["missing_train_document_id_rows"] += 1
        component_records.append({"group_id": group_id, "assignment_hash": score,
                                  "historical_overlap_ineligible": blocked,
                                  "counts": {s: dict(c) for s, c in counts.items()}})
    # Preserve original within-split ordering; assignment does not depend on labels.
    for splits in result.values():
        for rows in splits.values():
            rows.sort(key=lambda r: r["_control_source_row"])
    text_sets = {k: {_text_key(r) for s in result for r in result[s][k]}
                 for k in ("train", "dev", "test")}
    doc_sets = {k: {doc for s in result for r in result[s][k]
                   if (doc := _document_key(s, r["_control_source_split"], r)) is not None}
                for k in ("train", "dev", "test")}
    proof = {a + "__" + b: {"shared_normalized_texts": len(text_sets[a] & text_sets[b]),
                            "shared_document_keys": len(doc_sets[a] & doc_sets[b])}
             for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    proof["test__historical_dev_test"] = {"shared_normalized_texts": len(text_sets["test"] & history_texts),
                                            "shared_document_keys": len(doc_sets["test"] & history_docs)}
    if any(value for row in proof.values() for value in row.values()):
        raise RuntimeError(f"split independence assertion failed: {proof}")
    scenes = {}
    for scene, splits in sorted(result.items()):
        if any(not rows for rows in splits.values()):
            raise ValueError(f"fixed split produced an empty train/dev/test for {scene}; do not tune on outcomes")
        directory = output / scene
        directory.mkdir()
        info = {k: v for k, v in SOURCE_SCENES[scene].items() if k not in ("train", "dev", "test")}
        info.update({"counts": {}, "sha256": {}, "grouping": counters[scene]})
        for split, rows in splits.items():
            path = directory / f"{split}.jsonl"
            _write_rows(path, rows)
            info[split] = str(path)
            info["counts"][split] = len(rows)
            info["sha256"][split] = _sha(path)
        info["actual_holdout_row_fraction"] = len(splits["test"]) / len(raw[scene]["train"])
        scenes[scene] = info

    # Only training texts with the same existing 8--48 word requirement enter C*.
    pools = {}
    for scene, splits in sorted(result.items()):
        unique = {_text_key(row): row for row in splits["train"] if 8 <= len(row["text"].split()) <= 48}
        pools[scene] = sorted(unique.values(), key=lambda r: hashlib.sha256(
            f"calibration:{split_seed}:{_text_key(r)}".encode()).hexdigest())
    calibration = []
    seen: set[str] = set()
    offsets = {scene: 0 for scene in pools}
    while len(calibration) < CALIBRATION_COUNT:
        added = False
        for scene, pool in pools.items():
            while offsets[scene] < len(pool) and _text_key(pool[offsets[scene]]) in seen:
                offsets[scene] += 1
            if offsets[scene] >= len(pool):
                continue
            row = pool[offsets[scene]]
            offsets[scene] += 1
            key = _text_key(row)
            seen.add(key)
            calibration.append({"id": len(calibration), "text": row["text"], "source_scene": scene,
                                "source_id": str(row["id"]), "source_text_sha256": key})
            added = True
            if len(calibration) == CALIBRATION_COUNT:
                break
        if not added:
            raise ValueError(f"not enough unique train-only calibration texts: {len(calibration)}")
    calibration_path = output / "calibration_train_only.jsonl"
    _write_rows(calibration_path, calibration)
    components_path = output / "split_components.json"
    _write_json(components_path, sorted(component_records, key=lambda r: r["group_id"]))
    manifest = {"format_version": "scfc-controls-splits-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                "split_seed": int(split_seed), "holdout_fraction": holdout_fraction, "scenes": scenes,
                "source_manifest": sources, "calibration_path": str(calibration_path),
                "calibration_sha256": _sha(calibration_path), "calibration_count": len(calibration),
                "router_train_paths": {s: d["train"] for s, d in scenes.items()},
                "components_path": str(components_path), "components_sha256": _sha(components_path),
                "independence_checks": proof,
                "split_policy": "fixed SHA256 threshold on document/global-normalized-text components; historically evaluated overlap components forced to train; dev components touching train removed",
                "text_normalization": "Unicode NFC, collapsed whitespace, case preserved",
                "document_id_scope": "doc_key is global within scene; numeric document_id is namespaced by original source split",
                "holdout_qualification": "new campaign holdout from historical train; all teachers must restart from base; not a new dataset or guaranteed absent from base pretraining",
                "historical_official_test_is_primary_test": False,
                "old_adapters_signatures_predictions_forbidden": True,
                "labels_used_for_split": False}
    _write_json(output / "manifest.json", manifest)
    return manifest


def activate_control_splits(manifest_path: str | Path, *,
                            validate_splits: tuple[str, ...] = ("train", "dev")) -> dict[str, Any]:
    """Bind new paths in this process; by default never open any test/source data."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("format_version") != "scfc-controls-splits-v1":
        raise ValueError("unsupported controlled split manifest")
    if any(split not in ("train", "dev", "test") for split in validate_splits):
        raise ValueError("invalid validation split")
    for scene, info in manifest["scenes"].items():
        for split in validate_splits:
            if _sha(Path(info[split])) != info["sha256"][split]:
                raise ValueError(f"controlled split checksum mismatch: {scene}/{split}")
    from scfc_lora import independent_lora
    from scfc_select_v2 import paths
    for scene, info in manifest["scenes"].items():
        paths.SCENES[scene] = {key: info[key] for key in ("train", "dev", "test", "max_length", "max_new_tokens")}
        independent_lora.SCENES[scene] = tuple(info[key] for key in ("train", "dev", "test"))
    return manifest
