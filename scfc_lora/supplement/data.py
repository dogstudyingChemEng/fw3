"""Frozen scene manifests and data provenance for the supplemental experiments.

Official partitions are never reassigned. Few-NERD duplicate exclusion is a
pre-model M0 construction rule; CrossNER retains the full official benchmark.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import random
import unicodedata
from typing import Any

from scfc_lora.span_data import SpanEntity, SpanExample

DOMAINS = ("ai", "literature", "music", "politics", "science")
SPLITS = ("train", "val", "test")
FEWNERD_SCHEMAS = {
    "source": ("person", "organization", "location", "building"),
    "H1": ("person", "location", "building", "product"),
    "H2": ("person", "location", "building", "art"),
    "H3": ("organization", "location", "building", "product"),
    "M1": ("person", "location", "art", "event"),
    "M2": ("organization", "building", "product", "event"),
    "M3": ("location", "building", "art", "other"),
    "M4": ("organization", "location", "product", "other"),
    "L1": ("organization", "art", "product", "event"),
    "L2": ("location", "art", "product", "other"),
    "L3": ("building", "art", "event", "other"),
}
SceneMap = dict[str, dict[str, Any]]


def normalized_text(text: str) -> str:
    """Conservative duplicate key only; never changes model input or labels."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _data_root(root: Path, relative: str) -> Path:
    root = Path(root)
    return root / relative if (root / relative).exists() else root


def load_crossner_file(path: Path, domain: str, split: str) -> list[SpanExample]:
    examples: list[SpanExample] = []
    tokens: list[str] = []
    labels: list[str] = []

    def flush() -> None:
        if not tokens:
            return
        entities = []
        i = 0
        while i < len(labels):
            label = labels[i]
            if label.startswith("B-"):
                typ = label[2:]
                end = i + 1
                while end < len(labels) and labels[end] == "I-" + typ:
                    end += 1
                entities.append(SpanEntity(" ".join(tokens[i:end]), typ, i, end))
                i = end
            else:
                i += 1
        examples.append(SpanExample(
            example_id=f"crossner/{domain}/{split}/{len(examples)}",
            tokens=tuple(tokens), text=" ".join(tokens),
            entities=tuple(entities), scene_id=domain,
        ))

    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            flush()
            tokens, labels = [], []
        else:
            parts = line.split("\t")
            if len(parts) < 2:
                raise ValueError(f"Malformed CrossNER line: {path}:{line_no}")
            tokens.append(parts[0])
            labels.append(parts[-1])
    flush()
    return examples


def build_crossner(root: Path) -> SceneMap:
    root = _data_root(Path(root), "data/crossner/ner_data")
    scenes = {}
    for domain in DOMAINS:
        scene = {
            split: load_crossner_file(root / domain / f'{"dev" if split == "val" else split}.txt', domain, split)
            for split in SPLITS
        }
        scene["types"] = sorted({e.type for ex in scene["train"] for e in ex.entities})
        scenes[domain] = scene
    return scenes


def _load_fewnerd_rows(root: Path) -> dict[str, list[dict[str, Any]]]:
    root = _data_root(root, "data_repaired/normalized/fewnerd")
    rows = {}
    for split in SPLITS:
        values = []
        seen_ids = set()
        for line_no, line in enumerate((root / f"{split}.jsonl").open(encoding="utf-8"), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            source_id = str(row.get("id", line_no - 1))
            if source_id in seen_ids:
                raise ValueError(f"Repeated Few-NERD ID in {split}: {source_id}")
            seen_ids.add(source_id)
            if row.get("split", split) != split:
                raise ValueError(f"Split mismatch: {split}/{source_id}")
            if row["text"] != " ".join(row["tokens"]):
                raise ValueError(f"Text/token mismatch: {split}/{source_id}")
            row["id"] = source_id
            for ent in row.get("entities", []):
                start, end = int(ent["start_token"]), int(ent["end_token"])
                if not 0 <= start < end <= len(row["tokens"]):
                    raise ValueError(f"Invalid gold span: {split}/{source_id}")
            values.append(row)
        rows[split] = values
    return rows


def _annotation_key(row: dict[str, Any]) -> tuple:
    return tuple(sorted((int(e["start_token"]), int(e["end_token"]), e["type"], e["text"])
                        for e in row.get("entities", [])))


def clean_fewnerd_rows(rows: dict[str, list[dict[str, Any]]]) -> tuple[dict, dict]:
    """Drop all cross-split text groups, then retain first same-split occurrence."""
    groups = defaultdict(list)
    for split in SPLITS:
        for row in rows[split]:
            groups[normalized_text(row["text"])].append((split, row))
    cross_keys = {key for key, values in groups.items() if len({s for s, _ in values}) > 1}
    clean = {split: [] for split in SPLITS}
    excluded = {split: {"cross_split": [], "within_split": []} for split in SPLITS}
    for split in SPLITS:
        seen = set()
        for row in rows[split]:
            key = normalized_text(row["text"])
            if key in cross_keys:
                excluded[split]["cross_split"].append(f"fewnerd/{split}/{row['id']}")
            elif key in seen:
                excluded[split]["within_split"].append(f"fewnerd/{split}/{row['id']}")
            else:
                clean[split].append(row)
                seen.add(key)
    split_keys = {split: {normalized_text(r["text"]) for r in rows[split]} for split in SPLITS}
    duplicate_groups = []
    for key, values in groups.items():
        if len(values) < 2:
            continue
        duplicate_groups.append({
            "normalized_text": key,
            "source_ids": [f"fewnerd/{s}/{r['id']}" for s, r in values],
            "cross_split": key in cross_keys,
            "annotation_conflict": len({_annotation_key(r) for _, r in values}) > 1,
        })
    audit = {
        "normalization": "Unicode NFKC, casefold, whitespace collapse; deduplication key only",
        "policy": "exclude every cross-split duplicate text group; retain first original-order row within split",
        "original_counts": {s: len(rows[s]) for s in SPLITS},
        "clean_counts": {s: len(clean[s]) for s in SPLITS},
        "cross_split_text_groups": len(cross_keys),
        "pairwise_cross_split_text_groups": {f"{a}/{b}": len(split_keys[a] & split_keys[b])
                                            for a, b in itertools.combinations(SPLITS, 2)},
        "within_split_extra_rows_before_cleaning": {s: len(rows[s]) - len(split_keys[s]) for s in SPLITS},
        "annotation_conflict_groups": sum(g["annotation_conflict"] for g in duplicate_groups),
        "annotation_conflict_definition": "same normalized text with differing sorted (start,end,type,text) gold annotations",
        "excluded_ids": excluded,
        "duplicate_groups": duplicate_groups,
    }
    return clean, audit


def _scene_example(row: dict, scene_id: str, split: str, allowed: set[str]) -> SpanExample | None:
    entities = tuple(SpanEntity(
        text=e["text"], type=e["type"], start_token=int(e["start_token"]), end_token=int(e["end_token"]),
        start_char=int(e.get("start_char", -1)), end_char=int(e.get("end_char", -1)),
    ) for e in row.get("entities", []) if e["type"] in allowed)
    if not entities:
        return None
    return SpanExample(f"fewnerd/{split}/{row['id']}", tuple(row["tokens"]), row["text"], entities, scene_id)


def _sample_fewnerd(rows: dict, seed: int, quotas: dict[str, int]) -> tuple[SceneMap, dict]:
    scenes, eligible_counts = {}, {}
    for name, types in FEWNERD_SCHEMAS.items():
        scene: dict[str, Any] = {"types": sorted(types)}
        eligible_counts[name] = {}
        for split in SPLITS:
            candidates = [ex for row in rows[split]
                          if (ex := _scene_example(row, name, split, set(types))) is not None]
            eligible_counts[name][split] = len(candidates)
            if len(candidates) < quotas[split]:
                raise ValueError(f"Insufficient {name}/{split}: {len(candidates)} < {quotas[split]}")
            # Independent scene/split RNG avoids changes from enumeration order.
            rng = random.Random(f"{seed}:fewnerd:{name}:{split}")
            scene[split] = rng.sample(candidates, quotas[split])
        scenes[name] = scene
    return scenes, eligible_counts


def build_fewnerd(root: Path, seed: int = 20261201, n_train: int = 1500,
                  n_val: int = 500, n_test: int = 500) -> SceneMap:
    rows, _ = clean_fewnerd_rows(_load_fewnerd_rows(Path(root)))
    scenes, _ = _sample_fewnerd(rows, seed, dict(zip(SPLITS, (n_train, n_val, n_test))))
    return scenes


def write_scene_manifest(path: Path, scenes: SceneMap, dataset: str, metadata: dict | None = None) -> None:
    payload = {
        "manifest_version": 1, "dataset": dataset, "metadata": metadata or {},
        "scenes": {name: {"types": scene["types"],
                           **{s: [asdict(ex) for ex in scene[s]] for s in SPLITS}}
                   for name, scene in scenes.items()},
    }
    path = Path(path)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise FileExistsError(f"Refusing to overwrite different frozen manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_scene_manifest(path: Path) -> SceneMap:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("manifest_version") != 1:
        raise ValueError("Unsupported scene manifest version")
    scenes = {}
    for name, scene in payload["scenes"].items():
        result: dict[str, Any] = {"types": list(scene["types"])}
        for split in SPLITS:
            examples = []
            seen_ids = set()
            for row in scene[split]:
                if row["scene_id"] != name or row["example_id"] in seen_ids:
                    raise ValueError(f"Invalid scene/duplicate sample ID in {name}/{split}")
                seen_ids.add(row["example_id"])
                examples.append(SpanExample(
                    example_id=row["example_id"], tokens=tuple(row["tokens"]), text=row["text"],
                    entities=tuple(SpanEntity(**e) for e in row["entities"]), scene_id=name,
                ))
            result[split] = examples
        scenes[name] = result
    return scenes


def duplicate_audit(scenes: SceneMap) -> dict:
    text_keys = {s: defaultdict(list) for s in SPLITS}
    for name, scene in scenes.items():
        for split in SPLITS:
            for ex in scene[split]:
                text_keys[split][normalized_text(ex.text)].append({"scene": name, "id": ex.example_id})
    overlap = {}
    for a, b in itertools.combinations(SPLITS, 2):
        keys = set(text_keys[a]) & set(text_keys[b])
        overlap[f"{a}/{b}"] = {"text_groups": len(keys), "groups": [
            {"normalized_text": key, a: text_keys[a][key], b: text_keys[b][key]} for key in sorted(keys)
        ]}
    return {"normalization": "NFKC+casefold+whitespace", "cross_split": overlap}


def _simple_value(node: ast.AST, constants: dict) -> Any:
    if isinstance(node, ast.Name):
        return constants[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _simple_value(node.left, constants) | _simple_value(node.right, constants)
    if isinstance(node, ast.Dict):
        return {_simple_value(k, constants): _simple_value(v, constants) for k, v in zip(node.keys, node.values)}
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [_simple_value(x, constants) for x in node.elts]
        return set(values) if isinstance(node, ast.Set) else values
    return ast.literal_eval(node)


def historical_schema_audit(root: Path) -> dict:
    schemas = defaultdict(list)
    inspected = []
    inspected_artifacts = []
    files = ("ie_amortization_test.py", "ie_decision_test.py", "recoverability_decision.py",
             "overlap_sweep_decision.py", "mismatch_probe.py", "multisource_budget_probe.py", "amortization_curve.py")
    for filename in files:
        path = root / "scripts" / filename
        if not path.exists():
            continue
        inspected.append(str(path.relative_to(root)))
        constants = {}
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.Assign):
                continue
            try:
                value = _simple_value(node.value, constants)
            except (ValueError, TypeError, KeyError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = value
        for key in ("SOURCE", "SOURCES", "TARGETS", "SCENE_TYPES"):
            value = constants.get(key)
            entries = value.items() if isinstance(value, dict) else [(key, value)]
            for name, types in entries:
                if isinstance(types, (list, tuple, set)) and all(isinstance(t, str) for t in types):
                    schemas[tuple(sorted(types))].append(f"{filename}:{name}")
        if "CORE" in constants and "SPECS" in constants:
            for typ in constants["SPECS"]:
                schemas[tuple(sorted(set(constants["CORE"]) | {typ}))].append(f"{filename}:CORE+{typ}")
        if "CORE" in constants and "SPECS_POOL" in constants:
            for pair in itertools.combinations(constants["SPECS_POOL"], 2):
                schemas[tuple(sorted(set(constants["CORE"]) | set(pair)))].append(f"{filename}:dynamic:{pair}")

    coarse_types = set().union(*map(set, FEWNERD_SCHEMAS.values()))

    def collect_types(value: Any, location: str) -> None:
        if isinstance(value, dict):
            types = value.get("types")
            if isinstance(types, list) and types and all(isinstance(t, str) for t in types) and set(types) <= coarse_types:
                schemas[tuple(sorted(types))].append(location + "/types")
            for key, child in value.items():
                collect_types(child, location + "/" + str(key))
        elif isinstance(value, list):
            for i, child in enumerate(value):
                collect_types(child, location + "/" + str(i))

    for pattern in ("ie_*", "recoverability_decision_*", "mismatch_probe_*", "overlap_sweep_*", "amortization_curve_*", "multisource_budget_*"):
        for directory in sorted((root / "artifacts").glob(pattern)):
            for path in sorted(directory.glob("*.json")):
                inspected_artifacts.append(str(path.relative_to(root)))
                collect_types(json.loads(path.read_text()), str(path.relative_to(root)))
    return {
        "scope": "known IE recipe constants, all dynamic amortization_curve pairs (conservative), and schema types explicitly recorded in matching historical artifact JSON files",
        "inspected_scripts": inspected,
        "inspected_artifacts": inspected_artifacts,
        "historical_schemas": [{"types": list(types), "sources": sources} for types, sources in sorted(schemas.items())],
        "new_scene_matches": {name: schemas.get(tuple(sorted(types)), []) for name, types in FEWNERD_SCHEMAS.items()},
        "history_exposure": {
            "official_test_previously_evaluated": True,
            "evidence": ["artifacts/level0_full_gpu/evaluation.json", "artifacts/level0_llama3_3epoch_bf16_gpu1/evaluation.json"],
            "claim_limit": "new type-combination evaluation, not previously untouched samples",
        },
    }


def weight_inventory(root: Path) -> dict:
    faithful = root / "artifacts/crossner_faithful_20261118T074617Z"
    pilot = root / "artifacts/crossner_amortization_20261118T041005Z"
    suffixes = {".pt", ".pth", ".safetensors", ".bin"}
    records = []
    for directory in (faithful, pilot):
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                records.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
                                "weights": path.suffix in suffixes})
    backups = [str(p.relative_to(root)) for p in (root / "artifacts").rglob("*")
               if p.is_file() and p.suffix in suffixes and ("crossner" in str(p).lower() or "faithful" in str(p).lower())]
    return {
        "files": records, "crossner_named_weight_paths": sorted(backups),
        "faithful_has_weights": any(r["weights"] and "crossner_faithful" in r["path"] for r in records),
        "pilot_policy": "early single-run dense deltas may support implementation smoke only; not the three-seed faithful result and not a new low-rank deployment",
        "required_action": "rebuild three-seed independent models unless separately verified matching backups are found",
    }


def prepare_data(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    crossner = build_crossner(root)
    rows = _load_fewnerd_rows(root)
    cleaned, cleaning = clean_fewnerd_rows(rows)
    fewnerd, eligible = _sample_fewnerd(cleaned, 20261201, {"train": 1500, "val": 500, "test": 500})
    few_duplicates = duplicate_audit(fewnerd)
    assert all(v["text_groups"] == 0 for v in few_duplicates["cross_split"].values())
    schema = historical_schema_audit(root)
    counts = {"crossner": {n: {s: len(sc[s]) for s in SPLITS} for n, sc in crossner.items()},
              "fewnerd": {n: {s: len(sc[s]) for s in SPLITS} for n, sc in fewnerd.items()}}
    source_types = set(crossner["ai"]["types"])
    crossner_types = {name: {"types": sc["types"], "jaccard_to_ai": len(source_types & set(sc["types"])) / len(source_types | set(sc["types"]))}
                      for name, sc in crossner.items()}
    original_files = [p for p in (root / "data/crossner/ner_data").rglob("*.txt") if p.parent.name in DOMAINS]
    original_files += [root / f"data_repaired/normalized/fewnerd/{s}.jsonl" for s in SPLITS]
    provenance = [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size,
                   "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(original_files)]
    metadata = {"seed": 20261201, "selection": "independent Random string-seed for each scene/split; sample without replacement",
                "duplicate_policy": cleaning["policy"], "normalization": cleaning["normalization"],
                "historical_test_exposure": schema["history_exposure"]}
    write_scene_manifest(output / "crossner_manifest.json", crossner, "crossner", {"partitions": "complete official train/dev/test, val names official dev"})
    write_scene_manifest(output / "fewnerd_manifest.json", fewnerd, "fewnerd", metadata)
    outputs = {"fewnerd_cleaning.json": cleaning, "fewnerd_selected_duplicates.json": few_duplicates,
               "crossner_duplicates.json": duplicate_audit(crossner), "historical_schemas.json": schema,
               "weight_inventory.json": weight_inventory(root), "source_files.json": provenance,
               "counts.json": counts, "crossner_types.json": crossner_types, "fewnerd_eligible_counts.json": eligible}
    for filename, payload in outputs.items():
        (output / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return {"counts": counts, "fewnerd_clean_counts": cleaning["clean_counts"],
            "new_scene_matches": schema["new_scene_matches"], "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_data(args.root, args.output), indent=2))


if __name__ == "__main__":
    main()
