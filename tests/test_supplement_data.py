"""Partition, schema and manifest invariants for supplemental experiments."""
import json

import pytest

from scfc_lora.supplement.data import (
    FEWNERD_SCHEMAS,
    SPLITS,
    _sample_fewnerd,
    clean_fewnerd_rows,
    load_crossner_file,
    load_scene_manifest,
    normalized_text,
    write_scene_manifest,
)


def row(sample_id, text, typ="person"):
    tokens = text.split()
    return {"id": str(sample_id), "tokens": tokens, "text": text,
            "entities": [{"text": tokens[0], "type": typ, "start_token": 0, "end_token": 1}]}


def test_cross_split_groups_are_excluded_without_reassignment():
    raw = {
        "train": [row(0, "Shared Text"), row(1, "Keep train"), row(2, "Keep train", "location")],
        "val": [row(0, "shared text"), row(1, "Keep val")],
        "test": [row(0, "Keep test")],
    }
    clean, audit = clean_fewnerd_rows(raw)
    assert [[r["id"] for r in clean[s]] for s in SPLITS] == [["1"], ["1"], ["0"]]
    assert clean["train"][0]["entities"][0]["type"] == "person"
    assert audit["pairwise_cross_split_text_groups"]["train/val"] == 1
    assert audit["annotation_conflict_groups"] == 2
    assert audit["excluded_ids"]["train"]["cross_split"] == ["fewnerd/train/0"]
    assert audit["excluded_ids"]["train"]["within_split"] == ["fewnerd/train/2"]
    assert raw["train"][0]["text"] == "Shared Text"
    assert normalized_text("Ａ  B\tC") == "a b c"


def test_sampling_is_deterministic_qualified_and_never_changes_gold():
    types = sorted(set().union(*map(set, FEWNERD_SCHEMAS.values())))
    raw = {split: [row(i, f"{typ} {split} sample {i}", typ) for i, typ in enumerate(types * 3)] for split in SPLITS}
    first, counts = _sample_fewnerd(raw, 20261201, dict.fromkeys(SPLITS, 3))
    again, _ = _sample_fewnerd(raw, 20261201, dict.fromkeys(SPLITS, 3))
    assert first == again
    assert set(first) == set(FEWNERD_SCHEMAS)
    for name, scene in first.items():
        for split in SPLITS:
            assert counts[name][split] >= 3
            assert all(ex.example_id.startswith(f"fewnerd/{split}/") for ex in scene[split])
            assert all(e.type in scene["types"] for ex in scene[split] for e in ex.entities)
            assert all(ex.text == " ".join(ex.tokens) for ex in scene[split])
    with pytest.raises(ValueError, match="Insufficient"):
        _sample_fewnerd(raw, 20261201, dict.fromkeys(SPLITS, 1000))


def test_manifest_reload_is_exact_and_refuses_silent_replacement(tmp_path):
    types = sorted(set().union(*map(set, FEWNERD_SCHEMAS.values())))
    raw = {s: [row(i, f"{typ} {s}", typ) for i, typ in enumerate(types)] for s in SPLITS}
    scenes, _ = _sample_fewnerd(raw, 7, dict.fromkeys(SPLITS, 1))
    path = tmp_path / "manifest.json"
    write_scene_manifest(path, scenes, "fewnerd", {"seed": 7})
    assert load_scene_manifest(path) == scenes
    write_scene_manifest(path, scenes, "fewnerd", {"seed": 7})
    with pytest.raises(FileExistsError):
        write_scene_manifest(path, scenes, "fewnerd", {"seed": 8})
    data = json.loads(path.read_text())
    data["scenes"]["source"]["train"][0]["scene_id"] = "wrong"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_scene_manifest(path)


def test_crossner_reader_preserves_spans_and_final_sentence(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text("New\tB-location\nYork\tI-location\n.\tO\n\nAlice\tB-person\n")
    examples = load_crossner_file(path, "ai", "train")
    assert len(examples) == 2
    assert examples[0].example_id == "crossner/ai/train/0"
    entity = examples[0].entities[0]
    assert (entity.text, entity.start_token, entity.end_token) == ("New York", 0, 2)
    assert examples[1].entities[0].type == "person"
