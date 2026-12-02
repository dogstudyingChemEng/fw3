from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace

import numpy as np
import pytest

from scfc_lora.function_signature import SignatureConfig, projection_entries
from scfc_select_v3 import projection_cache as cache


CONFIG = SignatureConfig(output_dim=8)
INPUT_DIM = 32
LAYER_IDS = [0, 3]
TEXT_COUNT = 256


def prepare(root, **kwargs):
    options = dict(input_dim=INPUT_DIM, layer_ids=LAYER_IDS, text_count=TEXT_COUNT,
                   config=CONFIG, workers=1)
    options.update(kwargs)
    return cache.prepare_projection_cache(root, **options)


def load(root, **kwargs):
    options = dict(input_dim=INPUT_DIM, layer_ids=LAYER_IDS, text_count=TEXT_COUNT,
                   config=CONFIG)
    options.update(kwargs)
    return cache.load_projection_cache(root, **options)


def write_manifest(root, manifest):
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture
def prepared(tmp_path):
    root = tmp_path / "projections"
    manifest = prepare(root)
    return root, manifest


def test_all_text_entries_equal_legacy_and_are_read_only_mmaps(prepared):
    root, manifest = prepared
    entries = load(root)
    assert manifest["status"] == "complete"
    actual_total_bytes = 0
    for layer in manifest["layers"]:
        for kind in ("columns", "signs"):
            descriptor = layer[kind]
            actual_size = (root / descriptor["file"]).stat().st_size
            assert descriptor["size_bytes"] == actual_size
            actual_total_bytes += actual_size
    assert manifest["total_array_bytes"] == actual_total_bytes
    assert len(entries) == len(LAYER_IDS) * TEXT_COUNT
    for layer in LAYER_IDS:
        for text in range(TEXT_COUNT):
            columns, signs = entries[layer, INPUT_DIM, text]
            expected_columns, expected_signs = projection_entries(INPUT_DIM, layer, text, CONFIG)
            np.testing.assert_array_equal(columns, expected_columns)
            np.testing.assert_array_equal(signs, expected_signs)
            assert isinstance(columns, np.memmap)
            assert isinstance(signs, np.memmap)
            assert columns.dtype == np.dtype("int32")
            assert signs.dtype == np.dtype("int8")
            assert not columns.flags.writeable
            assert not signs.flags.writeable
            assert columns.mode == "r"
            assert signs.mode == "r"
    with pytest.raises(ValueError):
        entries[0, INPUT_DIM, 0][0][0, 0] = 0
    # Text slices retain one shared mapping per array and layer, not copies.
    assert entries[0, INPUT_DIM, 0][0]._mmap is entries[0, INPUT_DIM, 1][0]._mmap
    assert entries[0, INPUT_DIM, 0][1]._mmap is entries[0, INPUT_DIM, 1][1]._mmap


@pytest.mark.parametrize("changed", ["seed", "output_dim", "density_denominator", "positions"])
def test_configuration_mismatch_is_rejected(prepared, changed):
    root, _ = prepared
    values = {"seed": CONFIG.seed + 1, "output_dim": CONFIG.output_dim + 1,
              "density_denominator": 8, "positions": (0.2, 0.5, 0.8)}
    with pytest.raises(ValueError):
        load(root, config=replace(CONFIG, **{changed: values[changed]}))


@pytest.mark.parametrize("difference", ["input_dim", "layer_ids", "text_count"])
def test_requested_dimensions_must_match(prepared, difference):
    root, _ = prepared
    changes = {"input_dim": 64, "layer_ids": [0, 1], "text_count": 128}
    with pytest.raises(ValueError):
        load(root, **{difference: changes[difference]})


@pytest.mark.parametrize("field", ["sha256", "module", "function", "file"])
def test_source_provenance_mismatch_is_rejected(prepared, field):
    root, manifest = prepared
    manifest["source"][field] = "different source"
    write_manifest(root, manifest)
    with pytest.raises(ValueError):
        load(root)


def test_corrupt_array_checksum_is_rejected(prepared):
    root, manifest = prepared
    path = root / manifest["layers"][0]["columns"]["file"]
    value = bytearray(path.read_bytes())
    value[-1] ^= 1
    path.write_bytes(value)
    with pytest.raises(ValueError):
        load(root)


@pytest.mark.parametrize("corruption", ["negative_column", "column_out_of_bounds", "zero_sign",
                                         "shape", "dtype", "object_dtype"])
def test_array_semantics_are_checked_even_with_updated_checksum(prepared, corruption):
    root, manifest = prepared
    kind = "signs" if corruption == "zero_sign" else "columns"
    descriptor = manifest["layers"][0][kind]
    path = root / descriptor["file"]
    values = np.load(path, allow_pickle=False)
    if corruption == "negative_column":
        values[0, 0, 0] = -1
    elif corruption == "column_out_of_bounds":
        values[0, 0, 0] = INPUT_DIM
    elif corruption == "zero_sign":
        values[0, 0, 0] = 0
    elif corruption == "shape":
        values = values[:-1]
    elif corruption == "dtype":
        values = values.astype(np.int64)
    else:
        values = values.astype(object)
    np.save(path, values)
    descriptor["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    descriptor["size_bytes"] = path.stat().st_size
    manifest["total_array_bytes"] = sum(layer[name]["size_bytes"]
                                         for layer in manifest["layers"]
                                         for name in ("columns", "signs"))
    write_manifest(root, manifest)
    with pytest.raises(ValueError):
        load(root)


@pytest.mark.parametrize("corruption", ["invalid_json", "missing_array", "missing_descriptor",
                                         "duplicate_layer", "status", "schema"])
def test_declared_complete_cache_corruption_raises(prepared, corruption):
    root, manifest = prepared
    if corruption == "invalid_json":
        (root / "manifest.json").write_text("{unfinished", encoding="utf-8")
    else:
        if corruption == "missing_array":
            (root / manifest["layers"][0]["columns"]["file"]).unlink()
        elif corruption == "missing_descriptor":
            del manifest["layers"][0]["signs"]
        elif corruption == "duplicate_layer":
            manifest["layers"][1] = manifest["layers"][0]
        elif corruption == "status":
            manifest["status"] = "unfinished"
        else:
            manifest["schema_version"] = 999
        write_manifest(root, manifest)
    with pytest.raises(ValueError):
        load(root)


def test_missing_or_incomplete_cache_falls_back_without_writing(tmp_path):
    root = tmp_path / "missing"
    assert load(root) == {}
    assert not root.exists()
    root.mkdir()
    partial = root / "layer_0000_columns.npy"
    partial.write_bytes(b"incomplete computation")
    before = {item.name: item.read_bytes() for item in root.iterdir()}
    assert load(root) == {}
    assert {item.name: item.read_bytes() for item in root.iterdir()} == before


@pytest.mark.parametrize("field", ["size_bytes", "total_array_bytes"])
def test_serialized_size_corruption_is_rejected(prepared, field):
    root, manifest = prepared
    if field == "size_bytes":
        manifest["layers"][0]["columns"][field] += 1
        manifest["total_array_bytes"] += 1
    else:
        manifest[field] += 1
    write_manifest(root, manifest)
    with pytest.raises(ValueError):
        load(root)


@pytest.mark.parametrize("omitted", ["all_sizes", "array_sizes", "total_size"])
def test_v1_manifest_optional_sizes_remain_backward_compatible(prepared, omitted):
    root, manifest = prepared
    if omitted in {"all_sizes", "array_sizes"}:
        for layer in manifest["layers"]:
            for kind in ("columns", "signs"):
                del layer[kind]["size_bytes"]
    if omitted in {"all_sizes", "total_size"}:
        del manifest["total_array_bytes"]
    write_manifest(root, manifest)
    entries = load(root)
    assert len(entries) == len(LAYER_IDS) * TEXT_COUNT
    for layer in LAYER_IDS:
        for text in range(TEXT_COUNT):
            expected = projection_entries(INPUT_DIM, layer, text, CONFIG)
            actual = entries[layer, INPUT_DIM, text]
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])


def test_preparation_rejects_nonempty_target_without_mutation(prepared):
    root, _ = prepared
    before = {item.name: item.read_bytes() for item in root.iterdir()}
    with pytest.raises((ValueError, FileExistsError)):
        prepare(root)
    assert {item.name: item.read_bytes() for item in root.iterdir()} == before


def test_empty_existing_directory_is_accepted(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    prepare(root, layer_ids=[1])
    assert len(load(root, layer_ids=[1])) == TEXT_COUNT


def test_failed_preparation_does_not_publish_complete_manifest(tmp_path, monkeypatch):
    root = tmp_path / "failure"

    def fail_generation(*args, **kwargs):
        raise RuntimeError("intentional generation failure")

    monkeypatch.setattr(cache, "projection_entries", fail_generation)
    with pytest.raises(RuntimeError, match="intentional generation failure"):
        prepare(root)
    assert not (root / "manifest.json").exists()
    assert load(root) == {}


def test_parallel_layer_preparation_matches_legacy(tmp_path):
    root = tmp_path / "parallel"
    prepare(root, workers=2)
    entries = load(root)
    for layer in LAYER_IDS:
        for text in (0, 127, 255):
            actual = entries[layer, INPUT_DIM, text]
            expected = projection_entries(INPUT_DIM, layer, text, CONFIG)
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])


@pytest.fixture
def cli_environment(tmp_path, monkeypatch):
    from scripts.v3 import prepare_projection_cache as cli

    calls = []

    def fake_prepare(root, **kwargs):
        calls.append((root, kwargs))
        return {"status": "complete", "source": {"sha256": "verified source"},
                "total_array_bytes": 123456}

    monkeypatch.setattr(cli, "prepare_projection_cache", fake_prepare)
    model = tmp_path / "model"
    model.mkdir()
    config_path = model / "config.json"
    config_path.write_text(json.dumps({"hidden_size": 8, "num_hidden_layers": 2}), encoding="utf-8")
    output = tmp_path / "cli_output"

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["prepare_projection_cache.py", "--output", str(output), *arguments])
        cli.main()

    return run, calls, model, config_path, output


@pytest.mark.parametrize("source", ["config_file", "model_directory", "explicit_input", "explicit_hidden"])
def test_cli_infers_dimensions_and_preserves_production_defaults(cli_environment, capsys, source):
    run, calls, model, config_path, output = cli_environment
    if source == "config_file":
        run("--model-config", str(config_path))
    elif source == "model_directory":
        run("--model-config", str(model))
    elif source == "explicit_input":
        run("--input-dim", "32", "--layers", "2")
    else:
        run("--hidden-size", "8", "--layer-count", "2")
    assert len(calls) == 1
    root, options = calls[0]
    assert root == output
    assert options["input_dim"] == 32
    assert list(options["layer_ids"]) == [0, 1]
    assert options["text_count"] == 256
    assert options["workers"] == 4
    assert options["config"] == SignatureConfig()
    result = json.loads(capsys.readouterr().out)
    assert result["input_dim"] == 32
    assert result["layers"] == 2
    assert result["entry_count"] == 512
    assert result["source_sha256"] == "verified source"
    assert result["total_array_bytes"] == 123456
    assert not output.exists()


@pytest.mark.parametrize("arguments", [
    ["--input-dim", "64"], ["--hidden-size", "16"], ["--layers", "3"],
    ["--text-count", "128"],
])
def test_cli_rejects_conflicting_dimensions_and_partial_calibration(cli_environment, arguments):
    run, calls, _, config_path, output = cli_environment
    with pytest.raises(SystemExit) as exc:
        run("--model-config", str(config_path), *arguments)
    assert exc.value.code == 2
    assert calls == []
    assert not output.exists()


@pytest.mark.parametrize("configuration", [{}, {"hidden_size": 8}, {"num_hidden_layers": 2}])
def test_cli_rejects_incomplete_model_dimensions(cli_environment, configuration):
    run, calls, _, config_path, output = cli_environment
    config_path.write_text(json.dumps(configuration), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        run("--model-config", str(config_path))
    assert exc.value.code == 2
    assert calls == []
    assert not output.exists()
