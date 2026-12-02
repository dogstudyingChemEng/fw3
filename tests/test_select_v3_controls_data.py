import json
from pathlib import Path

import pytest

from scfc_select_v3 import controls_data as cd


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _row(i, scene, doc=None, text=None):
    row = {"id": str(i), "text": text or f"example {scene} number {i} has eight or more words here",
           "tokens": [], "entities": [], "split": "train"}
    if doc is not None:
        row["document_id"] = doc
    return row


@pytest.fixture
def sources(tmp_path, monkeypatch):
    config = {}
    for scene in ("a", "b"):
        config[scene] = {"max_length": 100, "max_new_tokens": 50}
        train = [_row(i, scene, i // 2) for i in range(80)]
        dev = [_row(i, scene + "dev", i // 2) for i in range(10)]
        test = [_row(i, scene + "historicaltest", i // 2) for i in range(10)]
        # Numeric doc 0 in dev is unrelated to numeric doc 0 in train.
        for split, rows in (("train", train), ("dev", dev), ("test", test)):
            path = tmp_path / "original" / scene / f"{split}.jsonl"
            _write(path, rows)
            config[scene][split] = str(path)
    monkeypatch.setattr(cd, "SOURCE_SCENES", config)
    monkeypatch.setattr(cd, "CALIBRATION_COUNT", 8)
    return config


def test_grouped_holdout_is_deterministic_and_originals_unchanged(tmp_path, sources):
    before = {p: Path(p).read_bytes() for s in sources.values() for k, p in s.items() if k in ("train", "dev", "test")}
    a = cd.prepare_control_splits(tmp_path / "new1")
    b = cd.prepare_control_splits(tmp_path / "new2")
    for scene in sources:
        assert a["scenes"][scene]["sha256"] == b["scenes"][scene]["sha256"]
        # All ten dev records survive despite split-local numeric doc overlap.
        assert a["scenes"][scene]["counts"]["dev"] == 10
    assert all(not count for pair in a["independence_checks"].values() for count in pair.values())
    assert all(Path(p).read_bytes() == content for p, content in before.items())
    assert a["calibration_sha256"] == b["calibration_sha256"]
    with pytest.raises(FileExistsError):
        cd.prepare_control_splits(tmp_path / "new1")


def test_global_duplicate_and_historical_evaluation_exclusion(tmp_path, sources):
    a = Path(sources["a"]["train"])
    b = Path(sources["b"]["train"])
    rows_a = [json.loads(x) for x in a.read_text().splitlines()]
    rows_b = [json.loads(x) for x in b.read_text().splitlines()]
    rows_b[0]["text"] = "  " + rows_a[0]["text"] + "  "
    _write(b, rows_b)
    hist = Path(sources["b"]["test"])
    hist_rows = [json.loads(x) for x in hist.read_text().splitlines()]
    hist_rows[0]["text"] = rows_a[0]["text"]
    _write(hist, hist_rows)
    dev = Path(sources["a"]["dev"])
    dev_rows = [json.loads(x) for x in dev.read_text().splitlines()]
    dev_rows[0]["text"] = rows_a[2]["text"]
    _write(dev, dev_rows)
    m = cd.prepare_control_splits(tmp_path / "new")
    for scene in sources:
        train = [json.loads(x) for x in Path(m["scenes"][scene]["train"]).read_text().splitlines()]
        assert {"0", "1"} <= {r["id"] for r in train}
        assert m["scenes"][scene]["grouping"]["historical_overlap_ineligible_components"] >= 1
    assert m["scenes"]["a"]["counts"]["dev"] == 8  # whole document removed
    assert all(not value for p in m["independence_checks"].values() for value in p.values())


def test_activation_does_not_open_test_or_original_sources(tmp_path, sources, monkeypatch):
    m = cd.prepare_control_splits(tmp_path / "new")
    original_sha = cd._sha
    permitted = {m["scenes"][s][k] for s in sources for k in ("train", "dev")}

    def guarded_sha(path):
        assert str(path) in permitted
        return original_sha(path)

    monkeypatch.setattr(cd, "_sha", guarded_sha)
    from scfc_lora import independent_lora
    from scfc_select_v2 import paths
    monkeypatch.setattr(paths, "SCENES", dict(paths.SCENES))
    monkeypatch.setattr(independent_lora, "SCENES", dict(independent_lora.SCENES))
    result = cd.activate_control_splits(tmp_path / "new/manifest.json")
    assert result["scenes"] == m["scenes"]
    assert paths.SCENES["a"]["train"] == m["scenes"]["a"]["train"]
    assert independent_lora.SCENES["a"] == tuple(m["scenes"]["a"][k] for k in ("train", "dev", "test"))
    Path(m["scenes"]["a"]["train"]).write_text("tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        cd.activate_control_splits(tmp_path / "new/manifest.json")
