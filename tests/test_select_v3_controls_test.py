"""CPU checks for frozen selection, tampering, permanent test gates and counts."""
import copy
import json
from pathlib import Path

import pytest

from scfc_select_v3 import controls_test as control
from scfc_select_v3.pareto import pareto_frontier


def _row(cid, metric, cost, score, group=None, rank=None):
    return {"candidate_id": cid, "metric": metric, "family": "B" if group else "D",
            "source_group": group, "source_scene": group, "parameters": {} if rank is None else {"rank": rank},
            "vector": {"deployment_bytes": cost, "macro_f1": score, "micro_f1": score,
                       "worst_f1": score, "old_scene_f1": {}, "old_scene_delta": {}}}


def _dev_fixture():
    references = [_row("D", "independent", 100, .8)] + [
        _row(f"direct{rank}", "direct_rank", cost, score, rank=rank)
        for rank, cost, score in [(1, 20, .2), (2, 40, .4), (4, 60, .6)]]
    groups = ["g0", "g1", "g2"]
    rows = references + [_row(f"{metric}_{group}_B4", metric, 70 + 10 * index,
                              .65 + .05 * index - (.01 if metric == "parameter" else 0), group, 4)
                         for index, group in enumerate(groups) for metric in ("jvp", "parameter")]
    dev = {"records": rows, "compatibility": {
        group: {"seed_scene": group, "function_response_similarity": [0, 1, 2][index],
                "parameter_space_similarity": [3, 2, 1][index], "text_prototype_similarity": [0, 2, 1][index]}
        for index, group in enumerate(groups)}}
    dev["metric_frontiers"] = {metric: pareto_frontier([*references, *[r for r in rows if r["metric"] == metric]])
                                for metric in ("jvp", "parameter")}
    dev["group_frontiers"] = {metric: {group: pareto_frontier([
        *references, *[r for r in rows if r["metric"] == metric and r["source_group"] == group]]) for group in groups}
                             for metric in ("jvp", "parameter")}
    return dev


def test_selection_keeps_prespecified_pairs_and_three_distinct_similarity_selectors():
    rows, selectors = control.select_frozen_candidates(_dev_fixture())
    assert {r["candidate_id"] for r in rows} >= {"D", "direct1", "direct2", "direct4"}
    assert {key: value["selected_group"] for key, value in selectors.items()} == {
        "function": "g2", "parameter": "g0", "text": "g1"}
    for group in ("g0", "g1", "g2"):
        for metric in ("jvp", "parameter"):
            selected = next(r for r in rows if r["candidate_id"] == f"{metric}_{group}_B4")
            assert f"prespecified_source_target_{metric}_B_rank4" in selected["freeze_reasons"]
    assert all(not value["uses_test"] and not value["uses_dev_to_select_group"] for value in selectors.values())


def test_similarity_ties_are_independent_of_candidate_dev_performance():
    dev = _dev_fixture()
    for row in dev["compatibility"].values():
        row["function_response_similarity"] = .5
    _, selectors = control.select_frozen_candidates(dev)
    assert selectors["function"]["selected_group"] == "g0"


def test_incomplete_dev_frontier_is_rejected():
    dev = _dev_fixture()
    dev["metric_frontiers"]["jvp"].pop()
    with pytest.raises(ValueError, match="frontier is incomplete"):
        control.select_frozen_candidates(dev)


def test_frontier_with_modified_payload_is_rejected():
    dev = copy.deepcopy(_dev_fixture())
    dev["metric_frontiers"]["jvp"][0]["parameters"] = {"test_selected": True}
    with pytest.raises(ValueError, match="differs from its canonical"):
        control.select_frozen_candidates(dev)


def test_freeze_defers_holdout_content_validation(tmp_path, monkeypatch):
    holdout = tmp_path / "test.jsonl"
    holdout.write_text("sensitive holdout labels\n")

    def no_hash(path):
        raise AssertionError("freeze must not open the holdout")

    monkeypatch.setattr(control, "sha256", no_hash)
    files = {}
    control._pin(files, holdout, "test_data", expected="a" * 64, deferred=True)
    assert files[str(holdout)]["sha256"] == "a" * 64
    assert "deferred" in files[str(holdout)]["freeze_validation"]


def test_started_test_permanently_prevents_refreeze(tmp_path, monkeypatch):
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"status": "complete_controls_freeze"}))
    (tmp_path / "freeze_ref.json").write_text(json.dumps({"path": str(frozen), "sha256": control.sha256(frozen)}))
    monkeypatch.setattr(control, "guard_single_gpu", lambda: {"physical_index": 0})

    def fail_verification(campaign):
        raise ValueError("intentional frozen source mismatch")

    monkeypatch.setattr(control, "verify_frozen_campaign", fail_verification)
    output = tmp_path / "test" / "wnut17"
    with pytest.raises(ValueError, match="source mismatch"):
        control.test_controls(tmp_path, output, "wnut17")
    assert (output / "test_start.json").is_file()
    assert not (output / "test_results.json").exists()
    with pytest.raises(RuntimeError, match="already started"):
        control.reject_previous_test(tmp_path)


def test_frozen_file_tampering_fails_before_evaluation(tmp_path, monkeypatch):
    payload = tmp_path / "weights.bin"
    payload.write_bytes(b"original")
    fake_runtime = {"batch_size": 32}
    monkeypatch.setattr(control, "_runtime_spec", lambda: fake_runtime)
    frozen = {"status": "complete_controls_freeze", "campaign": str(tmp_path), "runtime": fake_runtime,
              "targets": {scene: {"records": []} for scene in control.SCENES},
              "files": {str(payload): {"sha256": control.sha256(payload), "bytes": 8}}}
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen))
    (tmp_path / "freeze_ref.json").write_text(json.dumps({"path": str(path), "sha256": control.sha256(path)}))
    control.verify_frozen_campaign(tmp_path)
    payload.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        control.verify_frozen_campaign(tmp_path)


def test_group_annotations_preserve_raw_output_and_require_full_id_coverage(tmp_path):
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps({"example_id": "a", "raw_generation": "{}"}) + "\n"
                      + json.dumps({"example_id": "b", "raw_generation": "{}"}) + "\n")
    original = source.read_bytes()
    metrics = {"prediction_path": str(source), "prediction_sha256": control.sha256(source)}
    result = control.attach_prediction_groups(metrics, {"a": "group1", "b": "group1"}, tmp_path / "grouped.jsonl")
    assert source.read_bytes() == original
    rows = [json.loads(line) for line in Path(result["prediction_path"]).read_text().splitlines()]
    assert [r["example_id"] for r in rows] == ["a", "b"]
    assert all(r["_control_group_id"] == "group1" for r in rows)
    assert result["control_group_count"] == 1
    with pytest.raises(ValueError, match="complete frozen holdout"):
        control.attach_prediction_groups(metrics, {"a": "g1", "b": "g2", "c": "g3"}, tmp_path / "incomplete.jsonl")


def test_micro_f1_is_pooled_counts_not_average_scene_f1():
    counts = [(8, 2, 2), (1, 9, 9), (2, 0, 0), (0, 1, 4)]
    metrics = {}
    for scene, (tp, fp, fn) in zip(control.SCENES, counts):
        metrics[scene] = {"span_multiset": {"tp": tp, "fp": fp, "fn": fn,
                                          "f1": 2 * tp / (2 * tp + fp + fn)}}
    vector = control.aggregate_test_vector(metrics, "wnut17", 12345)
    assert vector["micro_f1"] == pytest.approx(22 / 49)
    assert vector["macro_f1"] == pytest.approx(.475)
    assert vector["micro_f1"] != vector["macro_f1"]
    assert vector["worst_f1"] == 0
    assert vector["deployment_bytes"] == 12345
    assert set(vector["old_scene_delta"].values()) == {0.0}


def test_macro_sum_is_canonical_after_json_key_reordering():
    scores = [1.0, 1e-16, 1e-16, 1e-16]
    metrics = {scene: {"span_multiset": {"tp": 1, "fp": 0, "fn": 0, "f1": score}}
               for scene, score in zip(control.SCENES, scores)}
    reversed_metrics = dict(reversed(list(metrics.items())))
    first = control.aggregate_test_vector(metrics, "wnut17", 10)
    reordered = control.aggregate_test_vector(reversed_metrics, "wnut17", 10)
    assert first["macro_f1"] == reordered["macro_f1"] == sum(scores) / 4


def test_shared_seed_dictionary_evidence_is_pinned_and_tampering_rejected(tmp_path):
    import torch
    from scfc_select_v3.gpu_evaluate import content_digest

    entry = tmp_path / "seed_cache"
    entry.mkdir()
    group = "candidate_conll2003"
    identity = {"group_id": group, "seed_scene": "conll2003", "atom_dtype": "bfloat16"}
    payload = {"modules": {"module": {"module_key": "module", "u": torch.eye(2).bfloat16(),
                                        "vh": torch.eye(2).bfloat16()}}}
    torch.save(payload, entry / "atoms.pt")
    dictionary_sha = content_digest(payload["modules"])
    provenance = {"identity": identity, "payload_sha256": control.sha256(entry / "atoms.pt"),
                  "dictionary_sha256": dictionary_sha}
    (entry / "provenance.json").write_text(json.dumps(provenance))
    import hashlib
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    record = {**provenance, "provenance_sha256": control.sha256(entry / "provenance.json"),
              "cache_key": key, "entry_path": str(entry)}
    records = {group: record}
    (tmp_path / "seed_group_cache.json").write_text(json.dumps(records))
    dev = {"seed_group_cache": records, "compatibility": {group: {}}}
    pins, canonical = {}, {}
    control.pin_seed_group_evidence(dev, tmp_path, pins, canonical)
    assert canonical["conll2003"]["dictionary_sha256"] == dictionary_sha
    assert set(pins) == {str(entry / "atoms.pt"), str(entry / "provenance.json"), str(tmp_path / "seed_group_cache.json")}
    payload["modules"]["module"]["u"] = torch.zeros(2, 2, dtype=torch.bfloat16)
    torch.save(payload, entry / "atoms.pt")
    with pytest.raises(ValueError, match="evidence SHA256 mismatch"):
        control.pin_seed_group_evidence(dev, tmp_path, {}, {})


def test_joint_systems_reuse_exact_frozen_deltas_and_store_one_shared_group(tmp_path):
    import torch
    from safetensors.torch import save_file
    from scfc_select_v2.state import AtomDictionary, GroupState
    from scfc_select_v3.deployment import deployment_files, load_bundle, materialize_binding, write_bundle
    from scfc_select_v3.gpu_evaluate import content_digest
    from scfc_select_v3.state import ParameterBinding, ParameterOrganizationState

    module = "model.layers.0.self_attn.q_proj"
    adapters = {}
    for index, scene in enumerate(control.SCENES):
        directory = tmp_path / "adapters" / scene
        directory.mkdir(parents=True)
        prefix = "base_model.model." + module
        save_file({prefix + ".lora_A.weight": torch.tensor([[1., 0.]], dtype=torch.bfloat16),
                   prefix + ".lora_B.weight": torch.tensor([[index + 1.], [.25]], dtype=torch.bfloat16)},
                  str(directory / "adapter_model.safetensors"))
        (directory / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 1, "target_modules": ["q_proj"]}))
        adapters[scene] = str(directory)
    schemas = {"scenes": {scene: {"entity_types": ["person"]} for scene in control.SCENES}}
    router = {"prototypes": {scene: torch.ones(2) for scene in control.SCENES}}
    targets = {scene: {"records": []} for scene in control.SCENES}
    for target_index, target in enumerate(control.SCENES):
        specs = [("independent", None, None), *(('direct_rank', rank, None) for rank in (1, 2, 4)),
                 *((metric, 4, source) for source in control.SCENES if source != target for metric in ("jvp", "parameter"))]
        for metric, rank, source in specs:
            state = ParameterOrganizationState(schema_registry=schemas, version=1)
            for scene in control.SCENES:
                state.bind(ParameterBinding(scene, "D", full_adapter=adapters[scene], schema_id=scene))
            family, group_id = "D", None
            if source is not None:
                family, group_id = "B", "candidate_" + source
                dictionary = AtomDictionary(module, torch.eye(2).bfloat16(), torch.eye(2).bfloat16())
                state.groups[group_id] = GroupState(group_id, source, adapters[source], {module: dictionary}, 0)
                coefficients = {module: torch.tensor([target_index + 1., .125], dtype=torch.bfloat16)}
                state.bind(ParameterBinding(target, "B", group_id, coefficients=coefficients, schema_id=target))
            cid = f"{target}_{metric}_{rank}_{source}"
            bundle = tmp_path / "points" / cid
            measured = write_bundle(bundle, deployment_files(state, router=router))
            loaded, _ = load_bundle(bundle)
            row = {"candidate_id": cid, "metric": metric, "family": family, "source_scene": source,
                   "source_group": group_id, "parameters": {} if rank is None else {"rank": rank},
                   "bundle_path": str(bundle), "vector": {"deployment_bytes": sum(measured.values())},
                   "scene_delta_sha256": {scene: content_digest(materialize_binding(loaded, scene)) for scene in control.SCENES}}
            targets[target]["records"].append(row)
    pins = {}
    systems = control.build_joint_systems(targets, tmp_path / "freeze", pins)
    assert len(systems) == 12
    assert sum(s["kind"] == "shared_star" for s in systems.values()) == 8
    for system in systems.values():
        state, _ = load_bundle(system["bundle_path"])
        assert len(state.groups) == (1 if system["kind"] == "shared_star" else 0)
        assert system["measured_bytes"] == sum(record["bytes"] for record in system["bundle_files"].values())
        for scene, source in system["prediction_sources"].items():
            assert source["candidate_id"] in {row["candidate_id"] for row in targets[scene]["records"]}
            assert content_digest(materialize_binding(state, scene)) == source["scene_delta_sha256"]
        assert system["exact_source_delta_identity_verified"]
        assert not system["additional_inference_required"]
    assert pins
    assert not torch.cuda.is_initialized()
