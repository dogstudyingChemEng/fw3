from pathlib import Path

import torch

from scfc_select_v3.candidates import Candidate
from scfc_select_v3.pareto import EvaluationVector, dominates, pareto_frontier
from scfc_select_v3.pipeline import V3Config, V3Selector
from scfc_select_v3.routing import ParameterBindingRegistry, identify_scene, resolve_route
from scfc_select_v3.storage import account_storage, serialized_bytes
from scfc_select_v2.state import AtomDictionary, GroupState
from scfc_select_v3.training import prepare_independent_lora


def test_pareto_has_no_quality_threshold_and_keeps_tradeoffs():
    cheap = {"candidate_id": "cheap", "vector": EvaluationVector(10, .4, .4, .4, {"old": .4}).to_record()}
    accurate = {"candidate_id": "accurate", "vector": EvaluationVector(20, .9, .9, .9, {"old": .9}).to_record()}
    assert not dominates(EvaluationVector(**cheap["vector"]), EvaluationVector(**accurate["vector"]))
    assert {row["candidate_id"] for row in pareto_frontier([cheap, accurate])} == {"cheap", "accurate"}


def test_storage_uses_serialized_payload_and_separates_peak(tmp_path: Path):
    before = {"deployment": {"a": torch.ones(4)}}
    after = {"deployment": {"a": torch.ones(4), "b": torch.zeros(2)}}
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "adapter_config.json").write_bytes(b"{}")
    accounting = account_storage(before=before, after=after, shared_dictionary={"d": torch.ones(1)},
                                 temporary_candidates={"candidate": torch.ones(10)},
                                 temporary_adapters={"new": adapter}, parent_version=before, new_version=after)
    assert accounting.after_bytes - accounting.before_bytes == accounting.incremental_bytes
    assert accounting.peak_bytes >= accounting.steady_bytes
    assert accounting.peak_components["temporary_adapter:new"] == 9
    assert serialized_bytes(torch.ones(4)) > 0


def test_update_only_signatures_are_not_deployment_bytes():
    base = GroupState("g", "s", "a", {"m": AtomDictionary("m", torch.ones(2, 1).bfloat16(), torch.ones(1, 2).bfloat16())}, 10)
    with_signatures = GroupState("g", "s", "a", {"m": AtomDictionary("m", torch.ones(2, 1).bfloat16(), torch.ones(1, 2).bfloat16(), signatures=torch.ones(1, 65536))}, 10)
    assert serialized_bytes(base) == serialized_bytes(with_signatures)


def test_routing_and_parameter_binding_are_separate():
    rows = identify_scene([{"example_id": "e", "top": [{"scene": "s", "probability": .8}, {"scene": "t", "probability": .2}]}], top_k=2)
    registry = ParameterBindingRegistry()
    registry.bind("s", group_id="g", family="B", schema_id="s")
    assert rows[0].scene_id == "s"
    assert resolve_route(rows[0], registry)[0]["group_id"] == "g"


def test_pipeline_writes_all_required_artifacts(tmp_path: Path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights" * 1000)
    (adapter / "adapter_config.json").write_bytes(b"{}")
    output = tmp_path / "outputs"
    def metrics(scene, payload, **kwargs):
        score = float(payload["score"] if isinstance(payload, dict) and "score" in payload else .8)
        return {"span_multiset": {"f1": score, "tp": int(score * 10), "fp": 1, "fn": 1}}

    class Eval:
        evaluate_deltas = staticmethod(metrics)
        evaluate_adapter = staticmethod(metrics)
        evaluate_old = staticmethod(lambda scene, **kwargs: metrics(scene, {"score": .7}))

    candidates = [
        Candidate("s|A", "A", "g", materialized={"score": .5}, deployment_bytes=100),
        Candidate("s|D", "D", None, full_adapter=str(adapter), materialized={"score": .9}, deployment_bytes=1000),
    ]
    result = V3Selector(V3Config()).admit_scene(scene_id="s", old_scenes=["old"], isolation_adapter=str(adapter),
                                                  evaluator=Eval(), output_dir=output, candidates=candidates,
                                                  old_scene_metrics={"old": {"span_multiset": {"f1": .7, "tp": 7, "fp": 1, "fn": 1}}})
    assert len(result["frontier"]) == 2
    for name in ("candidate_results.json", "pareto_frontier.json", "scene_performance.json", "storage_accounting.json",
                 "routing_results.json", "update_cost.json", "audit.json"):
        assert (output / name).exists()


def test_training_helper_resolves_v2_best_adapter_without_overwrite(tmp_path: Path):
    source = tmp_path / "run" / "best_adapter"
    source.mkdir(parents=True)
    (source / "adapter_model.safetensors").write_bytes(b"weights")
    result = prepare_independent_lora(scene_id="s", output_root=tmp_path / "out",
                                      train=lambda **kwargs: {"best_adapter": str(source)})
    assert result == tmp_path / "out" / "s_independent"
    assert (result / "adapter_model.safetensors").exists()


def test_uniform_2048_screen_then_selected_full_recheck(tmp_path: Path):
    calls = []
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights" * 1000)
    (adapter / "adapter_config.json").write_bytes(b"{}")

    class Eval:
        @staticmethod
        def evaluate_old(scene, **kwargs):
            calls.append((scene, kwargs.get("subset"), kwargs.get("subset_size"), kwargs.get("tag")))
            return {"span_multiset": {"f1": .7, "tp": 7, "fp": 1, "fn": 1}}

        @staticmethod
        def evaluate_deltas(scene, payload, **kwargs):
            calls.append((scene, kwargs.get("subset"), kwargs.get("subset_size"), kwargs.get("tag")))
            score = float(payload["score"])
            return {"span_multiset": {"f1": score, "tp": int(score * 10), "fp": 1, "fn": 1}}

        @staticmethod
        def evaluate_adapter(scene, adapter, **kwargs):
            calls.append((scene, kwargs.get("subset"), kwargs.get("subset_size"), kwargs.get("tag")))
            return {"span_multiset": {"f1": .9, "tp": 9, "fp": 1, "fn": 1}}

    candidates = [
        Candidate("s|A", "A", "g", materialized={"score": .5}, deployment_bytes=100),
        Candidate("s|D", "D", None, full_adapter=str(adapter), materialized={"score": .9}, deployment_bytes=1000),
    ]
    result = V3Selector(V3Config(deployment_policy="storage_first")).admit_scene(
        scene_id="s", old_scenes=["old"], isolation_adapter=str(adapter), evaluator=Eval(),
        output_dir=tmp_path / "outputs", candidates=candidates,
        old_scene_metrics={"old": {"span_multiset": {"f1": .7, "tp": 7, "fp": 1, "fn": 1}}})
    assert result["selected"]["candidate_id"] == "s|A"
    screen_calls = [call for call in calls if call[3] == "v3_screen"]
    full_calls = [call for call in calls if call[3] == "v3_full_dev_selected"]
    assert len(screen_calls) == 2
    assert all(call[1:3] == (True, 2048) for call in screen_calls)
    assert len(full_calls) == 1
    assert full_calls[0][1:3] == (False, None)
    old_screen = [call for call in calls if call[3] == "v3_old_screen"]
    old_full = [call for call in calls if call[3] == "v3_old_full_dev_selected"]
    assert all(call[1:3] == (True, 2048) for call in old_screen)
    assert old_full[0][1:3] == (False, None)
