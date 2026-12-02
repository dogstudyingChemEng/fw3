"""Synthetic regressions: no trained models, production outputs, or GPU needed."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scfc_lora.review_supplement.analysis import (
    ClusterCube, PredictionLibrary, _cluster_cube, _f1_array, _validate_storage,
    bootstrap_test_cube, build_analysis_decisions, build_cache_coverage,
    evaluate_counterfactuals, row_counts, select_counterfactual, sha256, summarize_choices, validation_noise_cube,
)
from scfc_lora.span_metrics import _prf, compute_span_metrics


def score(entity=1.0, span=1.0):
    return {"entity_set": {"f1": entity}, "span_multiset": {"f1": span}}


def validation_matrix():
    return {"source": {"i8": score(), "r0": score()},
            "target": {"i8": score(), "r2": score(.96, .98), "r4": score(.99, .96)}}


def test_validation_thresholds_source_joint_failure_and_no_target_share():
    val = validation_matrix()
    schemas = {"source": ["A", "B"], "target": ["B", "C", "D"]}
    assert select_counterfactual(val, "source", schemas, delta=0)["choices"]["target"] == "r2"
    assert select_counterfactual(val, "source", schemas)["choices"]["target"] == "r4"
    filtered = select_counterfactual(val, "source", schemas, tau=.30)
    assert filtered["choices"] == {"source": "i8", "target": "i8"}
    assert filtered["deployment_reason"] == "no_target_admitted"
    joint = select_counterfactual(val, "source", schemas, joint=True)
    assert joint["source_gate_passed"] and not joint["dictionary_open"]
    assert joint["deployment_reason"] == "no_target_admitted"
    val["source"]["r0"] = score(1.0, .96)
    joint = select_counterfactual(val, "source", schemas, joint=True)
    assert joint["deployment_reason"] == "source_gate_failed"
    assert joint["source_metric_gates"]["span_multiset"]["reason"] == "recovery_below_threshold"
    assert select_counterfactual(val, "source", schemas)["dictionary_open"]
    val["source"]["i8"] = score(0, 0)
    zero = select_counterfactual(val, "source", schemas)
    assert zero["source_recovery"]["entity_set"] is None
    assert zero["source_metric_gates"]["entity_set"]["reason"] == "zero_reference"
    assert not zero["dictionary_open"]


@pytest.mark.parametrize("kwargs", [{"delta": .04}, {"tau": .22}, {"delta": .01, "tau": .2},
                                    {"joint": True, "tau": .2}, {"joint": True, "delta": 0}])
def test_unregistered_grids_rejected(kwargs):
    with pytest.raises(ValueError):
        select_counterfactual(validation_matrix(), "source", {"source": ["A"], "target": ["A"]}, **kwargs)


def entity(text="Alice", typ="person", start=0, end=1):
    return {"text": text, "type": typ, "start_token": start, "end_token": end}


def test_sufficient_counts_preserve_frozen_span_multiset_and_entity_set_semantics():
    gold = [entity(), entity()]
    rows = [{"gold_entities": gold, "parsed_prediction": [entity(), entity(), entity(end=9), entity(typ="unknown")],
             "token_count": 2, "text": "Alice visited"},
            {"gold_entities": [entity()], "parsed_prediction": None, "token_count": 2, "text": "Alice visited"}]
    counts = sum((row_counts(row, ["person"]) for row in rows), np.zeros((2, 3), dtype=np.int64))
    frozen = compute_span_metrics(rows, ["person"])
    for index, metric in enumerate(("entity_set", "span_multiset")):
        assert counts[index].tolist() == [frozen[metric][key] for key in ("tp", "fp", "fn")]
        assert _f1_array(counts)[index] == frozen[metric]["f1"]
    assert counts.tolist() == [[1, 1, 1], [2, 2, 1]]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def old_tree(tmp_path):
    root = tmp_path / "old"
    protocol = dict(model_path="synthetic-model", eval_batch=256, max_length=384, max_new_tokens=160,
                    status="m0_frozen", plan_version="synthetic")
    dump(root / "protocol.json", protocol)
    dump(root / "m0_frozen.json", dict(ready_for_formal_runs=True, protocol_sha256=sha256(root / "protocol.json")))
    for dataset in ("crossner", "fewnerd"):
        schemas = {"source": ["X"], "target": ["Y"]}
        manifest = {"scenes": {}}
        for scene, types in schemas.items():
            samples = [{"example_id": f"{scene}-{i}", "scene_id": scene,
                        "text": " Shared " if i == 0 else f"other {scene}",
                        "tokens": ["shared", scene], "entities": [entity("shared", types[0])]}
                       for i in range(2)]
            manifest["scenes"][scene] = {"types": types, "test": samples, "val": samples}
        dump(root / f"m0_data/{dataset}_manifest.json", manifest)
        frozen = {"source": "source", "schema_types": schemas, "expected_seeds": [13, 42],
                  "test_union": {}, "seeds": {}, "baselines": {}, "protocol": protocol,
                  "manifest_sha256": sha256(root / f"m0_data/{dataset}_manifest.json"), "deployment_file_sha256": {}}
        for seed in (13, 42):
            frozen["test_union"][str(seed)] = {}
            frozen["seeds"][str(seed)] = {"policies": {}}
            for policy in ("I8", "P", "O-P"):
                frozen["seeds"][str(seed)]["policies"][policy] = {"choices": {
                    scene: "i8" if policy == "I8" else "r0" if scene == "source" else "r4"
                    for scene in schemas}}
            frozen["baselines"][str(seed)] = {"I3": {"choices": dict.fromkeys(schemas, "i3")}}
            for scene in schemas:
                candidates = ["i8", "i3", "r0", "r2", "r4"]
                frozen["test_union"][str(seed)][scene] = candidates
                for candidate in candidates:
                    base = root / dataset / f"seed_{seed}" / scene / candidate
                    base.mkdir(parents=True)
                    (base / "deploy.pt").write_bytes(b"synthetic-not-a-model")
                    seed_root = root / dataset / f"seed_{seed}"
                    (seed_root / "dictionary.pt").write_bytes(b"synthetic-dictionary")
                    (seed_root / scene / "coefficients.pt").write_bytes(b"synthetic-coefficients")
                    paths = ([base / "deploy.pt"] if candidate in ("i8", "i3") else
                             [seed_root / "dictionary.pt", seed_root / scene / "coefficients.pt"]
                             + ([] if candidate == "r0" else [base / "deploy.pt"]))
                    files = {str(path.resolve()): sha256(path) for path in paths}
                    frozen["deployment_file_sha256"].update(files)
                    rows = []
                    for i, sample in enumerate(manifest["scenes"][scene]["test"]):
                        rows.append({**{k: sample[k] for k in ("example_id", "scene_id", "text")},
                                     "token_count": len(sample["tokens"]), "gold_entities": sample["entities"],
                                     "parsed_prediction": [] if candidate in ("r2", "i3") and i == 0 else sample["entities"]})
                    for split in ("val", "test"):
                        dump(base / split / "metrics.json", compute_span_metrics(rows, schemas[scene]))
                        samples = manifest["scenes"][scene][split]
                        payload = [{"id": row["example_id"], "tokens": row["tokens"], "text": row["text"],
                                    "entities": row["entities"]} for row in samples]
                        dump(base / split / "eval_config.json", dict(
                            identity=dict(scene=scene, candidate=candidate, split=split, files=files),
                            batch_size=256, max_length=384, max_new_tokens=160,
                            example_ids=[row["example_id"] for row in samples], schema_types=schemas[scene],
                            examples_sha256=hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                            prompt_parser_sha256=sha256(Path("scfc_lora/span_prompt.py")),
                            metric_sha256=sha256(Path("scfc_lora/span_metrics.py")),
                            precision=dict(matmul_precision="highest", matmul_allow_tf32=False,
                                           cudnn_allow_tf32=False, autocast_enabled=False)))
                        (base / split / "predictions.jsonl").write_text(
                            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        dump(root / dataset / "test_freeze.json", frozen)
    return root


def test_decisions_use_val_only_and_coverage_checks_both_datasets(old_tree):
    # Test metric corruption cannot affect validation choices.
    test_path = old_tree / "crossner/seed_13/target/r4/test/metrics.json"
    test_path.write_text("not-json", encoding="utf-8")
    decisions = build_analysis_decisions(old_tree)
    assert len(decisions["datasets"]["crossner"]["seeds"]["13"]["policies"]) == 12
    rules = decisions["datasets"]["crossner"]["seeds"]["13"]["policies"]
    assert rules["delta_0.02"]["choices"] == {"source": "r0", "target": "r4"}
    assert rules["delta_0.03"]["same_decision_as"] == "delta_0.00"
    coverage = build_cache_coverage(old_tree, decisions)
    assert set(coverage["datasets"]) == {"crossner", "fewnerd"}
    assert coverage["datasets"]["crossner"]["missing_unit_count"] == 0
    assert coverage["datasets"]["fewnerd"]["delta_joint_unit_count"] == 8
    missing = old_tree / "fewnerd/seed_42/target/r4/test"
    for name in ("metrics.json", "predictions.jsonl"):
        (missing / name).unlink()
    coverage = build_cache_coverage(old_tree, decisions)
    assert coverage["missing_unit_count"] == 1
    assert coverage["missing_units"][0]["dataset"] == "fewnerd"
    assert coverage["missing_units"][0]["weight_exists"]
    assert coverage["datasets"]["crossner"]["missing_unit_count"] == 0


def test_prediction_library_recomputes_counts_and_rejects_identity_corruption(old_tree):
    library = PredictionLibrary(old_tree)
    unit = library.unit("crossner", 13, "target", "i3")
    assert unit.metrics["entity_set"]["f1"] == pytest.approx(2 / 3)
    result = summarize_choices(library, "crossner", "13", {"source": "i8", "target": "i3"}, "source")
    assert result["metrics"]["entity_set"]["all_services"]["violation_count"] == 1
    assert result["metrics"]["entity_set"]["targets"]["denominator"] == 1
    path = old_tree / "crossner/seed_13/target/i8/test/predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["gold_entities"][0]["type"] = "corrupt"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="identity mismatch"):
        PredictionLibrary(old_tree).unit("crossner", 13, "target", "i8")


def test_partial_and_unregistered_old_test_cache_not_silently_accepted(old_tree, tmp_path):
    path = old_tree / "crossner/seed_13/target/i8/test/metrics.json"
    path.unlink()
    with pytest.raises(ValueError, match="Incomplete old cache"):
        PredictionLibrary(old_tree, tmp_path / "new").unit("crossner", 13, "target", "i8")
    path = old_tree / "fewnerd/test_freeze.json"
    frozen = json.loads(path.read_text())
    frozen["test_union"]["13"]["target"].remove("i3")
    dump(path, frozen)
    with pytest.raises(ValueError, match="not registered"):
        PredictionLibrary(old_tree).unit("fewnerd", 13, "target", "i3")


def test_cluster_cube_shares_text_key_preserving_scene_specific_gold(old_tree):
    library = PredictionLibrary(old_tree)
    choices = {str(seed): {"I8": {"source": "i8", "target": "i8"},
                           "r2": {"source": "r0", "target": "r2"}}
               for seed in (13, 42)}
    cube = _cluster_cube(library, "fewnerd", choices, "val")
    assert cube.text_keys == ["other source", "other target", "shared"]
    assert cube.sum_counts()[0, 0, :, 6].tolist() == [2, 2]
    assert cube.sum_counts()[0, 1, 1, :3].tolist() == [1, 0, 1]
    noise = validation_noise_cube(cube, reps=40, seed=5, batch_size=7)
    source = [row for row in noise["records"] if row["scene"] == "source"]
    assert all(row["se_recovery"] == 0 for row in source)
    assert all(row["delta_0p02_over_se"] is None and row["zero_se"] for row in source)
    assert any(row["se_recovery"] > 0 for row in noise["records"] if row["scene"] == "target")


def toy_cube(zero_reference=False):
    # Every cluster occurs in both scenes and seeds, so no empty-scene ambiguity.
    # Micro F1 from pooled counts differs from mean sentence F1.
    shape = (2, 4, 2, 7)
    data = np.zeros((*shape, 3), dtype=float)
    for si in range(2):
        for mi in range(4):
            for ci in range(2):
                cells = np.array([[1, 0, 0], [0, 0, 9], [2, 1, 0]], dtype=float)
                if zero_reference and mi == 0:
                    cells[:, 0] = 0
                data[si, mi, ci, :3] = cells.T
                data[si, mi, ci, 3:6] = cells.T
                data[si, mi, ci, 6] = 1
    return ClusterCube(csr_matrix(data.reshape(-1, 3)), ["13", "42"], ["I8", "P", "O-P", "I3"],
                       ["source", "target"], ["a", "b", "c"], shape, {})


def test_cluster_bootstrap_exact_pairing_batch_invariance_and_pooled_micro_f1():
    cube = toy_cube()
    assert _f1_array(cube.sum_counts()[0, 0, 0, :3]) == _prf(3, 1, 9)["f1"]
    left = bootstrap_test_cube(cube, "source", reps=64, seed=12, batch_size=7)
    right = bootstrap_test_cube(cube, "source", reps=64, seed=12, batch_size=32)
    assert left == right
    for comparison in left["comparisons"].values():
        for scope in comparison.values():
            for metric in scope.values():
                assert metric["conditional_text_cluster_ci"]["percentile_ci95"] == [0, 0]
                assert metric["seed_paired_ci"]["n"] == 2
    risk = left["risk"]["P"]["all_services"]["entity_set"]
    assert risk["minimum_recovery"]["min"] == 1
    # A draw consisting solely of false-negative clusters has zero I8 F1;
    # the code records it rather than imputing recovery or re-drawing.
    assert risk["replicates_with_undefined_ratio"] > 0
    assert risk["violation_count"]["invalid_replicates"] == risk["replicates_with_undefined_ratio"]


def test_zero_reference_bootstrap_records_invalid_ratios_without_nan_json():
    output = bootstrap_test_cube(toy_cube(True), "source", reps=20, seed=2)
    risk = output["risk"]["P"]["all_services"]["span_multiset"]
    assert risk["minimum_recovery"]["valid_replicates"] == 0
    assert risk["minimum_recovery"]["percentile_ci95"] is None
    assert risk["replicates_with_undefined_ratio"] == 20
    json.dumps(output, allow_nan=False)


def test_nonzero_cluster_interval_matches_manual_shared_count_resampling():
    cube = toy_cube()
    dense = cube.matrix.toarray().reshape(*cube.shape, 3)
    # Improve only one fitted model/scene, preserving pairing for other cells.
    dense[0, 1, 1, :3, 1] = [9, 0, 0]
    dense[0, 1, 1, 3:6, 1] = [9, 0, 0]
    cube.matrix = csr_matrix(dense.reshape(-1, 3))
    output = bootstrap_test_cube(cube, "source", reps=73, seed=91, batch_size=8)
    manual = []
    for weights in np.random.default_rng(91).multinomial(3, [1 / 3] * 3, size=73):
        totals = (dense * weights).sum(axis=-1)
        seed_scene_differences = []
        for seed in range(2):
            for scene in range(2):
                p = _prf(*(int(x) for x in totals[seed, 1, scene, :3]))["f1"]
                i3 = _prf(*(int(x) for x in totals[seed, 3, scene, :3]))["f1"]
                seed_scene_differences.append(p - i3)
        manual.append(sum(seed_scene_differences) / 4)
    result = output["comparisons"]["P minus I3"]["all_services"]["entity_set"]
    assert result["conditional_text_cluster_ci"]["percentile_ci95"] == pytest.approx(np.quantile(manual, [.025, .975]))
    assert result["conditional_text_cluster_ci"]["std_ddof1"] == pytest.approx(np.std(manual, ddof=1))


def test_counterfactual_evaluation_keeps_every_seed_and_binds_val_input_hash(old_tree, tmp_path):
    decisions = build_analysis_decisions(old_tree)
    records = {}
    for dataset, block in decisions["datasets"].items():
        records[dataset], summary = {}, {"per_seed": {}}
        for seed, seed_record in block["seeds"].items():
            records[dataset][seed] = {}
            summary["per_seed"][seed] = {"P": {"cost": dict(payload_bytes=70, package_bytes=80,
                                                          payload_savings=.3, package_savings=.6)}}
            for policy, decision in seed_record["policies"].items():
                records[dataset][seed][policy] = dict(
                    choices=decision["choices"], payload_bytes=70, package_bytes=80,
                    reference_payload_bytes=100, reference_package_bytes=200,
                    payload_savings=.3, package_savings=.6, manifest_path="synthetic/manifest.json")
        dump(old_tree / dataset / "summary.json", summary)
    result = evaluate_counterfactuals(old_tree, tmp_path / "new", decisions, records)
    for block in result["datasets"].values():
        assert len(block["per_seed"]) == 2
        assert len(block["aggregate"]) == 12
        assert block["aggregate"]["J"]["metrics"]["entity_set"]["all_services"]["denominator"] == 4
        assert block["aggregate"]["J"]["metrics"]["entity_set"]["targets"]["denominator"] == 2
        assert block["per_seed"]["13"]["J"]["comparison_to_frozen_P"]["storage_differences"]["package_bytes"] == 0
    changed = old_tree / "crossner/seed_13/source/r0/val/metrics.json"
    changed.write_text(changed.read_text() + " ")
    with pytest.raises(ValueError, match="input changed"):
        evaluate_counterfactuals(old_tree, tmp_path / "new", decisions, records)


def test_storage_requires_choice_identity_actual_byte_ratios_and_manifest():
    choices = {"source": "r0", "target": "r2"}
    record = dict(choices=choices, payload_bytes=70, package_bytes=80,
                  reference_payload_bytes=100, reference_package_bytes=200,
                  payload_savings=.3, package_savings=.6, manifest_path="actual/manifest.json")
    assert _validate_storage(record, choices)["package_savings"] == .6
    corrupt = deepcopy(record)
    corrupt["package_bytes"] = 100
    with pytest.raises(ValueError, match="measured bytes"):
        _validate_storage(corrupt, choices)
    with pytest.raises(ValueError, match="exactly match"):
        _validate_storage(record, {"source": "i8", "target": "i8"})


@pytest.mark.parametrize('field,value', [('batch_size', 32), ('metric_sha256', 'wrong')])
def test_old_eval_config_is_mandatory_and_numerically_bound(old_tree, field, value):
    path = old_tree / 'crossner/seed_13/target/i8/test/eval_config.json'
    config = json.loads(path.read_text())
    config[field] = value
    dump(path, config)
    with pytest.raises(ValueError, match='Evaluation'):
        PredictionLibrary(old_tree).unit('crossner', 13, 'target', 'i8')
    path.unlink()
    with pytest.raises(FileNotFoundError):
        PredictionLibrary(old_tree).unit('crossner', 13, 'target', 'i8')


def test_old_package_hash_is_checked_against_both_files_and_freeze(old_tree):
    path = old_tree / 'crossner/seed_13/target/i8/deploy.pt'
    path.write_bytes(b'changed')
    evaluation_path = path.parent / 'test/eval_config.json'
    evaluation = json.loads(evaluation_path.read_text())
    # Even changing the config to agree with the modified package must not
    # bypass the independently recorded old freeze.
    evaluation['identity']['files'][str(path.resolve())] = sha256(path)
    dump(evaluation_path, evaluation)
    with pytest.raises(ValueError, match='package hash/frozen inventory'):
        PredictionLibrary(old_tree).unit('crossner', 13, 'target', 'i8')


def test_overlay_requires_protocol_identity_and_explicit_gap_registration(old_tree, tmp_path):
    import shutil

    old = old_tree / 'fewnerd/seed_13/target/r4/test'
    new_root = tmp_path / 'new'
    overlay = new_root / 'postreview_predictions/fewnerd/seed_13/target/r4/test'
    shutil.copytree(old, overlay)
    shutil.rmtree(old)
    old_freeze_path = old_tree / 'fewnerd/test_freeze.json'
    old_freeze = json.loads(old_freeze_path.read_text())
    old_freeze['test_union']['13']['target'].remove('r4')
    dump(old_freeze_path, old_freeze)
    protocol = json.loads((old_tree / 'protocol.json').read_text())
    protocol['plan_version'] = 'synthetic-review'
    dump(new_root / 'protocol.json', protocol)
    digest = sha256(new_root / 'protocol.json')
    dump(new_root / 'm0_frozen.json', dict(ready_for_formal_runs=True, protocol_sha256=digest))
    evaluation_path = overlay / 'eval_config.json'
    evaluation = json.loads(evaluation_path.read_text())
    evaluation['identity'].update(dataset='fewnerd', seed=13, protocol_sha256=digest,
                                  plan_version='synthetic-review', selection='frozen_postreview_counterfactual')
    dump(evaluation_path, evaluation)
    frozen = dict(protocol_sha256=digest, missing_units=[dict(
        dataset='fewnerd', seed=13, scene='target', candidate='r4',
        deployment_sha256=evaluation['identity']['files'], example_ids=evaluation['example_ids'])])
    freeze_path = new_root / 'counterfactual/test_freeze.json'
    dump(freeze_path, frozen)
    unit = PredictionLibrary(old_tree, new_root).unit('fewnerd', 13, 'target', 'r4')
    assert len(unit.counts) == 2
    assert str(freeze_path.resolve()) in unit.file_sha256
    evaluation['identity']['protocol_sha256'] = 'wrong'
    dump(evaluation_path, evaluation)
    with pytest.raises(ValueError, match='protocol/identity mismatch'):
        PredictionLibrary(old_tree, new_root).unit('fewnerd', 13, 'target', 'r4')
    evaluation['identity']['protocol_sha256'] = digest
    dump(evaluation_path, evaluation)
    frozen['missing_units'] = []
    dump(freeze_path, frozen)
    with pytest.raises(ValueError, match='absent or incompatible'):
        PredictionLibrary(old_tree, new_root).unit('fewnerd', 13, 'target', 'r4')
