"""Read-only, raw-prediction summaries for the December 3 follow-up controls."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from scfc_lora.review_supplement.analysis import METRICS, _gold_signature, row_counts
from scfc_lora.review_supplement.dare import dare_config_id
from scfc_lora.review_supplement.reporting import (
    _Evidence, _aggregate, _old_records, _record, _require, _with_reference_cost,
)
from scfc_lora.span_metrics import _prf
from scfc_lora.supplement.decisions import paired_summary
from scfc_lora.supplement.runtime import atomic_json, file_hash, stable_seed
from .alpha import RANKS, SCENES, SCALE
from .common import configuration, context, read
from .dense import PRECISION_CAVEAT, _identity as dense_identity


def _descriptive_pair(per_seed, left, right, metric):
    values = {
        method: {seed: record[method]["metrics"][metric]["all_services"]["macro_f1"]
                 for seed, record in per_seed.items()}
        for method in (left, right)
    }
    return {**paired_summary(values[left], values[right]),
            "left": left, "right": right,
            "sampling_unit": "seed; five-domain macro F1 within each seed",
            "interpretation": "descriptive paired interval with n=3; not an equivalence proof"}


def _alpha_freeze(evidence, cfg, seed, rank):
    base = evidence.new / "alpha_control" / f"seed_{seed}"
    candidate = f"i{rank}"
    expected = {
        **context(evidence.new, "crossner", int(seed)),
        "experiment": "crossner_fixed_alpha_over_rank_control",
        "rank": rank, "alpha": SCALE * rank, "alpha_over_rank": SCALE,
        "source_manifest": str((evidence.old / "m0_data/crossner_manifest.json").resolve()),
        "source_manifest_sha256": evidence.digest(evidence.old / "m0_data/crossner_manifest.json"),
        "reference_i8_deployment_sha256": {
            scene: {"path": str((evidence.old / "crossner" / f"seed_{seed}" / scene
                                 / "i8/deploy.pt").resolve()),
                    "sha256": evidence.digest(evidence.old / "crossner" / f"seed_{seed}"
                                               / scene / "i8/deploy.pt")}
            for scene in evidence.scenes},
    }
    trained = evidence.json(base / f"{candidate}_train_complete.json")
    frozen = evidence.json(base / f"{candidate}_test_freeze.json")
    tested = evidence.json(base / f"{candidate}_test_complete.json")
    _require(trained["status"] == tested["status"] == "complete", "Alpha controls are incomplete")
    _require(trained["identity"] == frozen["identity"] == tested["identity"] == expected,
             "Alpha training/test/source identities differ")
    _require(trained["models"] == 5 and trained["steps"] == 1000, "Alpha training scope differs")
    _require(frozen["selection"] == "fixed_rank_final_checkpoint_no_dev_selection",
             "Alpha models were not fixed before test")
    _require(set(frozen["files"]) == set(evidence.scenes), "Alpha freeze omits scenes")
    for scene in evidence.scenes:
        path = base / scene / candidate / "deploy.pt"
        row = frozen["files"][scene]
        _require(Path(row["path"]).resolve() == path.resolve()
                 and row["sha256"] == evidence.digest(path) == trained["deployment_sha256"][scene],
                 "Alpha package differs from training/test freeze")
        _require(row["example_ids"] == [r["example_id"] for r in evidence.manifest["scenes"][scene]["test"]],
                 "Alpha test sample order differs")
        evaluation = evidence.json(base / scene / candidate / "test/eval_config.json")
        _require(all(evaluation["identity"].get(k) == v for k, v in expected.items()),
                 "Alpha evaluation uses a different scaling/source identity")
        current = evidence.json(base / scene / candidate / "train_config.json")
        previous = evidence.json(Path(cfg["review_campaign"]) / "rank_sweep/crossner"
                                 / f"seed_{seed}" / scene / candidate / "train_config.json")
        common = ("model_path", "rank", "steps", "seed", "lr", "dropout", "train_batch",
                  "max_length", "input_samples", "usable_samples", "dropped_ids", "identity")
        _require(all(current.get(k) == previous.get(k) for k in common),
                 "Alpha comparison changed training settings other than alpha")
        _require(current["alpha"] == SCALE * rank and previous["alpha"] == 16
                 and current["rank"] == rank and current["steps"] == 200
                 and current["seed"] == stable_seed("crossner", scene, candidate, int(seed)),
                 "Alpha/r or paired training seed differs")
    expected_samples = sum(len(s["test"]) for s in evidence.manifest["scenes"].values())
    _require(tested["samples"] == expected_samples, "Alpha test completion count differs")


def summarize_alpha(campaign: Path, cfg: dict) -> dict:
    """Compare the 30 fixed-scale controls with I8 and same-rank alpha=16."""
    campaign = Path(campaign).resolve()
    old, review = Path(cfg["old_campaign"]).resolve(), Path(cfg["review_campaign"]).resolve()
    try:
        evidence = _Evidence(old, campaign, cfg, "crossner")
        previous_cfg = read(review / "protocol.json")
        previous = _Evidence(old, review, previous_cfg, "crossner")
        _require(tuple(evidence.scenes) == SCENES and evidence.seeds == ["13", "42", "123"],
                 "Alpha report requires the five-domain, three-seed matrix")
        methods = ["I8", "I2-alpha16", "I2-alpha2r", "I4-alpha16", "I4-alpha2r"]
        per_seed = {}
        for seed in evidence.seeds:
            records, references = _old_records(evidence, seed, ())
            records["I8"]["training_protocol"] = {"rank": 8, "alpha": 16, "alpha_over_rank": 2}
            for rank in RANKS:
                _alpha_freeze(evidence, cfg, seed, rank)
                for scaled in (False, True):
                    reader = evidence if scaled else previous
                    base = (campaign / "alpha_control" if scaled else review / "rank_sweep/crossner")
                    source = base / f"seed_{seed}"
                    route = base / "deployments" / f"seed_{seed}" / (
                        f"I{rank}-scale2" if scaled else f"I{rank}") / "manifest.json"
                    name, candidate = f"I{rank}-alpha{'2r' if scaled else '16'}", f"i{rank}"
                    record = _record(reader, seed, dict.fromkeys(SCENES, candidate),
                                     {s: source / s / candidate / "test" for s in SCENES}, route,
                                     new=True, references=references,
                                     expected_files={s: {source / s / candidate / "deploy.pt"} for s in SCENES})
                    _require(record["status"] == "complete", f"Missing alpha evidence: {name}/{seed}")
                    record["origin"] = "followup_alpha2r" if scaled else "historical_alpha16"
                    record["training_protocol"] = {
                        "rank": rank, "alpha": SCALE * rank if scaled else 16,
                        "alpha_over_rank": SCALE if scaled else 16 / rank,
                        "steps": 200, "selection": "fixed_final_checkpoint_no_dev_selection",
                    }
                    _with_reference_cost(record, records["I8"])
                    records[name] = record
            per_seed[seed] = records
        comparisons = {
            f"I{rank}-alpha2r minus {right}": {
                metric: _descriptive_pair(per_seed, f"I{rank}-alpha2r", right, metric)
                for metric in METRICS}
            for rank in RANKS for right in ("I8", f"I{rank}-alpha16")
        }
        return {
            "status": "complete", "kind": "followup_fixed_scaling_control", "split": "test",
            "threshold": .95, "seeds": evidence.seeds, "scenes": evidence.scenes,
            "methods": methods, "new_models": 30, "new_training_steps": 6000,
            "new_generated_rows": sum(len(s["test"]) for s in evidence.manifest["scenes"].values()) * 6,
            "per_seed": per_seed, "aggregate": _aggregate(per_seed, methods),
            "paired_descriptive_comparisons": comparisons,
            "interpretation": "Post-review control on historically exposed test data; no new rank selection. "
                              "Two metrics are separate; a seed is feasible only if all five scenes have "
                              "defined recovery >= 0.95 against same-seed I8. No universal-rank claim.",
            "input_sha256": {**evidence.hashes, **previous.hashes},
        }
    except FileNotFoundError as error:
        raise ValueError(f"Alpha control incomplete: missing {error.filename or error}") from error


class _Reader:
    def __init__(self):
        self.hashes = {}

    def digest(self, path):
        path = Path(path).resolve()
        if str(path) not in self.hashes:
            self.hashes[str(path)] = file_hash(path)
        return self.hashes[str(path)]

    def json(self, path):
        self.digest(path)
        return read(path)


def _dev_unit(reader, directory, manifest, cfg, scene, candidate, package, expected_identity):
    stored = reader.json(directory / "metrics.json")
    evaluation = reader.json(directory / "eval_config.json")
    identity = evaluation["identity"]
    _require(identity["scene"] == scene and identity["candidate"] == candidate
             and identity["split"] == "val", "Dense diagnostic split/candidate differs")
    _require(all(identity.get(k) == v for k, v in expected_identity.items()),
             "Dense diagnostic evaluation identity differs")
    for field, key in (("batch_size", "eval_batch"), ("max_length", "max_length"),
                       ("max_new_tokens", "max_new_tokens")):
        _require(evaluation[field] == cfg[key], "Dense comparison decoding protocol differs")
    package_hash = reader.digest(package)
    if "files" in identity:
        _require(identity["files"] == {str(package.resolve()): package_hash}, "Low-rank package changed")
    else:
        _require(identity["deployment_sha256"] == package_hash
                 and identity["dense_forward"] == "FP32_linear_then_cast_to_input_dtype_no_base_fusion",
                 "Dense package/forward path changed")
    expected = manifest["scenes"][scene]["val"]
    schemas = manifest["scenes"][scene]["types"]
    _require(evaluation["example_ids"] == [v["example_id"] for v in expected]
             and evaluation["schema_types"] == schemas, "Dev sample/schema inventory differs")
    rows_path = directory / "predictions.jsonl"
    totals = np.zeros((2, 3), dtype=np.int64)
    count = 0
    with rows_path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            _require(index < len(expected), "Extra development predictions")
            row, gold = json.loads(line), expected[index]
            _require(row["example_id"] == gold["example_id"] and row["scene_id"] == scene
                     and row["text"] == gold["text"] and row["token_count"] == len(gold["tokens"])
                     and _gold_signature(row["gold_entities"]) == _gold_signature(gold["entities"]),
                     "Dev predictions do not match frozen dataset ground truth")
            totals += row_counts(row, schemas)
            count += 1
    _require(count == len(expected) == stored["samples"], "Incomplete development predictions")
    reader.digest(rows_path)
    metrics = {}
    for index, metric in enumerate(METRICS):
        scores = _prf(*(int(value) for value in totals[index]))
        _require(all(scores[k] == stored[metric][k] for k in ("tp", "fp", "fn"))
                 and math.isclose(scores["f1"], stored[metric]["f1"], abs_tol=1e-12, rel_tol=0),
                 "Development raw counts disagree with reported metrics")
        metrics[metric] = scores
    return {"samples": count, "metrics": metrics, "predictions_path": str(rows_path.resolve()),
            "predictions_sha256": reader.digest(rows_path), "package_sha256": package_hash}


def _numerical_summary(audit):
    modules = audit["per_module"]
    _require(bool(modules) and len(modules) == audit["module_count"], "Missing p=0 module diagnostics")
    keys = ("dense_relative", "thin_qr_untruncated_relative", "fp32_truncated_relative",
            "bf16_deployment_relative")
    per_module = {}
    for name, row in modules.items():
        per_module[name] = {
            keys[0]: row["p0_dense_vs_independent_ta"]["relative_frobenius"],
            keys[1]: row["p0_dense_vs_thin_qr_untruncated"]["relative_frobenius"],
            keys[2]: max(v["fp32_dense_svd_vs_thin_qr"]["relative_frobenius"]
                         for v in row["p0_truncated"].values()),
            keys[3]: max(v["bf16_dare_p0_vs_ta_packages"]["relative_frobenius"]
                         for v in row["p0_truncated"].values()),
        }
    maximum = {key: max(row[key] for row in per_module.values()) for key in keys}
    _require(maximum == audit["max_errors"], "p=0 recorded maxima disagree with module evidence")
    limits = audit["tolerances"]
    checks = {key: maximum[key] <= limits[key] for key in limits}
    checks["thin_qr_untruncated_relative"] = maximum["thin_qr_untruncated_relative"] <= limits["fp32_truncated_relative"]
    _require(checks == audit["checks"] and all(checks.values()) == audit["numerical_witness_passed"],
             "p=0 recorded witness status differs from numerical evidence")
    return {"module_count": len(modules), "per_module": per_module, "max_errors": maximum,
            "checks": checks, "tolerances": limits, "passed": all(checks.values())}


def summarize_dense(campaign: Path, cfg: dict) -> dict:
    """Diagnose frozen dev candidates without replacing held-out/main results."""
    campaign = Path(campaign).resolve()
    old, review = Path(cfg["old_campaign"]).resolve(), Path(cfg["review_campaign"]).resolve()
    reader = _Reader()
    try:
        _require(reader.json(campaign / "protocol.json") == cfg, "Dense report protocol differs")
        manifest = reader.json(old / "m0_data/crossner_manifest.json")
        scenes = sorted(manifest["scenes"])
        _require(tuple(scenes) == SCENES and cfg["crossner_seeds"] == [13, 42, 123],
                 "Dense report requires all registered CrossNER seeds/scenes")
        prior_protocol_hash = reader.digest(review / "protocol.json")
        per_seed, candidate_total, sample_total = {}, 0, 0
        for seed in cfg["crossner_seeds"]:
            directory = campaign / "dense_diagnostics" / f"seed_{seed}"
            expected_identity = dense_identity(campaign, cfg, seed, scenes)
            for scene, digest in expected_identity["source_training_sha256"].items():
                source = old / "crossner" / f"seed_{seed}" / scene / "i8/train_fp32.pt"
                _require(reader.digest(source) == digest, "Dense source I8 changed")
            _require(reader.digest(review / "dare/test_freeze.json") ==
                     expected_identity["old_dare_selection_sha256"], "Historical DARE selection changed")
            build = reader.json(directory / "build_complete.json")
            completed = reader.json(directory / "dev_complete.json")
            frozen = reader.json(directory / "dev_freeze.json")
            results = reader.json(directory / "dev_results.json")
            audit = reader.json(directory / "p0_numerical_audit.json")
            _require(build["status"] == completed["status"] == "complete" and results["complete"],
                     "Dense development diagnostics incomplete")
            _require(all(row["identity"] == expected_identity for row in (build, completed, frozen, results, audit)),
                     "Dense build/dev/source identities differ")
            _require(build["numerical_audit_sha256"] == reader.digest(directory / "p0_numerical_audit.json")
                     and completed["dev_results_sha256"] == reader.digest(directory / "dev_results.json"),
                     "Dense numerical/results record changed after completion")
            for filename, digest in {**audit["historical_input_sha256"], **completed["metric_sha256"]}.items():
                _require(reader.digest(Path(filename)) == digest, "Dense registered evidence changed")
            specs = expected_identity["dense_candidates"]
            names = {row["name"] for row in specs}
            _require(set(build["candidates"]) == set(results["candidates"]) == set(frozen["candidate_names"]) == names,
                     "Dense candidate matrix incomplete")
            _require(frozen["split"] == "val" and frozen["selection_rule"] ==
                     "old_r16_r18_dev_selected_p_lambda_union_plus_p0_ta_no_new_selection",
                     "Dense diagnostic is not the frozen development-only matrix")
            _require(frozen["example_ids"] == {s: [v["example_id"] for v in manifest["scenes"][s]["val"]]
                                               for s in scenes}, "Dense dev freeze samples differ")
            numerical = _numerical_summary(audit)
            _require(build["numerical_witness_passed"] == numerical["passed"], "Dense build witness differs")
            candidates = {}
            old_dare = reader.json(review / "dare" / f"seed_{seed}/val_results.json")
            old_ta = reader.json(old / "crossner" / f"seed_{seed}/merges/merge_dev_results.json")
            for spec in specs:
                name, drop, value = spec["name"], spec["drop_rate"], spec["lambda_value"]
                receipt = build["candidates"][name]
                package = Path(receipt["path"]).resolve()
                _require(package == (directory / "candidates" / name / "dense_fp32.pt").resolve()
                         and reader.digest(package) == receipt["sha256"] == frozen["deployment_sha256"][name]
                         and package.stat().st_size == receipt["file_bytes"], "Dense saved package differs")
                _require(results["candidates"][name]["config"] == spec, "Dense result config differs")
                units = {scene: _dev_unit(reader, directory / "candidates" / name / scene / "val",
                         manifest, cfg, scene, name, package, expected_identity) for scene in scenes}
                macro = {metric: mean(unit["metrics"][metric]["f1"] for unit in units.values()) for metric in METRICS}
                _require(macro["entity_set"] == results["candidates"][name]["macro_entity_f1"]
                         and macro["span_multiset"] == results["candidates"][name]["macro_span_f1"],
                         "Dense macro scores disagree with raw predictions")
                comparisons = {}
                for rank in (16, 18):
                    if drop == 0:
                        old_name = f"ta_l{value:g}_r{rank}".replace(".", "p")
                        old_package = old / "crossner" / f"seed_{seed}" / "merges" / old_name / "deploy.pt"
                        paths = {scene: old / "crossner" / f"seed_{seed}" / scene / old_name / "val" for scene in scenes}
                        prior_identity = {}
                        recorded = old_ta["candidates"][old_name]["per_domain"]
                    else:
                        old_name = dare_config_id(drop, value, rank)
                        old_base = review / "dare" / f"seed_{seed}" / old_name
                        old_package, paths = old_base / "deploy.pt", {scene: old_base / scene / "val" for scene in scenes}
                        prior_identity = {"protocol_sha256": prior_protocol_hash, "dataset": "crossner", "seed": seed}
                        recorded = old_dare["candidates"][old_name]["per_scene"]
                    prior = {scene: _dev_unit(reader, paths[scene], manifest, cfg, scene, old_name,
                             old_package, prior_identity) for scene in scenes}
                    for scene in scenes:
                        for metric in METRICS:
                            _require(prior[scene]["metrics"][metric]["f1"] == recorded[scene][metric]["f1"],
                                     "Historical dev summary differs from raw predictions")
                    old_macro = {m: mean(v["metrics"][m]["f1"] for v in prior.values()) for m in METRICS}
                    comparisons[str(rank)] = {"candidate": old_name, "per_scene": prior, "macro_f1": old_macro,
                        "dense_minus_low_rank_macro_f1": {m: macro[m] - old_macro[m] for m in METRICS},
                        "dense_minus_low_rank_per_scene": {s: {m: units[s]["metrics"][m]["f1"] - prior[s]["metrics"][m]["f1"]
                                                               for m in METRICS} for s in scenes}}
                candidates[name] = {"config": spec, "per_scene": units, "macro_f1": macro,
                                    "low_rank_comparisons": comparisons,
                                    "diagnostic_file_bytes": receipt["file_bytes"],
                                    "diagnostic_payload_bytes": receipt["parameter_payload_bytes"]}
            samples = sum(unit["samples"] for row in candidates.values() for unit in row["per_scene"].values())
            _require(completed["samples"] == samples and completed["candidates"] == len(specs),
                     "Dense completion scope differs")
            per_seed[str(seed)] = {"candidates": candidates, "numerical": numerical, "samples": samples}
            sample_total += samples
            candidate_total += len(specs)
        return {"status": "complete", "kind": "postreview_dense_merge_diagnostic", "split": "val",
                "seeds": cfg["crossner_seeds"], "scenes": scenes, "dense_candidate_seed_units": candidate_total,
                "new_generated_rows": sample_total, "per_seed": per_seed,
                "p0_numerical_witness_passed": all(row["numerical"]["passed"] for row in per_seed.values()),
                "precision_caveat": PRECISION_CAVEAT,
                "scope": "All registered candidates are reported; historical dev-selected p/lambda are reused. "
                         "Development-only post-review diagnosis, not a new test result or storage-matched competitor. "
                         "No claim that every score difference is caused by truncation.",
                "input_sha256": reader.hashes}
    except FileNotFoundError as error:
        raise ValueError(f"Dense diagnostics incomplete: missing {error.filename or error}") from error


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    cfg = configuration(campaign)
    alpha, dense = summarize_alpha(campaign, cfg), summarize_dense(campaign, cfg)
    output = campaign / "summary"
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "alpha_control.json", alpha)
    atomic_json(output / "dense_diagnostics.json", dense)
    alpha_rows = []
    for seed, methods in alpha["per_seed"].items():
        for name, method in methods.items():
            for metric in METRICS:
                for scene, row in method["metrics"][metric]["per_scene"].items():
                    alpha_rows.append({"seed": seed, "method": name, "metric": metric, "scene": scene,
                        "f1": row["counts"]["f1"], "reference_i8_f1": row["reference_counts"]["f1"],
                        "recovery": row["recovery"], "violation": row["violation"],
                        "payload_savings": method["cost"]["payload_savings"],
                        "package_savings": method["cost"]["package_savings"]})
    _write_csv(output / "alpha_scenes.csv", alpha_rows)
    dense_rows, numeric_rows = [], []
    for seed, group in dense["per_seed"].items():
        for module, row in group["numerical"]["per_module"].items():
            numeric_rows.append({"seed": seed, "module": module, **row})
        for name, row in group["candidates"].items():
            for rank, comparison in row["low_rank_comparisons"].items():
                for metric in METRICS:
                    dense_rows.append({"seed": seed, "dense_candidate": name, "rank": rank, "metric": metric,
                        "dense_macro_f1": row["macro_f1"][metric], "low_rank_candidate": comparison["candidate"],
                        "low_rank_macro_f1": comparison["macro_f1"][metric],
                        "difference": comparison["dense_minus_low_rank_macro_f1"][metric]})
    _write_csv(output / "dense_comparisons.csv", dense_rows)
    _write_csv(output / "p0_numerical_modules.csv", numeric_rows)
    lines = ["# 两项补充实验完成报告（待审查）", "", "日期：2026-12-03。", "",
             "本报告独立保留评审后补充控制身份；不替换既有冻结主表。", "",
             "## 固定缩放的独立低秩控制", "",
             "30 个模型、6,000 步训练；仅评估固定末 checkpoint，未按新 test 结果选秩。", "",
             "| 方法 | 实体全域达标种子 | 实体违约/15 | 跨度全域达标种子 | 跨度违约/15 | 载荷节省 | 实际包节省 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method in alpha["methods"]:
        row = alpha["aggregate"][method]
        entity, span = (row["metrics"][metric]["all_services"] for metric in METRICS)
        lines.append(f"| {method} | {entity['feasible_seed_count']}/3 | {entity['violation_count']}/15 | "
                     f"{span['feasible_seed_count']}/3 | {span['violation_count']}/15 | "
                     f"{row['cost']['payload_savings']['mean']:.2%} | {row['cost']['package_savings']['mean']:.2%} |")
    lines += ["", "恢复率均对同种子同域 I8 计算；全五域达标才记该种子通过，实体与跨度分开计数。",
              "配对描述性 95% 区间见 summary/alpha_control.json；n=3，不作等价证明。", "",
              "## p=0 与稠密合并诊断", "",
              f"p=0 数值见证通过：{dense['p0_numerical_witness_passed']}。",
              f"完整开发集共 {dense['dense_candidate_seed_units']} 个候选×种子单元、{dense['new_generated_rows']:,} 条生成。", "",
              "| 种子 | 候选 | 实体 macro F1 | 跨度 macro F1 |",
              "|---|---|---:|---:|"]
    for seed, group in dense["per_seed"].items():
        for name, row in group["candidates"].items():
            lines.append(f"| {seed} | {name} | {row['macro_f1']['entity_set']:.6f} | {row['macro_f1']['span_multiset']:.6f} |")
    lines += ["", "稠密诊断为 FP32 增量单次线性计算；历史包为 BF16 因子加载为 FP32 后的两次线性计算。",
              "差异同时可能含输出秩约束、存储舍入与运算顺序影响，不能全部归因为截断。",
              "本项只诊断已使用过的开发集，不是新测试集结果，也不是同存储预算竞争方法。", "",
              "逐模块数值误差见 summary/p0_numerical_modules.csv；同 p/λ 的 r16/r18 对照见 summary/dense_comparisons.csv。", ""]
    (campaign / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": "complete", "alpha_models": 30,
                      "generated_rows": alpha["new_generated_rows"] + dense["new_generated_rows"]}))


if __name__ == "__main__":
    main()
