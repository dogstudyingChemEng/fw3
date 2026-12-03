"""Recompute the official DARE diagnostic from persisted CrossNER dev predictions.

Run from the repository root with --campaign artifacts/official_dare_20261203_v1.
No model loading, generation, candidate selection, or test-set reads occur here.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scfc_lora.span_data import gold_entities  # noqa: E402
from scfc_lora.span_metrics import compute_span_metrics  # noqa: E402
from scfc_lora.span_prompt import parse_span_json  # noqa: E402
from scfc_lora.supplement.data import load_scene_manifest  # noqa: E402
from scfc_lora.supplement.runtime import (  # noqa: E402
    atomic_json, examples_hash, file_hash, require_frozen,
)

METRICS = ("entity_set", "span_multiset")


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Reader:
    def __init__(self):
        self.hashes = {}

    def digest(self, path):
        path = Path(path).resolve()
        if str(path) not in self.hashes:
            self.hashes[str(path)] = file_hash(path)
        return self.hashes[str(path)]

    def json(self, path):
        self.digest(path)
        return json.loads(Path(path).read_text())


def assert_values(expected, actual, location="metrics"):
    """Check all recomputed values; stored timing/memory fields may be additional."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"Invalid dictionary: {location}")
        for key, value in expected.items():
            require(key in actual, f"Missing {location}.{key}")
            assert_values(value, actual[key], f"{location}.{key}")
    elif isinstance(expected, float):
        require(isinstance(actual, (int, float)) and math.isfinite(actual)
                and math.isclose(expected, actual, abs_tol=1e-12, rel_tol=0),
                f"Raw metrics disagree with stored {location}")
    else:
        require(expected == actual, f"Raw metrics disagree with stored {location}")


def audit_unit(reader, directory, examples, schema, cfg, identity, package):
    """Verify cached labels, parsing, evaluator identity, and recomputed metrics."""
    directory, package = Path(directory), Path(package)
    evaluation = reader.json(directory / "eval_config.json")
    require(all(evaluation["identity"].get(k) == v for k, v in identity.items()),
            f"Evaluation identity mismatch: {directory}")
    require(evaluation["identity"].get("split") == "val", "Only development data may be reported")
    for field, config_key in (("batch_size", "eval_batch"), ("max_length", "max_length"),
                              ("max_new_tokens", "max_new_tokens")):
        require(evaluation[field] == cfg[config_key], f"Decoding protocol mismatch: {directory}")
    require(evaluation["example_ids"] == [e.example_id for e in examples]
            and evaluation["schema_types"] == list(schema)
            and evaluation["examples_sha256"] == examples_hash(examples),
            f"Evaluation sample/schema inventory mismatch: {directory}")
    require(evaluation["prompt_parser_sha256"] == reader.digest(ROOT / "scfc_lora/span_prompt.py")
            and evaluation["metric_sha256"] == reader.digest(ROOT / "scfc_lora/span_metrics.py"),
            "Historical and official evaluations must use the same parser/metric version")
    package_hash = reader.digest(package)
    eval_identity = evaluation["identity"]
    if "files" in eval_identity:
        require(eval_identity["files"] == {str(package.resolve()): package_hash},
                f"Reference package changed: {package}")
    else:
        require(eval_identity["deployment_sha256"] == package_hash,
                f"Deployment package changed: {package}")
    rows_path = directory / "predictions.jsonl"
    reader.digest(rows_path)
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    require(len(rows) == len(examples), f"Incomplete or extra raw predictions: {directory}")
    for row, ex in zip(rows, examples):
        require(row["example_id"] == ex.example_id and row["scene_id"] == ex.scene_id
                and row["text"] == ex.text and row["token_count"] == len(ex.tokens)
                and row["gold_entities"] == gold_entities(ex),
                f"Frozen development ground truth mismatch: {directory}/{ex.example_id}")
        try:
            parsed = parse_span_json(row["raw_generation"])
            syntax = structure = True
        except ValueError:
            parsed, structure = [], False
            try:
                json.loads(row["raw_generation"].strip())
                syntax = True
            except json.JSONDecodeError:
                syntax = False
        require(parsed == row["parsed_prediction"] and syntax == row["json_syntax_valid"]
                and structure == row["json_structure_valid"],
                f"Raw generation/parser disagreement: {directory}/{ex.example_id}")
    recomputed = compute_span_metrics(rows, schema)
    assert_values(recomputed, reader.json(directory / "metrics.json"))
    return {"samples": len(rows), "metrics": {k: recomputed[k] for k in METRICS},
            "predictions_sha256": reader.digest(rows_path),
            "predictions_path": str(rows_path.resolve()), "deployment_sha256": package_hash}


def aggregate_scenes(per_scene):
    require(bool(per_scene), "No scene scores")
    return {"per_scene": per_scene, "samples": sum(v["samples"] for v in per_scene.values()),
            **{f"macro_{'entity' if m == 'entity_set' else 'span'}_f1":
               mean(v["metrics"][m]["f1"] for v in per_scene.values()) for m in METRICS}}


def aggregate_seeds(values):
    """Training seeds, not domains or prediction rows, are the replicate unit."""
    require(bool(values), "No training seed scores")
    return {"n": len(values), "mean": mean(values.values()),
            "sample_std": stdev(values.values()) if len(values) > 1 else None,
            "by_seed": values}


def audit_numerical(reader, audit, spec, scene_count):
    require(audit["status"] == "passed" and audit["source_count"] == scene_count
            and audit["module_count"] == len(audit["module_order"]) > 0,
            "Official numeric witness has incomplete source/module coverage")
    require(audit["drop_rate"] == spec["drop_rate"]
            and audit["lambda_mean"] == spec["lambda_mean"]
            and audit["scaling_coefficient"] == spec["official_scaling"]
            and math.isclose(audit["scaling_coefficient"], audit["lambda_mean"] / scene_count),
            "Official drop-rate or sum/mean scaling differs from frozen candidate")
    require(audit["official_calls"]["mask_merging"] == 1 and audit["rng_replay_matches"]
            and audit["native_rng_after_sha256"] == audit["replay_rng_after_sha256"],
            "Official call or native RNG replay witness failed")
    upstream = audit["upstream"]
    require(upstream["git_clean"], "Official source has unrecorded modifications")
    source_root = Path(upstream["path"]).resolve()
    for name, digest in upstream["file_sha256"].items():
        path = Path(name)
        path = path if path.is_absolute() else source_root / path
        require(reader.digest(path) == digest, "Official imported source changed")
    for path in upstream["imported_module_paths"].values():
        require(Path(path).resolve().is_relative_to(source_root), "Official import escaped pinned checkout")
    checks = [audit["same_mask_reference"]]
    require(checks[0].get("source_masking_passed", True), "Official per-source masking witness failed")
    if spec["drop_rate"] == 0:
        require(audit["official_calls"]["task_arithmetic_p0_witness"] == 1,
                "Missing independent official TA call at p=0")
        checks.append(audit["p0_task_arithmetic"])
    for check in checks:
        require(check is not None and check["passed"], "Numeric comparison failed")
        modules = check["per_module"]
        require(set(modules) == set(audit["module_order"]), "Numeric comparison omits modules")
        maximum = max(row["relative_frobenius"] for row in modules.values())
        absolute = max(row["max_absolute"] for row in modules.values())
        require(maximum == check["max_relative_frobenius"]
                and absolute == check["max_absolute"]
                and maximum <= check["tolerance_relative"], "Numeric comparison aggregate differs")
    return audit


def _historical(reader, cfg, scenes, seed, official_specs):
    old = Path(cfg["old_campaign"])
    followup = Path(cfg.get("followup_campaign", ROOT / "artifacts/followup_20261203_v1"))
    baseline = {}
    for scene, data in scenes.items():
        base = old / "crossner" / f"seed_{seed}" / scene / "i8"
        baseline[scene] = audit_unit(reader, base / "val", data["val"], data["types"], cfg,
                                    {"scene": scene, "candidate": "i8", "split": "val"},
                                    base / "deploy.pt")
    output = {"I8": aggregate_scenes(baseline), "dense": {}}
    base = followup / "dense_diagnostics" / f"seed_{seed}"
    old_results = reader.json(base / "dev_results.json")
    old_build = reader.json(base / "build_complete.json")
    require(old_build["status"] == "complete", "Historical dense build incomplete")
    old_protocol_hash = reader.digest(followup / "protocol.json")
    by_rate = {float(s["drop_rate"]): s for s in official_specs}
    for name, old_result in old_results["candidates"].items():
        drop = float(old_result["config"]["drop_rate"])
        if drop not in by_rate:
            continue
        require(float(old_result["config"]["lambda_value"]) == by_rate[drop]["lambda_mean"],
                "Historical comparison changed lambda")
        package = old_build["candidates"][name]
        require(reader.digest(package["path"]) == package["sha256"], "Historical dense package changed")
        per_scene = {}
        for scene, data in scenes.items():
            per_scene[scene] = audit_unit(reader, base / "candidates" / name / scene / "val",
                data["val"], data["types"], cfg,
                {"protocol_sha256": old_protocol_hash, "seed": seed, "scene": scene,
                 "candidate": name, "split": "val"}, package["path"])
        record = aggregate_scenes(per_scene)
        assert_values({k: record[k] for k in ("macro_entity_f1", "macro_span_f1")}, old_result)
        record["drop_rate"] = drop
        record["official_candidate"] = by_rate[drop]["name"]
        output["dense"][name] = record
    return output


def summarize(campaign):
    campaign = Path(campaign).resolve()
    reader = Reader()
    try:
        reader.json(campaign / "m0_frozen.json")
        require_frozen(campaign)
        cfg = reader.json(campaign / "protocol.json")
        protocol_hash = reader.digest(campaign / "protocol.json")
        manifest = Path(cfg["old_campaign"]) / "m0_data/crossner_manifest.json"
        reader.digest(manifest)
        scenes = load_scene_manifest(manifest)
        upstream = reader.json(campaign / "official_source.json")
        per_seed, history, numeric = {}, {}, {}
        for seed_text, specs in cfg["candidates"].items():
            seed = int(seed_text)
            base = campaign / f"seed_{seed}"
            build = reader.json(base / "build_complete.json")
            require(build["status"] == "complete", f"Official build incomplete: seed {seed}")
            require(build["identity"]["protocol_sha256"] == protocol_hash
                    and build["identity"]["seed"] == seed, "Official build identity differs")
            require(set(build["packages"]) == {s["name"] for s in specs},
                    "Package coverage differs from frozen candidates")
            per_seed[seed_text], numeric[seed_text] = {}, {}
            for spec in specs:
                name = spec["name"]
                package = build["packages"][name]
                require(reader.digest(package["path"]) == package["sha256"],
                        f"Official package hash mismatch: seed {seed}/{name}")
                audit = build["numerical_audits"][name]
                require(reader.digest(audit["path"]) == audit["sha256"], "Numerical audit hash mismatch")
                numeric[seed_text][name] = audit_numerical(
                    reader, reader.json(audit["path"]), spec, len(scenes))
                require(numeric[seed_text][name]["upstream"]["commit"] == upstream["commit"]
                        and numeric[seed_text][name]["mask_seed"] == cfg.get("mask_seed", 0),
                        "Official source version or masking seed differs")
                done = reader.json(base / "candidates" / name / "dev_complete.json")
                require(done["status"] == "complete", f"Candidate is incomplete: seed {seed}/{name}")
                for path, digest in done["metrics_sha256"].items():
                    require(reader.digest(path) == digest, f"Completed metric hash changed: {path}")
                identity = {"protocol_sha256": protocol_hash, "seed": seed,
                            "candidate": name, "split": "val",
                            "deployment_sha256": package["sha256"],
                            "upstream_commit": upstream["commit"], "mask_seed": cfg.get("mask_seed", 0)}
                require(all(done["identity"].get(k) == v for k, v in identity.items()
                            if k != "split"), "Candidate completion identity differs")
                per_scene = {}
                for scene, data in scenes.items():
                    per_scene[scene] = audit_unit(reader,
                        base / "candidates" / name / scene / "val", data["val"], data["types"], cfg,
                        {**identity, "scene": scene}, package["path"])
                per_seed[seed_text][name] = {"config": spec, **aggregate_scenes(per_scene)}
            history[seed_text] = _historical(reader, cfg, scenes, seed, specs)
        row_count = sum(r["samples"] for s in per_seed.values() for r in s.values())
        units = sum(len(r["per_scene"]) for s in per_seed.values() for r in s.values())
        require(row_count == cfg["expected_dev_rows"] and units == cfg["expected_evaluation_units"],
                "Completed prediction/evaluation counts differ from registered matrix")
        grouped = defaultdict(dict)
        for seed, records in per_seed.items():
            for name, record in records.items():
                grouped[name][seed] = record
        by_candidate = {name: {"drop_rate": next(iter(records.values()))["config"]["drop_rate"],
            **{metric: aggregate_seeds({s: r[metric] for s, r in records.items()})
               for metric in ("macro_entity_f1", "macro_span_f1")}}
            for name, records in grouped.items()}
        comparisons = {}
        for seed, hist in history.items():
            comparisons[seed] = {name: {"drop_rate": record["drop_rate"],
                **{metric: per_seed[seed][record["official_candidate"]][metric] - record[metric]
                   for metric in ("macro_entity_f1", "macro_span_f1")}}
                for name, record in hist["dense"].items()}
        return {"status": "complete", "split": "val", "official_generated_rows": row_count,
                "official_evaluation_units": units, "seeds": list(per_seed), "scenes": list(scenes),
                "protocol_sha256": protocol_hash, "official_source": upstream,
                "per_seed": per_seed, "by_candidate": by_candidate, "historical": history,
                "official_minus_historical_dense": comparisons, "numerical_audits": numeric,
                "input_sha256": reader.hashes,
                "interpretation": "Post-review development diagnostic; no test-based selection or fresh "
                    "holdout claim. Original author merge functions are adapted to effective LoRA deltas, "
                    "then evaluated as untruncated FP32 additive updates on the BF16 base. Native official "
                    "Bernoulli masks differ from historical hashed-uniform masks; score differences are "
                    "not an arithmetic implementation-error estimate. No universal losslessness or "
                    "unique interference-mechanism claim is supported."}
    except FileNotFoundError as error:
        return {"status": "incomplete", "missing": str(error.filename or error), "input_sha256": reader.hashes}


def markdown(summary):
    lines = ["# 官方 DARE 代码 CrossNER 核验", ""]
    if summary["status"] != "complete":
        return "\n".join(lines + [f"状态：未完成。缺失：`{summary['missing']}`。", ""])
    lines += [f"完整开发集推理：{summary['official_generated_rows']:,} 条预测，"
              f"{summary['official_evaluation_units']} 个候选×领域单元；训练种子为 "
              + "、".join(summary["seeds"]) + "。所有分数均为五域宏平均。", "",
              "| 丢弃率 p | 种子数 | 实体集合 F1（均值 ± 样本标准差） | 精确跨度 F1 |", "|---|---:|---:|---:|"]
    i8_entity = aggregate_seeds({seed: row["I8"]["macro_entity_f1"]
                                for seed, row in summary["historical"].items()})
    i8_span = mean(row["I8"]["macro_span_f1"] for row in summary["historical"].values())
    i8_std = f" ± {i8_entity['sample_std']:.6f}" if i8_entity["sample_std"] is not None else ""
    lines.append(f"| 独立 I8（同一 dev 参照） | {i8_entity['n']} | "
                 f"{i8_entity['mean']:.6f}{i8_std} | {i8_span:.6f} |")
    for _, record in sorted(summary["by_candidate"].items(), key=lambda v: v[1]["drop_rate"]):
        ent, span = record["macro_entity_f1"], record["macro_span_f1"]
        dispersion = f" ± {ent['sample_std']:.6f}" if ent["sample_std"] is not None else "（单种子）"
        lines.append(f"| {record['drop_rate']:g} | {ent['n']} | {ent['mean']:.6f}{dispersion} | {span['mean']:.6f} |")
    lines += ["", "p=0 是同一推理路径下的 TA 基线。本轮固定原平均系数 λ=1（官方求和系数 0.2），"
              "没有重新搜索 λ，也不声称这些结果是官方实现的完整网格最优值。p=0.3/0.5 仅用于复查历史选中配置，"
              "种子覆盖不同，不能与三种子均值直接排名；本轮没有重新选择测试集配置。", "",
              "| 训练种子 | 历史稠密候选 | 官方 − 历史：实体 F1 | 官方 − 历史：跨度 F1 |",
              "|---:|---|---:|---:|"]
    for seed, rows in summary["official_minus_historical_dense"].items():
        for name, row in rows.items():
            lines.append(f"| {seed} | {name} | {row['macro_entity_f1']:+.6f} | {row['macro_span_f1']:+.6f} |")
    lines += ["", "本轮是作者合并函数接入 LoRA 更新的开发集诊断，不是作者原始任务脚本的端到端复现。"
              "官方求和系数 0.2 对应原平均系数 1.0（五域）。未做 SVD 截断，使用 FP32 稠密更新与 BF16 基座相加；"
              "不属于同存储载荷比较。", "",
              "非零 p 使用官方原生 Bernoulli 掩码；历史实现使用另一种随机掩码序列。"
              "同掩码数值检查与真实开发集分数分别报告，不能把两次分数差直接归因于代码错误。"
              "完整逐种子/逐领域分数、源版本、数值核验和文件哈希见相邻 summary.json。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.campaign)
    atomic_json(args.campaign / "summary.json", summary)
    (args.campaign / "summary.md").write_text(markdown(summary))
    print(json.dumps({k: v for k, v in summary.items()
                      if k in {"status", "missing", "official_generated_rows", "official_evaluation_units"}}))
    if summary["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
