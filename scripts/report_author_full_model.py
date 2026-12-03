"""Audit raw CrossNER dev evidence from unchanged author DARE on complete models.

Usage: python scripts/report_author_full_model.py --campaign artifacts/author_full_model_20261203_v1
This CPU-only report never generates predictions, tunes candidates, or reads test results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_official_dare import (  # noqa: E402
    Reader, aggregate_scenes, aggregate_seeds, assert_values, audit_unit, require,
)
from scfc_lora.supplement.data import load_scene_manifest  # noqa: E402
from scfc_lora.supplement.runtime import atomic_json, require_frozen  # noqa: E402

SCORES = ("macro_entity_f1", "macro_span_f1")
METHODS = {"i8_full": ("single", 0.0), "single_dare_p0p9": ("single", 0.9),
           "merge_p0": ("merge", 0.0), "merge_p0p1": ("merge", 0.1),
           "merge_p0p2": ("merge", 0.2)}


def manifest_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def overlay_name(method, scene):
    require(method in METHODS, f"Unregistered full-model method: {method}")
    return f"i8_{scene}" if method == "i8_full" else (
        f"single_p0p9_{scene}" if method == "single_dare_p0p9" else method)


def audit_source(reader, source, commit):
    require(source["commit"] == commit and source["git_clean"],
            "Author source version differs or has recorded modifications")
    root = Path(source["path"]).resolve()
    require(bool(source["file_sha256"]) and bool(source["imported_module_paths"]),
            "Missing author source/import inventory")
    checked = set()
    for name, digest in source["file_sha256"].items():
        path = Path(name)
        path = (path if path.is_absolute() else root / path).resolve()
        require(path.is_relative_to(root) and reader.digest(path) == digest,
                "Author imported source changed or escaped checkout")
        checked.add(path)
    for path in source["imported_module_paths"].values():
        require(Path(path).resolve() in checked, "Author imported source has no hash witness")


def audit_overlay(reader, record, audit_record, spec, identity, cfg):
    """Bind serialized absolute weights to original calls and all parameter witnesses."""
    require(reader.digest(record["path"]) == record["sha256"], "Full-model overlay changed")
    require(reader.digest(audit_record["path"]) == audit_record["sha256"] == record["audit_sha256"],
            "Full-model author-call audit changed")
    audit = reader.json(audit_record["path"])
    require(record["metadata"] == {"identity": identity, "candidate": spec},
            "Overlay identity/candidate differs")
    require(audit["identity"] == identity and audit["candidate"] == spec
            and audit["scene_order"] == cfg["scene_order"], "Author-call identity/candidate differs")
    audit_source(reader, audit["upstream"], cfg["upstream_commit"])
    single = spec["kind"] == "single"
    expected = {
        "status": "complete", "operation": "official_single_model_dare" if single else "official_dare_average_merging",
        "method": "mask_model_weights" if single else "mask_merging",
        "official_entrypoint": "mask_model_weights + MergingMethod.copy_params_to_model" if single else "MergingMethod.get_merged_model",
        "p": spec["p"], "drop_rate": spec["p"], "mask_seed": cfg.get("mask_seed", 0),
        "source_count": 1 if single else len(cfg["scene_order"]),
        "mask_apply_method": None if single else "average_merging",
        "weight_format": "delta_weight", "mask_strategy": "random", "use_weight_rescale": True,
        "exclude_param_names_regex": [], "zero_reference": False, "svd_truncation": False,
        "base_mutation": not single, "source_mutation": True,
    }
    assert_values(expected, audit, "author_call")
    inventory = audit["input_inventory"]
    base, output = inventory["base_parameters"], audit["output_parameters"]
    require(bool(base) and set(base) == set(output), "Incomplete full-model parameter inventory")
    canonical = {name: row for name, row in base.items() if row["canonical_name"] == name}
    require(len(audit["parameter_order"]) == len(canonical)
            and set(audit["parameter_order"]) == set(canonical)
            and audit["parameter_order"] == inventory["parameter_order"], "Full parameter order/coverage differs")
    require(audit["parameter_count"] == inventory["full_parameter_count"]
            == sum(math.prod(row["shape"]) for row in canonical.values()), "Full parameter count differs")
    require(inventory["source_count"] == expected["source_count"] == len(inventory["source_parameters"]),
            "Complete source model coverage differs")
    for parameters in [output, *inventory["source_parameters"]]:
        require(set(parameters) == set(base), "Source/output omits full-model parameters")
        for name, row in parameters.items():
            require(all(row[k] == base[name][k] for k in ("shape", "dtype", "canonical_name"))
                    and row["dtype"] == "torch.float32"
                    and row["sha256"] == parameters[row["canonical_name"]]["sha256"],
                    "Parameter precision, structure or tied alias differs")
    require(record["output_parameters"] == output and record["base_parameters"] == base
            and record["full_parameter_sha256"] == manifest_digest(output)
            and record["base_parameter_sha256"] == manifest_digest(base), "Overlay/full-model audit hash differs")
    changed = {name for name in canonical if output[name]["sha256"] != base[name]["sha256"]}
    require(set(record["changed_parameter_names"]) == changed
            and record["changed_parameter_count"] == len(changed)
            and record["full_parameter_name_count"] == len(base)
            and record["payload_bytes"] == sum(math.prod(base[n]["shape"]) * 4 for n in changed)
            and record["file_bytes"] == Path(record["path"]).stat().st_size
            and record["roundtrip_exact"] is True
            and record["storage"] == "absolute_complete_parameter_tensors_not_deltas",
            "Absolute full-model serialization witness differs")
    require(all(isinstance(audit[k], str) and len(audit[k]) == 64
                for k in ("rng_before_sha256", "rng_after_sha256")), "Missing native RNG witness")
    return {"path": audit_record["path"], "sha256": audit_record["sha256"],
            "operation": audit["operation"], "p": spec["p"], "source_count": expected["source_count"],
            "parameter_count": audit["parameter_count"], "overlay_sha256": record["sha256"],
            "full_parameter_sha256": record["full_parameter_sha256"],
            "base_parameter_sha256": record["base_parameter_sha256"],
            "input_source_parameter_sha256": [manifest_digest(p) for p in inventory["source_parameters"]]}


def _historical(reader, cfg, scenes, seed):
    records = {}
    for scene in cfg["scene_order"]:
        data = scenes[scene]
        directory = Path(cfg["old_campaign"]) / "crossner" / f"seed_{seed}" / scene / "i8"
        records[scene] = audit_unit(reader, directory / "val", data["val"], data["types"], cfg,
            {"scene": scene, "candidate": "i8", "split": "val"}, directory / "deploy.pt")
    return aggregate_scenes(records)


def aggregate_results(per_seed, history, cfg):
    """First macro-average scenes within a seed, then summarize paired training seeds."""
    def values(function):
        return {score: aggregate_seeds({seed: function(seed, score) for seed in per_seed}) for score in SCORES}

    by_dtype, paired, conversion = {}, {}, {}
    for dtype in cfg["dtypes"]:
        by_dtype[dtype], paired[dtype] = {}, {}
        for spec in cfg["methods"]:
            name = spec["name"]
            by_dtype[dtype][name] = {"kind": spec["kind"], "p": spec["p"],
                **values(lambda seed, score: per_seed[seed][dtype][name][score])}
            if name != "i8_full":
                paired[dtype][name] = values(lambda seed, score:
                    per_seed[seed][dtype][name][score] - per_seed[seed][dtype]["i8_full"][score])
        conversion[dtype] = values(lambda seed, score:
            per_seed[seed][dtype]["i8_full"][score] - history[seed][score])
    precision = {spec["name"]: values(lambda seed, score:
        per_seed[seed]["float32"][spec["name"]][score] - per_seed[seed]["bfloat16"][spec["name"]][score])
        for spec in cfg["methods"]}
    return {"by_dtype": by_dtype, "paired_minus_same_dtype_i8": paired,
            "float32_minus_bfloat16": precision, "full_i8_minus_historical_i8": conversion,
            "historical_i8": {"per_seed": history, **values(lambda seed, score: history[seed][score]),
                "representation": "Historical BF16 base plus separate FP32 LoRA branch; not the complete-weight inference path"}}


def summarize(campaign):
    campaign, reader = Path(campaign).resolve(), Reader()
    try:
        reader.json(campaign / "m0_frozen.json")
        require_frozen(campaign)
        cfg = reader.json(campaign / "protocol.json")
        protocol_hash = reader.digest(campaign / "protocol.json")
        require(len(cfg["seeds"]) == len(set(cfg["seeds"])) > 0, "Duplicate/empty training seeds")
        require(set(cfg["dtypes"]) == {"bfloat16", "float32"} and len(cfg["dtypes"]) == 2,
                "Both inference precision controls are required")
        require({m["name"]: (m["kind"], m["p"]) for m in cfg["methods"]} == METHODS
                and len(cfg["methods"]) == len(METHODS), "Registered method matrix differs")
        manifest = Path(cfg["old_campaign"]) / "m0_data/crossner_manifest.json"
        reader.digest(manifest)
        scenes = load_scene_manifest(manifest)
        require(set(cfg["scene_order"]) == set(scenes) and len(cfg["scene_order"]) == len(scenes),
                "Frozen development scene inventory differs")
        upstream = reader.json(campaign / "official_source.json")
        audit_source(reader, upstream, cfg["upstream_commit"])
        per_seed, history, audits = {}, {}, {}
        for seed in cfg["seeds"]:
            seed_text, directory = str(seed), campaign / f"seed_{seed}"
            build = reader.json(directory / "build_complete.json")
            require(build["status"] == "complete", "Full-model build incomplete")
            build_identity = build["identity"]
            require(all(build_identity.get(k) == v for k, v in {
                "protocol_sha256": protocol_hash, "seed": seed, "upstream_commit": cfg["upstream_commit"]}.items()),
                "Full-model build identity differs")
            specs = {}
            for method in cfg["methods"]:
                for scene in cfg["scene_order"]:
                    name = overlay_name(method["name"], scene)
                    specs[name] = {"name": name, "kind": method["kind"], "p": method["p"],
                                   **({"scene": scene} if method["kind"] == "single" else {})}
            require(set(build["overlays"]) == set(build["audits"]) == set(specs), "Full-model overlay coverage differs")
            audits[seed_text] = {name: audit_overlay(reader, build["overlays"][name], build["audits"][name],
                spec, build_identity, cfg) for name, spec in specs.items()}
            seed_audits = audits[seed_text]
            require(len({a["base_parameter_sha256"] for a in seed_audits.values()}) == 1,
                    "Methods use different complete reference bases")
            source_hashes = {scene: seed_audits[f"i8_{scene}"]["input_source_parameter_sha256"][0]
                             for scene in cfg["scene_order"]}
            for name, spec in specs.items():
                expected_sources = [source_hashes[spec["scene"]]] if spec["kind"] == "single" else [
                    source_hashes[scene] for scene in cfg["scene_order"]]
                require(seed_audits[name]["input_source_parameter_sha256"] == expected_sources,
                        "Single/merge methods use different converted source models or source order")
            per_seed[seed_text] = {}
            for dtype in cfg["dtypes"]:
                per_seed[seed_text][dtype] = {}
                for method in cfg["methods"]:
                    name, records = method["name"], {}
                    output = directory / dtype / name
                    done = reader.json(output / "dev_complete.json")
                    identity = {**build_identity, "dtype": dtype, "method": name, "split": "val"}
                    require(done["status"] == "complete" and done["identity"] == identity,
                            "Method completion identity differs")
                    require(set(done["per_scene"]) == set(scenes), "Method scene completion differs")
                    expected_metrics = {str((output / scene / "val/metrics.json").resolve()):
                        reader.digest(output / scene / "val/metrics.json") for scene in cfg["scene_order"]}
                    require(done["metrics_sha256"] == expected_metrics, "Completed metric hashes/coverage differ")
                    for scene in cfg["scene_order"]:
                        key = overlay_name(name, scene)
                        overlay, data = build["overlays"][key], scenes[scene]
                        require(done["per_scene"][scene] == {"overlay_name": key, "overlay_sha256": overlay["sha256"]},
                                "Completed scene uses a different full-model overlay")
                        records[scene] = audit_unit(reader, output / scene / "val", data["val"], data["types"], cfg,
                            {**identity, "scene": scene, "deployment_sha256": overlay["sha256"],
                             "model_representation": "full_hf_absolute_weights"}, overlay["path"])
                    result = aggregate_scenes(records)
                    assert_values({k: result[k] for k in ("samples", *SCORES)}, done, "method_completion")
                    per_seed[seed_text][dtype][name] = result
            history[seed_text] = _historical(reader, cfg, scenes, seed)
        rows = sum(r["samples"] for seed in per_seed.values() for dtype in seed.values() for r in dtype.values())
        units = sum(len(r["per_scene"]) for seed in per_seed.values() for dtype in seed.values() for r in dtype.values())
        require(rows == cfg["expected_rows"] and units == cfg["expected_units"], "Registered evaluation coverage differs")
        overlays = sum(len(a) for a in audits.values())
        groups = sum(len(dtype) for seed in per_seed.values() for dtype in seed.values())
        require(overlays == cfg.get("expected_overlays", overlays) and groups == cfg.get("expected_groups", groups),
                "Registered overlay/method-group coverage differs")
        return {"status": "complete", "split": "val", "generated_rows": rows, "evaluation_units": units,
                "overlay_count": overlays, "method_groups": groups, "seeds": list(per_seed),
                "scenes": cfg["scene_order"], "dtypes": cfg["dtypes"], "protocol_sha256": protocol_hash,
                "official_source": upstream, "per_seed": per_seed, "author_call_audits": audits,
                **aggregate_results(per_seed, history, cfg), "input_sha256": reader.hashes,
                "scope": "Post-review fixed development diagnostics; unchanged author full-model single DARE and "
                    "DARE+average functions with converted CrossNER model inputs and the existing evaluator. "
                    "No SVD, zero-reference carrier, custom inference slot, storage-efficiency comparison, "
                    "test-set selection, or original Wizard/math/code benchmark reproduction. Full BF16 and FP32 "
                    "weights are separate arithmetic paths; conversion/rounding differences are not proof of an algorithm defect."}
    except FileNotFoundError as error:
        return {"status": "incomplete", "missing": str(error.filename or error), "input_sha256": reader.hashes}


def _format(stats, signed=False):
    value = format(stats["mean"], "+.6f" if signed else ".6f")
    return value + (f" ± {stats['sample_std']:.6f}" if stats["sample_std"] is not None else "（单种子）")


def markdown(summary):
    lines = ["# 作者原始 DARE 完整模型 CrossNER 复跑", ""]
    if summary["status"] != "complete":
        return "\n".join(lines + [f"状态：未完成。缺失：`{summary['missing']}`。", ""])
    lines += [f"完整开发集共 {summary['generated_rows']:,} 条预测、{summary['evaluation_units']} 个领域评估单元，"
              f"训练种子：{'、'.join(summary['seeds'])}。先在每个种子内做领域宏平均，再报告种子均值与样本标准差（ddof=1）。", "",
              "| 完整权重推理精度 | 方法 | 实体集合 F1 | 精确跨度 F1 |", "|---|---|---:|---:|"]
    for dtype, methods in summary["by_dtype"].items():
        for name, row in methods.items():
            lines.append(f"| {dtype} | {name}（p={row['p']:g}） | {_format(row[SCORES[0]])} | {_format(row[SCORES[1]])} |")
    lines += ["", "`i8_full` 是各领域独立完整模型经作者 p=0 路径的控制；`single_dare_p0p9` 是分别对各领域独立模型执行原始单模型 DARE。"
              "`merge_*` 对五域完整模型执行作者 DARE 后平均合并，未搜索合并系数。", "",
              "| 推理精度 | 方法 − 同精度 i8_full（配对） | 实体 F1 差 | 跨度 F1 差 |", "|---|---|---:|---:|"]
    for dtype, methods in summary["paired_minus_same_dtype_i8"].items():
        for name, row in methods.items():
            lines.append(f"| {dtype} | {name} | {_format(row[SCORES[0]], True)} | {_format(row[SCORES[1]], True)} |")
    lines += ["", "| 方法 | FP32 − BF16 实体 F1 | FP32 − BF16 跨度 F1 |", "|---|---:|---:|"]
    for name, row in summary["float32_minus_bfloat16"].items():
        lines.append(f"| {name} | {_format(row[SCORES[0]], True)} | {_format(row[SCORES[1]], True)} |")
    old = summary["historical_i8"]
    lines += ["", f"历史原 I8 开发集参照：实体集合 F1 {_format(old[SCORES[0]])}，精确跨度 F1 {_format(old[SCORES[1]])}。"
              "该参照使用 BF16 基座和独立 FP32 LoRA 加法分支，与本轮完整权重推理路径不同，单列而不混作同精度基线。", "",
              "| 完整 I8 − 历史 I8（路径差异诊断） | 实体 F1 差 | 跨度 F1 差 |", "|---|---:|---:|"]
    for dtype, row in summary["full_i8_minus_historical_i8"].items():
        lines.append(f"| {dtype} | {_format(row[SCORES[0]], True)} | {_format(row[SCORES[1]], True)} |")
    lines += ["", "## 逐种子领域宏平均", "",
              "| 种子 | 完整权重精度 | 方法 | 实体 F1 | 跨度 F1 |", "|---:|---|---|---:|---:|"]
    for seed, dtypes in summary["per_seed"].items():
        for dtype, methods in dtypes.items():
            for name, row in methods.items():
                lines.append(f"| {seed} | {dtype} | {name} | {row[SCORES[0]]:.6f} | {row[SCORES[1]]:.6f} |")
    lines += ["", "作者源码保持不变，输入为转换后的真实完整模型，接入既有 CrossNER 评测器。完整权重采用可精确重建的绝对参数覆盖文件保存；"
              "加载后为普通 HF 模型，无 SVD 截断、零参考参数载体或自定义 LoRA 推理模块。", "",
              "本轮是固定配置开发集诊断，不是作者 Wizard/数学/代码基准的端到端复现，也不是同存储载荷比较。"
              "BF16 与 FP32 完整权重，以及历史 LoRA 分支路径可能因舍入和运算顺序产生差异，不能直接解释成算法或实现错误。"
              "不预设 p=0.9 无损，也不据此推断所有 DARE 变体。逐领域分数、原始预测核验和来源哈希见 summary.json。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.campaign)
    atomic_json(args.campaign / "summary.json", summary)
    (args.campaign / "summary.md").write_text(markdown(summary))
    print(json.dumps({k: v for k, v in summary.items() if k in {"status", "missing", "generated_rows", "evaluation_units"}}))
    if summary["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
