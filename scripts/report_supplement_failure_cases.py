"""CPU-only illustrative cases from complete formal P/I3 test results.

Reads only frozen selected predictions and the same-seed I8 reference. Does not
generate predictions, change decisions, or infer error frequency from examples.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_supplement_claims import Evidence, close, load_complete, require  # noqa: E402
from scfc_lora.span_data import gold_entities  # noqa: E402
from scfc_lora.span_metrics import compute_span_metrics  # noqa: E402
from scfc_lora.supplement.campaign import _metric  # noqa: E402
from scfc_lora.supplement.data import load_scene_manifest  # noqa: E402
from scfc_lora.supplement.runtime import file_hash, require_frozen  # noqa: E402

METRICS = ("entity_set", "span_multiset")
RULE = ("Only examples with strictly higher same-seed I8 single-example F1; "
        "sort by I8 TP minus method TP descending, method FP minus I8 FP descending, "
        "then example_id lexicographically ascending; take at most max_cases.")
BOUNDARIES = [
    "展示性案例按固定规则选择，不代表错误发生频率，也不概括模型机制。",
    "仅分析完整正式摘要顶层 per_seed；不读取未完成数据集的预测，不评测未选候选。",
    "entity_set 是主指标，span_multiset 是独立辅助指标；恢复率阈值均按冻结 epsilon 展示，跨度违约不改变主指标选择。",
    "同文同类型但 token 区间错误的标注需逐项证据；未标注不表示不存在边界问题。",
    "跨度指标按冻结实现匹配 token 区间与类型，实体集合指标按原样 text 与 type 匹配；不是官方评测等价认证。",
    "仅为已选 P/I3 违约场景重核原始预测、gold 与摘要一致性，不构成全部候选或全部科学审计通过。",
    "Few-NERD 场景可能共享文本，其任务标签边界定义及历史测试暴露限制仍适用。",
]


def read_predictions(evidence, relative, examples, scene):
    rows = [json.loads(line) for line in evidence.text(relative).splitlines()]
    require(len(rows) == len(examples) > 0, f"Incomplete predictions: {relative}")
    require(len({row["example_id"] for row in rows}) == len(rows), f"Duplicate example IDs: {relative}")
    for index, (row, example) in enumerate(zip(rows, examples), 1):
        require(row["example_id"] == example.example_id and row["scene_id"] == scene,
                f"Prediction identity differs: {relative}:{index}")
        require(row["gold_entities"] == gold_entities(example), f"Gold differs: {relative}:{index}")
        require(row["text"] == example.text and row["token_count"] == len(example.tokens),
                f"Text/tokens differ: {relative}:{index}")
        require(isinstance(row["raw_generation"], str), f"Missing raw generation: {relative}:{index}")
        require(row["parsed_prediction"] is None or isinstance(row["parsed_prediction"], list),
                f"Invalid parsed prediction: {relative}:{index}")
    return rows


def check_metrics(actual, persisted, summary_row, label):
    for metric in METRICS:
        summary_metric = summary_row["metric_counts"][metric]
        for key in ("tp", "fp", "fn", "f1"):
            require(close(actual[metric][key], persisted[metric][key])
                    and close(actual[metric][key], summary_metric[key]),
                    f"Raw/persisted/summary metric differs: {label}/{metric}/{key}")


def boundary_evidence(baseline, method, tokens):
    """Conservative observable surface/type match with lost exact token position."""
    baseline_pred = baseline["parsed_prediction"] or []
    method_pred = method["parsed_prediction"] or []
    def key(item):
        return item["start_token"], item["end_token"], item["type"]
    baseline_spans, method_spans = {key(p) for p in baseline_pred}, {key(p) for p in method_pred}
    gold_spans = {key(item) for item in baseline["gold_entities"]}
    evidence = []
    for gold in baseline["gold_entities"]:
        if key(gold) not in baseline_spans or key(gold) in method_spans:
            continue
        if " ".join(tokens[gold["start_token"]:gold["end_token"]]) != gold["text"]:
            continue
        for pred in method_pred:
            if (pred["text"], pred["type"]) != (gold["text"], gold["type"]) or key(pred) in gold_spans:
                continue
            start, end = pred["start_token"], pred["end_token"]
            valid = type(start) is int and type(end) is int and 0 <= start < end <= len(tokens)
            evidence.append({"kind": "matched_surface_and_type_but_wrong_token_position",
                             "gold": gold, "method_prediction": pred,
                             "i8_has_exact_gold_span": True,
                             "gold_surface_verified_against_tokens": True,
                             "predicted_interval_in_bounds": valid,
                             "text_at_predicted_interval": " ".join(tokens[start:end]) if valid else None})
    return evidence


def select_cases(baseline, method, examples, types, metric, max_cases):
    require(metric in METRICS and 1 <= max_cases <= 3, "Invalid metric/case limit")
    require(len(baseline) == len(method) == len(examples), "Case input lengths differ")
    eligible = []
    for line, (base, value, example) in enumerate(zip(baseline, method, examples), 1):
        require(base["example_id"] == value["example_id"] == example.example_id, "Case IDs differ")
        base_metrics = compute_span_metrics([base], types)
        value_metrics = compute_span_metrics([value], types)
        b, m = base_metrics[metric], value_metrics[metric]
        if b["f1"] <= m["f1"]:
            continue
        tp_loss, fp_increase = b["tp"] - m["tp"], m["fp"] - b["fp"]
        eligible.append({"example_id": base["example_id"], "prediction_line": line,
                         "text_excerpt": base["text"][:240], "excerpt_truncated": len(base["text"]) > 240,
                         "text": base["text"], "tokens": list(example.tokens),
                         "gold_entities": base["gold_entities"],
                         "i8_prediction": base["parsed_prediction"], "method_prediction": value["parsed_prediction"],
                         "i8_raw_generation": base["raw_generation"], "method_raw_generation": value["raw_generation"],
                         "single_example_metrics": {"I8": {k: base_metrics[k] for k in METRICS},
                                                    "method": {k: value_metrics[k] for k in METRICS}},
                         "selection": {"i8_tp_minus_method_tp": tp_loss, "method_fp_minus_i8_fp": fp_increase},
                         "boundary_position_evidence": boundary_evidence(base, value, example.tokens)})
    eligible.sort(key=lambda row: (-row["selection"]["i8_tp_minus_method_tp"],
                                   -row["selection"]["method_fp_minus_i8_fp"], row["example_id"]))
    return {"qualifying_single_example_count": len(eligible), "cases": eligible[:max_cases],
            "case_status": "illustrations_available" if eligible else "no_single_example_meets_fixed_rule"}


def block_report(evidence, protocol, dataset, max_cases):
    block, summary = load_complete(evidence, protocol, dataset)
    if summary is None:
        return block
    freeze = evidence.read(f"{dataset}/test_freeze.json")
    manifest = Path("m0_data") / f"{dataset}_manifest.json"
    evidence.text(manifest)
    require(evidence.hashes[str(manifest)] == freeze["manifest_sha256"], "Manifest hash differs from freeze")
    scenes = load_scene_manifest(evidence.root / manifest)
    require(set(scenes) == set(block["scenes"]), "Manifest scene inventory differs")
    for scene in scenes:
        require(scenes[scene]["types"] == freeze["schema_types"][scene], "Manifest schema differs")
    threshold = 1 - protocol["epsilon"]
    aggregates, violations, undefined = [], [], []
    cache, package_hashes = {}, {}

    def selected_rows(seed, scene, method):
        methods = {**freeze["seeds"][seed]["policies"], **freeze["baselines"][seed]}
        candidate = methods[method]["choices"][scene]
        require(candidate in freeze["test_union"][seed][scene], "Candidate outside frozen test union")
        key = (seed, scene, candidate)
        if key not in cache:
            directory = Path(dataset) / f"seed_{seed}" / scene / candidate / "test"
            evidence.read(directory / "eval_config.json")
            persisted = evidence.read(directory / "metrics.json")
            _metric(evidence.root / dataset / f"seed_{seed}", scene, candidate, "test", scenes,
                    package_hashes, protocol)
            for filename, digest in package_hashes.items():
                require(freeze["deployment_file_sha256"].get(filename) == digest,
                        f"Selected deployment differs from test freeze: {filename}")
                evidence.hashes[filename] = digest
            relative = directory / "predictions.jsonl"
            rows = read_predictions(evidence, relative, scenes[scene]["test"], scene)
            actual = compute_span_metrics(rows, scenes[scene]["types"])
            cache[key] = (rows, actual, persisted, relative)
        rows, actual, persisted, relative = cache[key]
        check_metrics(actual, persisted, summary["per_seed"][seed][method]["per_scene"][scene], str(relative))
        for metric in METRICS:
            method_summary = summary["per_seed"][seed][method]
            values = method_summary if metric == "entity_set" else method_summary["span_evaluation"]
            require(close(actual[metric]["f1"], values["per_scene"][scene]["f1"]),
                    f"Raw F1 differs from summary: {relative}/{metric}")
        return rows, relative

    for seed in block["seeds"]:
        methods = summary["per_seed"][seed]
        for method in ("P", "I3"):
            if method not in methods:
                continue
            for metric in METRICS:
                values = methods[method] if metric == "entity_set" else methods[method]["span_evaluation"]
                for scene in block["scenes"]:
                    value = values["per_scene"][scene]
                    recovery = value["recovery"]
                    status = "undefined_reference" if recovery is None else "violation" if recovery < threshold else "within_threshold"
                    row = {"seed": seed, "scene": scene, "method": method, "metric": metric,
                           "candidate": value["candidate"], "i8_f1": value["i8_f1"], "method_f1": value["f1"],
                           "method_minus_i8_f1": value["f1"] - value["i8_f1"], "recovery": recovery,
                           "recovery_minus_threshold": recovery - threshold if recovery is not None else None,
                           "status": status}
                    aggregates.append(row)
                    if status == "undefined_reference":
                        undefined.append(row)
                    if status != "violation":
                        continue
                    baseline, baseline_path = selected_rows(seed, scene, "I8")
                    predictions, method_path = selected_rows(seed, scene, method)
                    violation = {**row, "i8_predictions": str(baseline_path), "method_predictions": str(method_path),
                                 "manifest": str(manifest), "schema_types": scenes[scene]["types"],
                                 "complete_scene_raw_metrics_verified": True,
                                 **select_cases(baseline, predictions, scenes[scene]["test"],
                                                scenes[scene]["types"], metric, max_cases)}
                    violations.append(violation)
    return {**block, "threshold": threshold, "aggregate_scene_results": aggregates,
            "violations": violations, "undefined_references": undefined,
            "i3_status": "included_in_frozen_formal_results" if "I3" in summary["per_seed"][block["seeds"][0]] else "not_evaluated",
            "raw_prediction_files_read": sorted(str(value[3]) for value in cache.values())}


def build_report(campaign, max_cases=3):
    require(type(max_cases) is int and 1 <= max_cases <= 3, "max_cases must be 1..3")
    campaign = Path(campaign).resolve()
    require_frozen(campaign)
    evidence = Evidence(campaign)
    protocol = evidence.read("protocol.json")
    evidence.read("m0_frozen.json")
    require(protocol["epsilon"] == 0.05, "Unsupported frozen threshold")
    blocks = {}
    for dataset in ("crossner", "fewnerd"):
        try:
            blocks[dataset] = block_report(evidence, protocol, dataset, max_cases)
        except (KeyError, ValueError, TypeError, OSError) as error:
            blocks[dataset] = {"status": "invalid_evidence", "reason": str(error)}
    statuses = [block["status"] for block in blocks.values()]
    return {"scope": "illustrative_selected_P_and_formal_I3_failures", "plan_version": protocol["plan_version"],
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "status": "invalid_evidence" if "invalid_evidence" in statuses else "complete" if all(s == "complete" for s in statuses) else "pending",
            "campaign": str(campaign), "max_cases_per_violation": max_cases, "selection_rule": RULE,
            "boundaries": BOUNDARIES, "blocks": blocks, "input_sha256": evidence.hashes,
            "script_sha256": file_hash(Path(__file__)),
            "summary_validator_sha256": file_hash(ROOT / "scripts/report_supplement_claims.py"),
            "metric_sha256": file_hash(ROOT / "scfc_lora/span_metrics.py")}


def markdown(report):
    lines = ["# 正式 P / I3 违约与展示案例", "", f"状态：{report['status']}；计划：{report['plan_version']}。", "",
             *[f"- {item}" for item in report["boundaries"]], "", f"选择规则：{report['selection_rule']}", "",
             "所有场景（含通过、违约、未定义）的 entity/span 恢复率与差值见 JSON；下表只列违约和未定义。", ""]
    for dataset, block in report["blocks"].items():
        lines += [f"## {dataset}", "", f"状态：{block['status']}。", ""]
        if block["status"] != "complete":
            lines += [block.get("reason", "等待完整正式摘要"), ""]
            continue
        lines += ["| seed | scene | method | metric | I8 F1 | method F1 | ΔF1 | recovery | 状态 |",
                  "|---|---|---|---|---:|---:|---:|---:|---|"]
        for row in block["aggregate_scene_results"]:
            if row["status"] == "within_threshold":
                continue
            recovery = "undefined" if row["recovery"] is None else f"{row['recovery']:.6f}"
            lines.append(f"| {row['seed']} | {row['scene']} | {row['method']} | {row['metric']} | {row['i8_f1']:.6f} | {row['method_f1']:.6f} | {row['method_minus_i8_f1']:+.6f} | {recovery} | {row['status']} |")
        lines.append("")
        for row in block["violations"]:
            lines += [f"### {row['seed']} / {row['scene']} / {row['method']} ({row['candidate']}) / {row['metric']}", "",
                      f"固定规则满足 {row['qualifying_single_example_count']} 句，展示 {len(row['cases'])} 句；不能据此外推错误频率。", ""]
            for case in row["cases"]:
                lines += [f"**{case['example_id']}**（原预测第 {case['prediction_line']} 行）", "",
                          f"文本摘录：{case['text_excerpt']}", "",
                          f"I8：[{row['i8_predictions']}]({Path(report['campaign']) / row['i8_predictions']})；"
                          f"{row['method']}：[{row['method_predictions']}]({Path(report['campaign']) / row['method_predictions']})。", "",
                          "```json", json.dumps({"gold": case["gold_entities"], "I8": case["i8_prediction"],
                                                  row["method"]: case["method_prediction"],
                                                  "single_example_metrics": case["single_example_metrics"]}, ensure_ascii=False, indent=2), "```", ""]
                if case["boundary_position_evidence"]:
                    lines += ["可核实的表面文本/类型匹配但 token 位置不符（不推断机制）：", "", "```json",
                              json.dumps(case["boundary_position_evidence"], ensure_ascii=False, indent=2), "```", ""]
    lines += ["完整 text、原始生成、tokens、路径、example_id、单句双指标与输入 SHA256 均保存在同名 JSON。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    report = build_report(args.campaign, args.max_cases)
    output = args.campaign / "failure_cases.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    output.with_suffix(".md").write_text(markdown(report))
    print(json.dumps({"status": report["status"], "blocks": {k: v["status"] for k, v in report["blocks"].items()},
                      "output": str(output.resolve())}))
    if report["status"] == "invalid_evidence":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
