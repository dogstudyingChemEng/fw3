"""Finalize raw-validated author full-model DARE results and a separate cost ledger.

python scripts/finalize_author_full_model.py --campaign artifacts/author_full_model_20261203_v1
Requires every registered dev group and terminal GPU receipts. No inference runs.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_author_full_model import (  # noqa: E402
    METHODS, SCORES, _format, aggregate_seeds, assert_values, require, summarize,
)
from scfc_lora.supplement.runtime import atomic_json, file_hash  # noqa: E402

EXPECTED = {"groups": 30, "units": 150, "rows": 63630, "overlays": 39}


def read(path):
    return json.loads(Path(path).read_text())


def validate_population(summary, cfg):
    require(summary.get("status") == "complete" and summary.get("split") == "val",
            "A complete raw-validated development summary is required")
    require(cfg["experiment_id"] == "author_full_model_20261203_v1"
            and cfg["new_training_steps"] == 0, "Unexpected campaign or training scope")
    require(summary["method_groups"] == cfg["expected_groups"] == EXPECTED["groups"]
            and summary["evaluation_units"] == cfg["expected_units"] == EXPECTED["units"]
            and summary["generated_rows"] == cfg["expected_rows"] == EXPECTED["rows"]
            and summary["overlay_count"] == cfg["expected_overlays"] == EXPECTED["overlays"],
            "Require exactly 30 groups, 150 units, 63630 rows and 39 full-model overlays")
    require(cfg["seeds"] == [13, 42, 123] and set(cfg["dtypes"]) == {"bfloat16", "float32"}
            and {m["name"]: (m["kind"], m["p"]) for m in cfg["methods"]} == METHODS,
            "Unexpected registered seed/precision/method matrix")


def _timestamp(value):
    date = datetime.fromisoformat(value)
    require(date.tzinfo is not None, "Receipt timestamp must include timezone")
    return date


def _argument(argv, flag):
    require(argv.count(flag) == 1 and argv.index(flag) + 1 < len(argv), f"Missing/duplicate receipt argument: {flag}")
    return argv[argv.index(flag) + 1]


def receipt_view(path, campaign, cfg):
    receipt = read(path)
    argv = receipt["argv"]
    require(receipt["status"] in {"completed", "failed"}, f"GPU worker is not terminal: {path.parent.name}")
    require((receipt["status"] == "completed") == (receipt["exit_code"] == 0), "Receipt exit/status disagreement")
    require("scfc_lora.author_full_model.worker" in argv
            and Path(_argument(argv, "--campaign")).resolve() == campaign,
            "GPU receipt belongs to another worker/campaign")
    stage = _argument(argv, "--stage")
    require(stage in {"dev", "smoke"}, "Unclassified GPU worker stage")
    require(receipt["gpu"] in cfg["allowed_gpus"], "GPU receipt uses unregistered device")
    start = _timestamp(receipt["started_utc"]) if receipt.get("started_utc") else None
    end, created = _timestamp(receipt["finished_utc"]), _timestamp(receipt["created_utc"])
    require(end >= created and (start is None or created <= start <= end), "Invalid receipt timing order")
    require(receipt["status"] != "completed" or start is not None, "Completed worker lacks a start time")
    result = {"attempt": path.parent.name, "stage": stage, "status": receipt["status"],
        "exit_code": receipt["exit_code"], "gpu": receipt["gpu"], "created_utc": receipt["created_utc"],
        "started_utc": receipt.get("started_utc"), "finished_utc": receipt["finished_utc"],
        "worker_elapsed_seconds": (end - start).total_seconds() if start else 0.0,
        "admission_wait_seconds": ((start or end) - created).total_seconds()}
    if stage == "dev":
        result.update(seed=int(_argument(argv, "--seed")), dtype=_argument(argv, "--dtype"),
                      method=_argument(argv, "--method"))
        require(result["seed"] in cfg["seeds"] and result["dtype"] in cfg["dtypes"]
                and result["method"] in METHODS, "Receipt contains an unregistered dev group")
    return result


def _row_count(path):
    """Count parseable JSON objects, distinguishing incomplete tail output."""
    counts = {"valid_object_rows": 0, "invalid_lines": 0, "partial_lines": 0, "blank_lines": 0}
    with path.open("rb") as stream:
        for raw in stream:
            if not raw.strip():
                counts["blank_lines"] += 1
                continue
            try:
                value = json.loads(raw.decode("utf-8"), parse_constant=_invalid_json_constant)
            except (UnicodeDecodeError, ValueError):
                # An unterminated invalid final line is preserved as partial output.
                counts["invalid_lines" if raw.endswith(b"\n") else "partial_lines"] += 1
                continue
            counts["valid_object_rows" if isinstance(value, dict) else "invalid_lines"] += 1
    return counts


def _invalid_json_constant(value):
    raise ValueError(f"Non-JSON numeric constant: {value}")


def _prediction_inventory(campaign):
    groups = {"formal": [], "engineering": [], "archived_failures": []}
    for path in campaign.rglob("predictions.jsonl"):
        first = path.relative_to(campaign).parts[0]
        if first.startswith("seed_"):
            category = "formal"
        elif first in {"preflight", "preflight_attempts"}:
            category = "engineering"
        elif first in {"failed_attempts", "failures"}:
            category = "archived_failures"
        else:
            raise ValueError(f"Unclassified prediction population: {path.relative_to(campaign)}")
        groups[category].append(path)
    return groups


def cpu_build_timing(builds):
    """Sum receipt wall durations, never substitute zero for missing build timing."""
    intervals = []
    for receipt in builds:
        if receipt.get("started_utc") is None or receipt.get("finished_utc") is None:
            continue
        start, finish = _timestamp(receipt["started_utc"]), _timestamp(receipt["finished_utc"])
        require(finish >= start, "Invalid CPU build receipt timing order")
        intervals.append((start, finish))
    recorded_sum = sum((finish - start).total_seconds() for start, finish in intervals)
    complete = bool(builds) and len(intervals) == len(builds)
    elapsed = recorded_sum if complete else None
    wall = (max(finish for _, finish in intervals) - min(start for start, _ in intervals)).total_seconds() if complete else None
    return {"completed_attempts": sum(r["exit_code"] == 0 for r in builds),
        "failed_attempts": sum(r["exit_code"] != 0 for r in builds),
        "elapsed_seconds": elapsed, "worker_elapsed_seconds_sum": elapsed, "wall_clock_seconds": wall,
        "timed_attempts": len(intervals), "untimed_attempts": len(builds) - len(intervals),
        "recorded_worker_elapsed_seconds_sum": recorded_sum}


def cost_summary(campaign, summary, cfg):
    validate_population(summary, cfg)
    inputs = [campaign / "summary.json", campaign / "protocol.json"]
    paths = sorted(campaign.glob("jobs/*/receipt.json"))
    receipts = [receipt_view(path, campaign, cfg) for path in paths]
    inputs += paths
    expected = {(seed, dtype, name) for seed in cfg["seeds"] for dtype in cfg["dtypes"] for name in METHODS}
    completed = [r for r in receipts if r["stage"] == "dev" and r["status"] == "completed"]
    keys = [(r["seed"], r["dtype"], r["method"]) for r in completed]
    require(len(keys) == len(set(keys)) and set(keys) == expected,
            "Completed GPU receipts must uniquely cover all 30 formal groups")
    inventory = _prediction_inventory(campaign)
    formal_paths = {Path(row["predictions_path"]).resolve() for seed in summary["per_seed"].values()
                    for dtype in seed.values() for method in dtype.values() for row in method["per_scene"].values()}
    require(set(inventory["formal"]) == formal_paths and len(formal_paths) == EXPECTED["units"],
            "Raw formal prediction inventory differs from audited summary")
    line_accounting = {}
    for key, paths in inventory.items():
        rows = [_row_count(path) for path in paths]
        line_accounting[key] = {field: sum(row[field] for row in rows)
            for field in ("valid_object_rows", "invalid_lines", "partial_lines", "blank_lines")}
    counts = {key: row["valid_object_rows"] for key, row in line_accounting.items()}
    require(all(line_accounting["formal"][field] == 0 for field in ("invalid_lines", "partial_lines", "blank_lines")),
            "Formal predictions contain invalid, partial or blank JSONL lines")
    require(counts["formal"] == EXPECTED["rows"], "Wrong formal raw prediction population")
    inputs += [p for group in inventory.values() for p in group]
    metric_paths = [p.parent / "metrics.json" for p in inventory["formal"]]
    metrics = [read(p) for p in metric_paths]
    require(len(metrics) == EXPECTED["units"] and sum(m["samples"] for m in metrics) == EXPECTED["rows"],
            "Formal metric inventory differs")
    inputs += metric_paths
    build_paths = sorted(campaign.glob("build_jobs/*/*/receipt.json"))
    builds = [read(p) for p in build_paths]
    require({r["seed"] for r in builds if r["exit_code"] == 0} == set(cfg["seeds"]),
            "CPU build receipts do not cover all training seeds")
    inputs += build_paths
    formal_receipts = [r for r in receipts if r["stage"] == "dev"]
    formal_starts = [_timestamp(r["started_utc"]) for r in formal_receipts if r["started_utc"]]
    formal_ends = [_timestamp(r["finished_utc"]) for r in formal_receipts]
    engineering_metrics = [p.parent / "metrics.json" for p in inventory["engineering"] if (p.parent / "metrics.json").exists()]
    inputs += engineering_metrics
    ledger = {}
    for name, selected in {
        "formal_success": completed,
        "formal_failed": [r for r in formal_receipts if r["status"] == "failed"],
        "engineering": [r for r in receipts if r["stage"] == "smoke"],
    }.items():
        ledger[name] = {"attempts": len(selected),
            "worker_elapsed_seconds_sum": sum(r["worker_elapsed_seconds"] for r in selected),
            "admission_wait_seconds_sum": sum(r["admission_wait_seconds"] for r in selected),
            "never_started_attempts": sum(r["started_utc"] is None for r in selected)}
    return {"status": "complete", "protocol_sha256": summary["protocol_sha256"],
        "summary_sha256": file_hash(campaign / "summary.json"), "upstream_commit": cfg["upstream_commit"],
        "formal_groups": EXPECTED["groups"], "formal_eval_units": EXPECTED["units"],
        "formal_generated_rows": counts["formal"], "full_model_overlays": EXPECTED["overlays"],
        "training_steps": 0, "svd_calls": 0, "gpu_ids_used": sorted({r["gpu"] for r in receipts}),
        "receipt_accounting": ledger, "gpu_attempts": receipts,
        "prediction_line_accounting": line_accounting,
        "engineering": {"generated_rows": counts["engineering"], "prediction_units": len(inventory["engineering"]),
            **{k: line_accounting["engineering"][k] for k in ("invalid_lines", "partial_lines", "blank_lines")},
            "completed_metric_units": len(engineering_metrics),
            "completed_metric_rows": sum(read(p)["samples"] for p in engineering_metrics)},
        "archived_failures": {"generated_rows": counts["archived_failures"],
                              **{k: line_accounting["archived_failures"][k] for k in ("invalid_lines", "partial_lines", "blank_lines")},
                              "prediction_units": len(inventory["archived_failures"])},
        "cpu_build": cpu_build_timing(builds),
        "formal_gpu_stage_wall_seconds": (max(formal_ends) - min(formal_starts)).total_seconds(),
        "peak_allocated_mib": max(r["peak_allocated_bytes"] for r in metrics) / 2**20,
        "peak_reserved_mib": max(r["peak_reserved_bytes"] for r in metrics) / 2**20,
        "timing_definition": "GPU receipt worker time begins at child launch and excludes prior memory-admission waiting; "
            "prior admission waiting is separately recorded; internal worker waiting is included in worker elapsed time. "
            "Formal stage wall time spans first formal launch through last formal receipt. "
            "Concurrent shared-GPU worker time is not exclusive GPU-hours. CPU build worker time sums receipt wall "
            "durations, not CPU utilization time; its stage wall spans first start through last finish. "
            "Both full CPU aggregates are null if any receipt lacks timestamps; recorded partial duration is separate. "
            "CPU elapsed_seconds is a compatibility alias for worker_elapsed_seconds_sum, not an additional cost. "
            "Generated rows count only valid JSON objects; invalid lines, partial final lines and blanks are separate. "
            "Engineering and archived-failure rows are excluded from formal results; unpersisted interrupted output is not measurable.",
        "input_sha256": {str(p.relative_to(campaign)): file_hash(p) for p in inputs}}


def paired_drop_effects(summary):
    """Summarize within-seed changes; never subtract marginal standard deviations."""
    records = summary["per_seed"]
    require(set(records) == {"13", "42", "123"}, "Drop-effect table requires all three paired training seeds")
    comparisons = (("single_dare_p0p9", "i8_full"), ("merge_p0p1", "merge_p0"), ("merge_p0p2", "merge_p0"))
    return {dtype: {f"{method} − {reference}": {
        score: aggregate_seeds({seed: records[seed][dtype][method][score] - records[seed][dtype][reference][score]
                               for seed in sorted(records, key=int)}) for score in SCORES}
        for method, reference in comparisons} for dtype in summary["dtypes"]}


def render_report(summary, cost):
    """Use aggregate numerical fields and fixed prose only; never copy sample-bearing text."""
    cpu = cost["cpu_build"]
    if cpu.get("worker_elapsed_seconds_sum") is not None and cpu.get("wall_clock_seconds") is not None:
        cpu_description = (f"CPU 构建 worker 墙钟时长合计 {cpu['worker_elapsed_seconds_sum'] / 60:.1f} 分钟，"
                           f"构建阶段墙钟 {cpu['wall_clock_seconds'] / 60:.1f} 分钟；前者包含并行与失败尝试，"
                           "不表示 CPU 核时，也不与后者相加。")
    else:
        cpu_description = (f"CPU 构建有 {cpu.get('untimed_attempts', 0)} 份记录缺少完整起止时间，"
                           "完整 worker 累计耗时与阶段墙钟保留为空，不推测缺失部分。")
    lines = ["# 作者原始 DARE 完整模型复跑：给导师的结果报告", "",
        f"已完成 CrossNER 完整开发集的 {cost['formal_groups']} 组实验、{cost['formal_eval_units']} 个领域评估单元、"
        f"{cost['formal_generated_rows']:,} 条正式预测。作者代码保持原样，分别运行单模型 DARE 与多模型 DARE 后平均合并；"
        "每条路径同时评估 BF16 和 FP32 完整权重。以下数字来自原始预测复算，没有预设 DARE 的结果。", "",
        "## 同精度完整模型结果", "",
        "每个训练种子先计算五域宏平均，再报告三个训练种子的均值与样本标准差（ddof=1）；这不是测试集成绩。", "",
        "| 完整权重精度 | 方法 | 实体集合 F1 | 精确跨度 F1 | 实体 F1 − 同精度独立 I8 |",
        "|---|---|---:|---:|---:|"]
    labels = {"i8_full": "独立 I8，作者 p=0 控制", "single_dare_p0p9": "独立单模型 DARE，p=0.9",
              "merge_p0": "五域平均合并，p=0", "merge_p0p1": "五域 DARE + 平均，p=0.1",
              "merge_p0p2": "五域 DARE + 平均，p=0.2"}
    for dtype, methods in summary["by_dtype"].items():
        for name, row in methods.items():
            delta = "参照" if name == "i8_full" else _format(summary["paired_minus_same_dtype_i8"][dtype][name][SCORES[0]], True)
            lines.append(f"| {dtype} | {labels[name]} | {_format(row[SCORES[0]])} | {_format(row[SCORES[1]])} | {delta} |")
    lines += ["", "### 随机丢弃相对各自 p=0 路径的配对变化", "",
        "逐个训练种子相减后，再计算差值的均值与样本标准差（n=3，ddof=1）；标准差来自配对差值，"
        "不是两组标准差相减。多模型的丢弃变化以同精度平均合并 p=0 为参照。", "",
        "| 完整权重精度 | 配对差值 | n | 实体集合 ΔF1 | 精确跨度 ΔF1 |",
        "|---|---|---:|---:|---:|"]
    for dtype, comparisons in paired_drop_effects(summary).items():
        for comparison, row in comparisons.items():
            lines.append(f"| {dtype} | {comparison} | {row[SCORES[0]]['n']} | "
                         f"{_format(row[SCORES[0]], True)} | {_format(row[SCORES[1]], True)} |")
    lines += ["", "单模型 p=0.9 检验作者对单个已微调模型执行丢弃及重缩放的路径；多模型结果以同精度 p=0 平均合并"
        "作为丢弃前参照。二者回答不同问题，不将五域合并低分直接归因于随机丢弃，也不把单模型结果推广到所有合并设置。", "",
        "## 精度路径与历史参照", "",
        "| 方法 | FP32 − BF16 实体 F1 | FP32 − BF16 跨度 F1 |", "|---|---:|---:|"]
    for name, row in summary["float32_minus_bfloat16"].items():
        lines.append(f"| {labels[name]} | {_format(row[SCORES[0]], True)} | {_format(row[SCORES[1]], True)} |")
    historical = summary["historical_i8"]
    lines += ["", f"历史原 I8 开发集参照：实体集合 F1 {_format(historical[SCORES[0]])}，"
        f"精确跨度 F1 {_format(historical[SCORES[1]])}。独立核验的 15 份历史 `deploy.pt` 中，A/B 因子均为 BF16，"
        "由 `train_fp32` 因子量化后存储；历史 `LoRASlot` 加载时再升至 FP32 计算，并与 BF16 基座相加。"
        "本轮则使用原始未量化的 `train_fp32` 因子展开完整权重。因此，完整 I8 与历史 I8 的差值同时包含"
        "因子存储量化、完整权重舍入及运算路径差异，不是纯粹的权重融合或前向顺序消融。"
        "历史分数只单列参照，这些差异不能直接解释为 DARE 算法错误。", "",
        "## 如何回应实现错误质疑", "",
        f"作者仓库 [MergeLM](https://github.com/yule-BUAA/MergeLM) 固定在 `{summary['official_source']['commit']}`。"
        "输入为真实完整基座与转换后的五个完整微调模型，单模型调用原始 `mask_model_weights`，多模型调用原始 "
        "`MergingMethod.get_merged_model` 的 `mask_merging` + `average_merging`。作者函数和源码文件哈希均留存。", "",
        "所有参数（包括未发生更新的参数）参与作者原始函数及随机数调用顺序；完整模型权重保存为可精确重建的绝对参数覆盖文件，"
        "加载后使用普通 HF 模型，没有零参考载体、自定义增量推理模块或 SVD 截断。各方法输入参数清单、输出参数哈希、"
        "逐域权重身份以及原始预测到双指标的重新计算均已核验。", "",
        "可据此说明本轮结果来自未修改的作者原始完整模型函数，而非自行重写的掩码实现。"
        "分数高低与数值实现核验分别报告；不得将低分本身当作 bug 证据，也不能据此证明所有潜在实现问题均不存在。", "",
        "## 范围与成本", "",
        "这是评审后、固定配置的 CrossNER 开发集诊断，训练种子为 13/42/123、掩码种子固定 0；"
        "不代表作者 Wizard/数学/代码任务脚本的端到端复现。没有重新搜索超参数网格，不声称得到 DARE 最优配置；"
        "没有使用测试集选参，也不替换历史冻结主表，不作同存储载荷优劣结论。", "",
        f"本轮新增训练 {cost['training_steps']} 步、SVD {cost['svd_calls']} 次。正式 GPU 阶段墙钟约 "
        f"{cost['formal_gpu_stage_wall_seconds'] / 60:.1f} 分钟；成功正式 worker 时长之和为 "
        f"{cost['receipt_accounting']['formal_success']['worker_elapsed_seconds_sum'] / 3600:.2f} 小时。"
        "共享 GPU 上并行 worker 时长之和不等于独占卡时；启动前显存准入等待另记，运行中的显存等待包含在 worker 时长中并留有日志。" + cpu_description, "",
        f"正式成功尝试 {cost['receipt_accounting']['formal_success']['attempts']} 次，正式失败尝试 "
        f"{cost['receipt_accounting']['formal_failed']['attempts']} 次；工程检查持久化预测 "
        f"{cost['engineering']['generated_rows']} 条，失败归档预测 {cost['archived_failures']['generated_rows']} 条，均与正式结果分开。"
        "这里仅计可解析的 JSON 对象行；工程与失败输出中的非法行、截断尾行另列成本账本，不计作已生成样本。", "",
        "完整逐种子、逐领域数字见[汇总](summary.json)与[阅读表](summary.md)；"
        "运行与等待时间见[成本摘要](cost_summary.json)，配置见[协议](protocol.json)，作者版本见[源码身份](official_source.json)。"
        "公开阅读记录只含聚合数字、来源哈希和说明，不含数据集、样本文本、逐句预测或权重。", ""]
    return "\n".join(lines)


def finalize(campaign):
    campaign = Path(campaign).resolve()
    cfg, stored = read(campaign / "protocol.json"), read(campaign / "summary.json")
    fresh = summarize(campaign)
    validate_population(fresh, cfg)
    assert_values(fresh, stored, "persisted_summary")
    cost = cost_summary(campaign, fresh, cfg)
    atomic_json(campaign / "cost_summary.json", cost)
    (campaign / "FINAL_REPORT.md").write_text(render_report(fresh, cost))
    return cost


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    args = parser.parse_args()
    result = finalize(args.campaign)
    print(json.dumps({k: result[k] for k in ("status", "formal_groups", "formal_eval_units", "formal_generated_rows")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
