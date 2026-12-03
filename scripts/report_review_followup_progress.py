"""Write a compact progress ledger without changing experimental artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    state = read(campaign / "execution_state.json")
    training = list(campaign.glob("alpha_control/*/*/i*/train_metrics.json"))
    evaluation = list(campaign.glob("alpha_control/*/*/i*/test/metrics.json"))
    dense = list(campaign.glob("dense_diagnostics/*/candidates/*/*/val/metrics.json"))
    complete_steps = sum(read(p)["steps"] for p in training)
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    lines = ["# 两项补实验执行跟踪", "", f"更新：{timestamp}", "",
             "完成状态以协议身份匹配的完成标记为准；部分文件计数只是进度，不能当作最终科学结果。", "",
             f"- 已完成模型：{len(training)}/30；对应完成训练步数：{complete_steps}/6000。",
             f"- 已完成固定缩放测试单元：{len(evaluation)}/30。",
             f"- 已完成稠密开发集单元：{len(dense)}/35。",
             "- 初次工程预检：2个两步模型、350条验证生成；与正式计数分离。",
             "- allocator工程探针：另训1模型200步，未通过精确一致性见证，未采用为正式模型。",
             "- R301：训练进程12GiB上限不足，归档失败；改为16GiB并保留1GiB余量，数值协议不变。", "",
             "| 任务 | 状态 | GPU |", "|---|---|---|"]
    for name, row in state["jobs"].items():
        gpu = row.get("gpu", "—")
        if row["status"] == "complete":
            receipts = [read(p) for p in campaign.glob(f"jobs/{name}_attempt*/receipt.json")]
            devices = sorted({str(r["gpu"]) for r in receipts if r["status"] == "completed"})
            if devices:
                gpu = ", ".join(devices)
        lines.append(f"| {name} | {row['status']} | {gpu} |")
    lines += ["", "## 结果入口", "", "- `dense_diagnostics/seed_*/p0_numerical_audit.json`：真实权重数值核对。",
              "- `summary/` 和 `FINAL_REPORT.md`：全部任务完成、逐句复算通过后生成。",
              "- `jobs/`、`failures/`、`resource_amendments/`：原始执行、失败尝试与资源修正记录。", ""]
    (campaign / "EXPERIMENT_TRACKER.md").write_text("\n".join(lines))
    print(json.dumps({"counts": state["counts"], "trained_models": len(training),
                      "completed_steps": complete_steps, "alpha_test_units": len(evaluation),
                      "dense_dev_units": len(dense)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
