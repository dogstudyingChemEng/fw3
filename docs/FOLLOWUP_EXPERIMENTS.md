# DARE 稠密诊断与固定缩放对照

2026-12-03 新增两个评审后实验。实现位于 `scfc_lora/review_followup/`，复用已有训练、生成、解析与评测函数，历史冻结代码保持不变。

| 实验 | 固定设计 | 正式工作量 |
|---|---|---|
| DARE p=0 / TA 数值核对 | 15份真实I8训练权重；32模块；三种子；r8/r16/r18和λ={.5,1,2} | 96次密集SVD及逐模块重构核查 |
| 未截断稠密合并 | 原r16/r18开发集胜出配置的并集，加每种子一个TA λ1 | 7个候选、14,847条dev生成 |
| 独立固定缩放 | I2 alpha4、I4 alpha8；五域、三种子；每模型200步 | 30模型、6,000步、15,036条test生成 |

## 输入与运行

先按 [USAGE](USAGE.md) 准备原环境、本地模型和两轮完整冻结工件：

- `artifacts/supplement_20261201_v1/`：数据清单、I8训练权重/部署包、TA包与原预测。
- `artifacts/review_supplement_20261202_v1/`：DARE构造、冻结选择、原固定alpha的I2/I4预测。

这些输入不随Git提供。仅有本仓库聚合记录不能替代原始工件。新输出目录为 `artifacts/followup_20261203_v1/`；原机器运行历史不能通过修改冻结路径伪装成新机器复现。

```bash
# 检查新增逻辑，无需GPU/数据
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_review_followup_*.py

# 原输入完整时登记协议；此步骤也核查两轮源冻结哈希
python scripts/prepare_review_followup.py \
  --campaign artifacts/followup_20261203_v1 --stage prepare
```

`freeze` 还要求计划、独立环境witness、带源码哈希的测试记录与工程GPU预检。请阅读登记计划并形成真实记录，不要手写“通过”以跳过前置步骤。单worker调用示例：

```bash
CUDA_VISIBLE_DEVICES=3 python -m scfc_lora.review_followup.worker \
  --campaign artifacts/followup_20261203_v1 \
  --stage alpha-train --seed 42 --rank 2 --allocator-cap-mib 16384
```

任务阶段为 `dense-build`、`dense-dev`、`alpha-train`、`alpha-test`；测试依赖训练完成及保存包身份校验。`scripts/dispatch_review_followup.py` 记录初始队列；`scripts/resume_review_followup.py` 是绑定本轮 `R301.json` 的资源恢复器，并非通用重试脚本。原队列训练上限12GiB不足，R301改为16GiB，保留失败尝试并从同种子初始状态重跑受影响模型。不要直接重启初始队列复现已知资源问题。

```bash
python scripts/report_review_followup_progress.py --campaign artifacts/followup_20261203_v1
python -m scfc_lora.review_followup.reporting --campaign artifacts/followup_20261203_v1
python scripts/summarize_followup_costs.py --campaign artifacts/followup_20261203_v1
python scripts/plot_review_followup.py --campaign artifacts/followup_20261203_v1
```

汇总要求实验完整，并重新读取逐句预测核对GT、两指标计数、配置与部署哈希。缺失或不一致会报错；输出在该campaign的 `summary/`、`FINAL_REPORT.md`、`cost_summary.json`。

绘图只读取完整汇总，保存 PDF/SVG/PNG、图注及输入哈希，不进行新的选择或检验。报告生成器会重写 `FINAL_REPORT.md` 的基础表格；终态解释和审计完成后，不应再次运行它覆盖人工核实的结论。查看精选记录请从 [实验记录索引](../records/README.md) 进入。

全部结果、图表与终态审计齐全后，可以导出不含数据、预测或权重的审阅包：

```bash
python scripts/export_review_records.py --include-followup --output records
python scripts/export_review_records.py --verify records
```

导出器检查完成状态、计数、图表与汇总哈希、审计范围及禁止样本字段；审计中的 WARN/FAIL 不会因导出被改为 PASS。默认不加 `--include-followup` 时只导出原两轮记录。

## 解释边界

这些实验使用已暴露过的历史test，是评审后补充控制。固定alpha2r模型使用最终checkpoint，无新选秩或早停；候选名和派生种子与旧同秩模型一致。实体集合与精确跨度分别按同域同种子I8归一化，逐域≥.95且五域全过才算一个种子通过。3个种子用于配对；15个域种子对不是15个独立训练重复。

稠密分支保存FP32矩阵并单独加到BF16基座，既解除秩限制，又不同于旧BF16因子的量化和乘法顺序。它是dev诊断，不是同存储预算的新主基线；数值一致性也不等于所有生成token完全一致。正式训练/生成、工程探针与失败尝试在成本记录中分别核算，共卡worker时长不等于独占GPU卡时。
