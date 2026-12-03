# 多场景实体抽取中的 LoRA 参数共享

本仓库保存固定源 LoRA 共享、独立低秩适配、合并基线和场景选择的研究实现，用于导师检查代码、实验设计、结果口径和失败边界。最近一轮为 **2026-12-03 原作者完整模型 DARE 复跑，包含单模型与平均合并**；此前的稠密诊断与固定缩放低秩对照保留原记录。

## 建议阅读顺序

1. [使用与复现说明](docs/USAGE.md)：环境、离线检查、训练/推理入口，以及完整复现所需的本地材料。
2. [实验记录索引](records/README.md)：修订计划、最终报告、论文副本、汇总表、图和审计结论。
3. [最新补实验使用说明](docs/FOLLOWUP_EXPERIMENTS.md)及实现 [`scfc_lora/review_followup/`](scfc_lora/review_followup/)；此前流程见 [`scfc_lora/supplement/`](scfc_lora/supplement/) 与 [`scfc_lora/review_supplement/`](scfc_lora/review_supplement/)。
4. [早期 Level 0 原型](README_LEVEL0.md)和[v3 选择器说明](scfc_select_v3/README.md)，用于理解项目演进；它们与最新生成式 NER 实验属于不同阶段。

最新入口：[完整模型复跑报告](records/20261203/author_full_model/FINAL_REPORT.md)、[作者原始 DARE 完整模型流程](docs/AUTHOR_FULL_MODEL_DARE.md)。将现有 LoRA 展开为完整 HF 模型，调用未经修改的作者单模型 DARE 与 DARE 后平均合并，并分别评测 BF16/FP32。

上一轮零参考 LoRA 载体接入的[核验报告](records/20261203/official_dare/FINAL_REPORT.md)与[运行方法](docs/OFFICIAL_DARE.md)单独保留，不与完整模型实验混称。

## 目录

| 路径 | 内容 |
|---|---|
| `scfc_lora/` | 数据适配、LoRA 组合、生成与评测、共享字典、冻结实验流程 |
| `scfc_lora/review_supplement/` | DARE-TA、独立秩扫描、τ/δ/J分析、配对统计与成本汇总 |
| `scfc_lora/review_followup/` | 真实权重p=0数值核对、未截断dev诊断、固定alpha/r对照及逐句复算 |
| `scfc_lora/official_dare/` | 锁定作者源码、官方DARE/TA真实调用、同掩码数值核验与开发集推理 |
| `scfc_lora/author_full_model/` | 真实完整模型输入、作者原始单模型/平均合并调用、双精度普通HF推理 |
| `scfc_select_v2/`、`scfc_select_v3/` | 历史/新版候选选择、函数签名、部署与存储核算 |
| `scripts/` | 启动、队列、数据准备、结果分析、绘图与审计入口 |
| `tests/` | 小型确定性测试及需要本地数据/模型的集成测试 |
| `configs/`、`specs/` | 场景配置、类型表与协议；校准文本集不入库 |
| `records/` | 精选实验文档、聚合指标与图；不含数据样本或权重 |
| `refine-logs/`、`implement-stage/`、`idea-stage/` | 历史方案、实现说明和协议演进记录 |
| `papers/` 下的 Markdown | 自写文献阅读笔记；下载的论文 PDF 不入库 |

## 快速检查

在仓库根目录运行，先按 [USAGE](docs/USAGE.md) 安装依赖：

```bash
python -m pytest -q tests/test_select_v3_core.py tests/test_review_supplement_*.py tests/test_review_followup_*.py
python -m scfc_select_v3.cli --describe /tmp/scfc-review-interface.json
```

接口输出请选择尚不存在的路径。离线 smoke 会重建其输出目录，具体命令和安全输出位置见使用说明。全量 `tests/` 中含本地数据、校准集和模型依赖，不能把缺少这些材料造成的失败解释为核心单元测试失败。

较早交付在不含数据和模型的独立目录中通过58项测试、CPU smoke、接口导出及记录包校验，详见[仓库交付检查记录](docs/REPOSITORY_CHECK.md)。后续两项补实验增加22项检查，冻结前合计80项通过。最新完整模型 DARE 实验另有20项冻结前检查及16项后处理检查；真实GPU实验与原始预测核验记录独立保存。

## 最近实验及结论边界

最新完整模型实验完成39份权重结果、30组评测和63,630条正式开发集预测。作者源码不改，无SVD；三种子实体集合F1中，BF16独立I8为0.486062，单模型DARE p=0.9为0.469486；FP32对应0.483209与0.470878。五域平均合并在p=0时已为0.248237/0.249146，加入p=0.1/0.2丢弃后仍约0.249。不能把五域合并降分全部归因于随机丢弃，也不声称单模型DARE无损或取得完整网格最优结果。双指标、同种子配对差与边界见[完整模型报告](records/20261203/author_full_model/FINAL_REPORT.md)。

上一轮作者 MergeLM commit `6d49ad96fd69c92013654b837041b868aa806564` 的官方合并函数在15个零参考载体候选上运行，完成31,815条完整开发集预测。三种子实体集合F1：TA/p=0为0.249822，DARE p=0.01/0.05/0.1为0.248159/0.248571/0.249181；历史同开发集独立I8为0.486623。官方输出与同掩码参考逐元素一致。这是固定系数、未截断稠密更新的LoRA接入诊断，不是原论文任务复现或完整网格最优结果；详细双指标和限制见[官方代码核验报告](records/20261203/official_dare/FINAL_REPORT.md)。

2026-12-03补实验完成30个新增模型、6,000步优化、96次密集SVD及29,883条正式生成。DARE p=0与TA最大相对矩阵误差为6.77e−8；登记的未截断稠密候选没有明显分数恢复。固定alpha/r=2后，CrossNER I2/I4的实体集合全域达标分别为0/3、2/3种子，精确跨度均为0/3。完整数值、配对表和范围限定见[最新报告](records/20261203/FINAL_REPORT.md)。

这些是已暴露历史test上的补充控制与dev诊断，不是新的确认性留出实验。稠密路径同时改变秩约束与数值精度，不能将差异全部归因于截断；未穷举其他秩或训练超参数。工程预检、失败重试与正式结果分别计数。

2026-12-02上一轮补实验包含155个新增模型、42,000步优化、384次密集SVD、256,320条正式生成，记录保持其历史身份。

Few-NERD独立秩2在实体集合指标上5/5种子达标，张量载荷节省75%，但精确跨度仍有失败。CrossNER的低秩结果不单调；共享与DARE的比较限于登记实现和预算。完整结论保留阴性结果、历史测试暴露、自定义任务/指标和固定alpha的限制，详见 `records/`，不主张共享普遍优于直接压秩。

## 数据与本地工件

**数据集不随仓库提交。** `data/`、`data_repaired/`、校准JSONL、`artifacts/`、模型权重、逐句预测和缓存都由 `.gitignore` 排除。内联的微型测试样例仅用于单元检查。

真实训练和原始统计重算需要另行准备具备使用权限的数据、模型，以及相应冻结工件。历史脚本和协议含原实验机器的绝对路径；请按使用说明建立新配置/新输出目录，保留历史文件身份。干净clone可检查实现及已发布的聚合记录，不能仅凭这些汇总记录重新核验全部逐句结果。

`records/` 中的仓库相对链接适合代码审阅。根目录和历史目录中的原始研究文档保持原样，其中指向被排除工件的绝对路径是历史证据位置，并不表示clone后自动具备这些文件。此仓库尚未附加再分发许可证；第三方数据、模型与论文的权限按其各自条款处理。
