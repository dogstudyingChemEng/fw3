# 使用与复现说明

本仓库包含研究代码、实验协议与审阅记录。数据集、基础模型、训练权重和逐句预测缓存需要在本地另备；克隆仓库后可先做离线代码检查，完整实验复现还需要恢复相应输入工件。

## 1. 代码入口与版本

| 入口 | 用途 |
| --- | --- |
| `scfc_lora/smoke_test.py`、`README_LEVEL0.md` | 早期独立场景适配器及离线示例；不代表论文正式结果 |
| `scfc_lora/generative.py`、`scfc_lora/generative_span.py` | 生成式抽取与跨度处理，供历史实验和正式流水线使用 |
| `scfc_lora/supplement/` | 2026-12-01 主补实验：CrossNER / Few-NERD、共享决策、合并基线与存储核算 |
| `scfc_lora/review_supplement/` | 2026-12-02 评审后补实验：离线分析、独立秩扫描、DARE |
| `scfc_select_v2/`、`scfc_select_v3/` | 更早的选择器与候选/签名/部署研究代码；接口检查不等于正式补实验 |
| `scripts/`、`tests/` | 启动、审计、统计绘图脚本及回归测试 |

正式实验定义分别见 `refine-logs/EXPERIMENT_PLAN.md` 和 `refine-logs/peer_review_20261202/EXPERIMENT_PLAN.md`；对应跟踪表说明完成状态、修正与历史口径。

## 2. 安装环境

所有命令从仓库根目录执行，无需 `pip install -e .`。实验记录使用 Python **3.13.9**；`requirements.txt` 固定的是已观察到的版本，不宣称支持所有 Python/CUDA 组合。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# GPU 实验先按本机驱动选择并安装 torch 2.8.0 的适配 CUDA wheel。
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

CPU 检查不需要 CUDA。完整训练/生成还需要 NVIDIA GPU、`nvidia-smi`、本地模型及 tokenizer 文件。调度器使用 Linux 的 `fcntl`、`/proc`，并按物理 GPU 0–3 编号；在其他机器上需另建配置与运行记录。

## 3. 无数据集、无模型的离线检查

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q \
  tests/test_select_v3_core.py \
  tests/test_review_supplement_analysis.py \
  tests/test_review_supplement_campaign.py \
  tests/test_review_supplement_dare.py \
  tests/test_review_supplement_reporting.py

SCFC_SMOKE_DIR=$(mktemp -d /tmp/scfc-smoke.XXXXXX)
CUDA_VISIBLE_DEVICES='' python -m scfc_lora.smoke_test \
  --train --infer --out "$SCFC_SMOKE_DIR"

SCFC_INTERFACE_DIR=$(mktemp -d /tmp/scfc-interface.XXXXXX)
python -m scfc_select_v3.cli --describe "$SCFC_INTERFACE_DIR/interface.json"
```

Smoke 使用内置小样例和 CPU `hash` 后端，不下载模型；它会删除并重建 `--out` 指定目录，因此应使用独立临时目录。上述检查验证实现行为，不产生论文证据。

完整测试命令为 `python -m pytest -q tests`，**新克隆不能保证整套通过**：`test_independent_lora.py` 指定了原机器的 Llama 路径，`test_signature_projection.py` 还需要本地 tokenizer 与 `specs/calibration_c_star.jsonl`，`test_span_pipeline.py` 读取 SciERC 数据。隐藏 GPU 不会跳过所有这些数据依赖；应先运行上面的独立测试集合，再准备集成输入。文档约定的 lint 命令为：

```bash
ruff check scfc_select_v3 scripts/v3 tests/test_select_v3_core.py
```

## 4. 本地数据与模型

正式数据读取位置：

```text
data/crossner/ner_data/{ai,literature,music,politics,science}/{train,dev,test}.txt
data_repaired/normalized/fewnerd/{train,val,test}.jsonl
```

CrossNER 使用原始 BIO 文件；Few-NERD 使用归一化后的带类型和跨度 JSONL。保留官方划分，不能重新随机混合 train/dev/test。模型路径由 campaign 的 `model_path` 指定，原实验为本地 `Llama-3.2-1B`，需要完整模型和 tokenizer，不能仅放适配器。

`scripts/repair_ner_datasets.py` 记录了原始数据来源及转换实现，但**不是下载器**：它还依赖 CoNLL、SciERC、WNUT、Few-NERD 的原始文件和旧数据对照，输出会写入固定的 `data_repaired/`。不要在历史数据上直接覆盖重跑。

具备完整本地数据后，可在新目录生成正式场景清单：

```bash
SCFC_MANIFEST_DIR=$(mktemp -d /tmp/scfc-manifest.XXXXXX)
python -m scfc_lora.supplement.data --root "$PWD" --output "$SCFC_MANIFEST_DIR"
```

该步骤包含固定抽样、去重和来源哈希；生成的 manifest 含样本文本，仍属于本地数据工件，不应提交到 Git。全新机器缺少历史工件时，历史暴露审计也不能自动恢复成原记录。

## 5. 主补实验 `supplement_20261201_v1`

下列命令用于**已恢复原 campaign 输入**的机器；仅有仓库中的审阅摘要不足以运行。先设置路径：

```bash
SCFC_OLD="$PWD/artifacts/supplement_20261201_v1"
```

完整依赖顺序：

1. M0：准备 `m0_data/`、`protocol.json`、环境/源码/数据哈希、预检记录及 `m0_frozen.json`。
2. CrossNER：三个种子的 `seed-dev`、`i3-dev`，再运行合并基线开发集评估；冻结 I3 分支与各策略选择。
3. 只生成冻结候选并集的 test 预测，汇总 CrossNER，产生 M3 是否继续的门控。
4. 门控通过后运行 Few-NERD 开发集候选与可选 I3 训练，冻结选择，再评估 test、汇总与报告。

M0 完整冻结后，原调度器负责上述依赖：

```bash
python scripts/dispatch_supplement.py --campaign "$SCFC_OLD" --scope all
```

可用下面的单任务入口检查原协议；其余种子由协议登记，不能用测试分数调整选择：

```bash
CUDA_VISIBLE_DEVICES=0 python -m scfc_lora.supplement.run \
  --campaign "$SCFC_OLD" --stage seed-dev --dataset crossner --seed 13
python -m scfc_lora.supplement.campaign \
  --campaign "$SCFC_OLD" --stage freeze --dataset crossner
```

`freeze` 要求所有相关开发集任务完整；第二条不是第一条完成后就能立即执行。旧 M0 是按实验协议和见证文件构建的，没有从空目录自动生成全部冻结材料的一键安装命令。

## 6. 评审后补实验 `review_supplement_20261202_v1`

本轮复用旧 campaign 的 I8 权重、数据清单、验证与测试缓存。B1 为统计/反事实分析，B2 为独立秩扫描，B3 为 DARE；不启动可选扩展 X1–X3。

```bash
SCFC_NEW="$PWD/artifacts/review_supplement_20261202_v1"
python -m scfc_lora.review_supplement.campaign --campaign "$SCFC_NEW" --stage prepare
CUDA_VISIBLE_DEVICES=0 python -m scfc_lora.review_supplement.worker \
  --campaign "$SCFC_NEW" --stage preflight
python -m scfc_lora.review_supplement.campaign --campaign "$SCFC_NEW" --stage freeze
```

这些命令要求预先存在 `protocol_draft.json`、`planning/` 输入清单、环境说明及验证见证。`prepare` 核对旧 TA 选择、复用权重哈希和两套数据的缓存覆盖；`preflight` 执行 GPU 冒烟；`freeze` 还要求完整代码检查和环境说明验证，不能手工伪造完成标记。

M0 冻结后按以下顺序执行，实际参数以冻结协议为准：

| 阶段 | 命令入口 / 依赖 |
| --- | --- |
| B1 决策冻结 | `python -m scfc_lora.review_supplement.campaign --campaign "$SCFC_NEW" --stage counterfactual-freeze` |
| B1 离线统计 | 同一模块 `--stage statistics`；仍需旧逐句预测缓存 |
| B1 缺失预测 | worker `--stage gap-test --dataset fewnerd --seed 13`；逐登记种子执行，需先冻结并集 |
| B2 独立秩 | worker `--stage rank-train --dataset crossner --seed 13 --rank 2`，完成后同参数 `--stage rank-test` |
| B3 DARE 构建 | `scripts/run_review_dare_initialized.py --campaign "$SCFC_NEW" --stage dare-build --seed 13`；先初始化 CUDA 的执行修正 |
| B3 开发集 | worker `--stage dare-dev --seed 13`；完成全部三个种子后运行 campaign `--stage dare-freeze` |
| B3 测试 | worker `--stage dare-test --seed 13`；只测已冻结选择 |

上表的 worker 均指 `python -m scfc_lora.review_supplement.worker --campaign "$SCFC_NEW"`，GPU 命令需绑定单张卡。CrossNER 秩扫描为 `{2,4,5}` × `{13,42,123}`；Few-NERD 为 `{2,4}` × `{13,42,123,2026,3407}`。固定秩模型使用最终 checkpoint，不依据新 test 选择秩。DARE 网格的最终实现为丢弃率 `{0.1,0.3,0.5,0.7}`、系数 `{0.5,1,2}`、输出秩 `{8,16,18}`；开发集是否校准 r8 由 `b1_mode` 决定。

查看原始 55 个任务的依赖清单可执行：

```bash
python scripts/dispatch_review_supplement.py --campaign "$SCFC_NEW" --dry-run
```

原始调度器及后续 `dispatch_review_*`、`retry_review_*` 脚本记录了实际恢复过程。后续脚本依赖该 campaign 的 `execution_amendments/`、既有 receipt 和冻结哈希，不能当作任意新机器的通用启动器。特别是 DARE CUDA 初始化修正及 OOM 恢复需与记录配套使用。

## 7. 汇总、绘图与验证

有完整原始工件时，可先检查依赖，再形成报告：

```bash
python scripts/check_supplement_completion.py --campaign "$SCFC_OLD"
python scripts/analyze_review_supplement.py --campaign "$SCFC_NEW" --dry-run
python scripts/analyze_review_supplement.py --campaign "$SCFC_NEW" --require-complete
python scripts/audit_review_outputs_v2.py --campaign "$SCFC_NEW" --require-complete
python scripts/plot_review_supplement_layout_v2.py --campaign "$SCFC_NEW" --validate-only
```

绘图使用新输出目录，避免覆盖已有图：

```bash
SCFC_PLOT_PARENT=$(mktemp -d /tmp/scfc-plots.XXXXXX)
python scripts/plot_review_supplement_layout_v2.py \
  --campaign "$SCFC_NEW" --output "$SCFC_PLOT_PARENT/figures" --include-dare
```

报告和审计仍会检查模型包、预测和哈希，不是仅凭已提交汇总 JSON 的独立验证器。成本核算应查阅最终修正账本；早期 `review_cost_ledger.py` 输出与后续 `correct_review_cost_classification.py` 的分类修正存在版本区别。

## 8. 并行运行和迁移边界

- 可使用已有负载的 GPU，只要**当前可用显存减去本项目尚未兑现的预留峰值**仍足够；`scripts/run_supplement_job.py` 保存命令、卡号、日志、退出码并执行显存准入。不要只看 GPU 利用率是否为零。
- 原正式生成批大小固定为 256；增加并行度或调整 allocator 应记录执行修正。训练 micro-batch、梯度累积、样本顺序或数值路径的改变需要单独协议，不能悄悄套用历史结论。
- 冻结记录包含原机器绝对路径及文件哈希。迁移要保留原证据，并在新 campaign 中记录路径映射和新输入哈希；不要编辑旧冻结 JSON 来消除校验失败。
- 新增任务采用新输出目录和 attempt 名称；失败、预检、正式运行成本分开记录。新旧指标、历史结果与评审后敏感性分析应分别标注。
- 本指南提供实际 CLI 和依赖顺序；当前仓库尚无可移植的“空目录到全部正式结果”初始化器。导师可直接审阅代码与提交的实验记录，重跑时需另行提供完整本地输入。
