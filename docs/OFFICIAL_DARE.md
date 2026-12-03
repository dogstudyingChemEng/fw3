# 作者 DARE 代码对照

本轮使用作者 [MergeLM](https://github.com/yule-BUAA/MergeLM) 的原始 Python 实现，锁定 commit `6d49ad96fd69c92013654b837041b868aa806564`。上游源码下载到忽略的 `artifacts/official_dare_20261203_v1/upstream/MergeLM`，不改源码，不把第三方副本、数据、权重或逐句预测上传到本仓库。

## 科学范围

- 复用 `supplement_20261201_v1` 的 CrossNER 五域、三训练种子 13/42/123、15 份 FP32 I8 权重和完整开发集 2,121 句；无新增训练。
- 每个训练种子固定评估 `p=0,0.01,0.05,0.1`，再补历史所选丢弃率：seed13 为 0.5，seed42/123 为 0.3。合计 15 个合并候选、75 个域评估、31,815 条开发集预测。
- 固定 `lambda_mean=1`；官方使用更新之和，故 `scaling_coefficient=0.2`。三组训练种子的掩码种子均为 0；不根据开发集结果重新选择旧测试集策略。
- 这是评审后诊断，不是新的独立测试结果，也不是作者原论文任务和完整命令行配置的复现。

## 官方调用与 LoRA 接口

`scfc_lora/official_dare/bridge.py` 直接导入原始 `MergingMethod('mask_merging').merging_models`，内部执行官方 `TaskVector`、随机 Bernoulli 丢弃、重缩放和 `task_arithmetic`。每次候选新建全 32 参数的五个载体，以 CPU FP32 有效更新 `scale * B @ A` 作为参数、零张量作为参考。这避免先加基座再相减造成额外的数值相消。

载体只包含 LoRA 更新层，参数顺序登记在审计文件中；不声称其随机掩码与包含所有基座零更新参数的原始 HF 脚本逐位一致。保留作者原生 RNG，不替换随机函数。另重放相同 RNG，独立核验相同掩码下的算术；`p=0` 另与作者直接 TA 路径比较。

本轮推理不截断 SVD。输出以 FP32 稠密增量添加到同一 BF16 基座，复用原提示、解析器、双指标评估器、batch256、max_length384、max_new_tokens160。稠密结果只用于排查实现和部署约束，不能作为同存储预算性能表。

## 使用方法

先按 `docs/USAGE.md` 准备现有环境、模型、数据及旧实验工件，再运行：

```bash
python scripts/prepare_official_dare.py --stage prepare
python scripts/prepare_official_dare.py --stage check
python scripts/prepare_official_dare.py --stage freeze
python -m scfc_lora.official_dare.worker --campaign artifacts/official_dare_20261203_v1 --stage build --seed 13
python scripts/run_supplement_job.py --campaign artifacts/official_dare_20261203_v1 \
  --name dev_13_p0_attempt1 --gpu 0 --peak-mib 12800 --margin-mib 1024 -- \
  python -m scfc_lora.official_dare.worker --campaign artifacts/official_dare_20261203_v1 \
  --stage dev --seed 13 --candidate p0
python scripts/report_official_dare.py --campaign artifacts/official_dare_20261203_v1
```

其余候选和种子取自冻结的 `protocol.json`。批量运行用 `scripts/dispatch_official_dare.py --campaign artifacts/official_dare_20261203_v1 --phase build`，完成后运行同一命令的 `--phase dev --gpu-slots 0,1,2,3,3,3`。CPU 建包与 GPU 推理分开；按空余显存准入，允许繁忙卡和同卡多进程。旧峰值约 11.7 GiB，先用 12.5 GiB 进程上限、1 GiB 余量；资源不足保留失败回执并用新任务名重试。科学批大小固定，不能因 OOM 静默改变。

结果以 `summary.json`、`summary.md` 和经过筛选的 `records/` 文档为准。源代码哈希、输入哈希、调用路径、同掩码误差、原始预测和完成标志均留在独立 campaign；报告脚本从逐句预测重算并核验指标。
