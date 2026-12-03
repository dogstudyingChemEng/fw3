# 作者原始 DARE 流程接入 CrossNER

## 本轮目的

用户确认继续使用 CrossNER，允许转换模型输入和连接现有评测，要求作者源码保持原样。此前的零参考 LoRA 参数载体实验保留，本轮独立记录，不把二者混称同一流程。

作者源码固定为 MergeLM `6d49ad96fd69c92013654b837041b868aa806564`。其单模型流程对完整微调模型减基座、随机丢弃增量、重缩放并加回基座；多模型流程先分别执行 DARE，再进行平均合并。本轮直接调用这两条官方函数链，全部真实模型参数参与，`exclude_param_names_regex=[]`、原生 CPU Bernoulli、mask seed=0。不修改源码、替换随机函数或增加 SVD。

## 输入和运行矩阵

将原15份 FP32 I8 LoRA 权重展开成普通 Hugging Face 完整模型：`W_scene = W_base + scale * B @ A`。作者函数收到真实非零基座与完整域模型，不收到零参考载体。合并调用 `get_merged_model(... mask_apply_method='average_merging')`，采用 README 的平均合并示例；单模型调用 `mask_model_weights`，再把返回权重复制到完整模型。

三训练种子13/42/123、五域原开发集，每组2,121句。固定五种策略：

| 策略 | 完整模型操作 |
|---|---|
| i8_full | 各域独立模型，经官方单模型p=0路径，作整模化参照 |
| single_dare_p0p9 | 各域独立模型使用官方单模型DARE，p=0.9（README示例） |
| merge_p0 | 五域官方平均合并，p=0参照 |
| merge_p0p1 | 五域官方DARE后平均合并，p=0.1（CLI默认率） |
| merge_p0p2 | 五域官方DARE后平均合并，p=0.2（README示例率） |

每种策略分别以BF16和FP32完整权重推理：BF16参数与原评测基座精度一致；FP32检查整模化舍入影响。HF位置编码等buffer保留原生精度，仅迁移设备，防止把RoPE频率意外量化。两种精度分别汇总，以各自的完整I8作参照，不能把精度差解释为DARE的独立因果效应。共39份完整权重结果、30组评估、150个领域单元、63,630条正式预测。无训练、无测试集选择、无新超参数搜索。

## 评测与存储

沿用冻结的样本、提示、JSON解析器、实体集合和跨度指标、贪心解码、batch256、max_length384、max_new_tokens160。推理使用普通HF模型，无LoRA/Basis/DenseDelta槽。原论文的固定模型名称、数学/代码评测与vLLM启动器不适用于CrossNER，因此仅替换外部输入和评测连接，不声称原论文任务的端到端复现；也不更改现有软件环境。

磁盘空间不足以重复保存数十份5GB整模，因此只持久化与固定基座不同的**完整绝对权重张量**，其余参数引用固定基座。保存所有参数形状及哈希，重载恢复普通完整模型后逐参数验证。此为无损存储方式，不是保存增量、压秩或推理时挂载adapter。旧数据与工件均不删除。

## 执行

以下命令依赖本地冻结的 `artifacts/supplement_20261201_v1/`（含15份训练权重、数据清单和完整历史身份）、上一轮 `official_dare_20261203_v1/` 的环境记录与原作者checkout，以及本地 Llama-3.2-1B。数据、权重和作者副本不随本仓库提供；干净clone可检查实现和聚合记录，但不能直接重算这批实验。环境准备见[使用说明](USAGE.md)。正式冻结的计划副本保存在campaign内；此文件同时提供后续阅读说明。

```bash
python scripts/prepare_author_full_model.py --stage prepare
python scripts/prepare_author_full_model.py --stage check
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python -m scfc_lora.author_full_model.worker --campaign artifacts/author_full_model_20261203_v1 --stage smoke
python scripts/prepare_author_full_model.py --stage freeze
python scripts/dispatch_author_full_model.py --campaign artifacts/author_full_model_20261203_v1 --phase build
python scripts/dispatch_author_full_model.py --campaign artifacts/author_full_model_20261203_v1 --phase dev
python scripts/report_author_full_model.py --campaign artifacts/author_full_model_20261203_v1
python scripts/finalize_author_full_model.py --campaign artifacts/author_full_model_20261203_v1
python scripts/export_author_full_model_records.py --campaign artifacts/author_full_model_20261203_v1 --output records
```

先用一批256条AI开发样本检查BF16/FP32加载与峰值，工程输出不计入正式结果。初始资源预算BF16为12,032MiB、FP32为22,528MiB，另留1,024MiB余量；所有GPU均可使用，允许繁忙卡和同卡并行，但不终止其他进程。资源重试保留记录，固定批大小与数值设置；不同GPU重启时整候选重新评估，归档部分输出。

## 结论边界

报告必须同时展示完整I8参照、单模型DARE及多模型DARE，避免把合并前后的差距都归因于随机丢弃。两种精度、历史LoRA推理和此前零参考实验分别列出。本轮未复现作者原模型任务、全部丢弃率、不同掩码种子或其他合并家族；不能据此概括DARE普遍有效或无效。

历史部署的LoRA因子先存为BF16，再升回FP32计算；本轮从原始FP32训练因子展开。因此新旧I8差值同时包含因子量化、完整权重舍入及运算路径差异。最终报告另列同种子配对的 `single_dare_p0p9 − i8_full` 与 `merge_p0p1/p0p2 − merge_p0`，用于直接区分丢弃效应和合并效应。
