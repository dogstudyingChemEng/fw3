# 多场景实体抽取实验总结

**记录对象**：`/home/kanghouyu/work/first_work_v3`
**记录日期**：2026-11-09
**当前主线**：SCFC-Select v2（`artifacts/scfc_select_v2/`）
**历史方法**：v1 SCFC-LoRA（`artifacts/final_scfc_lora_experiments/`，状态 `superseded_protocol_incomplete`）
**当前运行状态**：截至检查时，仓库内无 SCFC/v2 实验进程运行；v2 最后文件时间为 2026-11-07 13:30，v1 最后活动为 2026-11-06。

---

## 1. 实验动机

### 1.1 业务问题

每个业务场景绑定一个实体抽取 Schema。新场景到来时，系统拥有一批该场景数据。传统做法是为新场景训练一个独立 LoRA 并单独保存：

```text
新场景数据 → 训练场景 LoRA → 与基座或已有参数结合 → 新场景抽取
```

该做法存在两个问题：

- 每个场景保存一个独立 LoRA，场景数量增长时存储和管理成本线性增加；
- 将新 LoRA 直接合并进基座，可能损伤旧场景准确率。

### 1.2 研究问题与约束

项目目标为同时满足：

- 新场景达到目标准确率；
- 旧场景准确率尽量不受影响；
- 场景数量增长时参数体系可扩展；
- 接入过程新增或保留的参数尽可能少。

已明确的约束：

- Schema 由外部注册表维护，**不作为模型 Prompt 输入**；
- 推理时**不直接提供场景 ID**，模型从原始文本预测场景；
- 新场景有批量训练数据；
- 旧场景数据业务上可访问；
- 基座模型尽量冻结；
- 持久化状态不能按完整 LoRA 数量线性膨胀。

论文定位记录为：**给定 Schema 的多场景实体抽取中的准确率—扩展性—参数成本权衡**。

### 1.3 文献对照（来自 `papers/` 阅读报告）

| 论文 | 已覆盖的机制 |
|---|---|
| Share（2602.06043） | 共享低秩子空间、任务系数、持续扩基与系数重构 |
| ProtoAda（2606.02576） | 共享方向、任务残差、残差截断与周期固化 |
| CAST（2026.emnlp-main.1570） | 固定 LoRA 容量内的子空间分配 |
| GoD-MoE（03666-AAAI26） | 先复用、覆盖不足时按需扩展专家 |
| K-Merge（2026.acl-long.137） | 固定槽位预算下的在线 Adapter 合并 |
| Merge Before Forget（ICLR 2026） | 单 LoRA 持续合并 |
| MoLE-CIE（2025.findings-emnlp.718） | token 级 LoRA 路由、共享/任务专家、持续 IE |
| L2R（2024.findings-emnlp.38） | 历史样本训练的输入路由器与 Adapter 组合 |
| MoCL（2404.00790） | 模块化、task vector 组合、无任务 ID 推理 |
| LoraRetriever（2024.findings-acl.263） | 输入感知 LoRA 检索与组合 |
| LEAF（2025.findings-acl.387） | 少样本持续事件检测中的专家路由 |
| SEE（2509.24547） | 专家自判、顺序传递、基座回退 |
| TDM（2021.findings-emnlp.304） | 任务级 MoE，先适配再扩容 |
| CTR（2112.02706） | 共享/私有插件、相似/相异任务混合序列 |
| Task-Aware MoELoRA（FAIA-413） | Schema 表示与 token 表示联合路由 |
| AutoAdapt（2610.10349） | 自动领域发现、质心余弦路由、独立 LoRA |
| MixDA（2023.acl-long.280） | 历史语料上的输出对齐与领域 Adapter 门控 |
| MTD（3477495.3531976） | 跨域 NER 的边界检测与类型分类分解 |
| ICA（3773966.3777998） | Schema 无关 span 识别 + 概念生成 + Schema 对齐 |
| UC-UIE（2026.acl-long.561） | 共享 LoRA + 能力专家 + 层次路由 |
| HyPro（2609.39550） | 双曲原型路由、每任务独立 LoRA |

阅读报告记录的可防守差异为两点：

1. 用共同函数响应空间估计参数兼容性；
2. 在新旧场景准确率与实际字节约束下分配最小场景残差。

报告同时记录：共享基、场景系数、残差分解、预算内合并、按需扩容、持续 IE 路由均已有直接先例；仅组合这些模块不构成方法创新。

---

## 2. 方法

### 2.1 v1 SCFC-LoRA

#### 2.1.1 参数表示

所有被适配层的 LoRA 参数放入一个带层标签的全局参数空间。共享字典由 \(K\) 个 rank-1 原子组成：

\[
D=\{d_a\}_{a=1}^{K},\qquad d_a=u_a v_a^\top
\]

每个 \(d_a\) 只在一个适配层非零。固定双因子规范：

\[
\|u_a\|_2=1,\qquad \|v_a\|_2=1
\]

所有幅度放入场景系数。场景 \(s\) 的模型增量为：

\[
\Delta_s=\sum_{a=1}^{K} c_{s,a}d_a+R_s
\]

持久化状态包括：

- \(D\)：全局共享低秩基；
- \(C_s\)：场景系数；
- \(R_s\)：场景残差；
- \(m_s\)：Schema、版本与残差元数据；
- \(v_s\)：场景引用的共享字典版本。

#### 2.1.2 共同函数响应空间

取一组与 Schema 无关的校准文本 \(C_\star\)，在固定 hidden-state 位置计算线性响应：

\[
\Phi_\star(U)=\operatorname{vec}\left(\left[J_x\operatorname{vec}(U)\right]_{x\in C_\star}\right)
\]

其中 \(J_x\) 是基座模型在适配层的输出 Jacobian。由于签名线性：

\[
\Phi_\star\left(\sum_a c_a d_a\right)=\sum_a c_a\Phi_\star(d_a)
\]

#### 2.1.3 新场景投影

冻结基座和当前字典，只用新场景数据训练临时 LoRA \(T_s\)。建立共享签名字典：

\[
\Psi_\star=\left[\Phi_\star(d_1),\ldots,\Phi_\star(d_K)\right]
\]

求解场景系数：

\[
C_s^\star=\arg\min_C \left\|\Phi_\star(T_s)-\Psi_\star C\right\|_2^2+\eta\|C\|_1
\]

投影残差：

\[
e_s=\Phi_\star(T_s)-\Psi_\star C_s^\star
\]

参数空间残差：

\[
T_s-\sum_a c_{s,a}d_a
\]

再分解为候选 rank-1 残差方向；残差排序使用共同函数空间签名。

#### 2.1.4 自适应残差分配

最终场景状态由约束优化得到：

\[
\min_{\Delta_s}\ \mathcal{L}_{\text{new}}(\Delta_s)+\lambda\cdot \operatorname{Cost}_{\text{increment}}(C_s,R_s)
\]

约束：

\[
\mathcal{L}_{\text{new}}(\Delta_s)\le \text{target}_{\text{new}}
\]

\[
\mathcal{L}_{\text{old},i}(\Delta_i')\le \text{old\_limit}_i\quad \text{for affected old scenes}
\]

残差用最多 \(r_{\max}\) 个带门控的 rank-1 分量表示，再按成本约束裁剪。

#### 2.1.5 共享基固化

默认接入路径保持共享字典固定。只有多个已接受场景的残差在共同函数空间中出现重复方向时，才触发固化：

1. 在 \(\Phi_\star\) 空间比较不同场景残差；
2. 找到多个场景可复用的候选方向；
3. 在 \(\Phi_\star\) 度量下对受影响场景残差做联合 rank-1 拟合和规范化；
4. 创建候选字典版本 \(D^{(v+1)}\)，更新幅度受信任域约束；
5. 只重拟合受影响场景的系数和残差；
6. 比较候选状态与当前状态的全局持久化成本差；
7. 新场景目标、旧场景约束和全局成本同时满足时提交；
8. 父版本保留到所有引用场景迁移完成，再执行版本回收。

#### 2.1.6 Prompt-free 路由

Schema 不进入 Prompt。对输入文本 \(x\)，冻结基座产生表示 \(h(x)\)。每个已登记场景保存场景 key \(k_s\)：

\[
p(s\mid x)=\operatorname{softmax}_s\left(\frac{\operatorname{sim}(P h(x),k_s)}{\tau_{\text{route}}}\right)
\]

\(P\) 为可选轻量投影层，\(k_s\) 为场景原型。Top-1 置信度不足时保留 Top-k 候选，分别用各自参数状态和外部 Schema 生成结果，再按路由分数、抽取置信度和输出结构合法性选择。

#### 2.1.7 回退层级

1. 独立场景 LoRA；
2. 共享 LoRA + 场景 LoRA；
3. 固定共享低秩基 + 固定场景系数/残差；
4. LoRA 相似度或 SVD/K-Merge 风格合并；
5. 完整的函数兼容性投影、自适应残差和低频字典固化。

### 2.2 v2 SCFC-Select

#### 2.2.1 分组状态

每个组 \(g\) 保存一个固定字典 \(D_g\) 和若干场景状态。

共享场景：

\[
\Delta_s=D_gC_s+R_s
\]

隔离场景：

\[
\Delta_s=T_s
\]

隔离场景保存完整临时 LoRA，并注册为新的 seed group；其字典字节等于该场景完整 \(T_s\) Adapter 字节，且只计一次。

#### 2.2.2 字典构建

每个组的 seed 场景对其 LoRA 增量做逐模块 SVD：

\[
\Delta W=\frac{\alpha}{r}BA
\]

取：

\[
\Delta W=U\Sigma V^\top
\]

保留 \(k\le 8\) 个非零奇异值；奇异值吸收进 seed 场景系数；字典原子由 \(U\) 与 \(V^\top\) 构成。除冻结的 merge 触发外，字典不扩张。

#### 2.2.3 场景系数与残差

- 系数：逐模块稀疏向量，部署为 BF16 `(value, atom-index)` 对加计数；
- 低秩残差：逐模块 \(U,S,V^\top\)，联合 rank \(r\)；
- 块稀疏残差：16×16 块，uint32 块 id + BF16 值；
- 完整残差：不保存残差，直接隔离为完整 \(T_s\)。

#### 2.2.4 候选搜索

对每个已有组 \(g\) 生成四类候选。

**A. coefficient-only**

目标签名 \(\Phi(T_s)\) 在冻结的 256 条校准文本上计算。字典签名为单位原子签名。逐模块 FISTA L1：

\[
C_s^\star=\arg\min_C \left\|\Phi(T_s)-\Psi_g C\right\|_2^2+\eta\|C\|_1
\]

参数：系数相对容差 \(10^{-8}\)，最大迭代 5000；\(\eta\in\{10^{-6},10^{-5},10^{-4},10^{-3}\}\)；\(\eta\) 只用新场景完整 dev F1 选择；不使用残差。

**B. joint low-rank residual**

以 A 中最佳新场景 dev F1 的系数为起点：

\[
E=T_s-D_gC_s
\]

对 \(E\) 做逐模块一次性联合 rank-\(r\) SVD，\(r\in\{1,2,4\}\)；不使用逐 rank-1 贪心接受。残差 \(R\) 保留后，重新拟合：

\[
C_s=\arg\min_C \left\|\Phi(T_s-R)-\Psi_g C\right\|_2^2+\eta\|C\|_1
\]

残差存储为逐模块 BF16 \(U,S,V^\top\)。

**C. structured sparse residual**

以与 B 相同的 \(E\) 为起点。逐模块划分 16×16 块，按全局 Frobenius 范数排序；预算为 \(E\) 中块比例的 \(\{0.01,0.05,0.1,0.25,0.5\}\)。存储块 id（uint32）与块内 256 个 BF16 值；随后以 \(T_s-R_{\text{sparse}}\) 重拟合 \(C\)。

**D. isolation**

场景状态为完整临时 LoRA \(T_s\)；不声称共享。

#### 2.2.5 筛选与接受

- 候选生成在确定性 512 条 dev 子集上筛选；
- 接受在确定性 2048 条 dev 子集上判断；
- 每个组只对暂定最优候选做完整 dev 验证；
- 全局选择部署字节最低的已接受候选；并列时依次比较新场景 dev F1、更新秒数；
- 若没有候选通过，则隔离为完整 \(T_s\)。

接受条件必须同时成立：

\[
F_{\text{new}}(c)\ge F_{\text{ind}}(s)-0.01
\]

\[
\overline{\Delta}_{\text{old}}\le 0.005,\qquad \max_i \Delta_{\text{old},i}\le 0.01
\]

\[
B_{\text{global}}(c)\le B_{\text{global}}(\text{current})+B(T_s)-0.01\cdot B(T_s)
\]

其中 \(B(T_s)\) 为实际保存的 PEFT Adapter 文件字节（`adapter_model.safetensors` + `adapter_config.json`），不使用 BF16 公式低估。阈值不允许放松。

#### 2.2.6 成本口径

在线部署字节包括：

- 组字典；
- 场景系数；
- 低秩残差；
- 块稀疏值与 id；
- 路由原型；
- Schema 注册表；
- 一个强制回滚版本（父 committed state）。

不计入在线部署：

- 训练 checkpoint；
- 每 epoch dev 预测；
- 日志；
- 审计文件；
- 校准签名。

部署张量用 BF16（2 bytes/value），块 id 用 uint32；元数据计入。

#### 2.2.7 字典合并触发

触发条件：同一组内至少两个场景的同层残差矩阵展平后满足：

\[
|\cos(\cdot,\cdot)|\ge 0.95
\]

若无触发，记录“无自然触发”，不强制合并。

合并流程：

1. 对残差对做符号对齐；
2. 对齐后的残差分量做联合 rank-1 SVD；
3. 将合并原子加入 \(D_g\)（唯一允许的字典扩张）；
4. 从成员残差中减去合并分量；
5. 对组内所有场景重拟合 \(C\)；
6. 对组内所有场景重跑完整 dev；
7. 重新检查全部接受条件与字节节省；
8. 失败则整体回滚到父 committed version 并记录。

#### 2.2.8 路由

表示：冻结 LLaMA 最后一层 hidden 的 masked mean，排除 BOS，最大长度 512；每场景用 train split 构造原型。

相似度：与 L2 归一化原型的余弦；场景到组的映射。

报告：Oracle（真实场景状态）、routed Top-1、routed Top-k。

冻结后选择：\(k\in\{1,2\}\)，z-score 阈值 \(\tau\in\{-1.0,0.0,0.5,1.0\}\)，置信度温度 0.07；只在 v2 参数状态冻结后的 dev 上选择。

Top-k 重排：当 \(k=2\) 且 Top-1 z-score \(<\tau\) 时，用两个 Top 组分别生成，选平均 token log-probability 更高的结果；否则使用 Top-1。

路由只使用原始文本，不使用场景 ID。

#### 2.2.9 历史数据模式

- `full`：全量历史数据；
- `finite_256_per_old_scene`：按 `example_id` 排序取每个旧场景前 256 条；
- `none`：不做旧场景重拟合与字典合并，旧状态不可变，不声明旧场景保证。

默认主条件为 `full`。

#### 2.2.10 test-informed 披露

v2 规格记录：

- v2 方法设计受 v1 历史 test 观测启发；
- 不声称设计未使用 test 信息；
- 从 v2 开始，历史 test 指标不得用于候选、阈值、分组、epoch、路由或成本决策；
- 新 test 只在 v2 算法、模块版本、参数状态、路由/历史策略冻结后评估；
- 种子更换不能消除 test-informed 泄漏；当前没有新的 holdout。

---

## 3. 实验设计

### 3.1 数据

v2 冻结的数据根目录为 `data_repaired/normalized`。四个场景：

| 场景 | train | dev | test | `max_length_no_skip` |
|---|---:|---:|---:|---:|
| CoNLL2003 | 14,041 | 3,250 | 3,453 | 640 |
| SciERC | 1,861 | 275 | 551 | 544 |
| WNUT17 | 3,394 | 1,009 | 1,287 | 320 |
| Few-NERD | 131,767 | 18,824 | 37,648 | 2,304 |

v1 Level 0 汇总的完整 train split 为 151,063 条，完整 test split 为 42,939 条。

#### 数据修复记录

| 数据 | 修复记录 |
|---|---|
| CoNLL2003 | 文本与实体标注与 IOB2 镜像一致；补充 token/字符 span，未改变目标 |
| SciERC | 源 JSON 与当前 JSONL 一致；旧加载器在 train/dev/test 分别删除 54/7/18 个实体；修复后保留并补 token span；需要重训 |
| WNUT17 | 官方标注除 1 个 dev BOM token 外一致；2 个 dev、9 个 test 文本差异为引号/BOM 归一化；训练实体无损失 |
| Few-NERD | SUPERVISED 镜像文本与粗粒度实体一致；补充 token/字符 span，未改变目标 |

`data_repaired/validation.json` 记录 `validation: pass`。

仅重打分（未重训）的影响：

| 运行 | 指标 | 旧 | 修复后 | 差值 |
|---|---|---:|---:|---:|
| CoNLL2003 test，3 seeds | entity-set F1 | 0.90420 / 0.90924 / 0.89901 | 同值 | 0 |
| SciERC dev | entity-set F1 | 0.63459 | 0.63675 | +0.00216 |
| SciERC test | entity-set F1 | 0.59854 | 0.59657 | −0.00197 |

记录说明：SciERC 变化只来自替换评估 gold；旧 Adapter 训练时少了 54 个 train 实体，未重训；完整修复效果需要重训。

### 3.2 模型、任务与指标

**v1/v2 正式实验：**

- 基座：`/home/kanghouyu/models/Llama-3.2-1B`；
- LoRA 目标层：`q_proj`、`v_proj`；
- 基座冻结，BF16；
- 任务形式：生成式 span NER，Prompt-free；
- Schema：外部注册表，不进入 Prompt；
- 场景 ID：推理时不提供；
- 主指标：exact-span multiset P/R/F1；
- 辅助指标：entity-set F1、per-type F1、JSON syntax/structure valid rate、schema type legal rate、grounding rate、empty prediction rate、max-length hit rate；
- 系统指标：路由准确率、Oracle/routed F1、部署持久化字节、更新时间/显存/延迟。

**v1 Level 0：**

- TinyBERT：`huawei-noah/TinyBERT_General_4L_312D`，PEFT LoRA rank 8，target `query/value`，1 epoch，batch 64，学习率 \(2\times10^{-4}\)，BIO 头；
- LLaMA-3.2-1B 判别式：`q_proj/v_proj`，rank 8，3 epoch，batch 64，学习率 \(2\times10^{-4}\)，BF16 基座、FP32 分类头，BIO 头；清理 decoder tokenizer 首尾空白 offset。

### 3.3 v1 实验阶段

| 阶段 | 内容 |
|---|---|
| 0A | 训练前冻结 specs |
| 1 | 公共 span 数据、prompt、生成式、指标、训练、审计基础设施与 smoke |
| 2 | 独立 Prompt-free LoRA 基线 |
| 3 | 静态简化基线与离线合并基线 |
| 4 | 函数签名与兼容性信号 |
| 5 | 投影/残差消融 |
| 6 | 字典固化 |
| 7 | 持续场景流 |
| 8 | 多种子确认 |
| 9 | Top-k 置信度路由 |
| 10 | 历史数据敏感性 |
| 11 | 独立审计与最终表 |

v1 场景顺序：Order A = conll2003 → scierc → wnut17 → fewnerd；Order B 反向。种子 13/42/123。

### 3.4 v2 实验阶段

v2 run matrix 共 40 个正式 run：

| 阶段 | 内容 | run 数 |
|---|---|---:|
| Phase 2 | 独立 LoRA，4 场景 × 3 seeds | 12 |
| Phase 3 | sequential_shared、d002、kmerge、v1_coefficient、v1_fixed、v1_adaptive | 6 |
| Phase 4 | greedy_rank1、joint_rankr、block_sparse、isolation 诊断 | 4 |
| Phase 5 | select A/B 顺序 + single_global_dict、no_compat_gate、no_sparse_residual、no_isolation | 10 |
| Phase 6 | select seeds 42/123 | 2 |
| Phase 7 | routing、history_full、history_finite256、history_none | 4 |
| Phase 8 | audit_all、final_tables | 2 |

另有 25 个冻结后 test 评估计划（`specs/test_run_plan.json`）。

### 3.5 基线

主表基线记录包括：

- Joint Retraining；
- Independent LoRA；
- Sequential Shared LoRA；
- Shared LoRA + Scene LoRA；
- K-Merge++；
- MoLE-CIE；
- Prompt-free prototype/learned router + Independent LoRA；
- SCFC-LoRA / SCFC-Select。

扩展基线记录包括：

- CAST/Share；
- GoD-MoE；
- SEE；
- LoRA-LEGO/KnOTS；
- Task-Aware MoELoRA（Schema Prompt 单独条件）。

### 3.6 测试与审计协议

- v1：test 为冻结后的最终评估；独立审计；失败 run 保留，不删除目录；
- v2：test 只在 `specs/final_freeze.json` 写入后评估；run registry 追加写；module registry 锁定版本；audit 记录；
- v2 运行策略：严格串行、每 GPU 一个训练任务、GPU3 禁用、fresh output dir；
- 实际执行中记录过跨 GPU 并发与外部 SIGKILL，详见 4.5。

---

## 4. 实验结果

### 4.1 早期生成式 Schema-Prompt 实验（2026-11-01 至 2026-11-03）

该阶段使用 Schema-in-Prompt 的生成式 LoRA；指标为 `(entity text, entity type)` 去重集合的 entity-set F1，不是官方 span F1。

#### CoNLL2003 三 seed

| split | seed 13 | seed 42 | seed 123 | mean ± std |
|---|---:|---:|---:|---:|
| dev entity-set F1 | 0.94727 | 0.93964 | 0.93460 | 0.94050 ± 0.00638 |
| test entity-set F1 | 0.90420 | 0.90924 | 0.89901 | 0.90415 ± 0.00512 |

#### SciERC seed 13

| split | entity-set F1 |
|---|---:|
| dev | 0.63459 |
| test | 0.59854 |

记录：该阶段 Schema 在 Prompt 中，指标为 entity-set；与后续 Prompt-free exact-span 协议不同。

### 4.2 v1 Level 0 独立 LoRA 基线

#### TinyBERT，1 epoch，完整 train/test

| 场景 | train | test | 路由准确率 | Oracle F1 | Prompt-free F1 |
|---|---:|---:|---:|---:|---:|
| CoNLL2003 | 14,041 | 3,453 | 72.11% | 47.81% | 34.03% |
| SciERC | 1,861 | 551 | 98.37% | 0.00% | 0.00% |
| WNUT17 | 3,394 | 1,287 | 66.51% | 0.00% | 8.25% |
| Few-NERD | 131,767 | 37,648 | 84.44% | 57.96% | 53.83% |
| 宏平均 | — | — | — | 26.44% | 24.03% |

总体路由准确率 83.09%（35,678 / 42,939）。Oracle 微平均 P=53.05%、R=60.89%、F1=56.70%；Prompt-free 微平均 P=50.34%、R=53.80%、F1=52.01%；路由造成微平均 F1 下降 4.68 个百分点。

参数：四场景 LoRA/头合计约 731.8 KB；路由原型约 39.2 KB。各场景：CoNLL2003 177.9 KB、SciERC 183.0 KB、WNUT17 183.0 KB、Few-NERD 188.0 KB。

#### LLaMA-3.2-1B 判别式，3 epoch，BF16

| 场景 | Oracle F1 | Prompt-free F1 |
|---|---:|---:|
| CoNLL2003 | 64.54% | 38.06% |
| SciERC | 30.32% | 30.39% |
| WNUT17 | 27.01% | 21.23% |
| Few-NERD | 60.19% | 56.11% |
| 宏平均 | 45.52% | 36.45% |

总体路由准确率 87.78%（37,690 / 42,939）。Oracle 微平均 P=53.80%、R=67.04%、F1=59.69%；Prompt-free 微平均 P=48.67%、R=61.74%、F1=54.43%。

参数：四场景 LLaMA Adapter 合计约 14.15 MB；路由器约 236 KB；TinyBERT 对应约 0.73 MB Adapter、39 KB 路由器；LLaMA 基座约 2.47 GB。

### 4.3 v1 正式实验

#### Stage 2：独立 Prompt-free LoRA

CoNLL2003、SciERC、WNUT17 各 3 seeds 完成；Few-NERD 仅 seed 13 生成 `evaluation.json`。

| 场景 | seed | dev span F1 | test span F1 | train skipped |
|---|---:|---:|---:|---:|
| CoNLL2003 | 13 | 0.79868 | 0.78561 | 3 |
| CoNLL2003 | 42 | 0.81305 | 0.79429 | — |
| CoNLL2003 | 123 | 0.79171 | 0.77645 | — |
| SciERC | 13 | 0.38197 | 0.36338 | 0 |
| SciERC | 42 | 0.38020 | 0.37751 | — |
| SciERC | 123 | 0.35152 | 0.34234 | — |
| WNUT17 | 13 | 0.40979 | 0.22471 | 0 |
| WNUT17 | 42 | 0.29964 | 0.17817 | — |
| WNUT17 | 123 | 0.33805 | 0.19315 | — |
| Few-NERD | 13 | 0.72713 | 0.72802 | 319 |

Few-NERD seed 13：train 131,767，train_used 131,448，train_skipped 319；best epoch 3；epochs_run 4；train loss 0.05056；trainable parameters 851,968；total parameters 1,236,666,368；optimizer steps 65,724；部署持久化字节 3,417,252。Few-NERD seed 42/123 目录存在 checkpoint 与 `run_config.json`，未生成 `evaluation.json`。

三场景（CoNLL/SciERC/WNUT）汇总：

| 指标 | dev | test |
|---|---:|---:|
| macro span F1 mean ± std | 0.50718 ± 0.01999 | 0.44840 ± 0.01038 |
| micro span F1 mean ± std | 0.70919 ± 0.00979 | 0.63501 ± 0.01173 |

#### Stage 3：静态简化与离线合并基线

仅 `share_static` 与 `kmerge_static` 完成；`sequential_static`、`d002_static`、`d003_static` 缺失。

| 方法 | split / mode | micro span F1 | macro span F1 | 路由准确率 | 部署字节 |
|---|---|---:|---:|---:|---:|
| share_static | dev Oracle | 0.62710 | 0.24393 | — | 7,623,059 |
| share_static | dev routed | 0.58687 | 0.24394 | 0.85701 | — |
| share_static | test Oracle | 0.65037 | 0.24593 | — | — |
| share_static | test routed | 0.61187 | 0.24789 | 0.87862 | — |
| kmerge_static | dev Oracle | 0.37092 | 0.30545 | — | 13,761,314 |
| kmerge_static | dev routed | 0.35862 | 0.30090 | 0.96605 | — |
| kmerge_static | test Oracle | 0.38816 | 0.25085 | — | — |
| kmerge_static | test routed | 0.37470 | 0.24045 | 0.96094 | — |

test Oracle 分场景 span F1：

| 方法 | CoNLL2003 | SciERC | WNUT17 | Few-NERD |
|---|---:|---:|---:|---:|
| share_static | 0.30280 | 0.00000 | 0.00000 | 0.68100 |
| kmerge_static | 0.00000 | 0.36394 | 0.22700 | 0.41240 |

share_static 部署构成：共享基 7,340,032 bytes；场景系数 32,768 bytes；router 249,343 bytes；schema 916 bytes。
kmerge_static 部署构成：expert_0 10,226,688 bytes；expert_1 3,408,896 bytes；router 124,814 bytes；schema 916 bytes。

#### Stage 4：函数签名与兼容性

目录中存在 4 个 `pair_result.json`；进度文件记录 `pairs_complete=2`、`pairs_total=6`。

| 场景对 | Schema Jaccard | 原型余弦 | 参数投影误差 | 函数覆盖度 | 独立 dev F1 | 共享 dev F1 | ΔF1 | harmful_sharing | chosen η |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| conll2003–fewnerd | 0.00000 | 0.97215 | 0.99774 | 0.88135 | 0.72742 | 0.00664 | −0.72078 | true | 0.001 |
| conll2003–scierc | 0.00000 | 0.88896 | 0.99803 | 0.96516 | 0.37552 | 0.00000 | −0.37552 | true | 1e−6 |
| conll2003–wnut17 | 0.00000 | 0.94933 | 0.99643 | 0.94613 | 0.41012 | 0.02086 | −0.38926 | true | 1e−5 |
| scierc–wnut17 | 0.00000 | 0.86754 | 0.99592 | 0.94791 | 0.41012 | 0.00000 | −0.41012 | true | 0.001 |

#### Stage 5：投影/残差消融

`artifacts/scfc_goal_progress.json` 记录：

- seed 13，Order A；
- 场景 1 conll2003 dev F1 0.79888；
- SciERC coefficient-only F1 0.00000；
- SciERC fixed-rank F1 0.05451；
- SciERC adaptive F1 0.37552；
- SciERC decisions 128，accepted 0；
- SciERC fallback = true；
- 当前场景 wnut17；
- note：SciERC 残差候选全部被单独拒绝；低共享回退到完整临时 LoRA，目标由 fallback 达到。

`stage5_residual_ablation/seed13` 目录中仅存在 references 与部分逐模块 jsonl；未生成 `residual_ablation.json`。

#### Stage 6：字典固化

记录 `triggered: false`；未生成 `dictionary_consolidation.json`。

#### Stage 7：持续场景流

**Independent Order A / Order B**

stage records：

| stage | 新场景 | 新场景 dev F1 | 已见场景 dev F1 | forgetting | 路由准确率 | 部署字节 |
|---:|---|---:|---|---:|---:|---:|
| 0 | conll2003 | 0.79891 | conll 0.79891 | — | 1.00000 | 3,407,872 |
| 1 | scierc | 0.37552 | conll 0.79891; scierc 0.37552 | conll 0.0 | 0.99376 | 6,815,744 |
| 2 | wnut17 | 0.41012 | conll 0.79891; scierc 0.37552; wnut 0.41012 | conll 0.0; scierc 0.0 | 0.93538 | 10,223,616 |
| 3 | fewnerd | 0.72742 | 四场景同 final_dev_reference | 前三场景均 0.0 | 0.85701 | 13,631,488 |

final test，Oracle：

| 场景 | span F1 | entity-set F1 |
|---|---:|---:|
| conll2003 | 0.78617 | 0.89713 |
| scierc | 0.35764 | 0.58574 |
| wnut17 | 0.22011 | 0.48430 |
| fewnerd | 0.72750 | 0.76551 |
| macro | 0.52283 | 0.68318 |

final test，routed Top-1：route accuracy 0.87862；macro span F1 0.43792（Order A）/ 0.43797（Order B）；macro entity-set F1 0.54595 / 0.54606。分场景 routed span F1：conll 0.52181、scierc 0.35728、wnut 0.20347、fewnerd 0.66910。

部署：13,631,488 bytes；schema 916 bytes；总 13,632,404 bytes；training_seconds 0.0（复用 Stage 2 Adapter）。

**SCFC coefficient-only Order B**

stage records：

| stage | 新场景 | 新场景 dev F1 | 已见场景 dev F1 | forgetting | 路由准确率 | 部署字节 |
|---:|---|---:|---|---:|---:|---:|
| 0 | fewnerd | 0.72662 | fewnerd 0.72662 | — | 1.00000 | 3,411,968 |
| 1 | wnut17 | 0.05613 | fewnerd 0.72662; wnut 0.05613 | fewnerd 0.0 | 0.98291 | 3,411,968 |
| 2 | scierc | 0.00000 | fewnerd 0.72662; wnut 0.05613; scierc 0.0 | fewnerd 0.0; wnut 0.0 | 0.94520 | 3,411,968 |
| 3 | conll2003 | 0.00000 | fewnerd 0.72662; wnut 0.05613; scierc 0.0; conll 0.0 | 前三场景 0.0 | 0.85701 | 3,411,968 |

final test，Oracle：

| 场景 | span F1 | entity-set F1 |
|---|---:|---:|
| fewnerd | 0.72750 | 0.76559 |
| wnut17 | 0.00707 | 0.04547 |
| scierc | 0.00000 | 0.00000 |
| conll2003 | 0.00000 | 0.00019 |
| macro | 0.18366 | 0.20283 |

final test，routed Top-1：route accuracy 0.87862；macro span F1 0.19548；macro entity-set F1 0.21290。分场景 routed span F1：conll 0.0、fewnerd 0.6920、scierc 0.0、wnut 0.0899。

部署：3,411,968 bytes；schema 916 bytes；总 3,412,884 bytes；fallback_count 0；部署 Adapter 写出：fewnerd 1,712,528、wnut17 1,655,176、scierc 1,650,056、conll2003 1,666,448 bytes。

**K-Merge Order B（partial）**

| stage | 新场景 | 新场景 dev F1 | 已见场景 dev F1 | forgetting | 路由准确率 | 部署字节 |
|---:|---|---:|---|---:|---:|---:|
| 0 | fewnerd | 0.72742 | fewnerd 0.72742 | — | 1.0 | 3,408,896 |
| 1 | wnut17 | 0.41012 | fewnerd 0.72742; wnut 0.41012 | fewnerd 0.0 | 0.98291 | 6,817,792 |
| 2 | scierc | 0.00000 | fewnerd 0.44336; wnut 0.41012; scierc 0.0 | fewnerd 0.28406; wnut 0.0 | 0.98294 | 10,226,688 |
| 3 | conll2003 | 0.00000 | fewnerd 0.37282; wnut 0.41012; scierc 0.0; conll 0.0 | fewnerd 0.35460; wnut 0.0; scierc 0.0 | 0.96126 | 13,635,584 |

未生成 `evaluation.json` 与最终 test 汇总。

**Share Order B（partial）**

| stage | 新场景 | 新场景 dev F1 | 已见场景 dev F1 | forgetting | 路由准确率 | 部署字节 |
|---:|---|---:|---|---:|---:|---:|
| 0 | fewnerd | 0.72731 | fewnerd 0.72731 | — | 1.0 | 3,416,064 |
| 1 | wnut17 | 0.07669 | fewnerd 0.73087; wnut 0.07669 | fewnerd 0.0 | 0.98291 | 4,734,976 |
| 2 | scierc | 0.00000 | fewnerd 0.73025; wnut 0.08111; scierc 0.0 | fewnerd 0.00062; wnut 0.0 | 0.94520 | 6,053,888 |
| 3 | conll2003 | 0.28973 | fewnerd 0.68027; wnut 0.00567; scierc 0.0; conll 0.28973 | fewnerd 0.05060; wnut 0.07544; scierc 0.0 | 0.85701 | 7,372,800 |

未生成 `evaluation.json` 与最终 test 汇总。

其余 Stage 7 运行（sequential_stream、d002_stream、d003_stream、scfc_fixed_rank、scfc_adaptive、share/kmerge Order A 等）存在 aborted、GPU3 aborted、OOM failed 目录，未生成完整评估。

#### Stage 8–10

无结果文件；`stage8_multiseed` 目录存在但无完成 run；Stage 9 routing ablation、Stage 10 history sensitivity 未运行。

#### Stage 11

`final_summary.json` 记录：

- status: incomplete；
- phase_status：0A completed、1 completed、2–10 incomplete、11 completed；
- independent_test_mean_std: `{}`；
- scfc_adaptive_dev_test：四个场景 dev/test 均为 null；
- dictionary_consolidation_triggered: null；
- routing_selected: null；
- multiseed_methods: `[]`；
- history_conditions: `[]`；
- audits.stage2：9 条，matches 均为 true（CoNLL/SciERC/WNUT × 3 seeds）；
- audits.stage3: `[]`；
- audits.stage7: `[]`；
- registry_summary：runs 10、dependency_issues 0、reuse_issues 0。

汇总表状态：

| 文件 | 状态 |
|---|---|
| `independent_baseline.json` | incomplete；Few-NERD dev/test 为空 |
| `simplified_baselines.json` | 5 个方法均为 missing |
| `method_comparison.json` | 四个分组均为 `{}` |
| `compatibility_signal_comparison.json` | 空 |
| `residual_ablation.json` | missing |
| `routing_ablation.json` | missing |
| `dictionary_consolidation.json` | missing |
| `multiseed_table.json` | 空 |
| `history_sensitivity.json` | 空 |
| `limitations.json` | 有内容 |

### 4.4 v2 实验结果

#### Phase 0A / Phase 1

- specs 已冻结：`algorithm_spec.json`（v2-algorithm-1.0.0）、`data_spec.json`、`run_matrix.json`、`test_run_plan.json`、`test_informed_limitations.md`；
- 校准集 256 条；与训练数据重叠检查通过；
- `freeze_manifest.json` 记录哈希；
- CPU 测试：66 passed / 7 skipped；GPU 签名等价性测试此前记录 67 passed；
- Phase 1 SciERC smoke：16 个样本，1 个嵌套/重叠样本；审计 valid，无质量结论。

#### Phase 2：独立 LoRA，12/12 完成

所有 run 记录：零训练跳过、`train_used == train_samples`、dev/test 样本数与 normalized 文件一致、dev 审计 valid、无 test 预测。

| 场景 | seed 13 | seed 42 | seed 123 | mean ± std |
|---|---:|---:|---:|---:|
| conll2003 | 0.79804 | 0.73406 | 0.78422 | 0.77211 ± 0.03367 |
| scierc | 0.38197 | 0.38020 | 0.35152 | 0.37123 ± 0.01709 |
| wnut17 | 0.40979 | 0.29964 | 0.35669 | 0.35537 ± 0.05510 |
| fewnerd | 0.73894 | 0.74747 | 0.74382 | 0.74341 ± 0.00429 |

Few-NERD 训练记录：train 131,767；dev 18,824；test 37,648；seed13 best epoch 4；seed42 best epoch 3；seed123 best epoch 4，运行 6 epoch。

汇总文件：`artifacts/scfc_select_v2/audits/phase2/phase2_summary.json`。

#### Phase 3：6 个基线，完成 1 个

**K-Merge（`v2_p3_kmerge_A_s13`）完成，dev-only：**

| 场景 | dev span F1 |
|---|---:|
| conll2003 | 0.00000 |
| scierc | 0.37825 |
| wnut17 | 0.36416 |
| fewnerd | 0.34431 |

专家：

| 专家 | 成员 | 权重 | 字节 |
|---|---|---|---:|
| expert 0 | conll2003, fewnerd, wnut17 | 各 1/3 | 13,640,314 |
| expert 1 | scierc | 1.0 | 13,640,314 |

合并日志：

- conll2003 + fewnerd：prototype cosine 0.97215；
- 再与 wnut17：prototype cosine 0.94378。

部署：method_bytes 27,280,628；router_bytes 16,576；schema_bytes 916；deployment_total_bytes 27,298,120。

**Sequential Shared（partial，被 SIGKILL）：**

- CoNLL2003 阶段 epoch 1–6 dev F1：0.60468、0.71738、0.61676、0.77516、0.68482、0.73714；
- SciERC 阶段 epoch 1–5：macro 0.16160、0.20988、0.23976、0.21801、0.20403；micro 0.03657、0.04873、0.05599、0.05132、0.04829。

**D002（partial，被 SIGKILL）：**

- CoNLL2003 阶段 epoch 1–6 dev F1：0.63633、0.72306、0.72305、0.78215、0.75207、0.77365；
- SciERC 阶段 epoch 1：macro 0.51195，micro 0.63028。

**D003、v1_coefficient、v1_fixed、v1_adaptive：** 未完成；`v1_coefficient` 运行约 2 小时后被杀；`v1_fixed/v1_adaptive` 启动后被杀。

#### Phase 4–8

| 阶段 | 完成数 |
|---|---:|
| Phase 4 residual diagnostics | 0 / 4 |
| Phase 5 Select + ablations | 0 / 10 |
| Phase 6 multi-seed Select | 0 / 2 |
| Phase 7 routing/history | 0 / 4 |
| Phase 8 test evaluations | 0 / 64 |
| Phase 8 final tables | 不存在（`final/final_tables.json` 未生成） |

`scripts/v2/status.py` 输出：

```text
phase2 evaluations: 12 /12
phase2 valid audits: 12 /12
phase3 baselines: 1 /6
phase4 scene diagnostics: 0 /4
phase5 stream states: 0 /10
phase6 stream states: 0 /2
phase7 artifacts: 0 /4
phase8 test evals: 0 /64
final tables: False
```

#### 分析型信号（analysis-only，未参与决策）

`final/analysis_signals.json`：

- 标签集合：
  - conll2003: loc, misc, org, per；
  - scierc: Generic, Material, Method, Metric, OtherScientificTerm, Task；
  - wnut17: corporation, creative-work, group, location, person, product；
  - fewnerd: art, building, event, location, organization, other, person, product。
- 两两 Schema Jaccard：除 wnut17–fewnerd = 0.27273（交集 location/person/product）外，其余均为 0。
- 参数投影误差（以 conll2003 seed13 SVD atoms 为字典）：
  - conll2003 mean 0.00235，max 0.00241；
  - scierc mean 0.99606，max 0.99969；
  - wnut17 mean 0.99331，max 0.99922。
- 文件标注：descriptive，不用于分组或候选决策。

### 4.5 失败与中断记录

#### v1

| 阶段 | run | 原因 | 时间 |
|---|---|---|---|
| 3 | `stage3_kmerge_static_seed13` | `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!` | 2026-11-04 19:01:39 |
| 10 | `stage10_history_sensitivity_seed13` | `FileNotFoundError: /tmp/stage10_synth/teacher/conll2003.jsonl` | 2026-11-04 19:59:52 |
| 7 | `stage7_independent_orderA_seed13` | `TypeError: cannot unpack non-iterable SceneRouter object` | 2026-11-04 20:00:48 |
| 7 | `stage7_sequential_stream_orderA_seed13` | `FileNotFoundError: /tmp/stage7_synth/sequential_stream/stage0/conll2003.train.log` | 2026-11-04 20:01:01 |
| 7 | `stage7_d002_stream_orderA_seed13` | 同上 | 2026-11-04 20:01:13 |
| 7 | `stage7_d003_stream_orderA_seed13` | `TypeError: cannot unpack non-iterable SceneRouter object` | 2026-11-04 20:01:26 |
| 7 | `stage7_sequential_stream_orderA_seed13` | `FileNotFoundError`（`/tmp/stage7_synth2/...`） | 2026-11-04 20:02:05 |
| 7 | `stage7_d002_stream_orderA_seed13` | 同上 | 2026-11-04 20:02:19 |
| 7 | `stage7_d003_stream_orderA_seed13` | `FileNotFoundError: .../stage1/scierc.train.log` | 2026-11-04 20:02:36 |
| 7 | `stage7_sequential_stream_orderB_seed13` | CUDA OOM：GPU0 39.49 GiB，剩余 994 MiB | 2026-11-05 16:29:41 |
| 7 | `stage7_d003_stream_orderA_seed13` | CUDA OOM：GPU0 39.49 GiB，剩余 1.04 GiB | 2026-11-05 17:18:09 |
| 7 | `stage7_sequential_stream_orderB_seed13` | 早期 5-job GPU1 过载导致 OOM；保留 partial dir | — |
| 7 | `stage7_share_stream_orderA_seed13_restart2` | CUDA OOM：GPU0 39.49 GiB，剩余 31.69 MiB | 2026-11-06 10:06:18 |
| 5 | `stage5_residual_ablation_seed13_restart` | CUDA OOM：GPU0 39.49 GiB，剩余 11.69 MiB | 2026-11-06 10:06:18 |

v1 其他记录：

- GPU3 被用户指令排除；GPU3 上进程终止，partial 目录以 `_gpu3_aborted` 保留；
- Stage 5 在 GPU1 以 canonical path 重启；K-Merge/Share Order-A 评估以 `_restart2` 重启；
- v1 被标记为 `superseded_protocol_incomplete`，原因记录为：Phase 3/4/5/7 在 GPU 0/1/2 并发运行，存在不完整和暂停/恢复任务；CoNLL2003/Few-NERD 独立 Adapter 跳过超长训练样本；v1 结果不得进入 v2 正式表。

#### v2

| 事件 | 记录 |
|---|---|
| Phase 2 并发违规 | 空闲内存调度器短暂把轻量任务放到已运行 Few-NERD 的 GPU 上；相关进程终止，partial 目录归档到 `runs/phase2/_archived_concurrent_violation/`；无评估产物，排除 |
| Phase 3/4 SIGKILL | 2026-11-07 13:14–13:17，所有 Phase 3 训练/分析任务与刚启动的 Phase 4 任务被 `exit -9` 杀死；主机内存 312 GiB 可用，无 OOM 记录；partial 目录归档到 `runs/_archived_sigkill_20261107` |
| 重启 | 2026-11-07 13:23，Phase 3 以 canonical run id 重启；13:30 Phase 4 重启；此后无新输出 |
| 缓解措施 | `gpu_pool.Popen` 使用 `start_new_session=True`；pools 以 `setsid` 启动 |
| 当前状态 | 截至 2026-11-09，无 SCFC/v2 实验进程运行；最后文件时间 2026-11-07 13:30 |

### 4.6 当前产物状态

| 产物 | 状态 |
|---|---|
| `artifacts/final_scfc_lora_experiments/final_summary.json` | status incomplete；多数指标 null / 空 |
| `artifacts/scfc_select_v2/final/final_tables.json` | 不存在 |
| `artifacts/scfc_select_v2/final/analysis_signals.json` | 存在，analysis-only |
| `artifacts/scfc_select_v2/final/LIMITATIONS.md` | 存在 |
| v2 test evaluations | 0 / 64 |
| v2 Phase 5 Select | 0 / 10 |
| v2 Phase 4 diagnostics | 0 / 4 |
| v2 Phase 6 multi-seed | 0 / 2 |
| v2 Phase 7 routing/history | 0 / 4 |

---

## 5. 状态汇总

### v1

| 阶段 | 状态 |
|---|---|
| 0A 冻结 specs | 完成 |
| 1 基础设施与 smoke | 完成 |
| 2 独立 LoRA | 部分完成：CoNLL/SciERC/WNUT 各 3 seeds；Few-NERD 仅 seed13 有 evaluation |
| 3 静态/离线基线 | 部分完成：share_static、kmerge_static 完成；sequential/d002/d003 缺失 |
| 4 函数兼容性 | 部分完成：4 个 pair_result 文件；进度记录 2/6 |
| 5 残差消融 | 部分完成：仅有 progress 记录与部分中间文件；无汇总 json |
| 6 字典固化 | 未触发；无汇总 json |
| 7 持续场景流 | 部分完成：independent A/B、SCFC coefficient B 完整；K-Merge/Share B partial；其余 aborted/OOM/GPU3 |
| 8 多种子 | 无结果 |
| 9 路由消融 | 无结果 |
| 10 历史敏感性 | 无结果 |
| 11 审计与最终表 | 审计部分存在；最终表多数 missing/empty |

**v1 状态标记**：`superseded_protocol_incomplete`。

### v2

| 阶段 | 状态 |
|---|---|
| Phase 0A 协议冻结 | 完成 |
| Phase 1 基础设施/smoke | 完成 |
| Phase 2 独立 LoRA | 完成 12/12，审计 valid，dev-only |
| Phase 3 基线 | 完成 1/6（K-Merge）；Sequential/D002 partial；D003/v1_* 未完成 |
| Phase 4 残差诊断 | 0/4 |
| Phase 5 Select + 消融 | 0/10 |
| Phase 6 多种子 | 0/2 |
| Phase 7 路由/历史 | 0/4 |
| Phase 8 审计/最终表 | 0/64 test evaluations；final tables 未生成 |
| test 评估 | 未运行 |

---

**主要证据文件**

- `AGENT.md`
- `refine-logs/FINAL_PROPOSAL.md`
- `refine-logs/EXPERIMENT_PLAN.md`
- `refine-logs/EXPERIMENT_TRACKER.md`
- `artifacts/final_scfc_lora_experiments/final_summary.json`
- `artifacts/final_scfc_lora_experiments/independent_baseline.json`
- `artifacts/final_scfc_lora_experiments/stage3_static/seed13/{share_static,kmerge_static}/evaluation.json`
- `artifacts/final_scfc_lora_experiments/stage4_compatibility/seed13/pairs/*/pair_result.json`
- `artifacts/final_scfc_lora_experiments/stage7_scene_flow/*/*/seed13/evaluation.json` 与 `stage_records*.json`
- `artifacts/scfc_goal_progress.json`
- `artifacts/scfc_select_v2/PROGRESS.md`
- `artifacts/scfc_select_v2/specs/{algorithm_spec.json,data_spec.json,run_matrix.json,test_run_plan.json,test_informed_limitations.md}`
- `artifacts/scfc_select_v2/audits/phase2/phase2_summary.json`
- `artifacts/scfc_select_v2/runs/phase3/kmerge/seed13/orderA/baseline.json`
- `artifacts/scfc_select_v2/final/{analysis_signals.json,LIMITATIONS.md}`
- `data_repaired/{summary.json,validation.json,experiment_impact.json}`
- `papers/论文阅读总结报告.md`
- `papers/动态参数适应的多场景实体抽取报告.md`
