# Research Proposal: Schema-Conditioned Shared-Residual LoRA

## Problem Anchor

- **Bottom-line problem**：在场景与 Schema 绑定、给定新场景数据且业务上可访问历史数据的条件下，持续接入新实体抽取场景。
- **Must-solve bottleneck**：每个场景保存独立 LoRA 会导致参数和存储随场景增长；直接合并新 LoRA 又可能损伤旧场景准确率。
- **Non-goals**：暂不把未知 Schema 自动发现、关系/事件抽取、多模态任务和实验协议作为方法核心。
- **Constraints**：共享基座模型；新场景有一批同场景数据；旧场景数据业务上可访问；新增参数和长期管理成本需要受控。
- **Success condition**：新场景准确率达到业务要求，旧场景性能保持稳定，并且相比独立保存 LoRA 具有更低的边际参数成本。

## Technical Gap

现有工作分别研究共享低秩子空间、任务向量生成 LoRA、Adapter 槽位合并、共享/场景特定 LoRA 和持续信息抽取。尚未形成一个面向给定 Schema 的实体抽取参数分解：先判断新场景更新中有多少可以被共享基解释，再只为不可共享部分分配场景残差，并用新旧场景函数表现和参数字节共同约束分解。

仅用 Schema 或参数余弦相似度决定共享是不够的。参数相似不一定代表抽取行为兼容，Schema 相似也不一定代表更新方向相同。项目需要把“可共享性”定义为功能兼容性：共享后多个场景仍满足准确率要求，并且总参数更少。

## Method Thesis

对新场景先训练临时 LoRA，随后将其分解为共享低秩参数基上的场景系数和可选的最小场景残差；共享基的更新、残差秩和场景系数由 Schema 条件、参数投影和新旧场景损失共同决定。

## Contribution Focus

- **Dominant contribution**：Schema-conditioned shared/residual parameter allocation for continual multi-scenario IE。
- **Supporting contribution**：用功能兼容性而非单纯语义相似度决定场景是否共享参数。
- **Explicit non-contributions**：不主张自动发现未知 Schema，不主张无回放持续学习，不把四个动作本身作为主要创新。

## Proposed Method

### Complexity Budget

- 冻结共享语言模型基座。
- 共享参数基是全局唯一的低秩字典。
- 每个场景只保存少量系数和必要的残差低秩分量。
- 不增加独立的场景路由网络；Schema 已知，场景参数由 Schema 标识和场景状态直接访问。
- 场景向量用于条件化和参数选择，不与 LoRA 矩阵直接相加。

### System Overview

对每个被适配的 Transformer 线性层 (l)，维护 (K) 个共享 rank-1 原子：

\[
D^l_k=u^l_k(v^l_k)^\top,\quad k=1,\ldots,K.
\]

场景 (s) 的模型增量为：

\[
\Delta W^l_s=
\underbrace{\sum_{k=1}^{K}c^l_{s,k}D^l_k}_{\text{shared component}}
+
\underbrace{\sum_{j=1}^{r_s}\rho^l_{s,j}p^l_{s,j}(q^l_{s,j})^\top}_{\text{scene residual}}.
\]

因此，模型参数由三部分组成：

1. 只存储一次的共享低秩基 (D)；
2. 每个场景的低维系数 (C_s)；
3. 仅在必要时保存的场景残差 (R_s)。

### Scene Representation

由给定 Schema 和新场景样本构造场景表示：

\[
z_s=\operatorname{Enc}_{schema}(S_s)\oplus
\operatorname{Pool}(\operatorname{Enc}_{text}(D_s)).
\]

场景表示用于：

- 给共享原子产生候选支持集；
- 初始化或正则化场景系数；
- 判断候选残差是否可能被已有共享基解释。

它不直接替代 LoRA 参数，也不负责从原始输入猜测未知 Schema。

### New-Scene Onboarding

1. **临时适配**：冻结基座和历史参数，只用新场景数据训练临时 LoRA \(T_s\)。临时 LoRA 不是最终存储对象。
2. **共享投影**：将 \(T_s\) 投影到共享字典，求解场景系数 \(C_s\)：

\[
C_s^*=\arg\min_C\left\|T_s-D C\right\|_F^2+
\eta\,\Omega(C,z_s).
\]

其中 \(\Omega\) 使用场景表示产生稀疏或结构化先验。
3. **残差形成**：

\[
E_s=T_s-D C_s^*.
\]

对 \(E_s\) 做低秩分解，得到候选 residual rank 和残差方向。
4. **功能校验**：把“共享部分”和“共享部分 + 残差”分别作用于新场景及旧场景，估计共享误差和残差带来的实际收益。
5. **残差分配**：只保存能带来实际抽取收益的最小残差分量；如果共享部分已经足够，则场景只保存系数。
6. **共享基整合**：如果多个场景的残差方向反复出现，则将其提升为新的共享基方向，并重新拟合场景系数和残差；如果残差只属于单个场景，则保留在该场景。
7. **状态提交**：形成新的共享基、场景系数和残差状态；如果旧场景性能受到不可接受的影响，则回退共享基更新，保留场景残差。

### Adaptive Residual Allocation

残差不是由固定 rank 决定，而是由“功能收益—参数成本”共同决定。对每个候选残差 rank 分量，定义其边际价值：

\[
V_{s,j}=\frac{\Delta F1_{new}(s,j)
-\beta\,\Delta L_{old}(s,j)}{\operatorname{Bytes}(R_{s,j})}.
\]

残差分配可以通过带稀疏门控的最大 rank 训练实现：

\[
R_s=\sum_{j=1}^{r_{max}}\rho_{s,j}p_{s,j}q_{s,j}^{\top},
\]

并对 \(\rho_{s,j}\) 使用组稀疏正则，使不必要的方向被裁剪。这里的价值函数是方法接口，不预设具体阈值或实验协议。

### Shared-Basis Consolidation

共享基不应因为每个新场景而无限增长。共享基更新有两个来源：

- 新场景临时 LoRA 在现有基上出现稳定、可复用的残差方向；
- 多个场景残差在参数空间或函数行为上反复出现。

候选方向先经过正交化和重要性评估，再进入共享字典。提升后重新拟合旧场景系数，并用旧场景监督或旧模型输出约束共享基更新。唯一场景的特有方向不提升，避免把场景噪声写入全局基。

### Training Objective

基座冻结。对新场景更新共享基、当前场景系数和当前场景残差时，使用：

\[
\mathcal{L}=
\mathcal{L}_{new}
+\beta\mathcal{L}_{old}
+\gamma\mathcal{L}_{proj}
+\lambda_c\Omega(C_s,z_s)
+\lambda_r\sum_j|\rho_{s,j}|
+\lambda_D\|D-D_{old}\|_F^2.
\]

- \(\mathcal{L}_{new}\)：新场景 Schema 条件抽取损失；
- \(\mathcal{L}_{old}\)：旧场景监督损失或旧模型输出保持损失；
- \(\mathcal{L}_{proj}\)：临时 LoRA 与共享表示之间的投影/重构损失；
- \(\Omega\)：场景表示引导的系数稀疏或支持约束；
- 残差稀疏项：鼓励只保存必要的场景方向；
- 基础稳定项：避免共享基无边界漂移。

可以先采用交替优化：先拟合共享系数，再优化残差，再在旧场景约束下更新共享基。这样比同时训练所有场景参数更容易解释。

### Inference

Schema 已知时，推理不需要额外的未知场景路由器：

1. 根据 Schema/场景标识读取 (C_s) 和 (R_s)；
2. 将共享低秩基按 (C_s) 组合；
3. 叠加场景残差；
4. 将得到的 LoRA 增量注入冻结基座；
5. 按给定 Schema 输出实体结果。

如果未来需要处理多个相关 Schema，可以把 (z_s) 用于系数组合，但这不是当前方法的必要部分。

## Failure Modes and Diagnostics

- **共享投影误导**：参数空间投影误差小，但抽取 F1 下降。用函数级旧/新损失检查，而不是只看矩阵误差。
- **残差过大**：新场景几乎无法共享。保留独立残差，同时检查是否应扩展共享基。
- **共享基污染**：一个场景的特殊模式被写入全局基。只允许跨场景重复出现且能降低总成本的方向晋升。
- **系数不可解释**：不同场景使用近似系数但行为不同。增加 Schema 条件和行为验证，不能只依赖向量相似度。
- **LoRA 分解不唯一**：使用 SVD 规范化、函数输出和最终 F1 共同判断，不把单个因子矩阵相似度当作充分证据。
- **成本节省被辅助状态抵消**：统计共享基、场景系数、残差、Schema 表示、路由状态和 checkpoint 的总成本。

## Novelty and Elegance Argument

现有工作分别覆盖共享低秩空间、任务向量生成 LoRA、Adapter 槽位合并、共享/场景特定 LoRA 和持续 IE。当前方法的最小差异不是“再增加一个专家”，而是把给定 Schema 的新场景更新表示为：

```text
临时 LoRA
→ 共享低秩基投影
→ 场景系数
→ 只为功能上必要的部分分配残差
→ 将重复残差提升为共享基
```

因此，方法的中心对象是“功能兼容性驱动的参数分解与残差分配”。如果最终只使用固定相似度和固定 rank，这个差异会变薄；必须保留投影、功能校验和自适应残差这三个机制之间的因果关系。

## 当前不包含实验协议

本文只具体化方法接口、参数表示、训练目标和状态更新逻辑。数据划分、任务顺序、随机种子、基线、阈值和实验成功标准暂不固定。
