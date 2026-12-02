# Round 1 Refinement

## Problem Anchor

- **Bottom-line problem**：在场景与 Schema 绑定、给定新场景数据且业务上可访问历史数据的条件下，持续接入新实体抽取场景。
- **Must-solve bottleneck**：每个场景保存独立 LoRA 会导致参数和存储随场景增长；直接合并新 LoRA 又可能损伤旧场景准确率。
- **Non-goals**：暂不把未知 Schema 自动发现、关系/事件抽取、多模态任务和实验协议作为方法核心。
- **Constraints**：共享基座模型；新场景有一批同场景数据；旧场景数据业务上可访问；新增参数和长期管理成本需要受控。
- **Success condition**：新场景准确率达到业务要求，旧场景性能保持稳定，并且相比独立保存 LoRA 具有更低的边际参数成本。

## Anchor Check

- 原始瓶颈仍然是新场景接入时的参数增长与旧场景干扰。
- Schema/text 表示不再用于未知场景路由；Schema 只提供已知场景的参数支持先验。
- “重复残差提升”为低频的可选整理步骤，不是每次接入都必须执行的持续学习循环。

## Simplicity Check

- 主贡献收敛为：**功能兼容性约束下的共享低秩基和自适应残差分配**。
- 移除 pooled text encoder 作为核心模块。
- 将多项损失合并为一个“新场景损失 + 持久化成本”目标，并用旧场景保持作为约束。
- 固定字典和残差分配是主算法；共享基提升是可选的低频 consolidation。
- rank-1 原子只是参数存储原语，不再把原子、门控和语义路由包装成多个独立贡献。

## Revised Proposal

### Working Name

**Schema-Conditioned Functional-Compatibility LoRA（SCFC-LoRA）**。

名称只是当前讨论用标签，核心是机制，不依赖这个名称。

### Problem Formulation

每个场景 (s) 有一个给定 Schema (S_s) 和一批数据 (D_s)。冻结语言模型基座 (	heta_0)，已有参数状态为共享低秩字典 (D)、各场景代码 (C_i) 和必要残差 (R_i)。新场景需要得到 (C_s,R_s)，同时满足新场景抽取质量、旧场景保持和持久化成本要求。

### Persistent Parameter State

对每个被适配的线性层 (l)，维护共享 rank-1 原子：

\[
A_k^l=u_k^l(v_k^l)^\top,\quad k=1,\ldots,K.
\]

对每个原子固定规范：

\[
\lVert u_k^l\rVert_2=1,
\]

所有尺度放入场景系数，从而消除 LoRA 因子分解中的尺度不辨识。

场景 (s) 的更新为：

\[
\Delta W_s^l=
\underbrace{\sum_{k=1}^{K}c_{s,k}^l A_k^l}_{\text{shared dictionary component}}
+
\underbrace{R_s^l}_{\text{optional scene residual}}.
\]

残差使用最多 (r_{max}) 个 rank-1 分量，并带有可裁剪门控：

\[
R_s^l=\sum_{j=1}^{r_{\max}}\rho_{s,j}^l p_{s,j}^l(q_{s,j}^l)^\top.
\]

最终持久化状态包含：

- 一份共享字典 (D)；
- 每个场景的小型系数 (C_s)；
- 只有必要时保留的 (R_s)；
- Schema 标识、字典版本和残差版本元数据。

临时适配器不属于持久化状态。

### Schema-Conditioned Prior

由于 Schema 已知，场景表示只使用 Schema：

\[
z_s=\operatorname{Enc}_{schema}(S_s).
\]

共享原子附带轻量的 Schema key (q_k)。(z_s) 只用于：

- 为投影选择候选原子；
- 产生系数稀疏先验；
- 提供 Schema 结构上的共享提示。

它不负责识别未知场景，也不直接与 LoRA 矩阵相加。真正的共享判断由后面的函数兼容性和旧场景约束决定。

### Function-Space Compatibility

仅比较 LoRA 矩阵的 Frobenius 距离不够，因为不同的 LoRA 因子可能产生相近的模型行为。对场景 (s) 的校准输入集合 (mathcal{C}_s)，定义更新 (U) 的函数签名：

\[
\Phi_s(U)=operatorname{vec}\left(
 f_{\theta_0+U}(x)-f_{\theta_0}(x)
 \right)_{x\in\mathcal{C}_s}.
\]

其中 (f) 可以取抽取头的 token logits、span scores 或结构化输出的中间表示。由此定义函数空间距离：

\[
d_s(U,V)=\lVert\Phi_s(U)-\Phi_s(V)\rVert_2^2.
\]

所有三个步骤复用同一个函数兼容性对象：

1. 临时 LoRA 到共享字典的投影；
2. 场景残差的保留与裁剪；
3. 候选残差是否值得提升为共享原子。

这样“可共享”被定义为功能意义上的兼容，而不是参数矩阵相似。

### New-Scene Onboarding

#### Step 1：训练临时 LoRA

冻结基座和持久化字典，用新场景数据训练临时 LoRA (T_s)。它只用于估计新场景需要的模型更新，之后可以丢弃。

#### Step 2：函数空间投影

将共享原子在新场景上的函数签名组成字典：

\[
\Psi_s=[\Phi_s(A_1),\ldots,\Phi_s(A_K)].
\]

求解场景代码：

\[
C_s^*=\arg\min_C
\left\|\Phi_s(T_s)-\Psi_s C\right\|_2^2
+\eta\,\lVert W(z_s)C\rVert_1.
\]

(W(z_s)) 根据 Schema key 给出稀疏权重，使 Schema 相关原子更容易被选中，但不强行决定最终代码。

#### Step 3：形成候选残差

共享部分对应的模型更新为 (D C_s^*)，函数残差为：

\[
e_s=\Phi_s(T_s)-\Phi_s(D C_s^*).
\]

从 (T_s-D C_s^*) 中生成最多 (r_{max}) 个 rank-1 残差候选，并按函数签名而不是 A/B 因子本身排序。

#### Step 4：统一的成本约束分配

不为每个残差方向设置独立的启发式损失，而是求解统一问题：

\[
\min_{C_s,R_s}
\mathcal{L}_{new}(D C_s+R_s)
+\lambda\,\operatorname{Cost}_{inc}(C_s,R_s)
\]

满足旧场景保持约束：

\[
\mathcal{L}_{old,i}(D C_s+R_s;\,C_i,R_i)
\leq
\mathcal{L}_{old,i}^{previous}+\epsilon_i.
\]

其中持久化增量成本包括：

\[
\operatorname{Cost}_{inc}=
\operatorname{Bytes}(C_s)+
\operatorname{Bytes}(R_s)+
\operatorname{Bytes}(metadata_s).
\]

共享字典只有在发生版本更新时才计入一次版本增量成本。残差门控通过组稀疏或逐 rank 剪枝实现，最终保留能改善新场景函数表现且值得其持久化成本的方向。

#### Step 5：提交和回退

一次接入产生一个候选状态：

\[
\Theta_{candidate}=(D,C_{1:t},R_{1:t}).
\]

如果候选状态满足新场景要求和旧场景保持约束，则提交新版本；否则保留旧字典并只保存该场景的必要残差，或回退到完整临时 LoRA 作为最后的兼容性保护。

### Optional Shared-Basis Consolidation

共享基提升不是每个新场景接入的必经步骤。它只处理已经积累的残差：

1. 把不同场景残差映射到各自函数签名；
2. 在函数签名空间中寻找跨场景重复方向；
3. 将候选方向转换为规范化 rank-1 原子；
4. 在信任域内更新共享字典；
5. 重新拟合受影响场景的系数和残差；
6. 如果总持久化成本下降且旧场景约束保持，则提交新字典版本，否则回滚。

成熟原子冻结，候选原子单独维护；每个字典版本保留父版本指针，避免污染后无法恢复。受影响场景可以立即重拟合，也可以在下一次加载时懒更新，具体取决于业务对更新延迟的要求。

### Training and Inference Interfaces

基座模型始终冻结。方法的更新接口只需要：

- 给定 Schema (S_s)；
- 新场景批量数据 (D_s)；
- 当前共享字典和历史场景状态；
- 旧场景保持约束和持久化成本定义。

在线抽取时 Schema/场景已知：

1. 读取该场景的 (C_s) 和 (R_s)；
2. 组合共享字典和场景残差；
3. 注入冻结基座；
4. 按给定 Schema 输出实体结果。

因此，核心方法不需要额外的未知场景路由器。

### Failure Handling

- **参数投影好但功能不兼容**：函数签名误差大时保留残差，不强制共享。
- **残差接近完整 LoRA**：将该场景标记为低共享性，避免把完整场景 LoRA 伪装成共享成功。
- **共享字典污染**：只允许重复残差方向在信任域内提升，失败则回滚字典版本。
- **LoRA 因子不唯一**：所有原子归一化，并用函数签名判断兼容性。
- **状态成本被低估**：成本统计包含共享字典、场景代码、残差、Schema key、版本和 checkpoint。

### Novelty and Elegance

方法的中心不是增加更多专家，而是把新场景更新分解成三个有明确职责的对象：

```text
临时 LoRA
→ 函数空间投影到共享低秩字典
→ 场景系数
→ 只为功能上不可共享的部分保留残差
```

Schema 只提供可解释先验；功能兼容性决定最终共享结果；参数成本决定残差是否持久化；重复残差才有机会进入共享字典。这样可以把“场景相似”从直觉描述转化为可验证的参数分配机制。

## 当前不包含实验协议

本文只定义问题、参数状态、投影、残差分配、可选字典固化、训练接口和推理接口。数据划分、任务顺序、随机种子、基线、阈值和实验成功标准暂不固定。
