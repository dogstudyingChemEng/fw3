# Round 2 Refinement

## Problem Anchor

- **Bottom-line problem**：在场景与 Schema 绑定、给定新场景数据且业务上可访问历史数据的条件下，持续接入新实体抽取场景。
- **Must-solve bottleneck**：每个场景保存独立 LoRA 会导致参数和存储随场景增长；直接合并新 LoRA 又可能损伤旧场景准确率。
- **Non-goals**：暂不把未知 Schema 自动发现、关系/事件抽取、多模态任务和实验协议作为方法核心。
- **Constraints**：共享基座模型；新场景有一批同场景数据；旧场景数据业务上可访问；新增参数和长期管理成本需要受控。
- **Success condition**：新场景准确率达到业务要求，旧场景性能保持稳定，并且相比独立保存 LoRA 具有更低的边际参数成本。

## Anchor and Simplicity Check

方法解决已知 Schema 场景的增量接入、模型自路由、旧场景保持和参数成本问题。Schema 由系统预先登记，用于标签集合和输出解析，不作为模型输入；模型需要从原始文本中预测场景 ID。主参数状态包括共享字典、场景代码、场景残差和轻量路由状态。字典固化是低频的可选维护操作。

## Final Method Design

### 1. Parameter State

冻结语言模型基座 $\theta_0$。把所有适配层的 LoRA 参数展平到一个带层标签的参数空间中。一个共享原子 $d_a$ 只在一个适配层非零，但在全局参数向量中有明确位置：

\[
\mathcal D=\{d_a\}_{a=1}^{K},\qquad
\Delta_s=\sum_{a=1}^{K}c_{s,a}d_a+r_s.
\]

每个原子由两个单位范数向量组成：

\[
d_a=u_av_a^\top,\quad \lVert u_a\rVert_2=\lVert v_a\rVert_2=1,
\]

并固定符号规范；所有尺度和符号放入 (c_{s,a})。因此不同 LoRA 因子分解不会产生虚假的相似度。

场景 $s$ 的持久化状态是：

\[
\Theta_s=(C_s,R_s,m_s,v_s),
\]

其中 $C_s$ 是共享原子系数，$R_s$ 是必要的低秩残差，$m_s$ 是 Schema 和残差元数据，$v_s$ 是所依赖的字典版本。

### 2. External Scene Configuration

每个场景预先登记一个固定 Schema。Schema 不拼接到文本、不作为 Prompt 输入，也不由模型在线预测。它只负责：

- 确定该场景的实体类型集合；
- 确定训练标签和输出解析方式；
- 绑定场景 ID 与其参数状态。

SCFC-LoRA 的参数共享判断不读取 Schema 文本表示，而是根据新场景数据训练得到的临时 LoRA、共同函数响应和旧场景约束完成。

如果需要额外的场景描述，只能从新场景原始文本或临时 LoRA 中构造数据驱动表示；该表示只用于接入期分析，不进入在线抽取 Prompt。

### 3. Prompt-Free Scene Router

场景路由器只读取原始文本，不读取 Schema Prompt。对输入文本 $x$，冻结基座产生文本表示 $h(x)$。每个已登记场景保存一个由其训练数据形成的场景 key $k_s$，路由分布为：

\[
p(s\mid x)=\operatorname{softmax}_s\left(\frac{\operatorname{sim}(h(x),k_s)}{\tau_r}\right).
\]

场景 key 可以由场景训练样本的表示原型初始化，并用新旧场景数据进行轻量校准。路由器不使用 Schema 文本，也不改变共享 LoRA 字典的参数分解。新场景接入时，除了得到 $C_s,R_s$，还要加入场景 key，并更新路由器的场景注册状态；旧场景 key 通过冻结、原型保持或路由蒸馏保护。

推理时，系统先由 $p(s\mid x)$ 选择 Top-1 或 Top-k 候选场景，再读取候选场景的参数状态和外部 Schema 配置。Top-k 候选各自使用自己的抽取状态和 Schema 解析器，最终按路由置信度与抽取置信度选择输出，避免把不同 Schema 的标签直接混合。

路由模块的持久化成本包括场景 key、投影头（如果使用）和路由校准状态。

### 3. Linear Functional Signature

为解决参数空间和函数空间不一致，定义一个固定的、跨场景共享的 hidden-state/Jacobian 签名空间。取一组 Schema 无关的校准文本 $\mathcal C^\star$，在基座模型的固定 hidden-state 位置计算更新的线性响应：

\[
\Phi_\star(U)=
\operatorname{vec}\left[
J_x\operatorname{vec}(U)
\right]_{x\in\mathcal C^\star},
\]

其中 $J_x$ 是基座模型在指定适配层的输出 Jacobian。$\Phi_\star$ 是用于投影和跨场景比较的线性代理，并不等价于完整的非线性模型行为；业务正确性仍由真实的 $\mathcal L_{new}$ 和旧场景约束保证。由于 $\Phi_\star$ 是线性的：

\[
\Phi_\star\left(\sum_a c_ad_a\right)=
\sum_a c_a\Phi_\star(d_a).
\]

新场景的抽取质量仍然用真实模型输出和给定 Schema 计算；函数签名只负责参数投影、跨场景残差比较和字典固化。这样不会把不同场景的标签空间直接拼接到一起。

### 4. Ephemeral Candidate and Projection

新场景数据先训练临时 LoRA $T_s$。临时 LoRA 是估计工具，不是默认持久化状态。

在共享签名空间中建立字典：

\[
\Psi_\star=
[\Phi_\star(d_1),\ldots,\Phi_\star(d_K)].
\]

用稀疏函数投影：

\[
C_s^*=\arg\min_C
\left\|\Phi_\star(T_s)-\Psi_\star C\right\|_2^2
+\eta\lVert C\rVert_1.
\]

投影残差为：

\[
e_s=\Phi_\star(T_s)-\Psi_\star C_s^*.
\]

再把 $T_s-\sum_a c_{s,a}^*d_a$ 分解为一组候选 rank-1 残差方向。残差方向的排序和比较在 $\Phi_\star$ 空间完成，而不是比较 LoRA A/B 因子。

### 5. Unified Accuracy-Cost Allocation

新场景的最终参数分配解定义为：

\[
\min_{C_s,R_s}
\mathcal L_{new}(\theta_0+\Delta_s;S_s,D_s)
+\lambda\,\operatorname{Cost}_{inc}(C_s,R_s)
\]

满足：

\[
\mathcal L_{new}\leq \tau_s,
\]

以及对任何被共享字典更新影响的旧场景 $i$：

\[
\mathcal L_{old,i}(\theta_0+\Delta_i';S_i,D_i)
\leq
\mathcal L_{old,i}^{previous}+\epsilon_i.
\]

$\tau_s$ 和 $\epsilon_i$ 是业务目标的符号化接口，不在方法定义中固定具体值。

如果共享字典在本次接入中保持不变，则旧场景的 (C_i,R_i) 不变，旧场景约束自动满足；约束只在字典固化或受影响代码重拟合时生效。

残差使用门控 rank-1 分量，但门控只是上述成本约束的实现方式：不满足新场景目标的分量继续保留，无法带来足够函数收益的分量被裁剪。完整残差 LoRA 可以作为低共享性场景的持久化例外状态，但其完整字节成本必须计入。

### 6. Persistent Cost and Lifecycle

持久化状态在字典版本 $v$ 下的成本定义为：

\[
\operatorname{Cost}(\Theta^v)=
\operatorname{Bytes}(D^v)
+\sum_i[\operatorname{Bytes}(C_i^v)+
\operatorname{Bytes}(R_i^v)+
\operatorname{Bytes}(m_i^v)]
+\operatorname{Bytes}(index^v)
+\operatorname{Bytes}(snapshot^v).
\]

核心论文主张可以只使用持久化字节成本；版本数量、重拟合次数和更新时间作为单独的管理成本，不与参数字节混在一起。对普通新场景接入，增量成本是新状态相对当前状态的差值；对共享基固化，必须比较全局成本差：\(\operatorname{Cost}(\Theta^{v+1}_{candidate})-\operatorname{Cost}(\Theta^v_{current})\)，因为新原子、所有场景代码变化、残差删除和版本快照会共同影响总成本。

### 7. Optional Basis Consolidation

固定字典是默认接入路径。只有当多个已接受场景残差在共同签名空间中出现重复方向时，才触发低频固化：

1. 在 $\Phi_\star$ 空间比较不同场景残差签名；
2. 选出可被多个场景复用的候选方向；
3. 在共同 \Phi_\star 度量下，对受影响场景残差做联合 rank-1 拟合并规范化；
4. 创建候选字典版本 (D^{v+1})，且更新幅度受 trust region 约束；
5. 只对受影响场景重新拟合 $C_i\prime,R_i\prime$；
6. 只有在新场景目标、旧场景约束和总持久化成本同时满足时才提交；
7. 提交后保留父版本，直到所有仍引用该版本的场景迁移完成，再执行版本垃圾回收。

如果固化失败，继续使用 $D^v$ 和原有残差；失败不会污染正在服务的版本。

### 8. Inference

Schema/场景配置在系统注册表中已知，但模型不接收 Schema Prompt。推理流程是：

1. 对原始文本计算场景路由分布 (p(s\mid x))；
2. 选择 Top-1 或 Top-k 候选场景；
3. 读取候选场景对应的字典版本、(C_s)、(R_s) 和外部 Schema 配置；
4. 组合 \(\Delta_s=\sum_a c_{s,a}d_a^{v_s}+r_s\) 并注入冻结基座；
5. 由候选场景自己的抽取头或输出解析器生成实体结果；
6. 依据路由置信度和抽取置信度选择最终结果。

因此，旧场景和新场景都必须经过同一个文本路由入口；Schema 只负责场景对应的标签和输出解析。

### 9. Failure Handling

- 路由置信度低或 Top-1 不稳定：保留 Top-k 候选，分别执行候选场景抽取，再按联合置信度选择结果。
- 新场景路由覆盖旧场景：保护旧场景 key，并使用旧场景路由保持约束更新路由状态。
- 投影误差小但新场景抽取不达标：增加残差，不强行共享。
- 需要接近完整 LoRA 的残差：标记为低共享性并按完整状态成本管理。
- 固化导致旧场景退化：回滚到父字典版本。
- 版本数量过多：迁移完成后回收父版本，避免版本成本无限增长。
- 因子分解不一致：使用双因子单位范数和固定符号规范。

## Novelty Boundary

方法的中心贡献是：在场景和 Schema 由外部配置固定的多场景实体抽取中，以共同函数响应空间定义参数兼容性，用共享低秩字典表达可复用更新，用场景系数表达廉价差异，并仅为未被共享基解释且能满足新场景目标的部分持久化残差。Schema 只负责标签和输出解析；Prompt-free 场景路由、函数兼容性驱动的共享/残差分解和成本分配共同构成完整系统机制。rank-1 原子和版本维护是实现接口，不单独构成贡献。

## 当前不包含实验协议

本文只定义方法接口、状态、投影、成本、生命周期和推理过程。数据划分、任务顺序、随机种子、基线、阈值数值和实验成功标准暂不固定。

## Implementation Fallback Ladder

为保证工程流程始终可运行，SCFC-LoRA 使用可切换的参数存储接口。新机制失败时，只关闭上层功能，不需要重写数据、训练和推理流程。

### Level 0：独立场景 LoRA

令共享字典为空，直接保存每个场景的完整 LoRA：

\[
\Delta_s=R_s.
\]

这对应最直接的场景专家方案，用于验证数据、Schema、训练和 JSON 抽取链路。

### Level 1：共享参数 + 场景参数

维护一个固定共享 LoRA，再为每个场景保留固定 rank 的场景 LoRA：

\[
\Delta_s=\Delta_{shared}+R_s.
\]

这对应已有共享/场景特定 Adapter 方法，作为比独立 LoRA 更紧凑的退化版本。

### Level 2：固定共享低秩基 + 固定场景系数

启用共享字典和场景系数，但暂时关闭函数空间投影和自适应秩：

\[
\Delta_s=\sum_a c_{s,a}d_a+R_s,
\quad \operatorname{rank}(R_s)=r_{fixed}.
\]

系数可以通过参数空间最小二乘或简单 SVD 得到。这一层用于验证共享基的数据结构和部署接口。

### Level 3：LoRA 合并退化版本

关闭共享系数和残差分解，使用固定的 LoRA 合并策略，例如相似度选择、加权合并、SVD 对齐或 K-Merge 风格的槽位管理。这样可以复现合并类方法的基本流程。

### Level 4：完整 SCFC-LoRA

逐步打开：

1. 共同线性函数响应投影；
2. 稀疏场景系数；
3. 受新场景目标和旧场景约束的自适应残差；
4. 低频共享基固化和版本回滚。

任意一级出现不稳定，都可以退回上一级，保持相同的数据接口、模型接口和评测入口。

该回退层级不是实验协议，而是实现上的容错结构。它保证新方法的研究过程不会阻塞基础训练、推理和已知论文方法的复现。
