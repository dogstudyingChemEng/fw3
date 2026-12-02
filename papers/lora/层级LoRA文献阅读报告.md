# 层级 LoRA 文献阅读报告

> **范围**：`papers/lora/` 下 13 篇新下载文献（2026-11-15 下载并精读）。
> **目的**：评估"父 LoRA 适配 broad capability（如数学推理），子 LoRA 在其后进一步适配子域（如代数、几何）"这一层级多任务思路的可行性、先行工作与创新空间，并为 SCFC-LoRA（共享 rank-1 字典 + 场景系数 + 按需残差）提供设计依据。
> **配套**：可行性总判断见此前对话；本报告给出逐篇证据、横向比较与落地建议。原有 23 篇本地文献见 [论文阅读总结报告.md](file:///home/kanghouyu/work/first_work_v3/papers/论文阅读总结报告.md)。

---

## 0. 摘要与核心结论

1. **思路可行，但已被直接先行**。MAD-X（EMNLP 2020）的"语言 adapter → 任务 adapter"堆叠就是"父模块冻结、子模块在其输出上残差学习"的真层级；TreeLoRA（ICML 2025）用梯度相似度自动建树 + bandit 选支，是"树状 LoRA"的最直接 precedent。单纯提出"层级/树状 LoRA"不构成创新。
2. **必须区分两种"层级"**：
   - **真层级（条件式/残差式）**：子模块在冻结父模块的输出上训练，学到的是父模块未覆盖的残差。MAD-X、TreeLoRA 的残差梯度正则属此类。
   - **假层级（事后求和/合并）**：各 LoRA 独立训练后再相加或合并。LoRAHub、LoRA Soups、LoRA-LEGO 属此类。**MASA §3.6 证明：求和聚合下 multi-A 功能等价于单个 A_sum=ΣAᵢ**，即事后相加的"层级"在表达力上退化为一个更高 rank 的平坦 LoRA，收益只能来自优化动力学，而非信息上限提升。
3. **创新空间在"树怎么决定"与"子 rank 怎么分配"**，而非"有没有树"。TreeLoRA 用梯度相似度（功能信号）而非语义分类建树，这与 SCFC 的"功能响应空间投影"论题一致；SCFC 可进一步用 F1/byte 门控按需分配子残差 rank，这是 TreeLoRA 未做的。
4. **共享–私有因子分解是层级思路的"平坦化近亲"**。HydraLoRA、MTL-LoRA、MoSLD、FedSA-LoRA 一致发现"A 学通用、B 学特定"，并共享 A、私有 B；MASA 反过来批评"单 A 瓶颈"、主张 multi-A + 跨层共享。SCFC 的共享字典更接近 multi-A，但须正视 MASA 的求和等价性警告。
5. **LoRA-LEGO 的 MSU（rank 级最小语义单元）与 SCFC 的 rank-1 字典直接同构**；LoRA Soups 的 CAT 逐层可学系数与 SCFC 的场景系数 c_{s,a} 同构。这两篇是 SCFC 设计最可借鉴的组合类文献。

---

## 1. 文献分组总览

| # | 论文 | 发表 | 结构类型 | 共享粒度 | 路由/选择 | 训练范式 | 真层级? |
|---|------|------|----------|----------|-----------|----------|---------|
| 1 | TreeLoRA | ICML 2025 | 梯度相似度树 | 节点 adapter | bandit LCB 选支 | 持续学习 + 残差梯度正则 | 软条件式 |
| 2 | MAD-X | EMNLP 2020 | 语言→任务堆叠 | 语言 adapter | 换语言 adapter 即迁移 | MLM 预训练 + 下游冻结父 | **真条件式** |
| 3 | HydraLoRA | arXiv 2024 | 单 A 多 B | A 全共享 | softmax 门控 | 联合多任务 | 否（平坦混合） |
| 4 | MTL-LoRA | AAAI 2025 | 共享 A + Λ_t + 多 B | A 共享，B 组共享 | 任务权重 w_t | 联合多任务 | 否 |
| 5 | MoSLD | COLING 2025 | 共享 A + 专家 B + dropout | 层内 A 共享 | top-2 门控 + 负载均衡 | 联合多任务 | 否 |
| 6 | FedSA-LoRA | ICLR 2025 | 共享 A / 私有 B | 联邦聚合 A | 无（客户端私有 B） | 联邦个性化 | 否（分布式共享） |
| 7 | MASA | arXiv 2026 | multi-A 单 B + 跨层共享 | A 组跨层共享 | 求和（无门控） | 联合多任务 | 否 |
| 8 | LoRAHub | COLM 2024 | 事后线性合并 | 无（独立训练） | CMA-ES 学全局 w | 无梯度组合 | 否（事后） |
| 9 | LoRA Soups | COLING 2025 | 事后拼接 CAT | 无（独立训练） | 逐层可学 α | 冻结技能 + 学系数 | 否（事后） |
| 10 | LoRA-LEGO | arXiv 2024 | rank 级聚类重组 | MSU 聚类 | 无（合并为单 LoRA） | 无训练合并 | 否（事后） |
| 11 | MoELoRA | arXiv 2024 | 多 LoRA 专家 MoE | 无 | top-k + 对比损失 | 联合多任务 | 否 |
| 12 | Self-MoE | arXiv 2024 | 自特化专家 + 路由 | 基座共享 | 自优化线性路由 | 自生成数据 + 冻结专家 | 否 |
| 13 | PECFT Survey | arXiv 2026 | 综述 | — | — | — | 背景 |

---

## 2. 第一组：直接层级与树结构

### 2.1 TreeLoRA — Efficient Continual Learning via Gradient-Similarity Tree

- **基本信息**：Qian, Xu, Zhang, Zhao, Zhou（南京大学 LAMDA）；ICML 2025（PMLR 267）；arXiv 2506.10355v2（2026-06）；代码 github.com/ZinYY/TreeLoRA。
- **本地 PDF**：[2506.10355.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2506.10355.pdf)

**核心机制**

| 组件 | 公式/做法 | 作用 |
|------|-----------|------|
| 梯度相似度建树 | 节点 N_j = max{N : ‖g_i − g_i'‖₁ ≤ δ}，δ 取中位数自动阈值 | 按**功能信号**（梯度）而非语义标签分组任务，K-D tree 启发 |
| Bandit 选支 | LCB（Lower Confidence Bound）选分支，每轮仅 1 次梯度查询 | 测试时无 task ID，regret 从 O(√N) 降到 O(√log N) |
| 残差梯度稀疏更新 | w ← w − α·S[∇ℓ] − λ·∇ℓ_reg，ℓ_reg = ‖ĝ_n − ĝ_k‖₁ | 鼓励新 adapter 的梯度是父节点的**残差**，软条件式层级 |
| 存储预算 | 超预算时合并最近 adapter；树深 ViT=5 / LLM=64 | 控制持续学习存储膨胀 |

**关键结果**

- **ViT / Split CIFAR-100**：ACC **88.54±0.05**，BWT 4.37，214s；HiDeLoRA 88.46 / 692s（**3.2× 加速**）；EWC 84.79 / 4091s；SeqLoRA 10.35 / BWT 97.62（灾难遗忘）。ImageNet-R 71.94（HiDeLoRA 72.28 略高）；CUB-200 73.66 最佳；2 epochs 即 87.73 / 23s。
- **TRACE / Mistral-7B-Instruct-v0.3**：OP **54.77±1.1**，BWT **3.77±0.4**，510s；O-LoRA 52.02 / 8.13 / 1302s；EWC 52.45 / 5.98 / 52739s；HiDeLoRA 51.81；SeqLoRA 46.94 / 11.41。
- **LLaMA-2-7B-Chat**：OP 43.52 / BWT 3.46（O-LoRA 42.78 / 7.16）。
- **LLaMA-3.2-1B-Instruct**：OP **36.14±0.7**（O-LoRA 32.94，HiDeLoRA 33.73）——与 SCFC 基座同型号，可直接对标。
- **Gemma-2B-it**：OP 33.41（O-LoRA 33.73 略高，但 BWT 8.50 vs 12.36，271s vs 592s）。
- **消融**：51.92 → 54.03（+残差惩罚）→ 54.77（+LCB）。
- TRACE 任务：C-STANCE、FOMC、MeetingBank、20Minuten、Py150、NumGLUE-cm、ScienceQA。学到的树按梯度相似度分组，**不是**按语义域。

**与层级思路的关系 / 对 SCFC 的借鉴**

- 这是"树状 LoRA"最直接的先行工作，证明树结构 + 残差学习在持续学习下有效且高效。
- **关键启示**：TreeLoRA 刻意用梯度相似度（功能）而非语义分类建树——语义上同属"数学"的任务，梯度未必相容。这直接支持 SCFC 的"功能响应空间投影"论题：**树的划分应基于功能响应兼容性，而非人类语义分类**。
- SCFC 的差异化：TreeLoRA 的子节点 rank 固定、树由梯度阈值决定；SCFC 可用 **F1/byte 门控按需分配子残差 rank**，并把树决定与场景系数学习统一起来。

**局限**：面向持续学习（任务序列到达），非静态多任务；测试时选单支而非父+子叠加；梯度查询仍有开销；ImageNet-R 上略逊 HiDeLoRA。

---

### 2.2 MAD-X — An Adapter-Based Framework for Multi-Task Cross-Lingual Transfer

- **基本信息**：Pfeiffer, Vulić, Gurevych, Ruder；EMNLP 2020；arXiv 2005.00052。
- **本地 PDF**：[2005.00052.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2005.00052.pdf)

**核心机制**

| 组件 | 维度/公式 | 说明 |
|------|-----------|------|
| 语言 adapter | dim 384（reduction 2），MLM 训练 | 父模块，编码语言通用知识 |
| 任务 adapter | dim 48（reduction 16） | 子模块，**在冻结语言 adapter 输出上训练** |
| 堆叠公式 | TA_l(h_l, r_l) = U_l(ReLU(D_l(LA_l(h_l)))) + r_l | 残差接在 FFN 输出上（优于接语言 adapter 输出） |
| 可逆 adapter | NICE：o₁=F(e₂)+e₁，o₂=G(o₁)+e₂，dim 192 | 嵌入层语言适配，可逆 |
| 迁移方式 | 换语言 adapter，任务 adapter 不动 | 零样本跨语言迁移 |

**关键结果**（XLM-R Base；WikiANN NER 16 语 / XCOPA / XQuAD）

- 仅任务 adapter ≈ XLM-R 在**已见语言**上的表现，但在**未见语言**上失败。
- 加语言 adapter 后全面提升，**低资源/未见语言收益最大**（如阿拉伯语源→低资源目标）。
- 适用于 XLM-R Large、mBERT；MLM-TRG 是强基线但需逐语言全参微调，成本高。

**与层级思路的关系 / 对 SCFC 的借鉴**

- **这是用户设想的最直接历史 precedent**："数学推理大 LoRA（父）→ 代数/几何小 LoRA（子）"在结构上同构于"语言 adapter（父）→ 任务 adapter（子）"。
- 证明**真条件式层级**（子模块在冻结父模块输出上残差学习）确实能"充分利用参数"：父模块承载通用知识，子模块只学残差，故子模块可以很小（48 vs 384）。
- 对 SCFC：若采用条件式层级，子残差 R_s 应在冻结共享字典输出上训练，而非独立训练后相加——否则退化为假层级。

**局限**：2020 年工作，基座为 XLM-R/mBERT 而非现代 LLM；层级仅两层（语言→任务），未探索多层树；父模块需 MLM 预训练，成本不低。

---

## 3. 第二组：共享–私有因子分解

> 这组不是"父→子"层级，而是"共享通用因子 + 私有特定因子"的平坦分解。它们是层级思路的"近亲"：把通用知识压进共享组件、把特定知识留给私有组件，与"父 LoRA 承载通用、子 LoRA 承载残差"动机一致，但结构上是并行混合而非串行堆叠。

### 3.1 HydraLoRA — An Asymmetric LoRA Architecture for Efficient Fine-Tuning

- **基本信息**：Tian, Shi, Li, Guo, Xu（澳门大学 / UT Austin / 剑桥）；arXiv 2404.19245v2。
- **本地 PDF**：[2404.19245.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2404.19245.pdf)

**核心机制**

- **观察 I**：同等参数下，多个小头 > 单个大 LoRA。
- **观察 II**：A 矩阵收敛（Kaiming 初始化，学通用知识），B 矩阵发散（零初始化，学任务特定知识），t-SNE 证实。
- **架构**：y = W₀x + Σᵢ ωᵢ Eᵢ A x；ωᵢ = softmax(W_gᵀ x)，W_g ∈ R^{r×N}；**共享 A + N 个 B 头 + softmax 路由**。推理时加权合并 B，无额外延迟。

**关键结果**（LLaMA2-7B）

| 方法 | 可训练参数 | MMLU | Medical | Law | HumanEval P@1 | GSM8K |
|------|-----------|------|---------|-----|---------------|-------|
| LoRA r8 | 0.062% | 43.22 | 41.59 | 37.85 | 15.67 | 18.24 |
| LoRA-Split 4×8 | 0.248% | 46.94 | 45.28 | 41.35 | 18.20 | 21.92 |
| **HydraLoRA r8 (#B̄=3)** | **0.124%** | **47.22** | **45.71** | **42.18** | **18.31** | **22.27** |

- **BBH 3-shot 7B**：Base 31.6 / LoRA 36.8 / LoraHub 39.7（1.240%，20/20 推理）/ LoRA MoE 40.3（2.976%）/ **HydraLoRA 41.5（0.341%，1/10 推理）**；13B 44.1。
- 数据：dolly-15k、ChatDoctor、Lawyer-Instruct+US-Terms、GSM8K、CodeAlpaca、Flanv2。

**与层级思路的关系 / 对 SCFC 的借鉴**

- "A 通用 / B 特定"的不对称发现，为"共享通用组件 + 私有特定组件"提供了经验依据。SCFC 的共享字典 ≈ A（通用），场景残差 ≈ B（特定）。
- 但 HydraLoRA 是**单 A 多 B**，MASA（§3.5）批评其单 A 瓶颈。SCFC 用**多原子字典**，结构上更接近 multi-A，须注意求和等价性。

**局限**：单 A 可能成瓶颈；路由为 token 级 softmax，无显式任务结构；未探索层级/树。

---

### 3.2 MTL-LoRA — Low-Rank Adaptation for Multi-Task Learning

- **基本信息**：Yang, Muhtar, Shen 等（北大 + 微软）；AAAI 2025；arXiv 2410.09437v3；代码 github.com/pUmpKin-Co/MTL-LoRA。
- **本地 PDF**：[2410.09437.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2410.09437.pdf)

**核心机制**

- **动机**：LoRA 把不同任务投影到**同一个稠密低维空间** → 任务干扰（t-SNE Fig1）。
- **公式**：h_t = W x_t + (Σᵢ softmax(w_t/τ)ᵢ Bᵢ) Λ_t A x_t
  - 共享下投影 A；
  - **任务特定变换 Λ_t ∈ R^{r×r}**（对角 1 初始化 → 初始 ΔW=0），在低秩空间内隔离任务信息；
  - **多个上投影 Bᵢ**（n=2），任务特定权重 w_t ∈ R^n 经 softmax（温度 τ=0.8）加权 → 自适应信息共享。
- 设置：rank 64，α 16，n=2，τ=0.8。

**关键结果**

| 基准 | 基座 | MTL-LoRA | 对比 | 参数 |
|------|------|----------|------|------|
| GLUE 平均 | LLaMA2-7B | **0.8996** | FT 0.8879 / LoRA-MT 0.8887 / MultiLoRA 0.8791 / MoELoRA 0.8844 | 0.24% |
| 常识推理平均 | LLaMA2-7B | **82.1** | DoRA 80.5 / MoELoRA 78.3 / LoRA 77.6 / MultiLoRA 70.7 | 0.25% |
| Ads 14 任务 AUC | LLaMA2-7B | **0.8771** | MultiLoRA 0.8759 / MoELoRA 0.8755 / LoRA-MT 0.8722 | 0.24% vs 0.38% |
| 多模态平均 | VL-BART | **77.7** | DoRA 77.4 / LoRA 76.5 / FT 77.3 | 5.19% |

**与层级思路的关系 / 对 SCFC 的借鉴**

- Λ_t 是"低秩空间内的任务特定变换"，可视为 SCFC 场景系数 c_{s,a} 的矩阵化推广；多 B 加权 ≈ 多字典原子的场景化组合。
- 证明"共享下投影 + 任务特定中间变换 + 共享上投影组"能在低参数下超越全参微调。

**局限**：仍是平坦多任务（无父→子残差）；Λ_t 为 r×r 满矩阵，参数随 r² 增长；n=2 上投影的共享策略较粗。

---

### 3.3 MoSLD — Mixture-of-Shared-LoRA with Dropout

- **基本信息**：Zhao, Zeng, Shi, Zhou（BAAI）；COLING 2025 pp1647–1659。
- **本地 PDF**：[2025.coling-main.111.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2025.coling-main.111.pdf)

**核心机制**

- 每层**共享通用特征矩阵 A** + **每专家特定矩阵 B**：h_l = W₀x + (α/r) Σₖ Sₗᵏ(x) Aₗ B_{k,l} x。
- **对共享 A 施加 dropout**（p=0.1）：Mask ~ Bernoulli(p)，A' = Mask⊙A/(1−p)。原因：共享矩阵被所有专家更新，频率远高于私有 B → 优化不平衡/过拟合；dropout 抑制过度依赖。
- 负载均衡损失；专家数按层分组 8/6/4/2（层 1–8 / 9–16 / 17–24 / 25–32），top-K=2；LLaMA2-7B，r=8 α=16，仅 Q/V。

**关键结果**（6 常识数据集：OBQA、CSQA、Race、MCTest、ARC-e、ARC-c；3 次平均）

| 设置 | MoSLD | LoRA | MoLA | MixLoRA | FP-tuning | MoSL(无dropout) |
|------|-------|------|------|---------|-----------|-----------------|
| single | **70.20** | 69.57 | 67.59 | 68.57 | 67.24 | 69.16 |
| mixture | **71.56** | 69.15（↓0.42） | 70.00 | 69.95 | 70.38 | 70.88 |

- 普通 LoRA 在 mixture 下掉点（69.57→69.15），MoE 类方法更适合多任务；MoSLD 比 MoLA single +2.61 / mixture +1.56。
- 去掉 dropout（MoSL）：single −1.04 / mixture −0.68。
- 16× A100 40GB，10 epochs，lr 3e-4，batch 128。

**与层级思路的关系 / 对 SCFC 的借鉴**

- **共享矩阵更新频率不平衡**是 SCFC 共享字典必然面临的问题：字典原子被所有场景更新，场景残差只被本场景更新。MoSLD 的 dropout 是现成解法。
- 层分组专家数（浅层多、深层少）提示：不同层的功能多样性不同，SCFC 的字典规模/残差 rank 也可按层调整。

**局限**：单任务上 MoE 类方法对普通 LoRA 优势不大（集成复杂度致过拟合）；共享 A 仍是单矩阵。

---

### 3.4 FedSA-LoRA — Selective Aggregation for Low-Rank Adaptation in Federated Learning

- **基本信息**：Guo, Zeng, Wang, Fan, Wang, Qu（港大 / 斯坦福 / 中科院）；ICLR 2025；arXiv 2410.01463v3；代码 github.com/Pengxin-Guo/FedSA-LoRA。
- **本地 PDF**：[2410.01463.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2410.01463.pdf)

**核心机制**

- **Lemma 1**：A 学通用知识，B 学客户端特定知识。经验验证：RoBERTa-large / RTE / 3 客户端，A 跨客户端相似度高，B 随数据异构度增大而发散。
- **聚合误差**：mean(B)·mean(A) ≠ mean(BA)。FFA-LoRA 冻结 A（随机初始化）只聚合 B → 无误差但损害学习力。
- **FedSA**：A、B 均可训练，**仅 A 上传聚合，B 留本地** → 客户端 i 更新为 Bᵢ·mean(A)。属个性化联邦学习。
- 推广到 rsLoRA、VeRA（FedSA-VeRA：共享缩放向量 Ad，私有 Bb）。

**关键结果**（RoBERTa-large，GLUE，3 客户端 Dir(0.5)）

| 方法 | MNLI-m | RTE | 平均 |
|------|--------|-----|------|
| LoRA | 88.71 | 87.49 | 89.33 |
| FFA-LoRA | 88.83 | 86.08 | 89.39 |
| FedDPA-LoRA | 88.99 | 87.44 | 89.47 |
| **FedSA-LoRA** | **90.18** | **87.93** | **90.43** |

- FedSA-rsLoRA 90.52，FedSA-VeRA 88.45。
- 效率：RTE 达目标性能需 **91 轮 vs FFA 229 轮**；每轮 22s vs 20s（略高但总成本低）。

**与层级思路的关系 / 对 SCFC 的借鉴**

- 联邦场景是"共享通用 / 私有特定"的分布式版本，与层级思路动机一致：通用知识集中共享，特定知识分散私有。
- 对 SCFC：若未来做分布式/多设备场景适配，FedSA 的"只聚合通用因子"是现成范式；其聚合误差分析也提醒 SCFC 不要对独立训练的场景 LoRA 做简单平均。

**局限**：联邦设定，非层级堆叠；A/B 角色划分依赖经验观察，理论保证有限。

---

### 3.5 MASA — Rethinking the Representational Bottleneck in LoRA with Multi-A Shared Adaptation

- **基本信息**：Dong, Tang 等（华东师大 + 厦门大学）；arXiv 2510.06005v3（2026-03）。
- **本地 PDF**：[2510.06005.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2510.06005.pdf)

**核心机制**

- **批评单 A 瓶颈**：Theorem 3.1（信息上限）I(x; g(ũ)) ≤ ½ log det(I_r + AΣ_xAᵀ/σ²)，rank(u) ≤ r。单个 A 把所有输入压到至多 r 个正交方向，HydraLoRA 的"单 A 多 B"仍受此限。
- **Multi-A 单 B**：ΔW_MAE = B(Σᵢ₌₁ᴺ Aᵢ)，N=5 个 A 专家并行提取 diverse 特征，单个 B 还原。t-SNE：单 A 把 3 任务映到重叠区，multi-A 分离成簇。
- **ACS 非对称跨层共享**：A 专家组按层组共享（组大小 S=2，k=⌊l/S⌋），B 逐层独立。CKA 证据：A 输出的跨层相似度显著高于 BAx → A 可跨层共享，B 须逐层。
- **⚠️ §3.6 自我警告（极重要）**：求和聚合下 ΣAᵢx = A_sum x，**multi-A 功能等价于单个 A_sum**，并不提高信息上限。收益来自**可训练性**：
  - 更弱的有效 ℓ2 正则：Σ‖Aᵢ‖²_F ≥ ‖A_sum‖²_F / N；
  - 减少破坏性梯度干扰；
  - 随机初始化 + 随机优化打破对称 → 专家特化。
- 参数：L/S×N×d_in×r + L×d_out×r；3A1B S=2 比 HydraLoRA 1A3B **省 ~36.3%**。

**关键结果**（LLaMA3-8B，r=8 α=16，dolly-15k 训练）

| 方法 | MMLU 平均 | Law | GSM8K | Finance | 总平均 | 参数 | A/B |
|------|-----------|-----|-------|---------|--------|------|-----|
| LoRA r8 | 57.61 | 25.64 | 53.45 | 46.79 | 45.87 | 0.26% | 1/1 |
| LoRA r16 | 58.54 | 25.07 | 56.62 | 46.79 | 46.76 | 0.52% | 1/1 |
| HydraLoRA | 57.78 | 25.64 | 53.30 | 43.02 | 44.94 | 0.58% | 1/3 |
| CoLA | 57.86 | 24.73 | 58.53 | 51.32 | 48.11 | 0.66% | 2/3 |
| **MASA** | **59.62** | 25.41 | **58.98** | **52.45** | **49.12** | **0.52%** | **5/1** |

- **BBH**：LLaMA3-8B MASA 42.36（MTL-LoRA 42.23 / LoRA r16 42.00 / HydraLoRA 40.94）；LLaMA3.1-8B 42.82。
- Qwen2.5-7B-Instruct：比 HydraLoRA +0.44pp / 比 LoRA +0.20pp；Mistral-7B：比 HydraLoRA +0.81pp。

**与层级思路的关系 / 对 SCFC 的借鉴**

- **MASA 是层级思路最重要的"反面校准"**：它证明事后求和的"多组件"在表达力上等价于单组件，收益只来自优化动力学。这同样适用于"父 LoRA + 子 LoRA 相加"——若子 LoRA 独立训练后相加，等价于一个 rank≤r_p+r_c 的平坦 LoRA，**层级只是存储/路由意义上的，不是表达力意义上的**。
- 要获得真正的层级收益，必须走 MAD-X/TreeLoRA 的**条件式残差训练**路线。
- ACS 跨层共享对 SCFC 有直接价值：字典原子可跨层组共享，场景系数/残差逐层独立，大幅省参。
- multi-A 的"弱正则 / 减梯度干扰"解释，可为 SCFC 多原子字典为何优于单共享矩阵提供理论说辞。

**局限**：求和聚合无门控，专家特化依赖对称破缺而非显式路由；Theorem 3.1 的"瓶颈"被其自身 §3.6 削弱；未探索条件式层级。

---

## 4. 第三组：组合与路由

> 这组处理"多个独立训练的 LoRA 如何组合/路由"。它们本身不构建层级，但为 SCFC 的"字典原子组合 + 场景路由"提供工具与警告。

### 4.1 LoRAHub — Efficient Cross-Task Generalization via Dynamic LoRA Composition

- **基本信息**：Huang, Liu, Lin, Pang, Du, Lin（Sea AI Lab / WashU / AI2）；COLM 2024；arXiv 2307.13269v3；代码 github.com/sail-sg/lorahub，模型 huggingface.co/lorahub。
- **本地 PDF**：[2307.13269.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2307.13269.pdf)

**核心机制**

- **COMPOSE（逐元素线性合并）**：m̂ = (Σᵢ wᵢAᵢ)(Σᵢ wᵢBᵢ)。**要求各 LoRA 同 rank r**；注意这是**参数线性合并**，含交叉项，**不是**更新拼接。
- **ADAPT（无梯度权重优化）**：用 Shiwa 组合优化库（主要 **CMA-ES**），以 few-shot（5 例）交叉熵损失 + w 的 L1 正则搜索全局系数 w。**按任务**而非按样本组合。
- 候选空间过大时随机剪枝（从 ~200 个 FLAN-T5 任务 LoRA 中随机选 20）。

**关键结果**（BBH，FLAN-T5-large，EM）

- zero-shot 27.0 / ICL 37.5 / **LoRAHub 34.7**；推理 token 数 = zero-shot（111.6），远少于 ICL。
- 上界（不同 few-shot 例子的最佳）在 **18/27 任务上超过 ICL**。
- 单 A100 每任务 <1 分钟；CPU 可行。

**与层级思路的关系 / 对 SCFC 的借鉴**

- LoRAHub 是"假层级"的典型：独立训练 → 事后线性合并。其交叉项正是 LoRA Soups 批评的对象。
- 对 SCFC：CMA-ES 无梯度搜索系数可作为**冷启动/少样本场景**的备选路由方案；但 SCFC 的场景系数应联合训练而非事后搜索。
- 警告：组合模块数过多 → 搜索空间指数膨胀 → 不稳定。SCFC 字典原子数需控制。

**局限**：全局静态 w（非逐层、非输入相关）；线性合并有交叉项干扰；需同 rank；性能仍逊 ICL。

---

### 4.2 LoRA Soups — Merging LoRAs for Practical Skill Composition Tasks

- **基本信息**：Prabhakar, Li, Narasimhan, Kakade, Malach, Jelassi（普林斯顿 / 哈佛 / 微软研究院）；COLING 2025 Industry；arXiv 2410.13025v2；代码 github.com/aksh555/LoRA-Soups。
- **本地 PDF**：[2410.13025.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2410.13025.pdf)

**核心机制**

- **技能组合设定**：目标任务需 2 个技能，各技能来自一个独立 LoRA；无目标训练数据。
- **CAT（可学拼接）**：ΔWˡ = α₁ˡ B₁A₁ᵀ + α₂ˡ B₂A₂ᵀ —— **更新的线性组合（拼接）**，**逐层可学系数** α（区别于 LoRAHub 的全局静态 w）。冻结技能 LoRA，仅在 5% 两技能混合数据上训 α，1 epoch，lr 1e-4。
- **对比线性合并**：TIES/DARE/LoRAHub 用 (α₁B₁+α₂B₂)(α₁A₁+α₂A₂)ᵀ，含交叉项；CAT 无交叉项。
- **对比 MoE**：输入相关路由 W_rˡ。
- 设置：Llama-7b，r=32 α=64，q/k/v/up/down；DATA-MIX 用 rank 2r=64 保证同参数。

**关键结果**

- **GSM-Hard（MetaMathQA + CodeAlpaca）**：

  | | 无 Code | 有 Code |
  |---|---------|---------|
  | 无 Math | 5.91%（Base） | 8.04%（+36%） |
  | 有 Math | 14.18%（+140%） | **21.11%（+257%）** |

  **超线性**：257% > 140%+36%；至少 5% 的问题是任一单技能都解不出、组合后才解出的。DATA-MIX 18.8%。
- CAT 比模型合并平均高 **43%**，比数据混合高 **12%**。
- 闭卷 QA（Alpaca + 生物/D&D 手册）、开卷 BioASQ（SQuAD + 生物）：CAT 均最佳（ELO/胜率）；QA 技能比域知识有用 6×。

**与层级思路的关系 / 对 SCFC 的借鉴**

- **CAT 的逐层可学系数 αˡ 与 SCFC 的场景系数 c_{s,a} 直接同构**。区别：CAT 事后学、SCFC 联合训练；CAT 二技能、SCFC 多场景。
- 超线性收益证明"组合能产生单组件没有的能力"——但这是**功能组合**（数学+代码），不是层级残差。SCFC 若主张层级收益，须区分"组合超线性"与"条件式残差"两种来源。
- CAT 无交叉项 vs LoRAHub 有交叉项，提示 SCFC 字典组合应采用**更新拼接**（Σ c_a d_a）而非参数线性合并。

**局限**：仅 2 技能；需少量目标混合数据学系数；未探索多技能/层级。

---

### 4.3 LoRA-LEGO — Merging LoRAs Like Playing LEGO via Rank-Wise Clustering

- **基本信息**：Zhao, Shen, Zhu, Li, Su, Wang, Kuang, Wu（浙大 + 字节）；arXiv 2409.16167v3。
- **本地 PDF**：[2409.16167.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2409.16167.pdf)

**核心机制**

- **MSU（最小语义单元）**：sᵢ = [aᵢ, bᵢ]，A 的第 i 行 + B 的第 i 列。**每个 rank 是一个独立单元**。
  - 置换不变性：MSU 重排不影响输出。
  - 拼接–求和等价：多 LoRA 输出之和 = 拼接其 MSU 构成的高 rank LoRA 的输出。
- **两类参数干扰**（实验证实）：
  - 错位：随机置换后合并，QNLI −21.8%，整体 −5.74%。
  - 知识冲突：Avg MSU −36.06% vs Concat MSU −6.23%（CoLA 基座 + 各加 1 MSU 适配 MNLI/MRPC）。
- **框架**：MSU 分组 → k-means 聚成 k 簇 → 以簇心重构 rank-k LoRA + **双重加权**：
  - 参数范数衰减（三角不等式 ‖μ‖ ≤ mean‖sᵢ‖）→ 簇心缩放到簇平均范数（∞-范数）；
  - 输出方差随 rank 膨胀 → 乘 √(r/k)（Theorem 3.1 保证方差一致）。

**关键结果**（Llama2-{7b,13b}，逐任务 LoRA r=6 α=12，合并 7 个 GLUE LoRA）

| 方法 | 7b 平均 | 13b 平均 | OOD(SNLI/WNLI, 7b) |
|------|---------|----------|---------------------|
| Weight Average | 47.17 | 49.86 | 31.64 / 47.14 |
| Ensemble | 56.84 | 69.35 | 36.73 / 51.43 |
| Task Arithmetic | 54.77 | 69.03 | 34.08 / 54.29 |
| TIES | 58.30 | 69.61 | 48.45 / 61.43 |
| **LoRA-LEGO** | **62.21** | **70.27** | **51.36 / 52.86** |

- 可合并**异构 rank** LoRA；单 LoRA 剪枝：**保留 50% 参数 ≈ 原性能**。

**与层级思路的关系 / 对 SCFC 的借鉴（最直接的组合类文献）**

- **MSU 与 SCFC 的共享 rank-1 字典原子 d_a 直接同构**：都是"一个 rank = 一个可组合单元"。LoRA-LEGO 的聚类 ≈ 字典学习；簇心重构 ≈ 用共享原子表示场景更新。
- **双重加权对 SCFC 极有参考价值**：场景系数组合后范数衰减、输出方差随原子数膨胀——SCFC 的 c_{s,a} 需要类似的范数/方差校准，否则组合输出尺度失控。
- 知识冲突实验（Avg −36% vs Concat −6%）证明：**特定知识应保留为独立单元（拼接），不应平均**。这支持 SCFC 的"共享字典 + 按需独立残差"而非"场景 LoRA 平均"。
- 50% 剪枝 ≈ 原性能，提示 SCFC 字典可大幅压缩。

**局限**：无训练合并（事后），未联合优化；聚类数 k 需预设；未探索条件式层级。

---

### 4.4 MoELoRA — Contrastive Learning Guided Mixture of Experts on PEFT

- **基本信息**：Luo, Lei, Lei, Liu, He, Zhao, Liu（中科院自动化所）；arXiv 2402.12851。
- **本地 PDF**：[2402.12851.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2402.12851.pdf)

**核心机制**

- MoELoRA(x) = Σᵢ G(x)ᵢ ⊙ LoRAᵢ(x)，top-k 路由，每个专家是一个 LoRA 分支。
- **两大挑战**：负载不平衡 + **随机路由**（门控无偏好 → 各专家学相同东西）。
- 负载均衡损失 L_l = n Σ fᵢ·Pᵢ（Switch 式）。
- **专家对比损失**：同一专家分到的 token 为正样本对，不同专家为负样本；InfoNCE + 每专家记忆队列；L = α·L_l + β·L_E（α=β=0.01，τ=0.07）。**用对比学习迫使专家学不同特征、缓解随机路由**。

**关键结果**（LLaMA-7b，LoRA R=36 vs MoELoRA n=8 专家 r=4，均 18.9M 参数，q/v）

| 任务 | LoRA | MoELoRA | GPT-3.5(175B) |
|------|------|---------|---------------|
| AddSub | 84.8 | 88.6 | 85.3 |
| AQuA | 17.6 | **25.5** | 38.9 |
| GSM8K | 31.1 | 32.6 | 56.4 |
| MultiArith | 88.3 | **95.0** | 83.8 |
| SingleEQ | 90.2 | 94.1 | 88.1 |
| SVAMP | 65.0 | 66.0 | 69.9 |
| **数学平均** | 62.8 | **67.0（+4.2）** | 70.4 |

- 常识：ARC-C 72.2 / ARC-E 85.6 / OBQA 83.6 / PIQA 85.6。
- 对比损失消融：数学平均 64.0 → 67.0。单 RTX3090。

**与层级思路的关系 / 对 SCFC 的借鉴**

- **随机路由问题对 SCFC 的 prompt-free 路由是直接警告**：若门控无偏好，场景专家会坍缩成相同东西。MoELoRA 的对比损失是现成解法——SCFC 可用对比目标锐化场景分离。
- 同参数下 MoE > 单 LoRA，支持"多组件优于单组件"（与 HydraLoRA 观察 I 一致）。

**局限**：平坦 MoE，无层级；对比损失需记忆队列，训练开销增加；专家数/rank 需手工配平。

---

### 4.5 Self-MoE — Towards Compositional LLMs with Self-Specialized Experts

- **基本信息**：Kang, Hansen, Karlinsky, Glass, Feris, Luo, Cox, Wang, Panda, Ritter（Georgia Tech / MIT / MIT-IBM / UCSD）；arXiv 2406.12034v2。
- **本地 PDF**：[2406.12034.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2406.12034.pdf)

**核心机制**

- **MiXSE**：自特化 LoRA 专家 + 自优化路由。
- **自特化**：每域 100 种子 → 基座 LLM in-context 头脑风暴指令 → 生成响应 → LoRA 自对齐；每域 5K 合成数据，共 20K。**无需大教师模型、无需人工标注**。
- **路由**：h = θ₀x + Σᵢ αᵢ Δθ_Bᵢ Δθ_Aᵢ x；α = top-k(softmax(θ_r x))；θ_r 是**跨所有 LoRA 层共享的线性层**，仅在聚合合成数据上训路由，**专家冻结**以保持语义区分。
- 每 LoRA <0.3% 参数，总增 ~1%。

**关键结果**（Gemma-7B，同激活参数）

| 方法 | MMLU | BBH | GSM8K | HumanEval | 平均 |
|------|------|-----|-------|-----------|------|
| Base | 58.4 | 56.1 | 42.5 | 34.1 | 47.8 |
| Knowledge Self-Spec | 64.0 | 41.7 | 40.5 | 28.0 | 43.6 |
| Math Self-Spec | 59.3 | 58.9 | 50.0 | 36.0 | 51.1 |
| Instance Merging | 62.6 | 57.6 | 53.5 | 36.0 | 52.4 |
| TIES | 63.7 | 56.3 | 38.5 | 32.9 | 47.9 |
| DARE | 37.7 | 59.6 | 45.0 | 34.8 | 44.3 |
| **MiXSE** | **65.6** | **61.1** | **52.5** | **37.8** | **54.3（+6.5）** |

- **特化代价**：Knowledge Self-Spec 的 MMLU 涨到 64.0，但 BBH 跌到 41.7（base 56.1）——过度特化损害非目标域。
- MiXSE 甚至超过所有单域特化模型 → 模块化协同。亦适用于 LLaMA-2 7B/13B、Mistral 7B、LLaMA-3 8B。

**与层级思路的关系 / 对 SCFC 的借鉴**

- **特化代价**是层级思路必须面对的：父 LoRA 若过度特化"数学推理"，可能损害通用能力；子 LoRA 进一步特化"代数"可能损害"几何"。Self-MoE 用模块化 + 路由 + 保留基座贡献来缓解。
- 自特化（自生成数据）可为 SCFC 冷启动场景适配器提供数据来源。
- "冻结专家、只训路由"保持语义区分，与 SCFC 的 Level 0 冻结字典 + 学系数思路一致。

**局限**：平坦 MoE，无层级；依赖合成数据质量；路由为 token 级线性层，无显式任务结构。

---

## 5. 第四组：持续学习背景

### 5.1 Parameter-Efficient Continual Fine-Tuning: A Survey

- **基本信息**：Coleman, Quarantiello, Liu, Yang, Mukherjee, Hurtado, Lomonaco（比萨 / 华威 / IIT Bombay / 都灵理工 / 奥克兰 / LUISS）；arXiv 2504.13822v3（2026-07）。
- **本地 PDF**：[2504.13822.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2504.13822.pdf)

**核心框架**

- 首个系统定义 **PECFT**（参数高效持续微调）= CL + PEFT 的交汇：CL 解决顺序学习遗忘，PEFT 解决适配成本，二者单独都不够。
- **CL 四分类**：正则化（EWC）、回放（PODNet/AANets/RMM）、架构（固定容量/增容；任务特定参数；常需 task ID）、优化（梯度投影、元学习）。
- **CL 场景**：TIL（测试给 task ID）、CIL、DIL、CIR（概念自然重现）。
- **PECFT 分类（Sec 6）**：Adapter-based（路由/选择、MoE 扩展；STAMINA、InfLoRA、PILoRA、LoRAC-IPC 等）、Prompt-based、LoRA-based、其他。TreeLoRA/HiDeLoRA/O-LoRA 归入 LoRA-based PECFT。
- **关键论断**：架构式 CL 通过去相关任务参数防遗忘，但**牺牲可扩展性与任务间泛化**，且常需 task ID（可用预测不确定性推断缓解）。

**与层级思路的关系 / 对 SCFC 的借鉴**

- 层级/树状 LoRA 在综述中属"架构式 + LoRA-based"交汇：用结构化参数分配防遗忘、促迁移。
- 综述指出的"架构式牺牲任务间泛化"正是层级思路的风险：树分得太硬，跨支迁移受损。SCFC 的软系数组合（而非硬选支）可缓解。
- 若 SCFC 面向持续/增量场景，TreeLoRA 的梯度树 + 残差正则是现成基线；评测应区分 TIL/CIL/DIL。

**局限**：综述，无新方法；PECFT 评测协议尚未统一。

---

## 6. 横向比较

### 6.1 结构–共享–路由对比

| 论文 | 通用组件 | 特定组件 | 组合方式 | 路由 | 是否条件式训练 |
|------|----------|----------|----------|------|----------------|
| MAD-X | 语言 adapter（冻结） | 任务 adapter | 串行堆叠（残差） | 换父即迁移 | **是** |
| TreeLoRA | 父节点 adapter | 子节点 adapter | 树 + 残差梯度正则 | bandit LCB 选支 | 软条件式 |
| HydraLoRA | 单 A | N 个 B | Σωᵢ Bᵢ A | softmax 门控 | 否（联合） |
| MTL-LoRA | A + B 组 | Λ_t + w_t | (Σsoftmax B)Λ_t A | 任务权重 | 否 |
| MoSLD | 层内 A（+dropout） | 专家 B | Σ Sₖ A Bₖ | top-2 + 负载均衡 | 否 |
| FedSA-LoRA | 聚合 A | 本地 B | Bᵢ·mean(A) | 无 | 否（联邦） |
| MASA | A 组（跨层共享） | 逐层 B | B(ΣAᵢ) | 求和（无门控） | 否 |
| LoRAHub | 无 | 独立 LoRA | (ΣwA)(ΣwB) 线性合并 | CMA-ES 全局 w | 否（事后） |
| LoRA Soups | 无 | 独立 LoRA | Σαˡ BᵢAᵢᵀ 拼接 | 逐层可学 α | 否（事后） |
| LoRA-LEGO | 簇心 MSU | 独立 MSU | 聚类重构 rank-k | 无 | 否（事后） |
| MoELoRA | 无 | LoRA 专家 | Σ Gᵢ LoRAᵢ | top-k + 对比 | 否 |
| Self-MoE | 基座 + 冻结专家 | 自特化 LoRA | Σαᵢ Δθᵢ | 自优化线性路由 | 否（专家冻结） |

### 6.2 代表性数字速查

| 论文 | 基座 | 基准 | 关键数字 |
|------|------|------|----------|
| TreeLoRA | Mistral-7B / LLaMA-3.2-1B | TRACE | OP 54.77 / 36.14，BWT 3.77 |
| MAD-X | XLM-R Base | WikiANN/XCOPA | 未见语言大幅提升（条件式层级） |
| HydraLoRA | LLaMA2-7B | MMLU/BBH | 47.22 / 41.5（0.124% / 0.341%） |
| MTL-LoRA | LLaMA2-7B | GLUE/常识 | 0.8996 / 82.1（0.24% / 0.25%） |
| MoSLD | LLaMA2-7B | 6 常识 mixture | 71.56（LoRA 69.15） |
| FedSA-LoRA | RoBERTa-large | GLUE 联邦 | 90.43（LoRA 89.33） |
| MASA | LLaMA3-8B | MMLU/BBH | 59.62 / 42.36（0.52%） |
| LoRAHub | FLAN-T5-large | BBH | 34.7（ICL 37.5，zero 27.0） |
| LoRA Soups | Llama-7b | GSM-Hard | CAT 21.11%（超线性 +257%） |
| LoRA-LEGO | Llama2-7b/13b | GLUE 合并 | 62.21 / 70.27 |
| MoELoRA | LLaMA-7b | 数学平均 | 67.0（LoRA 62.8，+4.2） |
| Self-MoE | Gemma-7B | 四域平均 | 54.3（base 47.8，+6.5） |

---

## 7. 对层级 LoRA 思路的判定

### 7.1 可行性：成立，但有直接先行

- **真条件式层级**（父冻结、子残差）：MAD-X 已在跨语言上验证；TreeLoRA 在持续学习上用残差梯度正则验证。机制可行。
- **树状组织**：TreeLoRA 已实现梯度相似度自动建树 + bandit 选支。"树状 LoRA"本身不再是新贡献。

### 7.2 两种层级的本质区别（核心警告）

| | 真层级（条件式） | 假层级（事后求和） |
|---|------------------|--------------------|
| 训练 | 子在冻结父输出上学残差 | 各 LoRA 独立训练 |
| 表达力 | 子学父未覆盖部分，参数利用率高 | rank≤r_p+r_c 的平坦 LoRA（MASA §3.6） |
| 收益来源 | 残差学习 + 知识复用 | 仅优化动力学 / 存储路由 |
| 代表 | MAD-X、TreeLoRA | LoRAHub、Soups、LEGO |

**结论**：若只是"独立训练数学 LoRA、代数 LoRA、几何 LoRA 再相加"，数学上等价于一个更高 rank 的平坦 LoRA，层级无表达力收益。要"充分利用参数"，必须让子模块在父模块条件下训练。

### 7.3 创新空间

1. **树怎么决定**：TreeLoRA 用梯度相似度（功能信号）。SCFC 可主张**功能响应兼容性**（function-response compatibility）建树，比梯度相似度更贴近任务语义结构，且与 F1/byte 评测门控统一。语义分类（"数学→代数/几何"）≠ 功能分解，TreeLoRA 刻意避开语义分类正是此因。
2. **子 rank 怎么分配**：TreeLoRA 子节点 rank 固定。SCFC 用 **F1/byte 门控按需分配子残差 rank**（简单子域少 rank、难子域多 rank），是 TreeLoRA 未做的。
3. **条件式 + 软组合统一**：MAD-X 硬堆叠、TreeLoRA 硬选支；SCFC 的软系数组合 c_{s,a} 可在条件式训练基础上做软路由，缓解架构式 CL 的"任务间泛化受损"。

---

## 8. 对 SCFC-LoRA 的具体借鉴

| SCFC 组件 | 最相关文献 | 借鉴点 | 须规避的坑 |
|-----------|-----------|--------|-----------|
| 共享 rank-1 字典 d_a | LoRA-LEGO MSU | rank-1 单元可组合、置换不变、拼接–求和等价；聚类≈字典学习；50% 剪枝≈原性能 | 事后聚类≠联合训练；簇心范数衰减需校准 |
| 场景系数 c_{s,a} | LoRA Soups CAT | 逐层可学系数、更新拼接（无交叉项）；超线性组合收益 | CAT 事后学、仅 2 技能；SCFC 应联合训练 |
| 组合输出尺度 | LoRA-LEGO 双重加权 | 范数衰减 + 方差膨胀 → √(r/k) 校准 | 不做校准则组合输出尺度失控 |
| 共享字典更新频率 | MoSLD dropout | 共享组件被所有场景更新 → dropout(p=0.1) 抑制过拟合 | 单任务上 MoE 优势小 |
| 字典跨层共享 | MASA ACS | A 输出跨层 CKA 相似 → 跨层组共享，B 逐层 | 求和等价性：multi-A 不提高信息上限 |
| 功能响应树 | TreeLoRA 梯度树 | 用功能信号而非语义分类建树；残差梯度正则 | 梯度查询开销；硬选支损害跨支泛化 |
| 子残差 rank 分配 | TreeLoRA（未做） | F1/byte 门控按需分配（SCFC 差异化） | 门控阈值需校准 |
| prompt-free 路由 | MoELoRA 对比损失 | 对比目标锐化场景分离，防随机路由坍缩 | 记忆队列开销 |
| 冷启动场景数据 | Self-MoE 自特化 | 100 种子 → 自生成合成数据 → LoRA 自对齐 | 合成数据质量；过度特化代价 |
| 分布式扩展 | FedSA-LoRA | 只聚合通用因子 A，私有 B 留本地 | mean(B)mean(A)≠mean(BA) |
| 真层级训练 | MAD-X | 子残差在冻结父输出上训练，而非独立训练后相加 | 父模块需预训练成本 |

---

## 9. 建议实验基线协议

为验证 SCFC 层级/字典设计相对已有方法的优势，建议：

1. **基座**：LLaMA-3.2-1B-Instruct（与 TreeLoRA TRACE 同型号，可直接对标 OP 36.14）；LLaMA2-7B / LLaMA3-8B 用于多任务对标。
2. **多任务基准**：
   - GLUE 8 任务（对标 MTL-LoRA 0.8996 / FedSA 90.43）；
   - 常识推理 8 任务（对标 MTL-LoRA 82.1 / MoSLD 71.56）；
   - 数学 6 任务（对标 MoELoRA 67.0）；
   - BBH（对标 HydraLoRA 41.5 / MASA 42.36 / LoRAHub 34.7）。
3. **持续学习基准**：TRACE（对标 TreeLoRA OP/BWT/TIME）；Split CIFAR-100 / ImageNet-R（若做视觉）。
4. **组合基准**：GSM-Hard 数学+代码（对标 CAT 21.11% 超线性）；GLUE 7-LoRA 合并（对标 LoRA-LEGO 62.21）。
5. **必做消融**：
   - 条件式 vs 事后求和（验证真层级收益，回应 MASA §3.6）；
   - 功能响应树 vs 语义树 vs 梯度树（验证树决定策略）；
   - F1/byte 门控 rank 分配 vs 固定 rank；
   - 共享字典 dropout vs 无 dropout（对标 MoSLD）；
   - 组合输出范数/方差校准 vs 无校准（对标 LoRA-LEGO）；
   - 对比路由 vs 无对比（对标 MoELoRA）。
6. **报告指标**：准确率/F1 + 可训练参数% + 推理延迟 + BWT（持续学习）+ 存储占用。
7. **GPU 约束**：任何后续运行仅允许物理 GPU0/1/2，禁止 GPU3（见 [findings.md](file:///home/kanghouyu/work/first_work_v3/findings.md)）。

---

## 10. 风险与退化路线

| 风险 | 来源 | 退化路线 |
|------|------|----------|
| 事后求和退化为平坦 LoRA | MASA §3.6 | 改条件式残差训练（MAD-X 路线） |
| 语义树 ≠ 功能分解 | TreeLoRA 用梯度而非语义 | 用功能响应兼容性建树 |
| 共享字典更新不平衡 | MoSLD | 对字典施加 dropout |
| 组合输出尺度失控 | LoRA-LEGO 范数衰减/方差膨胀 | 双重加权校准 |
| 路由坍缩（随机路由） | MoELoRA | 对比损失锐化场景分离 |
| 过度特化损害通用 | Self-MoE 特化代价 | 保留基座贡献 + 软路由 |
| 架构式硬分支损害跨支泛化 | PECFT Survey | 软系数组合而非硬选支 |
| 字典原子数过多搜索爆炸 | LoRAHub | 控制原子数 + 剪枝（LEGO 50%） |
| 联邦聚合误差 | FedSA mean(B)mean(A)≠mean(BA) | 只聚合通用因子 |

---

## 附：本地 PDF 清单

| 文件 | 论文 |
|------|------|
| [2506.10355.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2506.10355.pdf) | TreeLoRA |
| [2005.00052.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2005.00052.pdf) | MAD-X |
| [2404.19245.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2404.19245.pdf) | HydraLoRA |
| [2410.09437.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2410.09437.pdf) | MTL-LoRA |
| [2025.coling-main.111.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2025.coling-main.111.pdf) | MoSLD |
| [2410.01463.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2410.01463.pdf) | FedSA-LoRA |
| [2510.06005.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2510.06005.pdf) | MASA |
| [2307.13269.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2307.13269.pdf) | LoRAHub |
| [2410.13025.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2410.13025.pdf) | LoRA Soups |
| [2409.16167.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2409.16167.pdf) | LoRA-LEGO |
| [2402.12851.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2402.12851.pdf) | MoELoRA |
| [2406.12034.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2406.12034.pdf) | Self-MoE |
| [2504.13822.pdf](file:///home/kanghouyu/work/first_work_v3/papers/lora/2504.13822.pdf) | PECFT Survey |