# Novelty Check Report — FRC 兼容性信号

**日期**：2026-11-17
**结论**：WEAK NOVELTY / 创新性偏弱（前提受质疑）
**评分**：4/10
**对象**：实验总报告收敛出的创新点——"函数响应兼容性（FRC）作为参数化不变信号，在秩异构多任务适配中预测参数共享收益优于参数相似度"。
**关联**：原 SCFC-LoRA IE 方法的新颖性见 [NOVELTY_CHECK.md](NOVELTY_CHECK.md)（6/10）；本报告专门评估经 8 组实验收敛出的 FRC 信号主张。实验证据见 [FRC兼容性_实验总报告.md](../FRC兼容性_实验总报告.md)。

---

## Proposed Claim

用 JVP/探针函数签名（适配器 delta 在校准文本上引起的注意力输出响应，稀疏投影后取 cosine）作为**参数化不变**的任务兼容性信号，预测残差共享收益；主张在适配器**秩异构**时优于参数空间 cosine（后者随秩失配退化），且远胜梯度相似度。

## 实验证据现状（自评）

- FRC ≫ 梯度（数学设定，P=1.0）——稳固，但梯度本非强基线。
- FRC ≈ 参数 cosine（同构 rank，打平）；FRC < 参数 cosine（廉价探针，成本劣势）。
- FRC > 参数 cosine（异构 rank，+0.107，P=0.909，**CI[−0.05, +0.274] 含 0，未严格显著**）。
- 合成算术、单模型（LLaMA-3.2-1B）、3 种子。

---

## Closest Prior Work

| Paper | Overlap | Key Difference |
|---|---|---|
| **[SSR-Merge, ICML 2026](https://arxiv.org/abs/2606.10617)**（vivo+南大） | **核心哲学重合**："不在参数空间做算术，在信号上做路由"；用校准前向的二阶统计量（相关矩阵 G）解混+路由，R=QG⁻¹ 为 OLS 解析解，免训练、零推理开销 | SSR 是**合并/路由方法**（如何无干扰合并），非**兼容性预测**（哪些任务该共享）；用激活相关统计而非 JVP 探针签名；有解析最优性证明，比 FRC 更优雅便宜 |
| **Net Utility（三星研究院美国分部，[报道](https://m.sohu.com/a/1090332043_121718165/)，arXiv 号待确认）** | **异构秩/容量分配 + 数学子领域**：SVD 方向按"自身收益−跨任务干扰"打分，全局按需分配秩预算；**用 MATH 七子领域（代数/几何/数论…）实验**，与本项目数学例子几乎一致；发现净效用与任务难度负相关(−0.78) | Net Utility 是**参数空间/data-free**（只看权重几何），FRC 是函数空间/需探针；Net Utility 做合并预算分配，FRC 做共享预测 |
| **[The Appeal and Reality of Recycling LoRAs, ICML 2026](https://vectorinstitute.ai/?p=26768)**（Vector, Liu/Raffel） | **前提威胁**：近 1000 真实 LoRA 回收，随机选择≈参数相似度/任务性能精细选择，随机初始化 LoRA 也差不多→收益是正则化非迁移 | 直接质疑"兼容性预测决定共享"是否有用；本项目须证明残差共享设定下预测显著优于随机 |
| **[立场论文, arXiv:2506.13479](https://arxiv.deeppaper.ai/papers/2409.16167v3/similar)**（Chen 等） | **前提威胁**：LoRA 重用在 disjoint 数据上常无法逻辑整合知识，呼吁暂停回收方法 | 同上，质疑数据自由重用的可行性 |
| **[Benchmark Task Reduction, arXiv:2410.13804](https://arxiv.org/html/2410.13804v3)**（引 Xia et al. 2024） | 用 LoRA 梯度特征相似度作可迁移性度量 | 梯度信号（本项目证明其弱/是源能力代理）；非函数签名 |
| **[任务特定神经元相似度, COLING 2025](https://next.hyper.ai/cn/papers/coling__2025__2025.coling-main.200)** | 参数相似度与泛化相关，按相似度加权共享(W-NCFT) | 参数空间相似度；非函数空间、非秩不变性 |
| **[LoraRetriever](https://www.aas.net.cn/cn/article/doi/10.16383/j.aas.c250451) / [Task-Aware LoRA Composition, arXiv:2602.21222](https://arxiv.org/html/2602.21222v1)** | 输入感知相似度检索/组合 LoRA | 输入/任务表示相似度；非 JVP 函数签名 |
| **[LoRA-LEGO, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b54e0146a82945f01e69c2e3309ba925-Abstract-Conference.html) / [SMoRE](https://www.researchgate.net/publication/388422159_Each_Rank_Could_be_an_Expert_Single-Ranked_Mixture_of_Experts_LoRA_for_Multi-Task_Learning)** | rank-1/最小语义单元组合 | 离线合并/专家化；非兼容性预测 |
| **[Mixture of Ranks, arXiv:2410.13408](https://arxiv.org/html/2410.13408v1) / AdaLoRA** | 异构秩/自适应秩 | 训练时秩分配；非秩不变兼容性信号 |
| **[Crowded in B-Space (Pico), arXiv:2604.16826](https://huggingface.co/papers/2604.16826) / [Decouple&Orthogonalize, arXiv:2505.15875](https://arxiv.org/abs/2505.15875)** | data-free 参数空间合并去干扰 | 参数空间；非函数空间预测 |

---

## Overall Novelty Assessment

**Score：4/10。Recommendation：不宜直接以"FRC 是新兼容性信号"为主张投稿。**

**为什么弱：**
1. **概念空间拥挤**：函数/信号空间哲学被 SSR-Merge 占（且有理论、免训练）；异构秩分配被 Net Utility 占（且 data-free、用同样的数学子领域例子）；兼容性/可迁移性预测有多篇（梯度/参数/输入）。
2. **前提受质疑**：Recycling LoRAs（ICML 2026）与立场论文直接挑战"相似度预测共享有用"。若不回应，审稿人会以此拒稿。
3. **贡献窄且未显著**：可能新的只是"JVP 函数签名用于兼容性预测 + 秩不变性实证发现"，是已有技术的直接应用 + 经验观察；异构对照 CI 含 0、合成数据、单模型。
4. **无实用优势**：FRC 除异构秩外不超简单参数 cosine，且 JVP 更贵、无 SSR 的解析保证。

**为什么不是 0：** "JVP 探针函数签名 specifically 预测共享兼容性"未检索到直接相同工作；"FRC 秩参数化不变、参数 cosine 随秩失配退化"作为实证发现可能有新颖性——但需做显著并回应前提威胁。

---

## 下一步建议（按优先级）

### 生死线（必须先做）
1. **回应 Recycling LoRAs 质疑**：在本项目残差共享设定下，证明 FRC 预测的共享决策**显著优于随机选择**。若做不到，整个主张不成立，应转向。
   - 实验：固定预算下，按 FRC 选父 vs 随机选父 vs 按参数 cosine 选父，比 recovery；bootstrap 检验 FRC>随机。

### 若生死线通过
2. **异构秩发现做显著**：≥5 种子（推 CI 离 0）+ 真实数学基准（GSM8K/MATH，若网络恢复）+ 跨模型。
3. **确立相对 SSR/Net Utility 的不可替代性**：
   - SSR 免训练有理论、Net Utility data-free 更便宜——FRC 须证明在它们失效处有用。
   - 候选差异化：**跨模型兼容性**（参数 cosine 跨模型无意义，FRC 量函数可比）；**预测 vs 合并**的问题区分；**无需目标适配器**的纯函数探针。
4. **成本论证**：量化异构场景精度收益 vs JVP 成本，或探索廉价 FRC 近似（缓解成本劣势）。

### 更现实的重构（推荐认真考虑）
5. **转向"何时 LoRA 共享真正有效"的机制性研究**：呼应 Recycling LoRAs 与立场论文的反思潮流，用本项目受控实验给出**边界条件**（源能力混杂、秩失配、探针任务相关性、设定依赖）。这比硬推一个新信号更契合当前领域需求，也更能容纳已有的负面结果（NER 失效、成本劣势）作为贡献而非缺陷。
   - 卖点：一套受控诊断协议 + "兼容性信号何时有效/失效"的系统证据 + 源能力混杂的方法学警示。

---

## Sources

- [SSR-Merge (ICML 2026)](https://arxiv.org/abs/2606.10617) / [ICML poster](https://icml.cc/virtual/2026/poster/62664) / [报道](https://m.sohu.com/a/1073935687_610300)
- [Net Utility 报道（三星，arXiv 号待确认）](https://m.sohu.com/a/1090332043_121718165/)
- [The Appeal and Reality of Recycling LoRAs (Vector, ICML 2026)](https://vectorinstitute.ai/?p=26768)
- [立场论文 arXiv:2506.13479](https://arxiv.deeppaper.ai/papers/2409.16167v3/similar)
- [Benchmark Task Reduction arXiv:2410.13804](https://arxiv.org/html/2410.13804v3)
- [任务特定神经元相似度 COLING 2025](https://next.hyper.ai/cn/papers/coling__2025__2025.coling-main.200)
- [Task-Aware LoRA Composition arXiv:2602.21222](https://arxiv.org/html/2602.21222v1)
- [Mixture of Ranks arXiv:2410.13408](https://arxiv.org/html/2410.13408v1)
- [Crowded in B-Space arXiv:2604.16826](https://huggingface.co/papers/2604.16826)
- [Decouple & Orthogonalize arXiv:2505.15875](https://arxiv.org/abs/2505.15875)
- [PEFT 综述（含 LoraRetriever/LoRA Soups 等）](https://www.aas.net.cn/cn/article/doi/10.16383/j.aas.c250451)
- [Model Merging survey arXiv:2603.09938](https://arxiv.org/html/2603.09938v1)