# IE 系统论文框架（草案）

**日期**：2026-11-18
**定位**：应用系统论文（不是新信号/新合并算法）。核心是 Schema 重叠感知的增量 IE 参数管理。
**证据基础**：见 [FRC兼容性_实验总报告.md](../FRC兼容性_实验总报告.md) 与 `artifacts/ie_amortization_*`、`scfc_amortization_*`、`math_*`、`frc_*`。
**诚实前提**：新颖性中等（组件多已被占），靠"Schema 条件化共享/回退决策 + IE 增量成本 management"差异化；需补真实多域 IE + 多种子才能投。

---

## 1. 标题候选

1. **"Share or Isolate? Schema-Overlap-Guided Parameter Management for Incremental Entity Extraction"**（推荐——突出决策贡献）
2. "Schema-Aware Low-Rank Sharing for Cost-Efficient Multi-Scenario Information Extraction"
3. "Knowing When to Share: Boundary Conditions of Adapter Reuse in Continual Information Extraction"（偏分析/负面结果 framing）

---

## 2. 核心主张（一句话）

> 在多场景增量实体抽取中，适配器共享能否省参数且保精度，**由场景间 Schema 重叠度决定**；据此做"重叠高则共享字典+残差、重叠低则回退独立"的 Schema 条件化决策，可在重叠场景省 ~50% 部署字节而 F1 无损，并避免不相交场景的灾难性共享失败。

**不主张**：新兼容性信号（FRC 已证不超参数 cosine）、新合并算法（SSR/Net Utility 已占）。

---

## 3. 贡献点（3–4 个）

**C1（系统/决策）**：Schema 重叠感知的增量 IE 参数管理系统。给定新场景 Schema + 数据，自动决定共享（进字典+系数+残差）或回退（独立 LoRA），并按摊销预算分配字典规模/残差秩。
- 区别于"无脑合并/无脑独立"：用 Schema 重叠度（实体类型 Jaccard）+ 参数 cosine 做决策。

**C2（机制验证 + 边界条件）**：共享低秩字典+场景系数+按需残差机制的成本-精度 Pareto，及其**失效边界**。
- 正面：重叠 schema（Jaccard 0.6）IE 省 49.9% 字节、recovery 1.006（F1 无损）；数学兼容任务省 62.4%。
- 负面：disjoint schema NER 共享更费字节、F1 崩（CoNLL→Few-NERD 73→18）。
- 边界：Schema 重叠度是共享成败的决定变量。

**C3（方法学警示）**：兼容性信号评估必须控制源能力混杂。
- NER 中成对信号（梯度/文本/FRC）的表观相关是源能力伪相关，偏相关控源后坍缩。
- FRC（函数签名）不优于简单参数 cosine，且跨模型更差（参数结构跨模型稳 0.875，FRC 0.088）。→ 实用信号选参数 cosine。

**C4（可选，分析贡献）**：跨设定/跨模型的兼容性信号系统比较（FRC vs 梯度 vs 参数 vs 文本），给出"何时哪个信号可靠"的诊断。若投分析 track 可作主贡献。

---

## 4. 与现有工作差异

| 工作 | 它做什么 | 本文差异 |
|---|---|---|
| [SSR-Merge, ICML'26](https://arxiv.org/abs/2606.10617) | 信号空间路由合并（免训练、OLS 解析） | 它是**合并算法**；本文是**增量场景管理 + 共享/回退决策**，不做信号路由 |
| [Net Utility（三星）](https://m.sohu.com/a/1090332043_121718165/) | SVD 方向净效用、异构秩预算分配 | 它优化**单次合并的预算**；本文做**增量接入的共享/回退 + Schema 条件化** |
| [K-Merge++ ACL'26](https://aclanthology.org/2026.acl-long.137/) / [CAST](https://aclanthology.org/2026.emnlp-main.1570/) / [Share](https://arxiv.org/abs/2602.06043) | 相似度合并/共享子空间/持续整合 | 它们默认共享；本文**显式建模何时不该共享**（Schema 不相交回退），IE 特定 |
| [Recycling LoRAs, ICML'26](https://vectorinstitute.ai/?p=26768) / [立场论文 2506.13479](https://arxiv.deeppaper.ai/papers/2409.16167v3/similar) | 批判重用≈随机/重用常失败 | 它们是**负面诊断**；本文给**建设性系统 + 正面 regime（重叠 schema）+ 边界** |
| [LoRA-LEGO](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b54e0146a82945f01e69c2e3309ba925-Abstract-Conference.html) / KnOTS | rank 单元聚类/SVD 对齐合并 | 离线合并；本文增量 IE + 成本决策 |
| [MoLE-CIE](../papers/2025.findings-emnlp.718.pdf) / Task-Aware MoELoRA | 持续 IE 专家/Schema 路由 | 专家数随任务增长；本文**共享字典摊销控制参数增长** |

**一句话差异**：现有工作要么"如何合并"（算法），要么"重用行不行"（批判）；本文是"**给定 Schema 的增量 IE，何时共享/何时回退、如何摊销预算**"（系统+决策），并给出正面 regime 与失效边界的实证。

---

## 5. 方法（系统架构）

```
新场景 (Schema S_new, 数据 D_new)
  │
  ├─ 1. Schema 重叠度计算：max_Jaccard(S_new, S_existing)
  │
  ├─ 2. 决策：
  │     overlap ≥ τ_share  → 共享路径
  │     overlap <  τ_share  → 回退独立 LoRA
  │
  ├─ 3a. 共享路径：
  │     • 选源字典（参数 cosine 选最兼容已有场景）
  │     • 投影系数 c = lstsq(字典, 新场景临时 LoRA)
  │     • 训按需残差（秩由 F1 缺口门控）
  │     • 字典摊销：场景越多字典越摊薄
  │
  └─ 3b. 回退路径：独立 LoRA（避免不相交共享的 F1 崩塌）
```

- 兼容性信号：**参数 cosine**（已证够用、跨模型稳、便宜）。FRC 不用（无优势）。
- 字典：源场景 LoRA 的 SVD 原子（rank1），存一次。
- 残差秩门控：按 F1/byte 缺口分配（简单场景小残差）。
- 决策阈值 τ_share：由 Schema 重叠度校准（实验确定）。

---

## 6. 实验组织

### 已完成（可复用）
| 实验 | 结果 | 支撑 |
|---|---|---|
| IE 重叠 schema 摊销（Few-NERD 4 子场景） | k=1 省 49.9% 字节、recovery 1.006 | C2 正面 |
| 数学兼容任务摊销（8 任务） | k=1 省 62.4%、recovery 0.856 | C2 正面（机制） |
| disjoint NER 共享（v3 campaign） | 更费字节、F1 崩（73→18） | C2 负面边界 |
| FRC vs 参数/梯度（数学/NER） | FRC 不超参数 cosine | C3 |
| 源能力偏相关（NER） | 成对信号控源后坍缩 | C3 |
| 跨模型（LLaMA↔Qwen） | 参数结构稳 0.875、FRC 0.088 | C3 |
| 生死线（FRC/参数 vs 随机选父） | 预测>随机，FRC≈参数 | C3/C4 |

### 必须补（投稿前）
1. **真实多域 IE 数据**（非人工子场景）：OntoNotes 多域、或 Few-NERD 真实 coarse-type 分组、或 CrossNER 大域。验证重叠 schema 省字节+保 F1 在真实数据成立。
2. **多种子（≥3）+ 更多场景（≥8）**：摊销曲线（省字节 vs 场景数）、recovery 置信区间。
3. **决策自动化验证**：τ_share 阈值校准；自动共享/回退 vs 全共享/全独立的 Pareto 对比（证明决策有用）。
4. **基线对比**：独立 LoRA、全合并（Task Arithmetic/TIES/SSR）、K-Merge++、无决策共享。本文系统应在成本-精度 Pareto 上占优。
5. **残差秩门控消融**：固定秩 vs F1 门控秩的成本-精度。

### 可选（加强）
- 持续场景流（顺序接入，旧场景 F1 保持）。
- 跨模型参数复用（参数 cosine 跨模型稳的利用）。

---

## 7. 新颖性诚实评估

**评分：5–6/10（应用系统）。**
- 组件（共享字典、SVD、残差、参数相似度）均已有。
- 新颖性在 **Schema 条件化共享/回退决策 + IE 增量成本管理 + 失效边界实证** 的组合。
- 风险：审稿人可能认为"只是把已有组件用在 IE 上"。需靠 C2 的边界条件实证 + C3 方法学警示 + 决策自动化提升厚度。

**提升新颖性的关键**：
- 把"Schema 重叠度→共享成败"做成**可预测的定量规律**（不只是案例），给出决策阈值理论/校准。
- 决策自动化显著优于固定策略（全共享/全独立）——这是系统价值的硬证据。
- 真实多域 IE + 持续流，区别于玩具子场景。

---

## 8. 目标 venue

- **应用系统**：ACL/EMNLP/NAACL（IE track）、COLING。需补真实数据+基线对比。
- **分析/负面结果**（若走 C4 主贡献）：EMNLP Findings、TACL、或 reproducibility track。"兼容性信号何时可靠"的诊断。
- **Workshop**（先投试水）：CL4LLM、PEFT workshop、SpaCeNLP（持续学习）。

---

## 9. 风险与退路

| 风险 | 退路 |
|---|---|
| 真实多域 IE 上共享不省字节/掉 F1 | 转 C4 分析论文（边界条件诊断），负面结果也有价值 |
| 新颖性被审稿人判薄 | 强化决策自动化 + 定量规律 + 方法学警示；或转 workshop |
| 决策阈值不稳健 | 退化为"重叠度报告 + 推荐"，弱化自动决策 |
| 基线（SSR/K-Merge）更强 | 本文不竞争合并质量，竞争"增量成本 management + 何时不共享" |

---

## 10. 下一步执行顺序

1. **真实多域 IE 验证**（最关键，决定生死）：OntoNotes/Few-NERD 真实分组，跑摊销，确认重叠 schema 省字节+保 F1。
2. **决策自动化**：τ_share 校准 + 自动共享/回退 vs 固定策略 Pareto。
3. **多种子+多场景摊销曲线** + 基线对比。
4. 写作：以 C1 系统 + C2 边界 + C3 警示为骨架。

---

## 附：研究弧总结（写作 intro 素材）

起点"层级 LoRA 多任务适配"→ 文献判定 TreeLoRA/MAD-X 已先行 → 转向"什么信号预测共享兼容性"→ FRC 系列实验证明 FRC 不超参数 cosine（跨模型更差）→ 共享字典摊销实验证明机制在兼容任务成立（数学省 62%、重叠 IE 省 50%、F1 无损）→ disjoint NER 共享失败划定边界 → **收敛到 Schema 重叠感知的 IE 参数管理系统**。负面结果（FRC 无优势、disjoint 失败）不是缺陷，而是系统的边界条件与方法学警示，构成贡献的一部分。