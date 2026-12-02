# Novelty Check Report

**日期**：2026-10-29  
**结论**：PROCEED WITH CAUTION  
**初步评分**：6/10

## Proposed Method

在已知实体抽取 Schema、拥有新场景批量数据且业务上可以访问历史数据的条件下，使用共享基座和可复用的 LoRA/低秩参数结构接入新场景。目标是在新场景准确率达标、旧场景准确率尽量保持的同时，减少新增参数和长期存储成本。候选表示是共享低秩参数基、场景系数和必要的场景残差。

## Core Claims

1. **场景参数可以部分共享**：场景向量、Schema 结构、数据分布或 LoRA 更新几何可以帮助判断哪些场景适合共享。
2. **共享基 + 场景系数/残差可以改善参数扩展**：相似场景主要保存系数，只有共享能力不足时才分配场景残差。
3. **按新旧准确率与参数成本联合决策可以优于固定策略**：新场景接入不应只选择“新增 LoRA”或“全部合并”。
4. **给定 Schema 的多场景实体抽取是一个有应用价值的验证场景**：现有工作多在通用持续学习、模型合并或多任务 IE 中验证，尚未看到同一论文完整覆盖 Schema 绑定、参数共享、残差分配和成本决策。

## Closest Prior Work

| Paper | Overlap | Key Difference |
|---|---|---|
| [CAST, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1570/) | 固定共享 LoRA 容量、任务子空间分配、语义向量路由 | 没有给定 Schema 的 IE 特定分解，也没有按新旧 F1 和字节成本分配可变残差的决策。 |
| [Share, arXiv 2602.06043](https://arxiv.org/abs/2602.06043) | 动态共享低秩基础子空间，持续整合任务 | 主要是通用持续学习/多模态设置，没有 Schema 条件化的 IE 参数兼容性和成本决策。 |
| [Meta-UCF, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/12202970782399ee67981dc5269c3b8a-Abstract-Conference.html) | 用任务向量生成单一 LoRA，控制参数增长 | 是黑盒生成式 LoRA；项目可强调显式共享基、投影系数、残差分配和可解释成本。 |
| [K-Merge/K-Merge++, ACL 2026](https://aclanthology.org/2026.acl-long.137/) | 按相似度决定新增 Adapter 槽位或合并，受存储预算约束 | 合并完整 Adapter/固定槽位，未处理 Schema/IE 中的共享低秩基和场景残差。 |
| [CONEC-LoRA, 2025](https://arxiv.org/abs/2510.16077) | 共享 LoRA + 域特定 LoRA | 仍按域保存特定 LoRA，主要是域增量分类设置，不做参数基压缩。 |
| [CL-LoRA, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/He_CL-LoRA_Continual_Low-Rank_Adaptation_for_Rehearsal-Free_Class-Incremental_Learning_CVPR_2025_paper.pdf) | 任务共享 Adapter + 任务特定 Adapter | 关注类增量视觉学习，没有 Schema 绑定的 IE 和成本决策。 |
| [CoDe-LoRA, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1188/) | 共享分支、任务专家、null-space 投影和语义路由 | 没有 Schema 条件化的实体抽取和基于准确率/字节的容量选择。 |
| [MoLE-CIE, EMNLP 2025 Findings](/home/kanghouyu/work/first_work_v3/papers/2025.findings-emnlp.718.pdf) | 直接面向持续 IE，使用共享 IE 专家、任务专家、路由和蒸馏 | 专家数仍随任务增长，未解决低秩子空间共享和成本优化。 |
| [Task-Aware MoELoRA, ECAI 2025](/home/kanghouyu/work/first_work_v3/papers/FAIA-413-FAIA251308.pdf) | 使用 Schema/task 表示给多个 LoRA 专家加权 | 重点是未见 IE 场景泛化，不是持续参数整合和存储管理。 |
| [LoRA-LEGO, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b54e0146a82945f01e69c2e3309ba925-Abstract-Conference.html) | 按 rank/最小语义单元聚类并重组 LoRA | 主要是离线 LoRA 合并，不涉及新旧 IE 场景准确率约束下的增量管理。 |
| [KnOTS, ICLR 2025](https://research.ibm.com/publications/model-merging-with-svd-to-tie-the-knots) | 用 SVD 把多个 LoRA 对齐到共享空间后合并 | 重点是离线模型合并，不是给定 Schema 的持续场景接入。 |
| [PCLR, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5a5acfd0876c940d81619c1dc60e7748-Abstract-Conference.html) | 压缩旧参数、合并相似任务、释放容量给新任务 | 主要针对多模态持续指令调优，未处理 IE Schema 和场景兼容性。 |

## Overall Novelty Assessment

- **Score**：6/10。
- **Recommendation**：PROCEED WITH CAUTION。
- **为什么不是 ABANDON**：目前没有找到一篇已发表论文同时覆盖“给定 Schema 的多场景 NER/IE、共享 LoRA 基/场景系数/可选残差、按新旧准确率和存储成本做容量决策”。
- **为什么不是直接 PROCEED**：CAST、Share、Meta-UCF、K-Merge++、CONEC-LoRA、CL-LoRA 和 CoDe-LoRA 已分别覆盖共享低秩空间、场景系数、持续合并、共享/特定 LoRA 和成本扩展。若方法只是把这些组件放到实体抽取上，差异会被认为较薄。

## Minimum Verifiable Delta

较清晰的最小差异是：

> 对新场景先得到临时 LoRA，计算它在现有共享低秩基上的投影；优先只保存场景系数，只有当残差带来的新场景 F1 增益相对于额外字节足够大、且旧场景性能满足约束时，才分配最小 residual rank，并据此更新共享基。

这要求方法真正学习或估计“共享性”，而不是仅使用 Schema 字面相似度或固定合并权重。

## What Would Carry the Paper

- 把“可共享场景”定义为一个功能兼容性：共享后多个场景都达标且参数成本下降；
- 展示 Schema、文本分布和 LoRA 几何相似度对兼容性的预测关系；
- 比较独立 LoRA、简单合并、固定共享 LoRA、CAST、Share、Meta-UCF、K-Merge++ 和 MoLE-CIE；
- 报告新场景 F1、旧场景遗忘、总存储、每场景参数增长和训练/推理开销；
- 做 coeff-only、固定 residual、adaptive residual、去掉 Schema 条件、固定/可变 rank 和不同数据访问范围的消融；
- 同时给出业务模式（历史数据可访问）和受限数据模式，避免把业务设定误称为无回放持续学习。

## Main Risks

1. 已知 Schema 可能使问题退化成简单的任务 ID 选择；需要把贡献放在参数共享/容量分配，而不是路由器。
2. 如果每个场景都需要大残差，说明共享基不能带来实际成本收益。
3. LoRA 因子分解不唯一，不能只用矩阵余弦相似度判断共享，应结合函数行为和验证集影响。
4. 成本核算必须包括共享基、场景系数、残差、路由器和 checkpoint，而不是只计算 LoRA 矩阵。
5. 旧数据可访问会削弱严格持续学习叙事，论文应明确它研究的是增量参数管理和成本控制。
