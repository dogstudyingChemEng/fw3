> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../../README.md)。

# R241 文献与范围修订备忘录

核查日期：2026-12-02。状态：**文献核查与待应用文字建议已完成；不是修订稿，也不是新实验结果验收。** 本文件仅服务于实验计划 §10 的 R2-1、R2-2、R2-3、R2-4、R2-5、A1、A2。没有修改论文、报告、冻结模块或测试，没有训练或模型推理，没有对外发送消息或发布工件。B1–B3 主实验结论须待根任务回收并核验，不从本文献核查推出实验通过。

## 1. 输入版本与核查方法

已阅读以下本地输入，以及旧冻结 SSR 实现；审稿意见针对的是大纲，不能把其描述直接当作当前全文事实。

| 输入 | SHA-256 |
|---|---|
| `refine-logs/peer_review_20261202/inputs/peer_review_report.md` | `d82ec299c7bf6ec28fed3785583a3138b3032b7e775f1fd8975d9170ebc792f8` |
| `refine-logs/peer_review_20261202/EXPERIMENT_PLAN.md` | `903a085e7d364e92a1201b248c6981e3d35ba304142d5218fef815315b98deaa` |
| `论文初稿_模式重叠感知的增量实体抽取参数管理.md` | `aa5e534e116962ec60b07ec2908f06d4382db634c0e0b9fa991544cd2af52669` |
| `实验总结报告_给导师_20261201.md` | `eb7761a6d712f4a40e8f3d760c7a03b86fb69cdab84a715bfcd80d90acd41708` |
| `scfc_lora/supplement/merges.py` | `b4c6009e7c3c9eb6ff58151707bfc42bc8db65a18db6605e1bbdacc5994cc8ec` |
| `scfc_lora/supplement/packages.py` | `235c35505b4b4b711502d5a3117ad1c00941592d493e022e44a8fb47f8df7ee3` |
| `scfc_lora/supplement/merge_worker.py` | `a08a34e03dc514673480c738326a660190ba333827fa54ddbe5a0cf26a29d8ba` |

按 [research-lit 技能（原始证据未打包）](../../LOCAL_EVIDENCE.md#local-2e14fb32d1d6)先查本地文献：限量扫描 20 个候选 PDF 的前三页，未在该扫描范围找到下述主要新增文献；这不是全库不存在的结论。当前没有可用的 Zotero/Obsidian 连接，本地 arXiv 下载 helper 与安装清单亦未找到，故用官方论文网页、作者 arXiv 原文和会议论文集核查。仅将原始论文/官方网页作为结论依据；没有创建下载件或第二份文献库。预印本与会议版本按 arXiv ID/题名合并，不重复计为不同工作。

以下“已核实”指相应原文或官网支持所列窄主张，不代表复现实验或全篇技术审计。版本页提供元数据，正文链接提供机制和条件；不能用摘要的概括覆盖正文限制。没有实施穷尽式新颖性检索，因此不背书审稿意见中的“无在先同框架工作”。

## 2. R2-1：Compress then Serve 与参数化边界

**已核实正式年份为 ICML 2025，2024 是预印本年份。** Rickard Brüel Gabrielsson 等，*Compress then Serve: Serving Thousands of LoRA Adapters with Little Overhead*，PMLR 267:18062–18095。正式引用入口为 [PMLR](https://proceedings.mlr.press/v267/gabrielsson25a.html)，技术定位参见 [作者版本 v4，§3.1–3.2，PDF 第 3–4 页](https://arxiv.org/pdf/2407.00066v4)。

原文联合拟合多个更新的共享左右基与各自缩放矩阵，目标为各 LoRA 重构误差之和；JD-Full 的每适配器系数为 `r×r` 矩阵，JD-Diag 为 `r` 个对角系数，两者基的约束也不同。它还支持联合压缩簇，保留各适配器的不同更新；不能写成“所有先驱只产生一个全局合并模型”。§6.1 说明先按 Frobenius 范数归一化、测试前恢复尺度，并限制迭代次数。

| 比较项 | 原文已核实内容 | 本项目当前范围 |
|---|---|---|
| 字典来源 | 多 LoRA 联合优化共享基，可聚类 | 预先固定单一源，源更新 SVD 后固定字典 |
| 每场景表示 | JD-Diag 或 JD-Full 缩放矩阵 | 每原子标量系数，另加低秩残差或独立回退 |
| 决策对象 | 压缩与服务一组已有适配器 | 已知场景身份下，开发集选择残差秩/回退与库存计费 |
| 数值格式 | **系数保存 dtype 未核实** | 当前协议的系数 FP32；因子保存/重载与计算精度分别披露 |

检索作者正文/附录的精度、字节与内存描述，未找到足以断言其系数保存为 FP32/BF16 的依据；参数个数不是实际文件字节。**待核查 `CTS_COEFFICIENT_DTYPE`：不得把“没找到”写成“原文不规定”，也不得宣称双方位宽完全相同。** 若未来比较实际字节，需核对原作者对应实现提交及序列化张量；本任务未做该比较。

待应用定位句：本文沿用共享基加任务系数这一既有路线，评估固定源条件下的开发准入、独立回退和存储核算；这些组合在本文协议中的经验表现不构成共享参数化首创、全局最优性或未来任务精度保证。当前全文已有类似克制定位，应补确切引用与差异表，不恢复大纲中“新架构”的暗示。

## 3. R2-2：合并崩塌与谱过累积，不能只凭题名划界

**Merge Collapse 确有原文。** Jungseob Lee 等，*Predicting and Repairing Merge Collapse in Large Language Models*，2026-10-02 的 [arXiv:2610.03199v1](https://arxiv.org/abs/2610.03199)。本次未确认正式评审会刊，引用为预印本。[原文 §3、§4、§5.7](https://arxiv.org/html/2610.03199v1)讨论任务向量干扰预测及 PRISM 层级修复；§4.2 已有依抵消程度选择修复或保留平均的门控。因此“既有合并都默认无条件融合/没有拒绝”是过宽陈述。

适当划界是：该工作针对合并更新的风险评分和修复操作；本项目针对带场景身份的部署库存，在共享表示与独立适配器之间作开发决策。两者门控对象与所用证据不同，不应把后者包装为最早的合并风险门控；当前也没有与 PRISM 作同预算实验，不能断言优于它。

**Spectral Over-Accumulation 亦已核实。** Yayuan Li 等，*When Shared Knowledge Hurts: Spectral Over-Accumulation in Model Merging*，ICML 2026，PMLR 306:69355–69375，[正式记录](https://proceedings.mlr.press/v306/li26ep.html)；[arXiv:2602.05536v2，§3–4](https://arxiv.org/html/2602.05536v2)。原文分析更新在谱方向上的重复累积，并用 SVC 校准奇异值、保持相应方向。

本项目的实体类型集合 Jaccard 与参数谱重叠不是同一量。类型集合相同也可能存在文本域和条件分布变化；尚无证据把两种重叠单调对应，或把“谱方向重叠可能有害”解释成“类型集合重叠越大越宜共享”。当前 P 不使用模式预筛，模式筛查只属于 O-P。可回答“为何选 Jaccard”：它是已有 schema 可得的低成本启发式；**不能回答成已证明优于谱特征**。SVC/PRISM 的比较属于未执行扩展，不补造结果。

## 4. R2-3：SSR-Merge 原文与本项目 NER 适配差异

Zhengxuan Wei 等，*SSR-Merge: Subspace Signal Routing for Training-Free LoRA Merging in Diffusion Models*，ICML 2026，PMLR 306:133561–133580，[正式记录](https://proceedings.mlr.press/v306/wei26e.html)。[原文 arXiv:2606.10617v1](https://arxiv.org/html/2606.10617v1)的主体是扩散模型，**附录 D 还报告 GLUE 扩展**；不能写成“文献没有此方法”，也不能写成“原文只评估图像、从未涉及语言”。来源不是 Twin-Merging 或 Task Singular Vectors 的猜测对应。

原文 §3.2 式 (2)–(5) 拼接各任务低秩因子，令 `Z_k=A_concat X_k`，累计 `G=Σ Z_k Z_kᵀ` 和分块方向统计 `Q`，求 `R=QG⁻¹`。§3.4 式 (14) 将路由吸收入因子；Algorithm 1 的校准前加载对应任务 LoRA。§3.5 的扩散校准采用代表性提示和单个时间步；附录 H 说明实验使用无正则 OLS。以下实现对照来自已冻结本地代码，不改动它。

| 环节 | 本项目实际实现 | 披露含义 |
|---|---|---|
| 源因子 | `source_svd_factors` 吸收原 scale，以 SVD 平衡平方根因子表示秩 8 源 | 不是默认直接沿用原 checkpoint 的 A/B 坐标 |
| 激活 | `capture_base_inputs` 关闭所有 adapter gates；各域 train 前 32 个原始文本，最长 128 token；复用前 8/32 句激活 | **base-only**，不是原算法校准时加载各任务 LoRA；不输入金标，但需前向计算 |
| 路由求解 | FP32 的 `Q @ torch.linalg.pinv(G)`，记录 Gram 谱/有效秩/条件信息 | 用伪逆处理实际数值系统，不能无条件套用原文可逆情形结论 |
| 维度与截断 | 五个秩 8 源，Gram 为 `40×40`；对组合更新再次 SVD，输出秩 8/16/18 | 输出秩不改变源 Gram；额外压秩是本项目近载荷适配 |
| 包与选择 | 平衡因子保存为 BF16 后重载；8/32 校准句数按完整 CrossNER dev 实体宏 F1 选择 | 无梯度合并不等于零成本；开发选择使用标签，不能称整个流程无监督 |

代码锚点：[merges.py](../../../scfc_lora/supplement/merges.py#L138)、[merge_worker.py](../../../scfc_lora/supplement/merge_worker.py)、[packages.py](../../../scfc_lora/supplement/packages.py)、[campaign.py](../../../scfc_lora/supplement/campaign.py)。表中 dtype 需区分分解/统计计算、序列化及模型执行，不以基座 BF16 代指全部步骤。

建议表格名称为 **“SSR-Merge（生成式 NER 适配：base-only 校准及输出压秩）”**。差异可能影响效果，但本次没有消融其影响方向或幅度。只能报告登记实现下的结果，不能将适配版弱结果解释为原论文在原任务的失败；其理论最优性也不自动传递为截断、量化重载后的 NER F1 保证。

## 5. R2-4：LoRA 回收与生成式 NER 边界观察

### 5.1 回收观察有确切出处，但条件不可省略

Haokun Liu 等，*The Appeal and Reality of Recycling LoRAs with Adaptive Merging*，ICML 2026，PMLR 306:76767–76793，[正式记录](https://proceedings.mlr.press/v306/liu26bh.html)；[作者 v2，§5 Q3、Figure 3，PDF 第 7 页](https://arxiv.org/pdf/2602.12323v2)。研究考察公共 LoRA 池及有限目标任务适配数据。精细评估选源与随机选源差距很小这一观察，依赖池内**包含目标任务训练的 LoRA**；不含它时，正文明确评估选源优于随机。随机选 LoRA 与把其他 LoRA 参数随机初始化是两项不同消融；后者保留目标任务 LoRA。§5 Q5 的高相关受控池仍可产生正迁移。

因此不能写“精细选源与随机选源普遍等价”，也没有统计等价检验可借用。不能把这一结果归给 AdaMerging 原论文，或当作固定源 P 不需要强独立基线的证据。待应用句：在该公共池和适配设置中，加入目标任务 LoRA 后额外来源的选择收益有限；这一限定观察提示需要检验复用收益来自何处。

另一区分：Mei-Yen Chen、Thi Thu Uyen Hoang、Michael Hahn、M. Saquib Sarfraz 的 [*Position: Pause Recycling LoRAs and Prioritize Mechanisms to Uncover Limits and Effectiveness*，arXiv:2506.13479](https://arxiv.org/abs/2506.13479)是 2025 预印本立场文，讨论特定组合任务中的限度；本次未确认正式会刊，不能借其立场证明任意复用无效。

**当前参考文献第 6 项存在确定的标识符错误：** [arXiv:2409.16167](https://arxiv.org/abs/2409.16167)实际是 Ziyu Zhao 等的 *Merging LoRAs like Playing LEGO: Pushing the Modularity of LoRA to Extremes Through Rank-Wise Clustering*，不是 Pause Recycling 立场文。建议将回收实证、Pause 立场文各保留一个准确条目，消除与当前第 15/16 项的混淆；若正文没有讨论 LoRA-LEGO，不应以错误说明保留其 ID。

### 5.2 生成式 NER：已有窄证据，2024 期刊对应关系仍待核查

已核实 Ying Mo 等的 [*Multi-task Transformer with Relation-attention and Type-attention for Named Entity Recognition*，arXiv:2303.10870](https://arxiv.org/abs/2303.10870)，作者页注明 ICASSP 2023。其摘要报告所考察生成式模型的实体边界和类型检测不足，并据此设计辅助任务。这支持“已有研究观察到边界检测问题”，不支持“一切生成式 LLM 都有系统性跨度偏差”，更不能替代本项目解码器和 span 对齐核验。

审稿所指 2024 期刊条目的定位线索为 *Multi-Task Multi-Attention Transformer for Generative Named Entity Recognition*，DOI `10.1109/TASLP.2024.3458796`、[IEEE 文档 10679732](https://ieeexplore.ieee.org/document/10679732/)。本次出版社页受访问验证阻挡，**未完成该版本作者、内容与 2023 论文关系核查**；题名不同，不能直接视作同文换年份。保守做法是暂用已核实的 2023 窄表述，或删去强泛化句；不要把此待核查线索写成已验证期刊依据。

## 6. R2-5：并发库存不等于持续学习抗遗忘

Natawut Monaikul、Giuseppe Castellucci、Simone Filice、Oleg Rokhlenko 的 *Continual Learning for Named Entity Recognition*，AAAI 2021，[官方论文 PDF](https://ojs.aaai.org/index.php/AAAI/article/download/17600/17407)，研究实体类型依次扩展以及旧知识保持。Jiangpeng He、Zhihao Duan、Fengqing Zhu 的 *CL-LoRA: Continual Low-Rank Adaptation for Rehearsal-Free Class-Incremental Learning*，CVPR 2025，30534–30541，[官方论文 PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/He_CL-LoRA_Continual_Low-Rank_Adaptation_for_Rehearsal-Free_Class-Incremental_Learning_CVPR_2025_paper.pdf)，研究视觉类别增量学习；**CL-LoRA 不是 NER 基线**。

当前全文引言已经明确“固定单源、静态多场景服务库存”。待应用一句可保留为：本文假定场景身份与每场景验证参照可用，评估并发服务的部署存储和精度；没有验证按时间到达、旧数据不可得时的长期保持或灾难性遗忘。将上述论文作为背景时须写明任务差别，不以“增量”一词暗示已完成持续学习实验。

## 7. A1/A2：当前 ARR 官方要求与实际稿件状态

此处 A1/A2 是审稿问题编号，**不是** Responsible NLP 清单中的同名条目。当前报告曾讨论 TMLR；若最终选择 ARR/ACL，才应用以下检查，具体投稿周期仍需重新确认。查询依据为 2026-12-02 的 [ARR CFP](https://aclrollingreview.org/cfp) 与 [Responsible NLP Research](https://aclrollingreview.org/responsibleNLPresearch/)。

CFP 要求独立且标题为 **Limitations** 的节，置于结论后、参考文献前；该节不计主文页限，不可塞入新方法或结果。**当前中文全文已经有顶层“七、局限”，位于“八、结论”之前**。因此真实待办是英文投稿版标题/位置适配与内容补齐，不是沿用审稿大纲的“完全没有独立局限节”。清单页面较宽泛的组织建议不能覆盖 CFP 的具体结构要求。

双向匿名要求覆盖正文、补充材料及仓库链接。当前没有经验证可公开交付的匿名仓库，不能添加虚构链接或宣称“全部代码数据已发布”。本地用户名路径、日志和元数据只应在未来匿名发布副本中清理，同时保留内部原始证据链。非匿名预印本并非一律禁止；投稿表的预印本选项有各自约束。引用有正式版本的论文时应使用正式记录。是否属三个月内同期工作取决于**实际投稿截止日**，不能仅凭“2026 年”要求额外实验，也不能现在宣告 Merge Collapse 获豁免。以上均据 [CFP](https://aclrollingreview.org/cfp)。

Responsible NLP 清单通过投稿表填写，自 2024 年 2 月起不是必需的单独 PDF。Yes 应给出确切章节，No 应说明缺失；不能默认全 Yes。与本项目相关的准备项是工件版本和许可、派生任务与划分统计、完整计算和选择成本、随机性与区间含义、评测器设置、适用风险及 AI 协助披露。尚未核实的模型/数据发布权限应如实标缺，不能由“本地可读”推成“可再分发”。[官方清单](https://aclrollingreview.org/responsibleNLPresearch/)

匿名可用性声明只能在事实具备时填入，例如“可复现工件包括冻结配置、选择清单、原始预测、计量清单及重算脚本；匿名访问方式见〔实际可用链接/补充材料位置〕”。方括号是待办占位，**不可原样用于投稿或自动承诺未来发布**。当前任务不承担投稿提交、匿名打包或许可证完整审计。

## 8. 改稿时必须保留的本地证据边界

这些条目来自当前论文/报告与已登记协议，不因新增文献或新增组合而消失：

1. 两套官方 test 已有历史使用；新冻结组合与新随机种子不构成独立新语料确认。需区分本轮冻结后不看 test 选择，与历史开发期间从未接触 test。
2. Few-NERD 是正例句上的粗类型连续段任务，可能合并细类型边界；11 个场景不是 11 个独立领域。5,500 个场景测试行只有 5,055 个唯一文本，训练种子共用数据。CrossNER 官方划分也存在重复文本。
3. 保留被截断输入但保留完整 gold 的已登记样本 `H1 / fewnerd/test/5438`，以及对应任务解释；不能为提高结果事后剔除。
4. 实体集合 F1 与位置敏感 span F1 同报；二者未经证明与官方 evaluator 等价。文献的边界问题不能成为本实现低 span 表现的归因证据。
5. 原报告 P 的 Few-NERD 3/5 与跨度失败是历史已核验范围内的结论；新 B1–B3 未回收时不能替换它们，也不能将 O-P、反事实选择或扫秩最优点升级为原主策略。I3 是强简单替代，必须保留。
6. 少量种子配对区间不等于等价检验；场景—种子项存在依赖，通过次数不是未来可靠性的置信下界。没有新证据就不扩大到更大模型、自然连续接入或未见语料。
7. 部署参数载荷、唯一包文件字节加实际路由 manifest、训练/选择成本、显存是不同口径。共享与合并的预算及场景条件化表示不同；SSR 的校准、分解与压秩成本不得省略。保持审计 WARN 与语义暂定的原有限定。

## 9. 完成与开放项

| 审稿项 | 本次交付 | 仍需后续行动 |
|---|---|---|
| R2-1 | 正式年份、JD-Diag/JD-Full、共享基流程和本项目差异已定位 | CTS 系数序列化 dtype 未核实，不填猜测 |
| R2-2 | 两篇原文存在性、机制与边界已定位 | 无 PRISM/SVC 比较实验；不声称首创或优越 |
| R2-3 | SSR 原始公式、任务范围、附录 GLUE 及冻结实现差异已对应 | 改稿时明确适配标签；不能宣称原任务忠实复现 |
| R2-4 | 回收 Figure 3 的条件已定位；错误 arXiv ID 已识别；2023 NER 窄证据可用 | 2024 TASLP 版本因官方访问受阻仍待核实；不保留无依据强表述 |
| R2-5 | NER 持续学习与视觉 CL-LoRA 来源已定位 | 继续保留静态库存/旧数据可用的任务边界 |
| A1/A2 | 当前稿件结构与当期官网对照已完成 | 最终周期复查、匿名工件与许可审查、真实链接和逐项清单尚未交付 |

覆盖回执：本次围绕指定问题核对 10 个有明确原始记录的论文对象（含纠错用 LoRA-LEGO），其中 2023 NER 证据限于作者摘要及会议信息；另有 1 个 2024 TASLP 版本线索未完成原文核查。官网规范核对 2 页。关键技术来源读至对应章节/附录，CTS 和回收文记录了可核对 PDF 页码；其他采用章节、公式、算法锚点，不猜页码。此交付是可应用的文献/范围备忘录，**不是全部参考文献审计、匿名发布完成证或新增实验成功声明**。
