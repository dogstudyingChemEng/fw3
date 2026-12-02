> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../README.md)。

**总体判定：FAIL（当前文稿的已审计历史主张）；本轮补实验为 WARN／阶段性审计，尚不能认证最终结果。**

未发现本轮已完成工件存在模型输出充当金标、F1 自归一化、原始计数错配或部署包字节虚报。FAIL 来自仍未修正的历史数字与算法语义，不是要求停止正在运行的实验。

审计从原始代码、数据、预测、权重与作业回执独立开展。数值复核固定快照为 **2026-12-02 00:30:04–00:30:24（Asia/Shanghai）**；状态闭合检查为 00:32:52。期间输入继续增长，未追逐后续预测。请求路线为 `gpt-6-astra / ultra`；实际后端模型和推理档位未被宿主独立暴露，不将请求值写成实际身份。语义判断为 Codex 同系列暂定审查，不声明跨系列接受。

**A. Ground truth provenance：WARN**

真实标注来源和转换链通过确定性检查：全部 18 个来源文件、3 个 Few-NERD 原始 Parquet 哈希匹配；独立重建的 5,327 条 CrossNER 和 188,239 条 Few-NERD 数据与现有转换完全一致，33 个 Few-NERD 场景／划分抽样序列均复现。CrossNER 来自 BIO 标注，Few-NERD 来自 Parquet 的标签列；正式预测中的 gold 来自数据对象，不来自模型输出。证据：[data.py:50](../../scfc_lora/supplement/data.py#L50)、[runtime.py:370](../../scfc_lora/supplement/runtime.py#L370)、[独立来源重建证据（原始证据未打包）](../LOCAL_EVIDENCE.md#local-9a2dc9b9dcd1)。本次验证本地来源链与哈希，没有声称验证远端发布方真实性。

需要明确三个边界：

- CrossNER 保留完整官方分区，但存在规范化文本跨分区重复：train/dev 5 组、train/test 8 组、dev/test 38 组。2,506 条 test 场景记录对应 2,484 个唯一文本，不能称为完全去重的留出集。
- Few-NERD 是类型过滤、仅保留至少一个目标实体的自定义粗类型场景。清理后所选数据跨分区文本重复为零，但 5,500 个 test 场景记录只有 5,055 个唯一文本，场景并不独立。转换器按连续相同粗标签组成跨度，细标签变化有时被合并；所选 train/dev/test 分别有 16/14/7 个受影响场景实体，涉及 15/8/6 个来源句子。例如 `fewnerd/test/15603` 的 “Democratic Florida State Senator” 被记为一个 organization 跨度。证据：[转换代码:112](../../scripts/repair_ner_datasets.py#L112)、[边界例证（原始证据未打包）](../LOCAL_EVIDENCE.md#local-a83397e32276)。应称为粗类型连续段抽取，不能声称保留了官方细类型实体边界。
- 当前调用自定义 `compute_span_metrics`；本地 CrossNER 官方参考训练器调用 `conll2002_measure`，未执行其官方评测器，也未建立评测等价性。证据：[runtime.py:387](../../scfc_lora/supplement/runtime.py#L387)、[官方参考代码:76（原始证据未打包）](../LOCAL_EVIDENCE.md#local-022964428e23)。

进一步比对冻结协议：计划第 244、265、396 行明确使用既有 normalized 数据和转换器，第 404 行“原文/token/实体不变”处于去重处理语境；协议 `fewnerd_dedup=…preserve_tokens` 也被满足。所选实体确实逐一保留 normalized 来源的跨度，因此**未发现冻结后的协议执行偏离**。但 `m0_data/README.md:3` 的“原始 token/实体下标”若被理解为原始细类型实体边界全部保留，则该表述不成立。应补充自定义粗类型任务限定；不应静默修改冻结数据。逐划分全部受影响 ID、计数口径和代码／协议比对见 [边界与协议审查（原始证据未打包）](../LOCAL_EVIDENCE.md#local-a45c936f5005)。

**B. Score normalization：PASS（限已检查计算链）**

两类原始 F1 均按 TP/FP/FN 计算，没有除以模型自身最大分、均分或预测分数的归一化。[span_metrics.py:9](../../scfc_lora/span_metrics.py#L9) 实现常规 precision/recall/F1；恢复率分母是同种子、同场景、同划分 I8 的金标 F1，零参考返回 undefined，不制造满分：[decisions.py:63](../../scfc_lora/supplement/decisions.py#L63)、[decisions.py:305](../../scfc_lora/supplement/decisions.py#L305)。源完整 dev 的原始 I8/r0 F1 与恢复率分别为：

| seed | I8 F1 | r0 F1 | r0/I8 |
|---|---:|---:|---:|
| 13 | 0.488466 | 0.489901 | 1.002938 |
| 42 | 0.475546 | 0.474212 | 0.997195 |
| 123 | 0.470056 | 0.467066 | 0.993638 |

恢复率超过 1 是相对 I8 的改善，不是绝对准确率超过 100%。三者满足预设 dev 门槛，不保证 test 达标。

必须同时保留指标语义：entity-set F1 忽略位置和重复提及次数，错误下标仍可能得满分；span-multiset F1 则按起止词元与类型匹配。两者均有原始分数和计数，不能由实体集合恢复率推断跨度恢复率。[span_metrics.py:47](../../scfc_lora/span_metrics.py#L47)、[runtime.py:397](../../scfc_lora/supplement/runtime.py#L397) 明确体现这一差别。

**C. Result existence and numeric accuracy：FAIL（历史文稿）；本轮完整结论 pending**

本轮固定快照包含 **453 份完整指标文件：387 份 dev、66 份 test，共 192,519 行预测**（164,388 dev、28,131 test）。逐行重新解析原始生成，核对样本、文本、token 数与冻结金标，并独立重算两类 TP/FP/FN/P/R/F1，全部在 `1e-12` 容差内匹配。72 个冻结核心／I3 dev 标量也匹配。计数包含同一数据被不同候选重复评估，不能当作独立样本数量。详见 [raw_evidence_results.json（原始证据未打包）](../LOCAL_EVIDENCE.md#local-2c71c79e8a09)。

历史材料有两项明确不通过：

1. [论文第 170 行](../../论文初稿_模式重叠感知的增量实体抽取参数管理.md#L170) 把 `0.902` 写成 faithful 主表最低恢复率。直接重算 `crossner_faithful_20261118T074617Z/seed_13.json`、`seed_42.json`、`seed_123.json` 的逐域分数，三个种子最低恢复率实际为 **0.970110798、0.890550980、0.943111701**，仅 **1/3** 全域达到 0.95。0.902 来自另一先导运行，不能用于该主表。
2. [摘要](../../论文初稿_模式重叠感知的增量实体抽取参数管理.md#L12)、[主方法讨论](../../论文初稿_模式重叠感知的增量实体抽取参数管理.md#L319) 将旧 **19.97%** 解释为验证门槛下的秩下限二机制。实际 [derive_fair_ablation.py:81](../../scripts/derive_fair_ablation.py#L81) 先在 r1/r2/r4 中选秩，再强制提升到至少 r2，未重验。seed123/ov60 的 r1 验证恢复率为 **0.955312460**，提升后的 r2 为 **0.936611282**，低于 0.95。旧 test 的 3/3 算术仍成立，但最终部署秩在 dev 全部达标仅 **2/3**。严格先排除 r1 的旧池离线重算为 **14.971955%**；这也不是本轮 V2 结果。旧 **11.638622% / F1 0.628507 / test 3/3** 属于另一配置，应独立保留。

历史 faithful 的主要均值可复现：I8 `0.484751057 ± 0.006851901`，SCFC `0.480229546 ± 0.010162230`（样本 SD）。SCFC−I8 的三种子配对差为 `[-0.000815852, -0.015627497, +0.002878816]`；均值 `-0.004521511`，样本 SD `0.009793867`，95% t 区间 **[-0.028850826, +0.019807804]**。不能称等价。历史原始逐句生成与对应低秩部署包缺失，因此这只是逐域分数与聚合重算，无法认证旧模型的原始 TP/FP/FN、跨度 F1 或实际 BF16 重载精度。证据：[独立历史复算（原始证据未打包）](../LOCAL_EVIDENCE.md#local-03d9a0f93152)。

闭合检查时三个 `test_complete.json`、`crossner/summary.json`、`m3_go.json`、`fewnerd/summary.json` 均不存在。`claim_evidence.json/status=pending` 与实际一致。尚无本轮完整 C1、C2、I3 比较、配对统计或 B4 外推结论；未把缺失值补零，也未借用历史结果填充。

**D. Called code and persisted deployment：PASS（已完成路径）**

正式路径是保存部署包 → 清除现有槽 → 从磁盘加载因子／字典／系数 → 生成 → 保存原始预测与两类指标。并非只定义评测函数：[run.py:43](../../scfc_lora/supplement/run.py#L43)、[run.py:109](../../scfc_lora/supplement/run.py#L109)、[runtime.py:346](../../scfc_lora/supplement/runtime.py#L346)。合并模型同样重载并生成：[merge_worker.py:234](../../scfc_lora/supplement/merge_worker.py#L234)。

38 个 M0 冻结文件加协议哈希全部匹配，包含基座权重；159 个冻结部署文件哈希全部匹配。CPU 反序列化实际张量，按 `numel × element_size` 计费，与部署回执一致；11 个已成功作业的 exit=0、回执哈希、完成标记哈希及身份全部匹配。BF16 磁盘因子加载后以 FP32 运算，磁盘载荷不能写成运行显存。证据：[packages.py:91](../../scfc_lora/supplement/packages.py#L91)、[lora_composition.py:58](../../scfc_lora/lora_composition.py#L58)、[闭合证据（原始证据未打包）](../LOCAL_EVIDENCE.md#local-e37c3329ab2b)。

独立去重实测的共同成本如下；文件体积尚不含未生成的路由清单：

| 配置 | 张量载荷 B | 适配器文件体积 B |
|---|---:|---:|
| I8，五域 | 8,519,680 | 8,616,495 |
| F2 | 3,838,976 | 4,003,169 |
| F2-src0 | 3,412,992 | 3,557,822 |
| I3，五域 | 3,194,880 | 3,291,695 |
| TA-r16 默认 | 3,407,872 | 3,428,451 |
| TA-r18 默认 | 3,833,856 | 3,854,435 |

F2-src0/r16、F2/r18 均相差 **5,120 B 张量载荷**；实际文件差距更大，不能称精确字节相等。冻结 P 的 seed13/42/123 载荷为 **5,966,848 / 3,838,976 / 4,689,920 B**，仅证明这些选择的存储成本，不证明测试可行。最终总部署包还需加入实际路由清单。证据：[frozen_cost_evidence.json（原始证据未打包）](../LOCAL_EVIDENCE.md#local-27d2f56160c5)。

最终汇总函数会再核对原始预测和清单金标，但尚未执行完成；本次 PASS 不覆盖其未来产物。

**E. Scope, selection and independence：WARN**

实际已完成的是一个模型上的 CrossNER 五域、三种子，共 **69 次训练／11,850 步**及完整 dev；315 份 TA/SSR 配置×域 dev 评估包含在 387 份 dev 指标中。训练长度筛除有明确 dropped IDs，重复候选训练合计记录 843 次样本筛除，不能把输入句数都写成实际训练可用数。Few-NERD 当前只有冻结数据准备，没有正式结果。

验证选择和时间顺序检查通过：独立从 dev 重建七策略、全部 B1 全局校准选择、基线及测试并集，与冻结记录一致。并集为 **226 个种子×场景×候选单元**，seed13/42/123 分别 66/80/80，预定生成 113,421 条；已检查快照中只完成 66 个 test 单元。00:30:04 观察到的 69 个 test 配置均属于冻结并集，无额外未注册候选。冻结完成于 UTC **16:19:27.667592**，三个 test 作业分别于 **16:19:35.512454、16:19:41.811197、16:19:48.324452** 启动；全部合并校准及 I3 分支先完成。证据：[selection_and_scope_evidence.json（原始证据未打包）](../LOCAL_EVIDENCE.md#local-1d781ce3941a)、[campaign.py:166](../../scfc_lora/supplement/campaign.py#L166)、[run.py:338](../../scfc_lora/supplement/run.py#L338)。这些是本地冻结／回执顺序证据，不是外部时间戳认证。

范围限制包括：

- CrossNER 的 P 与 O-P 因所有目标通过既定 Jaccard 门槛而结构等价，不能把两行相同解释成新筛查发现。
- 三或五个训练种子不是新数据划分；共享文本的 Few-NERD 十目标×五种子不能作为 50 个独立统计单位。两个历史 Level0 结果均记录使用全部 37,648 条 Few-NERD test，新组合不等于从未暴露的样本。
- 旧决策池所谓 test 实为官方 val 过滤后的后续切片：[recoverability_decision.py:69](../../scripts/recoverability_decision.py#L69)。旧阈值／秩下限缺少可核验的曝光前冻结；“测试集零参与决策”只能限定为脚本该次选秩读取 val，不能扩大成整个方法开发未受历史 test 影响。
- 存储接近不等于训练成本或表示能力相等。共享候选额外残差训练必须披露，TA/SSR/TIES 应分别判读，不能由 TIES 弱推出所有合并方法弱。
- 六组实际 SSR 诊断各有 32 个有限、满秩 40×40 Gram 矩阵；最大条件数约 10,802–13,707。现有“求解敏感性”仅是谱／条件数代理，没有独立扰动或精度敏感性实验；`ssr_numerical_audit.json/sensitivity_measure` 已明说这一限制，不能升级为实证数值稳定保证。

M3 的 2/3 仅决定 B4 算力投入；C1 的强表述仍需 CrossNER 3/3 或 B4 5/5 全场景达标且各有正节省。当前两者均不能提前判定。

**F. Evaluation classification：PASS（分类明确）**

| 评估 | 分类与可支持范围 |
|---|---|
| 当前 CrossNER 生成结果 | `real_gt`；真实 BIO 金标、自定义实体集合／跨度指标 |
| 已准备的 Few-NERD 协议 | `real_gt` 的自定义粗类型场景；尚无正式模型结果 |
| 旧 faithful 与旧单源决策分数 | `real_gt` 来源，但本次只能认证保存分数的聚合，原始预测链不完整 |
| gold→JSON→parser、故意错误下标 | 使用真实 gold 的确定性工程单元检查；其 F1=1 不是模型效果 |
| 源权重重构、同前缀 logits、SSR Gram | 无任务金标的数值工程诊断，属于 `self_supervised_proxy` 范畴，不替代真实标签评估 |
| 文稿历史本地算术题 | `simulation_only` 的规则生成任务；本次未全面审计其原始结果，不据此认证真实数学应用效果 |

本轮已审计正式路径未发现 `synthetic_proxy` 金标或 `human_eval`。吞吐、显存、两步 smoke 与代数字节曲线均须和科学效果结果分开。

**后续必须完成的审计事项**

1. 应用历史稿件修订，尤其 0.902 混用、19.97% 的实际算法、旧池来源和部署字节／表示区别。现有修订清单尚未应用。
2. 完整测试结束后复核余下冻结并集、成功回执、原始预测、两类指标、最终路由清单与总包字节，再独立重算每种子违约、C1、六组 C2、I3 和配对区间。缺失或失败继续保留，不择种子、不补零、不构造未测候选神谕。
3. 仅在 M3 明确生成后判断 B4 的应运行／预定不运行状态；B4 未执行不能填写外推结论。
4. 在方法与结果文字中增加 Few-NERD 粗类型连续段定义、CrossNER 官方重复及测试历史暴露说明。保持现有冻结实验，任何后续定义变化应另立版本。

本报告及证据仅写入指定审计目录；没有修改数据、冻结代码、实验工件或作业。完整输入哈希与时间记录见 [input_snapshot.json（原始证据未打包）](../LOCAL_EVIDENCE.md#local-bcea1805daa4)、[raw_evidence_results.json（原始证据未打包）](../LOCAL_EVIDENCE.md#local-2c71c79e8a09) 和 [data_provenance_evidence.json（原始证据未打包）](../LOCAL_EVIDENCE.md#local-9a2dc9b9dcd1)。初始快照覆盖 2,062 个文件；闭合记录保留其后 6 个可变输入的变化。**这份阶段性审计不认证尚未产生的未来结果，也不是投稿接受判断。**
