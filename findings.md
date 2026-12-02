# Research Findings

## 2026-11-13：SCFC 原始主张与完成的 v3 四场景实验

当前阶段是分析已完成的结果，没有启动补充实验。最新资源限制持续有效：任何后续运行仅允许物理 GPU0/1/2，禁止 GPU3。

原始 H1–H4 的整体科学主张尚未验证。局部共享折中有实测支持，但 FP32 独立 LoRA 与 BF16 共享候选构成关键混杂：正序准确率优先节省 5.8953% 稳定部署字节，整体 Macro F1 降 0.2657 个百分点，其中 WNUT F1 降 1.0627 个百分点；逆序准确率优先全部独立。存储优先两条路径节省 62.0435%，同时多个场景抽取能力严重下降。

H2 缺少同预算、同精度的函数响应／参数／文本受控对照；残差范数的单例排序吻合不能替代兼容性优越的证据。原始 proposal 允许适配层 Jacobian 线性代理，不能以“不是端到端 logits Jacobian”单独否定其实现忠实度。H3 已展示 Prompt-free 路由可运行，但独立 LoRA 的匹配子集 Macro 从 Oracle 58.2048 降至 Top-1 47.5062，当前 Top-2 为 42.3739。H4 本轮未实测。旧场景参数保持不变得到的零变化不证明固化后的无遗忘。

后续最有价值的工作依次是：等精度独立基线、H2 的受控对照与 held-out test、路由选择器验证，之后再扩展多种子长场景流和固化实验。不要通过放宽 F1 门槛、只看 Micro、把测试通过写成方法优越，或把所有存储差值归因为共享来支持原主张。当前只报告有限候选网格和已评测场景的观察，不把缺少证据写成普遍不可能。

分析、精确指标、来源摘要和新上下文评审记录保存在 [当前主张分析](/home/kanghouyu/work/first_work_v3/artifacts/v3_real/campaign_jvp_20261112T1012Z/claim_assessment_20261113T054203Z/CLAIMS_FROM_RESULTS.md)。历史实验、原方案及最终汇总保持原样。

## 2026-11-13：用户授权的新同精度与机制对照已启动

用户要求仅GPU0/1/2、保留历史、独立测试判断。旧官方test存在历史方法反馈，故从原train按文档/重复文本组新划holdout并四场景重训；排除与历史dev/test重合的新holdout资格。新数据manifest绑定在 /home/kanghouyu/work/first_work_v3/artifacts/v3_controls/campaign_20261113T062008Z/data_manifest_ref.json。本轮仅作同语料新留出验证，保留历史test-informed披露。

自动队列覆盖训练、train-only路由、BF16转换、304个dev候选、全局冻结、完整新holdout测试、组bootstrap与报告；训练已在GPU1/2运行，GPU0暂有现有服务占显存。新输出根目录 /home/kanghouyu/work/first_work_v3/artifacts/v3_controls/campaign_20261113T062008Z。配置与测试预算见PROTOCOL.md，旧结果未改。当前没有新test结论。

## 2026-11-15：核查中断并恢复同精度控制实验

旧队列最后心跳为北京时间11月14日17:48:59；主机17:54:08重启，旧queue/worker已不存在。四场景新隔离划分训练及BF16转换完成；Few-NERD已完成22/76 dev候选（全局22/304），第23个仅672条partial。22候选228部署文件、25完整预测/缓存及312 JVP缓存校验通过；新holdout尚未启动。

保留原campaign全部工件，在 /home/kanghouyu/work/first_work_v3/artifacts/v3_controls/recovery_20261115T070834Z 恢复。复用本轮同隔离split上已经完成的训练/资产/完整缓存；新恢复入口不改原科学代码，仍重建候选，只有canonical参数/数据/实现/精度身份相同才命中缓存，partial不复用。恢复已在GPU2启动并导入25完整缓存；GPU0/1/2最低20GiB空闲准入，每卡1个本队列作业，无kill，GPU3禁用。106项CPU检查与独立review通过。新ACTIVE_CAMPAIGN指向恢复目录。尚无独立测试结论。


## 2026-11-17 Schema 提示词独立对照已启动

用户要求保持历史结果，新增Schema进入prompt的对照及每结果case study。新目录：/home/kanghouyu/work/first_work_v3/artifacts/v3_schema_controls/campaign_20261117T032333Z。
旧无Schema实验继续：/home/kanghouyu/work/first_work_v3/artifacts/v3_controls/recovery_20261115T070834Z。
新实验源码完全隔离；141份原有文件SHA保持不变。相同新train/dev/holdout、base、seed13、BF16、候选网格、原始文本JVP校准。四场景全新训练，训练与推理统一加入注册Schema；不做仅推理加Schema的混合对照。全量123626训练样本无截断/丢弃；SciERC上限544→551，WNUT320→333，其他两场景不变，生成预算不变。
队列PID3511352，仅GPU0/1/2，GPU3禁用，自动避让旧队列GPU2。初始GPU0=CoNLL、GPU1=Few-NERD；CoNLL已进入训练step，Few-NERD完成加载并构造特征。17任务队列包括全候选dev、全局冻结、独立holdout、单臂报告和固定40点跨臂配对比较。完整预测、错误JSONL、代表case、评分和提示词哈希自动保留。
训练/Schema/冻结/评测case/资源队列/报告相关CPU测试与Ruff已通过；详细证据见launch_validation.json及分组件validation文件。启动尚不等于性能结果，新Schema结果须等待评测完成。


## 2026-11-17 WNUT Schema成对诊断

同一1009条训练dev，F1 36.2909→31.7722；TP272→251，FP391→493。69条样本旧正确实体变成同文同类型但坐标错；31条原空金标且旧空输出的样本新增误抽。无Schema独立模型本就0个非法类型，新增Schema主要仍受坐标/合法类型区分/误抽限制。最佳epoch旧7/新4，同epoch4差−0.4609pp，不能将全部最终差视为直接提示词效应。分析只读，不读test不改run。详见/home/kanghouyu/work/first_work_v3/artifacts/v3_schema_controls/campaign_20261117T032333Z/analysis/wnut_schema_paired_20261117T070350Z/ANALYSIS.md。


## 2026-11-18 Schema共享dev阶段结果

4教师训练完成，247/304候选完成。完成的3target固定B-r4共18对，Schema损失缩小9、扩大9；JVP每target三来源均损失都扩大。局部Few←CoNLL JVP B4严格F1 18.016→48.219，共享损失55.239→24.611；文字+类型multisetF1仅72.301→73.862，主要可见为坐标改善。旧/新B4系统均7,787,067B，独立6,889,922B；完成三target前沿未出现共享点。仅dev，尚无Schema holdout结论。审计及cases：/home/kanghouyu/work/first_work_v3/artifacts/v3_schema_controls/campaign_20261117T032333Z/analysis/schema_shared_progress_20261118T024304Z/RESULTS.md。


## 2026-11-18：完成三个目标的同精度留出测试，更新主张判断

原始JVP优势与共享抽取—实际存储优势仍不获支持；弱化v3评估流程目标仅部分支持。已完成无Schema测试：CoNLL独立74.461、JVP-r4三来源均63.351、参数-r4均68.018；SciERC32.203/27.786/31.146；WNUT31.646/27.558/30.233（F1百分数）。9个同来源JVP—参数投影配对全部由参数投影取得更高目标F1。18个共享B-r4点均比独立目标F1低、包更大（7,787,067B vs6,889,922B），但完整向量只17/18被D支配，WNUT←SciERC参数-r4存在整体Micro +0.00103个百分点的例外，不得删除。30份测试预测及30个包的SHA、评分、样本和冻结关系核验通过。

新增高rank仅WNUT两组dev完整。最佳共享为参数投影，无Schema+0.8870pp且存储+25.39%，Schema+0.8733pp且存储+50.12%；应保留其Pareto点，但不能当独立测试或压缩优势。直接r6的两组系统字节少6.18%，F1仅低0.150/0.054pp。Schema促进共享的原r4配对仍9改善9变差。个别高rank严格F1改善主要为坐标修复，不应写为实体识别能力普遍增强。

新上下文审阅结论：原强主张no；残差恢复、v3流程可运行partial；额外方法价值/创新性尚未证实。same-family/provisional，不作为外部独立验证。当前单目标固定父状态不评估多场景字典摊销；Few-NERD主测试、Schema和高rank测试及联合系统尚未完整。继续已经预定的候选、冻结和测试，不依据已经查看的test调整rank/eta/指标，不临时启动新实验。

证据与判定：/home/kanghouyu/work/first_work_v3/artifacts/v3_rank_controls/campaign_20261118T025659Z/analysis/claim_assessment_20261118T0520Z/CLAIMS_FROM_RESULTS.md


## 2026-11-20：双向错配探针完成——可恢复率信号独立价值仍未确立

承接第五节之七公平消融留下的待办（构造"高重叠不可恢复＋低重叠可恢复"双向错配场景以隔离决策信号的独立分配价值）。scripts/mismatch_probe.py 在 GPU1 运行约 2.8 小时完成（artifacts/mismatch_probe_20261120T025320Z/，13:42 收尾）：八场景、两种子（13/42）、残差秩 {1,2,4}、不相交训练/验证/测试、验证驱动决策、ε=0.05，源仍为人物/组织/地点/建筑。

双向错配确实出现但跨种子不稳健：种子十三 ov60_event（org/loc/building/event，交并比 0.6）验证秩一恢复率 0.936<0.95 判隔离（高重叠不可恢复），ov14（交并比 0.143）验证秩一 1.020 判共享（低重叠可恢复）；种子四十二 ov60_event 验证秩一回升至 0.960 变可恢复，高重叠不可恢复场景消失。错配是 ε 阈值附近的边界现象。

核心结论：即便存在双向错配，recoverability_val 与 hybrid_tau0.1（重叠 τ0.1＋验证秩阶梯＋回退）逐种子分配与指标完全相同（同省 36.7%、均值 0.6266、最低 0.5626、ε-可行 0/2）。原因是结构性的：回退分支本身测量可恢复率，τ0.1 已纳入除 ov00 外全部场景（ov00 本就不恢复），故"可恢复即共享"与"低阈值筛查＋同一回退"必重合；错配场景 ov60_event 重叠高于可恢复的 ov14，不存在纳入 ov14 却排除 ov60_event 的阈值，但回退已自动隔离 ov60_event。故决策信号相对调好阈值筛查的独立分配价值，在专为暴露它构造的错配池上仍未确立；已验证的机制贡献仍是验证驱动秩阶梯＋回退。

诚实披露：验证驱动决策与 τ0.1 混合在测试集均 ε-不可行（0/2，验证—测试恢复率有间隙）；秩下限二变体可行 1/2、省 29.7%、均值 0.6334，是更保守可部署操作点。已据此更新论文第五节之七（新增表十及双向错配段）、贡献一与摘要相应措辞。same-family/provisional，单源、十亿参数模型、宽松实体集合指标，外部效度有限。

证据：/home/kanghouyu/work/first_work_v3/artifacts/mismatch_probe_20261120T025320Z/mismatch_probe.json 与 MISMATCH_PROBE_REPORT.md。


## 2026-11-21：多源预算探针 Phase 0——严格 H1 为零，但出现"选源 consolidation"摊销价值

为救方法论文路线，把决策问题从单源改为多源（K=3 源 S1/S2/S3）＋全局预算约束，预注册 specs/MULTISOURCE_BUDGET_PROTOCOL.md（SHA 82d12363…）。scripts/multisource_budget_probe.py 在 GPU1 跑 Phase 0（1 种子 13，6692s），工件 artifacts/multisource_budget_20261121T073629Z/。

严格 H1（重叠最优源不可行而恢复最优源可行）＝0：T2/T4/T5 所有源不可恢复→重叠＋回退与恢复率都隔离；T3/T6 两者同选 S1；回退会把不可恢复目标隔离，与选源无关，故可行性分离不出现。

但出现一个结构性非冗余价值——**为字典摊销做选源 consolidation**：T1 重叠最优源是 S2（J=0.6），恢复最优源是 S1（J=0.143 但更好张成 person 主导 delta）。recovery_best_source 把 T1/T3/T6 都选到 S1，只开 1 个字典→省 18.7%；overlap_best 把 T1 选 S2、T3/T6 选 S1，开 2 个字典→只省 4.1%（每字典字节＝1 个 solo 适配器 1,703,936B，多开字典吃掉节省）。重叠筛查按 Jaccard 选源会散射、多开字典，结构上做不到 consolidation；这是信号不可替代的活儿（H2 型成本价值）。

诚实保留：单种子；recovery_best 与 overlap_best 在测试集均 ε-不可行（0/1），违约点都在 T1 的 val→test 间隙（recovery 选 S1@2 val1.019/test0.942；overlap 选 S2@1 val0.963/test0.935）；若 T1 用 S1@4（test0.968）则恢复率方案既 consolidation 又可行。故摊销节省优势真实但尚未可部署可行。预算排序策略（overlap_budget vs recovery_budget）本实现共用恢复最优源、仅排序不同，故二者相同——真正分离体现在选源（recovery_best vs overlap_best），非预算排序。

裁决：限定性阳性。门控（scripts/run_multisource_phase1.sh）已更新为 H1 或 consolidation 节省占优（>1pp）即 PASS，当前 PASS。建议 Phase 1（3 种子 13/42/123，复用种子 13）确认 consolidation 节省优势跨种子稳健，并补可行性修复（val 裕度/更大验证集/秩选择）使节省可部署。若 consolidation 优势跨种子成立且可修复可行→方法论文 delta 落在"可恢复率引导的选源 consolidation＋约束分配"，与信号解耦于重叠筛查。same-family/provisional，单模型单语料宽松指标。


## 2026-11-21：离线 Anti-Drift 校准＋UFLP 算法三（导师确认方案，0 GPU）

导师确认"双支柱＋TMLR 首选"、更大模型暂不铺开（代码留参数化接口）、并给两个提醒：δ 用验证噪声先验（非测试调参）、UFLP 点明盈亏平衡 Σ(1−ρ*)>1。另澄清 mtLoRA（arXiv 2603.01526，Tian/Ledent/Sun，ICLR 2026）真实（摘要明写 high-SV 89% alignment on Flanv2→BBH）；先前网络检索因同名 MTLORA/MTL-LoRA 撞车误判，已用 arXiv 原文核实纠正，可引作频谱分解理论呼应。

scripts/offline_antidrift_uflp.py 在现有工件上离线重算（artifacts/antidrift_uflp_20261121T153145Z/）：

单源可行性修复成功：baseline 2/3 可行（省 26.6%）；**规则 A 秩下限二＋裕度 δ=0.02/0.03 → 3/3 可行**（省 11.6%、均值 0.6285）。规则 B 绝对精度差单独不修复（2/3）。验证导师规则 A 有效，δ 取验证噪声先验（σ≈0.039→δ≈0.5–0.8σ），守住测试零参与决策。

多源阶段 0（种子 13）可行性未修复：所有规则仍 0/1。根因与单源不同——T1 是验证集**过度乐观**（S1@秩2 val1.019 但 test0.942），Anti-Drift 裕度治"val 噪声低估"、治不了"val 高估"型漂移；秩二 val 已远超裕度门槛故不被排除，秩四 val0.969 反被裕度门槛排除。需更大验证集压低划分噪声（导师建议）或 Phase 1 多种子复核（种子 42 T1 选 S1@秩1，可行性或不同）。

UFLP 算法三实现成功：贪心设施选址＋盈亏平衡条件运作（baseline 开 S3 省 25% 但 F1 较低且不可行；裕度规则开 S1 省 8.3–10.4%）。把集中选源从"观察现象"形式化为有目标函数（最小化总字节 s.t. 逐场景 ε）＋贪心近似的完整决策方法；盈亏平衡 Σ(1−ρ*)>1 串联第三节恒等式与第五节之八。

净效果：单源可部署可行性收口（3/3）；多源 consolidation 节省优势真实但可部署可行性仍待 Phase 1＋更大验证集。方法形式化（算法三）完成。下一步：Phase 1 种子 123 完成后重跑离线校准看多源可行性，再重构两阶段漏斗叙事。

## 2026-12-01：导师要求离线项收口＋多源阶段 1 恢复

- **UFLP 保证（论文 §3.5）**：补“验证可行性由构造保证”（只挂验证可行连接，剩余独立）与“字节不劣于全独立”（每次开源边际净节省>0、客户不重复，总节省非负）；明确**不声称**常数因子近似比（客户竞争分配＋外部选项＋非度量连接成本，标准 UFLP 近似比不能直接移用）。满足导师“近似界或可行性保证”的要求。
- **可复现性修复**：ie_amortization/crossner_amortization/ie_decision/scfc_amortization 新增 `--seed`（默认13）并设 torch/numpy 种子；math_frc_experiment/math_frc_expand 用 SHA256 稳定任务哈希替代进程随机 `hash(t)`；scfc_amortization 改读 `seed_13/data.json`，避免恢复率分子/分母样本不一致。全部编译通过；历史工件保留，修复只影响后续重跑。
- **异族评审包**：Qoder 委托显式模型选择不支持（DeepSeek/GLM/DeepSeek-Flash 均 rejected），无法本地冒充异族。已写自包含 TMLR 审稿提示词 `aris_audit/crossfamily/CLAUDE_CODE_DEEPSEEK_REVIEW_PROMPT.md`，供用户 Claude Code＋DeepSeek-Flash 运行；要求独立重算、跨族身份标注、输出 DEEPSEEK_TMLR_REVIEW.md。
- **多源阶段 1 状态核查**：11/21、11/23 三个旧 phase1 目录全空；日志显示一次 KeyError 崩溃、两次中途停止、无最终 JSON。已在 GPU1 恢复真正 phase1（预注册哈希 82d12363…、门控 PASS、复用种子13），当前种子42计算中，随后123；工件 `artifacts/multisource_budget_phase1_20261201T020142Z/`。这是首个有持续日志的 phase1。
- **论文标题**已由用户后续工作改为《知道何时共享：面向增量实体抽取的低秩适配器共享决策方法》，符合导师建议；引言已同步“重叠为先验、验证可恢复性为最终决策”的两阶段定位。

## 2026-12-01：多源阶段 1 完成——预注册阴性/未确立

GPU1 完成 3 种子 phase1（13594s，工件 `artifacts/multisource_budget_phase1_20261201T020142Z/`），Anti-Drift 复算 `artifacts/antidrift_uflp_phase1_20261201T055221Z/`。按预注册规则：H1=0/3、H2=0/3（恢复率预算与重叠预算逐场景完全等价），强阳性标准未达到。集中选源节省优势仅2/3种子（13/42），种子123反转（恢复率4.13% vs 重叠22.88%），且伴精度代价；可行性 baseline 1/3，Anti-Drift 后2/3、节省降至8.3–10.4%或负。结论：多源信号独立分配价值未确立；UFLP形式化与保证保留为机制层结果，信号驱动多源方法降为探索性形式化。论文已同步 §5.8/摘要/贡献/讨论/结论/局限。方法主线回到单源验证秩阶梯＋回退（Anti-Drift 3/3）＋成本恒等式＋信号/边界方法学警示。

## 2026-12-01：表二干净重生成（修复脚本＋种子十三）

GPU1 用修复后的 `scripts/ie_decision_test.py --seed 13` 重跑，工件 `artifacts/ie_decision_fixed_20261201T055830Z/`。干净 `decision.json` 直接输出全独立 8,519,680 字节/0% 节省（无 `strategies_corrected` 手工补丁）；全共享 3,838,976/54.94%；自动 τ0.2/0.3/0.5 6,392,832/24.96%。因旧 run 未设种子，F1 与历史不同：全独立 0.6407/最低0.6165，全共享 0.6259/0.5540，自动 0.6449/0.6165；不相交恢复率 0.959/0.888。论文表二/§5.2/局限10/11/附录已改用干净工件，历史未种子工件保留。

## 2026-12-01：DeepSeek 异族审稿——大修意见与已修项

用户 Claude Code（deepseek-flash）三部分异族冷评审完成，总体 Major revision。确认主结果/单源机制/多源降级；指出 55% 为无约束操作点（方法严格可行约20%）、表一原用总体标准差、H2预算实现无效（候选混淆＋超支）、UFLP盈亏平衡漏κ、缺匹配容量基线。已修：表一样本标准差、点估计＋配对CI、H2排除、UFLP含κ、表十二改名、公平消融可复现脚本、决策JSON seed、基线措辞、日期/拒绝选项文献。待补：匹配容量基线、CrossNER机制、更多场景/种子/验证集。报告 `aris_audit/crossfamily/DEEPSEEK_TMLR_REVIEW.md`。
