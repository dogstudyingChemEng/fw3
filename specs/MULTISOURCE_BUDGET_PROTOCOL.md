# 多源·预算约束共享分配：判决性实验预注册协议

**日期**：2026-11-20
**目的**：检验"可恢复率决策信号"在**多源选择＋全局预算约束**设定下，是否具有重叠筛查＋回退**结构上不可替代**的独立分配价值。这是方法论文路线的判决性实验：阳性→信号有不可替代的活儿，方法贡献成立；阴性→信号在此设定仍冗余，方法路线（经信号）基本堵死，回批判性实证定位。

**承接**：mismatch_probe（单源）已证 recoverability_val ≡ overlap τ0.1＋回退。冗余根源＝单源＋逐场景独立决策＋回退已测可恢复率。本实验改换决策问题，给信号一件回退/重叠干不了的活儿：**从哪个源共享**（选源）与**预算下选哪些场景共享**（联合分配）。

---

## 一、科学假设（预注册，先看测试前冻结）

- **H1（选源分离）**：存在目标场景，其"重叠最优源"ε-不可行，而"恢复率最优源"ε-可行。即 argmax_s Jaccard(t,s) 与 argmax_s recovery_val(t,s) 分离，且后者可行前者不可行。
- **H2（预算分配占优）**：在绑定预算 B 下，recovery_budget 相对 overlap_budget 在预注册终点上占优——同字节更高平均/最低实体 F1，或同 ε-可行性更多省字节。
- **零假设 H0**：H1 不成立（无分离目标），或 H2 不成立（recovery_budget 被 overlap_budget 支配或逐种子反转无一致占优）。H0 成立→信号冗余，方法路线阴性。

**判决规则**：H1 与 H2 至少一个在 ≥2/3 种子一致成立，方判阳性。仅聚合均值占优、逐种子反转→按本项目既定标准记"未确立"，不判阳性。

## 二、构造（Few-NERD 类型过滤子场景，统一四类型粒度）

源字典 K=3（各源 solo 训练 rank8/300步，SVD 原子建字典）：
- S1 = {person, organization, location, building}（富频繁类型）
- S2 = {art, product, event, other}（富稀有类型，与 S1 不相交）
- S3 = {person, organization, art, product}（混合）

目标 M=6（含分离候选与锚点）：
| 目标 | 类型集 | J(S1) | J(S2) | J(S3) | 角色 |
|---|---|---|---|---|---|
| T1 | person,art,product,event | 0.143 | 0.6 | 0.6 | 分离候选（person 主导 delta，S2 无 person 恐不可行） |
| T2 | organization,location,event,other | 0.333 | 0.333 | 0.143 | 分离候选（O/L 频繁，S1 张成好） |
| T3 | person,organization,location,art | 0.6 | 0.143 | 0.6 | 锚点（重叠最优≈恢复最优，可恢复） |
| T4 | building,art,product,other | 0.143 | 0.6 | 0.333 | 锚点（稀有类型，S2 张成好，可恢复） |
| T5 | person,building,event,other | 0.333 | 0.333 | 0.143 | 分离候选 |
| T6 | person,organization,location,building | 1.0 | 0.0 | 0.333 | 锚点（≡S1，可恢复） |

**注**：分离是**假设**，须由 Phase 0 实测恢复率确认，不得假定。若实测无分离目标→H1 阴性，提前终止。

## 三、决策策略（预注册，全部验证集驱动、测试只评估）

每目标 t 选源 s(t)∈{S1,S2,S3}∪{独立}，残差秩 r∈{1,2,4}（独立用 solo rank8）。
1. **all_independent**：基线，0 节省，全可行。
2. **overlap_best_source**：s=argmax_s Jaccard(t,s)；若 max-overlap≥τ 且该源验证秩阶梯达标则共享，否则回退独立。τ∈{0.1,0.2,0.4}。
3. **recovery_best_source**：s=argmax_s recovery_val(t,s)（取最优可行源）；验证秩阶梯达标则共享，否则独立。
4. **overlap_budget**：按重叠覆盖度决定开哪些源字典，预算 B 下按重叠排序＋回退分配共享子集。
5. **recovery_budget**：按"可行覆盖/成本效率"决定开哪些源，预算 B 下按 recovery-gain/residual-bytes 效率贪心分配（设施选址式：开字典有固定摊销成本，共享有边际成本）。
6. **oracle_budget**：测试集神谕上界，**仅作参考、不可部署**，不参与阳性判定。

**预算网格**：B ∈ {0.5, 0.7, 0.9} × all_independent 总字节（绑定预算）。
**ε=0.05 固定**；秩阶梯 {1,2,4}；最小达标秩否则隔离。

## 四、度量与字节口径

- 总部署字节＝Σ(每个**开启**源字典字节，仅计一次)＋Σ共享场景(系数字节＋残差字节)＋Σ独立场景 solo 字节。
- 平均/最低实体集合 F1（主指标，与论文一致）；逐场景 ε-可行性（recovery_test≥1−ε）。
- 省字节%＝1−总字节/all_independent 字节。
- **主终点**：绑定 B 下 recovery_budget vs overlap_budget 的平均 F1、最低 F1、可行场景数；及同可行性下省字节。
- **次终点**：H1 分离目标计数（重叠最优源不可行而恢复最优源可行）。
- 报告逐种子（13/42/123），非仅均值；附逐场景选源对照表。

## 五、诚实控制

- 每场景不相交 train/val/test（n_train=1500, n_val=150, n_test=150，与 mismatch_probe 一致）；**决策仅读 val，test 只评估**。
- 预注册：源/目标类型集、ε、秩阶梯、τ/B 网格、策略、种子、主终点、判决规则——**在看任何 test 前冻结本文件**。
- 不依据已查看的 test 调 τ/B/秩/指标；不临时加策略。
- 字典摊销口径透明（开哪些源、各计一次）；披露单模型（Llama-3.2-1B）、单语料、宽松实体指标的外部效度限制。
- 多种子一致性按本项目标准（聚合占优＋逐种子无反转方称占优；否则"未确立"）。

## 六、阶段与 GPU 预算（遵守资源策略：仅 GPU0/1/2，禁 GPU3，≥20GiB 空闲准入，每卡 1 作业，不 kill）

- **Phase 0（pilot，1 种子，~3–4h，GPU1）**：测全部 recovery_val(t,s,r)（M×K×R=54 残差训练＋评测）＋各源/目标 solo。**门控**：是否存在 H1 分离目标？无→终止，报阴性，省 GPU。有→进 Phase 1。
- **Phase 1（判决，3 种子，~10–12h，GPU1/2 错峰；GPU0 现被 rank_controls 占用则避让）**：完整策略对比＋预算网格＋逐种子选源表。按判决规则裁阳性/阴性。
- **Phase 2（仅阳性后）**：把 recovery_budget 形式化为约束分配算法（设施选址/背包混合），补近似界或可行性保证；重写论文第三节问题形式化与第五节实验。

## 七、实现要点（复用现有代码，无需新科学组件）

- 助手已支持多源：`scripts/ie_amortization_test.py` 的 `build_dictionary(deltas, sources, rank, modules)`（可传单源 dict 建各源字典）、`fit_coefficients(D, delta, modules)`、`install_deltas`、`ie_eval_delta`、`lora_bytes`；`mh.train_slot/extract_delta/build_composed`。
- 新脚本 `scripts/multisource_budget_probe.py`，结构沿用 `mismatch_probe.py`：外层循环源 solo→建各源 D_s；目标 solo→对每源 fit_coefficients＋残差训练｛1,2,4｝＋val/test 评测→记录 recovery_val/test(t,s,r)；策略层实现选源＋预算贪心；落盘 `multisource_budget.json`＋`MULTISOURCE_BUDGET_REPORT.md`。
- 预算贪心（recovery_budget）：候选"开源"动作按可行覆盖增益/字典字节排序，开启后按场景 recovery-gain/residual-bytes 效率纳入共享直至预算耗尽；独立场景兜底。overlap_budget 同构但用重叠度排序。两者共用同一字节核算与可行性判定，确保公平。

## 八、风险与诚实底线

- **最大风险**：Few-NERD 同语料类型过滤下，delta 由频繁类型主导，恢复率可能仍与"含频繁类型"高度相关，而该相关未必与 Jaccard 分离——若 Jaccard 已隐含频繁类型信息，选源分离可能不出现。Phase 0 即为此设门控，避免盲目烧 GPU。
- 若 H1/H2 均阴性：诚实结论＝信号在多源/预算设定仍冗余，方法论文（经信号）路线关闭；转批判性实证或"约束分配算法本身"贡献（与信号无关）。
- 若仅"分配算法"有效而信号无独立价值：方法贡献可落在**约束分配算法＋成本恒等式**，但须与信号解耦表述，不得借信号名义。
- 本实验不主张架构新颖性；阳性仅确立"信号在多源/预算下有不可替代分配价值"这一方法 delta。

## 九、产物与归档

- 工件：`artifacts/multisource_budget_<TS>/`（json＋md＋log，无权重）。
- 预注册冻结：本文件 SHA256 记入工件 `preregistration_sha256`。
- 完成后同步至 `/home/kanghouyu/work/scfc_ie_sharing_archive/`（scripts＋artifacts＋aris_audit），更新 README 与 findings。