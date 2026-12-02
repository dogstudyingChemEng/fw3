> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../../README.md)。

# R241 完整实验修订应用记录

日期：2026-12-02。只生成 `PAPER_DRAFT_completed.md` 与本记录；原root稿、`PAPER_DRAFT_postreview.md`、冻结科学代码和结果保持不变。本文为完整结果整合工作副本，待根任务/fresh reviewer最终复核；没有发布、提交、对外通知或生成匿名URL。

## 1. 文件与完成门槛

- 原root稿 SHA-256：`aa5e534e116962ec60b07ec2908f06d4382db634c0e0b9fa991544cd2af52669`。
- 输入文字副本：[PAPER_DRAFT_postreview.md（原始证据未打包）](../../LOCAL_EVIDENCE.md#local-dc221fc7ff9e)，SHA-256 `5c292635dcf87299abf909ad300d19869c0288afb06768b19ce167b8d7a04e06`。
- 新完整副本：[PAPER_DRAFT_completed.md](PAPER_DRAFT_completed.md)，SHA-256 `dba05613a044ec7ded325555b0c051c9159b0bf51470607a7ca764879c255014`。
- 读取前要求 `tables/reporting_manifest.json.status=complete` 与 `cost_ledger.json.status=counts_complete`；随后接入 `cost_ledger_corrected.json` 并逐项确认正式工作量、预测、训练和SVD记录未变；逐项核验 reporting manifest 的全部输出SHA，完成写入前再次核验下表输入未变。
- 摘要含356个汉字（Unicode U+4E00–U+9FFF），446个总字符；符合350–450汉字约束。旧摘要按授权压缩更新，旧稿原文保留。

## 2. 修改位置与数值来源

| 修改 | 来源与计算口径 |
|---|---|
| 稿首版本说明、五点九/五点十标题 | 明示OLD与NEW身份；原P/O-P不重定义；计数完成不冒称独立科研审查通过 |
| 摘要、结论及讨论追加 | 仅抽取下面完整表格支持的有限结论；保留P Few3/5、两块跨度失败、J零节省通过、fixed-alpha |
| 表E1：完整τ/δ/J | `statistics/counterfactuals.json.datasets.*.aggregate.*` 的双指标all_services、storage与selection；24登记行无测试择优；分母15/55，括号为positive_saving_feasible_seeds |
| 表E2：两类区间 | `statistics/cluster_bootstrap_test.json.comparisons.*.all_services.*`；配对seed t与条件簇百分位同时保留 |
| 验证噪声段 | 两个validation_noise JSON的unique_text_clusters与summary_delta_over_se；均值和min/max是候选间分布描述，未称其为总体置信区间 |
| 表E3：独立秩完整扫描 | `tables/rank_sweep.json.datasets.*.aggregate.*`；F1、双指标通过/违约、payload/package均值与节省；完整seed/scene TPFPFN见对应CSV |
| 表E4：DARE冻结选择 | `dare/test_freeze.json.seeds.*.*.config`；r8固定、r16/r18 dev选择，未按test重选 |
| 表E5：DARE实际成本与性能 | `tables/dare.json.aggregate.*`；旧F2两版与新DARE分行、三seed全服务口径 |
| 表E6：DARE两项主比较 | `tables/dare.json.primary_comparisons.*.metrics.*`；平均差、ci95、双侧p及两项实体Holm；跨度在家族之外 |
| 表E7及执行成本段 | `cost_ledger_corrected.json.expected_formal_rows/predictions/formal_training/failed_training/dare_construction`；求和仅用于不重叠的行数与同类SVD计时 |
| 任务/统计/成本局限追加 | 旧文本保留并补充CrossNER5/8/38，条件簇范围、fixed-alpha、J零节省、工程witness有限性；5/8/38同时见fresh方法审查F003 |

所有小数均从上述JSON直接格式化：F1及区间6位、百分比4位、平均字节1位、p值8位；表内未填补缺失。I2−P/I5−P区间直接取rank_sweep的paired_descriptive_comparisons。J相对P节省代价由两份完整JSON对应均值相减，未重新择优或改变统计总体。

## 3. 保留性与范围校核

- 全部143行旧Markdown表格按原顺序逐行保留；原实验表数字不覆盖，新表均置于五点十一。
- 原P Few-NERD3/5未达预定5/5、CrossNER/Few的P跨度0/3和0/5、I3跨度失败、历史test暴露及自定义任务限制继续保留。
- Few-NERD I2/I3/I4实体5/5但跨度均0/5；CrossNER新增I2/I4/I5无实体3/3，且非单调。
- J Few的跨度2/5对应seed123/3407全I8、零节省，positive_saving_feasible_seeds=0；源门槛未失败，未误归因。
- DARE两项实体Holm支持固定F2相对该适配实现的宏F1差，不认证F2两版自身全域达标；二者实体均2/3、跨度0/3。未合并成新旧八项检验族。
- 簇bootstrap固定模型、训练seed和选择；不推断联合训练/数据保证、官方评测等价或可靠性下界。
- 新独立秩只作外部基线，固定α的混杂明确；不按test曲线增设内部动作。
- 文献/公式修订沿用已核对副本；没有扩大未核实引文、投稿匿名URL或发布声明。完整书目及投稿清单仍由根任务依事实处理。

## 4. 输入hash清单

| 证据文件 | SHA-256 |
| --- | --- |
| tables/reporting_manifest.json | 3023bd520a3535cb33518f95688f8e1d20dd08baeda560370751d226b625fe47 |
| cost_ledger.json | abba4248023a28244422db942a02a8114f6c5234dfb1d1d6b45cd41cf34585ee |
| statistics/counterfactuals.json | 630b59baa3a55573bcef0efd68710e663aa57f18748adc5382411addc62a5732 |
| tables/counterfactuals_populations.csv | bbde8318de71b9c1a1d37c27d8234bf9da2a9a65d7889925616817d6d44d2a1d |
| tables/counterfactuals_scenes.csv | 9e319737edd286c3de748822eae7956c5cb8b8e7804d2908babd1b43171ba145 |
| tables/rank_sweep.json | 2f356095570403da3ec67ceeb34241ac3c1832d6c070bb7473be0745102125d8 |
| tables/rank_sweep_populations.csv | d020f54a63177f69106fbfea39be53eb8b7714fa7ca6aad37438fa5bc222ccab |
| tables/rank_sweep_scenes.csv | 34d96ea531e3d1688d891b9006508b93745bb798baf048e49e5c5be0a1b3d75d |
| tables/dare.json | c5f226dbe92d716b6a2e731ee752f7bbea51509b29b002093d7d93590112f534 |
| tables/dare_populations.csv | e09332ecf1cba0e75dc44309256bedffe982ad39ac418f9b77c2bd304e6f5d77 |
| tables/dare_scenes.csv | 2c29d348a9279777072f36a5b845feb87d01c16b2da8de96220791d3e9cfeaaa |
| statistics/cluster_bootstrap_test.json | a077a1df4e7ff4bb3b54b482038ec02fc8ed4646021c39faa9e63349e5ea6887 |
| statistics/validation_noise_crossner.json | beafb24d49389f9f121a828bd61a724b3aeff6a5aed87bd0f6b4c759c044285b |
| statistics/validation_noise_fewnerd.json | da03dcc6694c65f21a54d43e55c36aa460d3e1743d9a347628dda718f81d0a27 |
| dare/test_freeze.json | b70b6759164f5cdf45cbc8d6a90cbc2646020dd901c4f54922ca044a3f06f439 |
| protocol.json | 4dbf51dc9b15d7567376211ab81e2e5af05de9ee319d6593a56d3ff4e7995872 |
| counterfactual/test_freeze.json | 9159a2d8e9d9c54d98be18251c30695b81625021489b2c3ffdf1c4eb4ca6aa51 |
| audit/fresh_methodology/EXPERIMENT_AUDIT.json | 7af4803330167b7e939ffac787ed8b38596f92f73791971f22f78fb59aa4de47 |

| cost_ledger_corrected.json | c6e51e5ef8a9024a8106f0bf4406bfd07db206719e3a413fc0995c00da1eba4c |
| statistics/threshold_timeline.json | ff3e3f452cfd12d1650d6bb15b7c7bc23f27605de1eddc4e749b18bd2064c8be |
| audit/FINAL_OUTPUT_AUDIT.json | 6018a6e2c7c3a9b357a31db8caa5fdcd0cf1b88fd4e9dc3aaa0fbe9fff79a308 |

## 5. 根任务最终整合与审查项

本副本没有代替根任务的FINAL_REPORT、claim_evidence、review_response_map、tracker或最终执行状态。作者侧确定性原始输出终态审计已complete/PASS（0错误/0pending），本文链接其实际回执；独立终态语义审查与本文最终数字/叙述核查仍需绑定本文SHA；当前不自行把旧WARN或语义provisional升级为PASS。

成本分类勘误已完成：原 `cost_ledger.json` 保留；`cost_ledger_corrected.json` 将 `r203c_allocator_witness` 的83.153952秒归回工程，科学工作量及预测不变。本文采用分类勘误版并保留原始hash，不采用混入工程的旧正式目的小计。训练段/SVD/worker时段有不同覆盖与重叠，本文没有补造总独占卡时。

审计器路径更正保留在 `writing/audit_source_snapshots/V2_SOURCE_LINEAGE.json`：v1原文件未变，v2仅将旧merge评估查找改为实际scene/candidate/test布局，消除165个伪pending；这不改变任何科学预测。正式终态审计使用v2 SHA `5c8cfdebbd44291b4b59ccb9fe4bbc16e6afae20ced5d707bbf12319df1d5eb2`，旧初版源码及stdout均保留。
