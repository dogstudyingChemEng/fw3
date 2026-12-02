> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../README.md)。

# 评审后补充实验跟踪表

**日期/版本**：2026-12-02 / 20261202_184912。  
**状态**：B1–B3及R240/R241已完成；更新时间 2026-12-02T14:27:50.696107+00:00。终态审计WARN/语义暂定，保留科学局限；X1–X3未执行。  
**计划**：[版本化计划（原始证据未打包）](../LOCAL_EVIDENCE.md#local-09a6755be08c)。旧实验为 `artifacts/supplement_20261201_v1/`，新实验使用 `artifacts/review_supplement_20261202_v1/`。

| Run ID | 阶段 | 目的/配置 | split与预算 | 依赖 | 优先级 | 状态 | 完成证据 |
|---|---|---|---|---|---|---|---|
| R200 | M0 | 数据、I8、冻结代码与旧TA λ胜出记录核查 | 无新增科学生成 | 无 | MUST | COMPLETED | preflight/r200.json；旧代码/数据/484个部署文件及TA开发记录SHA匹配 |
| R201 | M0 | 原结果回归、两基准δ/J完整缓存并集与源门槛 | 旧dev/test；CrossNER 30单元缺0，Few 84单元缺7 | R200 | MUST | COMPLETED | cache_coverage.json；CrossNER缺0、Few缺7；5472项旧计数/包字节回归通过 |
| R202 | M0 | DARE正确性、GPU FP32密集SVD与资源预检 | 工程样例单列；不看新test作选择 | R200 | MUST | COMPLETED | 95 tests、Ruff；GPU FP32 gesvd与batch256预检；工程生成350条另计 |
| R203 | M0 | 补充协议冻结 | matched_only；λ={.5,1,2}；两基准δ/J；I2缩放；X1–X3排除 | R201,R202 | MUST | COMPLETED | m0_frozen.json锁定1005文件；R203A–G及D2记录资源修正与整单元重试；新增Few推理采用500条旧val数值一致性验证后的expandable allocator；冻结科学代码未改 |
| R210 | M1 | τ扫描＋本地冻结时间线 | 6个τ×2基准；缓存全部覆盖 | R203 | MUST | COMPLETED | τ表随完整反事实汇总发布 |
| R211 | M1 | 文本簇bootstrap及val恢复率噪声 | 10,000次，RNG20261202；CPU | R203 | MUST | COMPLETED | statistics/：10000次文本簇bootstrap与两基准val噪声 |
| R212 | M1–M2 | δ扫描与J双指标准入选择 | 5个δ＋J；仅val决定选择 | R203 | MUST | COMPLETED | counterfactual/test_freeze.json及storage_records.json；先导出实际成本再发布完成标记 |
| R213 | M3 | 补足反事实测试预测与实际包 | Few 7×500=3,500条test；0训练 | R212 | MUST | COMPLETED | postreview_predictions/；7单元共3500条 |
| R220 | M1 | CrossNER I2/I4/I5训练 | 45模型×200=9,000步；不跑dev | R203 | MUST | COMPLETED | rank_sweep/crossner/；45模型固定最终checkpoint |
| R221 | M3 | CrossNER固定独立秩test | 22,554条；三种子全覆盖 | R220 | MUST | COMPLETED | rank_sweep/crossner/；完整test22554条 |
| R222 | M1 | Few-NERD I2/I4训练 | 110模型×300=33,000步；不跑dev | R203 | MUST | COMPLETED | rank_sweep/fewnerd/；110模型固定最终checkpoint |
| R223 | M3 | Few-NERD固定独立秩test | 55,000条 | R222 | MUST | COMPLETED | rank_sweep/fewnerd/；完整test55000条 |
| R230 | M1 | DARE-TA构造与开发校准 | 384次GPU FP32 SVD；λ={.5,1,2}；72配置，152,712条dev | R203 | MUST | COMPLETED | dare/；attempt1 CUDA初始化失败保留，attempt2构造由R203A明确修正 |
| R231 | M2 | DARE所有种子/秩选择冻结 | r16/r18各seed选1；r8 p=.5 λ=1 | R230 | MUST | COMPLETED | dare/test_freeze.json；全部seed开发齐全才统一冻结 |
| R232 | M3 | DARE完整test | 22,554条 | R231 | MUST | COMPLETED | dare/；22554条test，仅冻结选择 |
| R240 | M4 | 表格/图形/审稿映射及独立复核 | B1/B2/B3全部结果 | R210,R211,R213,R221,R223,R232 | MUST | COMPLETED | tables/、figures/r240_layout_v2/、FINAL_REPORT.md、review_response_map.md、cost_ledger_corrected.json、终态审计WARN（范围限制） |
| R241 | M4 | B1–B3完成后文稿收尾与应用记录 | 不新增GPU；保留原稿及差异 | R240 | MUST | COMPLETED | writing/PAPER_DRAFT_completed.md、TEXT_REVISION_FINAL_APPLICATION.md、FINAL_ACCEPTANCE.md；原稿保留 |
| X100 | 本轮排除 | 监督开发集系数合并 | 不计入本轮 | 不设自动触发 | DEFERRED | NOT_SCHEDULED | 本轮不采用；正文限定免梯度合并并披露dev校准 |
| X200 | 后续候选 | politics/music换源 | 本轮0；未来48模型、7,200步 | 核心完成＋目标/资源需要＋另定范围及协议 | DEFERRED | NOT_SCHEDULED | 唯一优先考虑的后续扩展；不能因GPU空闲自动启动 |
| X300 | 修回储备 | 本地3B基座检查 | 本轮0；未来54模型、9,600步 | 明确跨模型修回需求＋另定范围及协议 | DEFERRED | NOT_SCHEDULED | 本轮不做；同基座I8参照，不混称纯规模效应 |

## 核心工作量核对

| 项目 | 新训练模型 | 新训练步数 | 新dev行数 | 新test行数 |
|---|---:|---:|---:|---:|
| B1缓存补齐 | 0 | 0 | 0 | 3,500 |
| B2 CrossNER | 45 | 9,000 | 0 | 22,554 |
| B2 Few-NERD | 110 | 33,000 | 0 | 55,000 |
| B3 DARE | 0 | 0 | 152,712 | 22,554 |
| 合计 | 155 | 42,000 | 152,712 | 103,608 |

默认新增生成256,320条；可选DARE full-r8开发再加76,356条，总计332,676条。工程预检、构造、失败重试另计，不作为独立科学样本。

## 执行纪律

- GPU 0–3可共卡，按剩余显存与峰值准入；不停止其他进程。固定训练batch8/推理batch256，优先多任务并行。
- `TODO → RUNNING → COMPLETED/FAILED`，记录开始/结束时间、GPU、配置SHA、重试和产物路径。科学结果阴性也可正常COMPLETED。
- 推理缺失不记零分、不删seed；预算变化在新结果前登记，不能事后裁剪坏结果。
- 旧P/O-P及已完成M5不改。新实验的状态、图表和文稿应用记录自成版本。
- R200–R202为预检，R203才是冻结。B1–B3完成后转R240/R241收尾，X1–X3不进入调度DAG。
- 本表为最终执行状态；完成不代表假设全部成立或投稿就绪，详见终态审计及claim_evidence.md。
