# 导师检查用实验记录

这里是已完成实验的精选阅读与数值记录，**不含数据集、逐句文本/gold/预测、模型权重或完整输入清单**。最新入口为20261203的作者完整模型DARE复跑；同日早先补充实验及20261202、20261201记录完整保留各自的历史身份。审计完成不等于PASS，原有WARN、FAIL及科学范围限制均保留。

## 建议阅读顺序

先读[作者完整模型 DARE 复跑报告](20261203/author_full_model/FINAL_REPORT.md)：真实完整模型输入、单模型DARE及平均合并、双精度对照、63,630条开发集预测与直接配对差值。以下条目是此前实验。

1. [最新补充实验报告](20261203/FINAL_REPORT.md)：固定有效缩放的独立I2/I4控制，以及DARE p=0数值核对和稠密开发集诊断。
2. [冻结计划](20261203/EXPERIMENT_PLAN.md)、[最终跟踪表](20261203/EXPERIMENT_TRACKER.md)、[协议配置](20261203/protocol.json)。
3. [补充数值表目录](20261203/summary)、[补充图注](20261203/figures/followup_captions.md)、[逐种子恢复率图](20261203/figures/alpha_minimum_recovery.pdf)、[稠密开发集诊断图](20261203/figures/dense_dev_comparison.pdf)。
4. [补充终态审计](20261203/audit/fresh_audit/EXPERIMENT_AUDIT.md)与[成本摘要](20261203/cost_summary.json)。
5. 此前的[20261202完成报告](20261202/FINAL_REPORT.md)、[主张边界](20261202/claim_evidence.md)、[论文修订稿](20261202/writing/PAPER_DRAFT_completed.md)、[审稿逐项映射](20261202/review_response_map.md)及[终态审计](20261202/audit/EXPERIMENT_AUDIT.md)。
6. [20261201历史报告](20261201/FINAL_EXPERIMENT_REPORT.md)，以及20261202的[冻结计划](20261202/EXPERIMENT_PLAN.md)、[最终跟踪表](20261202/EXPERIMENT_TRACKER.md)、[数值表](20261202/tables)、[统计目录](20261202/statistics)、[图注](20261202/figures/captions.md)与[成本摘要](20261202/cost_summary.json)。

## 包内与包外

- JSON是白名单导出的聚合/统计视图，不是同名本地原件的逐字节副本；逐域、逐种子指标保留在JSON与CSV中。完整原始输入、预测与权重仍在作者环境。
- `PROVENANCE.json`逐文件记录仓库相对源路径、原SHA、导出SHA及转换类型。CSV与PDF/SVG/PNG原样保存；Markdown加阅读说明并重写链接；JSON进行明确字段投影和路径脱敏。SHA不能重建未提交的工件。
- 无法随仓库提供的证据链接改到[本地证据索引](LOCAL_EVIDENCE.md)。原审计中的旧SHA仍指本地原件；此阅读包的身份以PROVENANCE为准。
- 20261203的缩放控制使用历史已见测试集；稠密诊断只使用开发集。三种子描述性比较不构成等价证明，稠密与低秩包并非等字节且数值精度路径不同。补充实验不会自动替换历史冻结主表。
- 成本摘要保留正式、工程与失败尝试的区分。共享GPU上各worker墙钟时长之和不等于独占卡时，也不等于整轮实验耗时。
- 审计结论和适用范围见原报告；下载此仓库不代表重新训练或重新审计成功。

## 重新导出与验证

在保留完整本地artifacts的作者环境执行：

```bash
python scripts/export_review_records.py --include-followup --output /tmp/scfc-review-records-followup
python scripts/export_review_records.py --verify records
```

不加`--include-followup`时保持原20261201/20261202白名单。启用时要求补充汇总与成本完整、终态审计范围完成、全部白名单文件存在，且图表绑定当前汇总。`--verify`只核对已导出包的SHA、禁止文件类型/样本字段及Markdown本地链接；不需要数据集，也不证明原实验重新运行。数据准备与运行方法见仓库主README及docs/USAGE.md。

<!-- official-dare-records:start -->
## 官方 DARE 代码核验

- [20261203 官方代码开发集核验](20261203/official_dare/FINAL_REPORT.md)：直接调用固定版本 MergeLM，包含 p=0 与小丢弃率对照；仍是固定 λ 的开发集诊断，不是新测试集或完整调参最优结果。

追加导出：`python scripts/export_official_dare_records.py --campaign artifacts/official_dare_20261203_v1 --output records`。已有历史文件保持原样；验证仍使用 `python scripts/export_review_records.py --verify records`。
<!-- official-dare-records:end -->

<!-- author-full-model-records:start -->
## 作者原始 DARE 完整模型复跑

- [20261203 完整模型双精度结果](20261203/author_full_model/FINAL_REPORT.md)：未修改作者函数，实际完整 CrossNER 模型输入；区分单模型 p=0.9 与多模型 DARE 后平均，历史 LoRA 路径只作参照。固定配置开发集诊断，不是测试集或完整调参最优结果。

追加导出：`python scripts/export_author_full_model_records.py --campaign artifacts/author_full_model_20261203_v1 --output records`。验证：`python scripts/export_review_records.py --verify records`。历史记录保持原样。
<!-- author-full-model-records:end -->
