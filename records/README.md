# 导师检查用实验记录

这里是已完成实验的精选阅读与数值记录，**不含数据集、逐句文本/gold/预测、模型权重或完整输入清单**。CSV只含场景/种子/配置级计数与统计，PNG/PDF/SVG是结果图。20261201保留前一轮历史身份，20261202是当前补充实验；阴性结果和WARN范围限制保留。

## 建议阅读顺序

1. [最新完成报告](20261202/FINAL_REPORT.md)与[主张边界](20261202/claim_evidence.md)。
2. [论文修订稿](20261202/writing/PAPER_DRAFT_completed.md)，新增结果在五点十一；[审稿逐项映射](20261202/review_response_map.md)。
3. [冻结计划](20261202/EXPERIMENT_PLAN.md)、[最终跟踪表](20261202/EXPERIMENT_TRACKER.md)、[协议配置](20261202/protocol.json)。
4. [数值表目录](20261202/tables)、[统计目录](20261202/statistics)、[图注](20261202/figures/captions.md)。
5. [终态审计](20261202/audit/EXPERIMENT_AUDIT.md)、[成本摘要](20261202/cost_summary.json)及[前一轮报告](20261201/FINAL_EXPERIMENT_REPORT.md)。

## 包内与包外

- 包内JSON是白名单导出的聚合/统计视图，保留指标与检验结果，删除逐句输入与庞大源文件清单。相关段落所称“完整原始JSON”指本地实验原件；仓库中的同名JSON不是逐字节原件。完整逐种子/逐场景汇总见六份CSV。
- `PROVENANCE.json`逐文件记录原件的仓库相对路径、原SHA、导出SHA及转换类型。CSV与图二进制原样保存；Markdown只加阅读说明、重写路径，JSON有明确字段投影。源SHA用于与作者本地原件核对，不能单靠它重建未提交文件。
- 无法随仓库提供的证据链接改到[本地证据索引](LOCAL_EVIDENCE.md)，不伪装成可下载文件。本机路径替换为仓库相对路径或占位符。论文与审计中的旧SHA仍指原始本地副本，导出身份看PROVENANCE。
- 审计记录了原环境的已完成检查；下载仓库本身并不等于重新审计成功。恢复逐句统计、重新训练或验证冻结文件清单需要另外准备合法取得的数据集、模型与完整工件。
- 成本摘要来自分类勘误版：正式155模型、42,000步、384次SVD、256,320条生成；工程1,700条和失败预测768条单列。GPU共卡worker时长不代表独占卡时。
- Few-NERD独立I2实体5/5、载荷省75%，但跨度失败；J未获得Few-NERD正节省且跨度全域通过。科学结论与任务范围限制不能因打包或审计完成而升级。

## 重新导出与验证

在保留完整本地artifacts的作者环境，从仓库根目录执行：

```bash
python scripts/export_review_records.py --output /tmp/scfc-review-records
python scripts/export_review_records.py --verify records
```

`--verify`只核对已导出包的SHA、禁止扩展名/样本字段及Markdown本地链接，不需要数据集，也不证明原实验重新运行。导出采用显式白名单，不遍历复制artifacts。数据下载和实验运行方法见仓库主README与docs/USAGE.md。
