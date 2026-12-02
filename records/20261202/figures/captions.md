> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../../README.md)。

## rank_recovery

Minimum scene recovery relative to I8, separately for each registered seed and both metrics. All services include the source. The dashed line is 0.95. Connecting segments only guide the eye between tested discrete ranks; they do not assume monotonicity or identify an optimal rank. No scene-level error bars are used. CrossNER: 5 scenes, n=3 seeds; Few-NERD: 11 scenes, n=5 seeds.

## sensitivity_risk_package

Post-review sensitivity analyses, not newly selected main policies. Faint points are individual seeds; connected large markers are arithmetic means across seeds. Risk is the fraction of registered services with test recovery below 0.95; source is included. The x-axis uses actual serialized packages plus routing manifest, relative to the matching I8 deployment. Letter callouts and the parameter key belong to entity-set points. Coincident parameters share labels. No confidence intervals or scene-independent sampling assumptions are introduced. CrossNER: 5 scenes, n=3 seeds; Few-NERD: 11 scenes, n=5 seeds.

## dare_near_payload

Paired CrossNER seed trajectories for entity-set and exact-span macro F1. F2-src0 is compared with DARE-r16, and historical F2 with DARE-r18. Labels show observed mean tensor payload and actual serialized package size, using decimal MB. Near tensor payload does not imply equal representation or training/calibration budget. Three seed pairs are shown without significance claims; the tests and Holm family remain in the source report.
