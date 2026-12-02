# Research Contract: 验证驱动的增量实体抽取参数管理

## Selected Idea

依据`refine-logs/EXPERIMENT_PLAN_20261201_224259.md`，在已知场景的实体抽取中，用源字典、场景系数、低秩残差和验证回退降低稳态存储。既有信号/多源UFLP路线不构成本轮主张。

## Core Claims

1. C1：冻结的验证选秩/回退能在指定范围提供正存储节省及可量化的逐场景精度风险。
2. C2：对应预算下的共享收益不能仅由更大的参数载荷解释。

## Method Summary

源r0复用自身字典；目标从r1/r2/r4候选按验证恢复率选秩。主方法P用最低秩2及0.02安全裕度，不达标回退独立。真实低秩包保存重载后评估与计费。

## Experiment Design

CrossNER完整官方train/dev/test，三种子；B1含I3及TA/SSR/TIES r8/r16/r18。七策略共用候选预测，全种子val选择冻结后只评test并集。B4在M3通过后运行Few-NERD新增类型组合五种子；数据重复净化、旧test暴露明确披露。条件性B4-I3只test。主指标实体集合F1/逐域恢复率与载荷；同时报告跨度F1及实际包大小。

## Current Results

M0数据、工程及资源配置已冻结，正式CrossNER三种子开发实验已启动。当前仅有源I8/r0验收及部分目标候选开发结果，完整test与C1/C2结论尚无。模型/GPU冒烟不作为主张证据。

## Key Decisions

固定epsilon=0.05、delta=0.02；CrossNER源AI；测试不调参。M3至少2/3经验可行且正节省才投入B4，强CrossNER表述仍需3/3。用户授权全部GPU并按剩余显存共享。

## Status

- [x] 研究主张与补实验方案确定
- [x] 实验代码与CPU回归/初始GPU冒烟
- [x] M0正式冻结
- [ ] CrossNER完整三种子/合并对照
- [ ] M3判定与条件性B4
- [ ] 完整报告与逐数核查
