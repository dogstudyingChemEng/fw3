# 实验跟踪表

| Run ID | Milestone | 目的 | 系统/变体 | 数据/顺序 | 指标 | 优先级 | 状态 | 备注 |
|---|---|---|---|---|---|---|---|---|
| R001 | M0 | Schema 和标签审计 | 数据检查脚本 | 全部数据集 | 映射错误率、样本统计 | MUST | TODO | 先修复 OntoNotes/WNUT17 |
| R002 | M0 | 指标正确性 | 100 样本过拟合 | 每个数据集抽样 | JSON F1、序列 F1 | MUST | TODO | 检查实体边界和类型 |
| R003 | M1 | 顺序遗忘基线 | Shared Sequential LoRA | 8 场景，3 seeds | 新旧 F1、遗忘量 | MUST | TODO | 固定训练预算 |
| R004 | M1 | 参数上界基线 | Direct New LoRA | 8→SciERC，3 seeds | 新旧 F1、总参数 | MUST | TODO | 独立专家 |
| R005 | M1 | 简单注册基线 | Simple Registration | 8→SciERC，3 seeds | 新旧 F1、成本 | MUST | TODO | 固定最近专家/注册规则 |
| R006 | M2 | 完整方法主结果 | 四动作 + Top-k 路由 | 2 个顺序，3 seeds | 新旧 F1、参数、延迟 | MUST | TODO | 先固定 Schema |
| R007 | M3 | 动作选择机制 | 四动作穷举 | 相似/部分相似/差异场景 | 动作准确率、效用 | MUST | TODO | 只用开发集决策 |
| R008 | M3 | 路由机制 | Oracle/Top-1/Top-k | 已知和留出场景 | Recall@k、端到端 F1 | MUST | TODO | 测试共享专家回退 |
| R009 | M4 | 决策项消融 | 去掉相似度/遗忘/成本项 | 主序列，3 seeds | 新旧 F1、动作分布 | MUST | TODO | 证明机制贡献 |
| R010 | M4 | 简单性消融 | 只新增、只合并、固定参数量 | 主序列 | F1、成本、延迟 | MUST | TODO | 排除参数规模解释 |
| R011 | M4 | 顺序稳健性 | 完整方法 | 3 个任务顺序 | 均值、标准差、最差场景 | MUST | TODO | 检查顺序敏感性 |
| R012 | M4 | 论文对照扩展 | GoD-MoE/SEE/TA-MoELoRA/K-Merge | 可复现设置 | 主表指标 | NICE | TODO | 代码可用时加入 |
