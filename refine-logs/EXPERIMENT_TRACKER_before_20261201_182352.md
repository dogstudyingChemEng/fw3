# SCFC-LoRA 实验跟踪表

> Level 0 已完成一次全量工程验证；其余条目仍为实验设计，尚未运行。

| ID | 模块 | 目的 | 系统 | 状态 |
|---|---|---|---|---|
| D001 | B0 | 打通独立 LoRA 和外部 Schema 解析 | Level 0 | DONE |
| D002 | B0 | 打通共享/场景 LoRA | Level 1 | DESIGN |
| D003 | B0 | 打通固定共享基和场景系数 | Level 2 | DESIGN |
| D004 | B0 | 打通 LoRA 合并回退 | Level 3 | DESIGN |
| D101 | B1 | 主准确率—成本比较 | SCFC-LoRA + 核心基线 | DESIGN |
| D102 | B1 | Oracle route 与 learned route | SCFC-LoRA | DESIGN |
| D201 | B2 | 参数/文本/函数兼容性 | 三类兼容性方法 | DESIGN |
| D202 | B2 | 自适应残差消融 | coefficient/fixed/adaptive/full | DESIGN |
| D301 | B3 | Prompt-free Top-1/Top-k 路由 | 原型/校准/联合置信度 | DESIGN |
| D401 | B4 | 长期字典固化和版本成本 | 固定字典/SCFC consolidation | DESIGN |
| D501 | B5 | 历史数据访问敏感性 | 全量/有限/无历史数据 | DESIGN |
