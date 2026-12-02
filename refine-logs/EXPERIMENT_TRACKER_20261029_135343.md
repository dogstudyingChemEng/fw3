# SCFC-LoRA 实验跟踪表

> 当前只记录设计中的运行项，不运行实验、不填写结果。

| Run ID | 模块 | 目的 | 系统 | 状态 |
|---|---|---|---|---|
| D001 | B0 | 验证统一数据、Schema、训练和推理入口 | Level 0 独立 LoRA | DESIGN |
| D002 | B0 | 验证共享/场景参数接口 | Level 1 | DESIGN |
| D003 | B0 | 验证固定共享字典接口 | Level 2 | DESIGN |
| D004 | B0 | 验证 LoRA 合并回退 | Level 3 | DESIGN |
| D101 | B1 | 主准确率—成本比较 | 核心基线 + SCFC-LoRA | DESIGN |
| D201 | B2 | 投影和兼容性比较 | Schema/参数/函数投影 | DESIGN |
| D202 | B2 | 残差分配消融 | coefficient-only/fixed/adaptive/full | DESIGN |
| D301 | B3 | 长期字典固化 | 固定字典/SCFC consolidation | DESIGN |
| D401 | B4 | 数据访问敏感性 | 全量/有限/旧模型约束 | DESIGN |
