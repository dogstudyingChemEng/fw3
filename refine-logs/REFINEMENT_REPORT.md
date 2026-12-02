# Refinement Report

**主题**：Schema-Conditioned Shared-Residual LoRA  
**状态**：方法已具体化，实验协议暂不制定。
**方法审查**：第三轮 READY，8.32/10。  
**新颖性判断**：PROCEED WITH CAUTION，6/10。

## 最终方法主线

1. 冻结基座模型，维护一份共享低秩字典。
2. 新场景先训练临时 LoRA。
3. 在共同的线性函数响应空间投影到共享字典，得到场景系数。
4. 只为无法被共享字典解释且能使新场景达标的部分保存残差。
5. 共享字典固化是低频、可回滚、以全局持久化成本差为准的可选操作。
6. Schema 已知，推理直接读取对应场景代码和残差，不增加未知场景路由器。

## 文件

- `refine-logs/FINAL_PROPOSAL.md`
- `refine-logs/round-0-initial-proposal.md`
- `refine-logs/round-1-review.md`
- `refine-logs/round-1-refinement.md`
- `refine-logs/round-2-review.md`
- `refine-logs/round-2-refinement.md`
- `refine-logs/NOVELTY_CHECK.md`
