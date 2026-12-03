> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../README.md)。

# 两项补实验执行跟踪

更新：2026-12-03T03:43:49+08:00

完成状态以协议身份匹配的完成标记为准；部分文件计数只是进度，不能当作最终科学结果。

- 已完成模型：30/30；对应完成训练步数：6000/6000。
- 已完成固定缩放测试单元：30/30。
- 已完成稠密开发集单元：35/35。
- 初次工程预检：2个两步模型、350条验证生成；与正式计数分离。
- allocator工程探针：另训1模型200步，未通过精确一致性见证，未采用为正式模型。
- R301：训练进程12GiB上限不足，归档失败；改为16GiB并保留1GiB余量，数值协议不变。

| 任务 | 状态 | GPU |
|---|---|---|
| alpha_train_s42_r2 | complete | 3 |
| dense_dev_s13 | complete | 3 |
| dense_dev_s42 | complete | 3 |
| dense_dev_s123 | complete | 3 |
| alpha_test_s13_r2 | complete | 1 |
| alpha_test_s13_r4 | complete | 3 |
| alpha_test_s42_r2 | complete | 1 |
| alpha_test_s42_r4 | complete | 2 |
| alpha_test_s123_r2 | complete | 1 |
| alpha_test_s123_r4 | complete | 2 |
| dense_build_s13 | complete | 0 |
| alpha_train_s13_r2 | complete | 3 |
| alpha_train_s13_r4 | complete | 3 |
| dense_build_s42 | complete | 0 |
| alpha_train_s42_r4 | complete | 3 |
| dense_build_s123 | complete | 0 |
| alpha_train_s123_r2 | complete | 3 |
| alpha_train_s123_r4 | complete | 3 |

## 结果入口

- `dense_diagnostics/seed_*/p0_numerical_audit.json`：真实权重数值核对。
- `summary/` 和 `FINAL_REPORT.md`：全部任务完成、逐句复算通过后生成。
- `jobs/`、`failures/`、`resource_amendments/`：原始执行、失败尝试与资源修正记录。
