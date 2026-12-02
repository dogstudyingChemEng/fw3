# 仓库交付检查记录

检查日期：2026-12-02。本次检查针对导师审阅用 Git 快照，不是重新运行论文实验。

## 检查方式

从 Git 暂存区使用 `git checkout-index` 导出独立临时目录，仅包含待提交文件。该目录没有 `data/`、`data_repaired/`、`artifacts/` 或模型权重。检查使用原机器已安装的 Python 3.13.9 环境；未验证从空环境重新安装全部依赖。

运行时隐藏 GPU，并设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。以下命令均在导出的目录中通过：

```bash
python -m pytest -q -p no:cacheprovider \
  tests/test_select_v3_core.py \
  tests/test_review_supplement_analysis.py \
  tests/test_review_supplement_campaign.py \
  tests/test_review_supplement_dare.py \
  tests/test_review_supplement_reporting.py

SCFC_CHECK_DIR=$(mktemp -d /tmp/scfc-review-check.XXXXXX)
python -m scfc_lora.smoke_test --train --infer --out "$SCFC_CHECK_DIR/smoke"
python -m scfc_select_v3.cli --describe "$SCFC_CHECK_DIR/interface.json"
python scripts/export_review_records.py --verify records
```

## 结果与范围

| 检查 | 结果 |
|---|---|
| 核心选择器及补充实验单元测试 | 58 passed |
| CPU 离线训练/推理 smoke | 通过；仅验证流程，不代表抽取质量 |
| v3 接口描述导出 | 通过，产生 JSON 文件 |
| 实验记录包 | 50 个文件、3,486,301 字节；哈希和本地链接校验通过 |
| 暂存内容检查 | 未发现数据集、权重、逐句预测、常见凭据、符号链接或大于 10 MB 的文件 |
| 阅读入口 | README、USAGE 和记录索引的 21 个本地链接均有对应提交内容 |

数据和模型相关的全套集成测试未在此无数据快照中运行。完整实验复现所需输入与历史路径限制见 [使用说明](USAGE.md)；聚合记录的来源、转换及未随库提供的证据见 [记录索引](../records/README.md)。
