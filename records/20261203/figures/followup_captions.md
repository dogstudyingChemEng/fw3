> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../../README.md)。

# Follow-up figure captions

## Figure 1 — Fixed-scaling control

CrossNER test recovery under independent ranks 2 and 4, comparing fixed alpha = 16 with alpha = 2r. Each point is the minimum F1 recovery across all five domains relative to the same-seed, same-domain I8 reference. Colours and markers identify three seeds; lines connect paired runs at the same rank. Entity-set and exact-span metrics are reported separately. The dashed line marks recovery 0.95; a seed passes only when all five domains meet this threshold. The sampling unit is a seed (n = 3), not one of the 15 domain–seed pairs. This is a post-review control on historically exposed test data, with no new rank selection or equivalence claim.

## Figure 2 — Dense development-set diagnostic

Five-domain CrossNER development macro F1 for the seven registered candidate–seed units. Each row compares an untruncated dense increment with historical rank-16 and rank-18 results using the same drop probability p and merge scale lambda; p = 0 denotes TA. Historical development-selected settings are reused. Rows are separate diagnostics, not independent replicates of a common method, and no confidence intervals are implied. Dense evaluation uses an FP32 increment and a single linear operation; historical BF16-stored factors are loaded as FP32 and use two linear operations. These comparisons do not match storage budgets, and differences cannot be attributed solely to rank truncation. Neither figure replaces the frozen main results.
