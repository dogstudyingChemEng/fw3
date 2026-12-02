# Signature semantics review — 2026-11-12

**结论：当前 campaign 继承的是绝对注意力响应签名，不是所要求的 JVP。** 这会改变 A/B/C 的系数拟合目标，并使函数相似度和残差响应范数含有基座激活。已有抽取 F1、预测文件和部署字节仍是所运行候选的真实测量，但不能据此宣称完成了严格线性 JVP 方案，或把这些候选的 Frontier 当成修正后方案的 Frontier。

本次仅阅读源代码、模型配置和已有缓存，并执行 CPU 上的小型随机注意力模块核验；未加载真实模型权重进行推理、未使用 GPU、未修改运行代码或控制作业。本文件是本次审查唯一新增产物。

## 1. 要求与直接证据

- 归档方法要求 [FINAL_PROPOSAL.md:109](/home/kanghouyu/work/first_work_v3/refine-logs/FINAL_PROPOSAL.md:109) 定义 `Phi(U) = vec([J_x vec(U)])`；[同文件:112](/home/kanghouyu/work/first_work_v3/refine-logs/FINAL_PROPOSAL.md:112) 明确这是基座上的线性代理，[同文件:117](/home/kanghouyu/work/first_work_v3/refine-logs/FINAL_PROPOSAL.md:117) 要求 `Phi(sum c_i d_i) = sum c_i Phi(d_i)`。这不是要求完整非线性模型满足可加性。
- [v3/run.py:70](/home/kanghouyu/work/first_work_v3/scfc_select_v3/run.py:70) 实际构造继承的 v2 `SignatureBank`。[v2/signatures.py:184](/home/kanghouyu/work/first_work_v3/scfc_select_v2/signatures.py:184) 插入权重增量，然后调用正常前向；[第 70 行](/home/kanghouyu/work/first_work_v3/scfc_select_v2/signatures.py:70) 捕获并 detach 完整 attention 输出；[第 195 行](/home/kanghouyu/work/first_work_v3/scfc_select_v2/signatures.py:195) 直接投影该输出。没有减去零更新响应，也没有求导。实际计算为 `S_m(U) = P h_m(W + U)`。
- 对 [已有零更新证据](/home/kanghouyu/work/first_work_v3/artifacts/v3_real/campaign_20261112T0855Z/validation/inherited_signature_semantics.json) 的 **20 个缓存**进行了独立 CPU 核验：按模块名、默认 `SignatureConfig` 和真实 q/v 矩阵形状的全零 FP32 字节重建 SHA-256，全部与文件名匹配；载入形状全部为 `[1, 65536]`。其中 4 个 q、16 个 v，零更新签名范数 **24.8958588–238.2430115**。线性映射必须满足 `Phi(0)=0`；该反例足以否定严格 JVP 解释。
- [投影线性测试:88](/home/kanghouyu/work/first_work_v3/tests/test_signature_projection.py:88) 只验证随机响应数组上的 `sparse_project` 线性；[v1/v2 等价测试:14](/home/kanghouyu/work/first_work_v3/tests/test_select_v2_signatures.py:14) 只比较两套响应实现。二者都没有验证更新 `U` 到签名的线性。v1 的 [零更新快捷返回:211](/home/kanghouyu/work/first_work_v3/scfc_lora/function_signature.py:211) 也不能修复非零输入路径的语义。

## 2. 为什么会影响候选，而不只是术语

令 `b = P h(W)`，在基座附近写作 `S(U) = b + L(U) + r(U)`，其中 `L(U)=P J vec(U)`，`r` 为高阶项。令 `D c = sum c_i d_i`。

系数拟合使用 [v2/candidates.py:59–68](/home/kanghouyu/work/first_work_v3/scfc_select_v2/candidates.py:59) 的绝对原子签名作为字典，并最终恢复物理系数。原子归一化不会消除基座项。即使暂时忽略高阶项，A 的拟合误差也是：

```text
S(T) - sum_i c_i S(d_i)
= L(T - D c) + (1 - sum_i c_i) b
```

因此会附带一个要求系数和接近 1 的偏置；它不是所声明的纯 JVP 投影误差。

B/C 在 [v3/compute.py:244](/home/kanghouyu/work/first_work_v3/scfc_select_v3/compute.py:244) 先做 `S(T)-S(R)`，然后仍用未中心化的原子字典拟合：

```text
S(T) - S(R) - sum_i c_i S(d_i)
= L(T - R - D c) - (sum_i c_i) b       [忽略高阶项]
```

目标中的两个基座项抵消了，字典中的基座项没有抵消；其偏置与 A 还不同。对 q 更新，高阶项进一步破坏可加性。[函数余弦诊断](/home/kanghouyu/work/first_work_v3/scfc_select_v3/run.py:115) 和 [残差响应范数](/home/kanghouyu/work/first_work_v3/scfc_select_v3/candidate_analysis.py:84) 也不能解释为纯更新的一阶函数影响。没有测得偏差的完整量级，不能声称它一定导致某个具体 F1 降幅。

## 3. 中心化响应与真正导数的区别

`S(U)-S(0) = P[h(W+U)-h(W)]` 是中心化的有限更新响应；一般仍不是 `P J vec(U)`。正确的方向导数为：

```text
Phi_m(U) = P d/dα h_m(W_m + α U) | α=0
```

当前输出位置是**被更新模块所在层的 attention 输出、residual add 之前**；其他模块和基座状态冻结。在这个局部定义下：

- **v_proj：** Q/K 不变，注意力概率 A 固定，`delta Y = concat(A delta V) W_o^T`，`delta V = H U_v^T`，含正确 GQA 重复。实数计算中这是仿射函数，中心化有限响应等于 JVP；BF16 两次大响应相减仍有消减误差。
- **q_proj：** `delta Q` 经过同一 RoPE，`delta S = delta Q K^T / sqrt(d)`；`delta A = A * (delta S - sum_keys(A * delta S))`；`delta Y = concat(delta A V) W_o^T`。Q 改变 softmax，所以必须求导。只做单位步长中心化不满足线性要求。

中央差分 `(h(W+epsilon U)-h(W-epsilon U))/(2 epsilon)` 只能作为有步长误差的导数近似或验证工具；不能默默标成精确 JVP。在 BF16 下减小 epsilon 还可能使扰动被舍入吞掉。

CPU 工具核验使用安装的 Transformers 4.57.3 / PyTorch 2.8.0、随机小型 `LlamaAttention`、eager attention、FP32；不是实验性能数据。`torch.func.jvp` 成功执行，q/v 的零方向导数均为 0，线性组合相对误差分别为 `3.41e-7`、`2.47e-7`。单位步长中心化与 JVP 的相对差异分别为 **0.637**、**2.07e-7**，符合上述 q/v 区别。

## 4. 最小正确的 v3 独立扩展

1. 新增 `scfc_select_v3/signatures.py`，保持 `SignatureBank` 所需接口；复用既有校准文本、位置选择、稀疏投影和签名形状，但**替换响应计算**。v3 入口选择新 bank；不修改 v1/v2，不覆写历史运行。
2. 所有 adapter gate 关闭、模型 eval、无 KV cache 时，一次基座校准前向缓存每层 attention 的输入 `H_l`（已过 input RMSNorm）、RoPE 与 mask。每次仅对该层重放注意力，用 `torch.func.jvp` 对标量 `α` 在 0、方向 1 求导。可以用 `functional_call` 替换目标权重为 `W_m+αU`，无须建立完整 Jacobian，也无须反传整个 1B 模型。ComposedLinear 的参数名为 `q_proj.base.weight` / `v_proj.base.weight`，不能照搬未包装模块的名称。不得复用旧的 detach 捕获函数。
3. 局部响应使用明确声明的 FP32 primals/tangents；固定实际缓存的基座输入与解码后的基座权重，使用相同 RoPE、GQA、因果/填充 mask、缩放和输出投影。采用 eager 可微计算，避免将 fused attention 的 JVP 支持当作未经验证的假设。这里“精确”指自动微分的一阶方向导数，仍有正常浮点误差；应记录基座前向精度与局部导数精度。
4. 将新 bank 同时用于临时更新、字典原子、B/C 残差、兼容度和残差分析。独立 cache namespace 至少包含签名语义版本、实现/模型/校准身份、位置/投影配置与精度。现有 v2 key [仅包含模块、投影配置、增量字节](/home/kanghouyu/work/first_work_v3/scfc_select_v2/signatures.py:117)，**不能与 JVP 共用缓存**。输出显式记录 `signature_kind = jvp_attention_output_at_frozen_base`。
5. 真正 JVP 允许非零更新落入校准映射的零空间。既有 [拟合器:61](/home/kanghouyu/work/first_work_v3/scfc_select_v2/candidates.py:61) 遇零范数原子会报错；v3 需明确处理：在规范化前将零响应列固定为零系数，对其余列调用原有 FISTA 核心。无需引入新的准确率或压缩阈值。

## 5. 可行性与证据边界

实际 [模型配置](/home/kanghouyu/models/Llama-3.2-1B/config.json) 为 16 层、hidden 2048、32 query heads、8 KV heads、head_dim 64、attention dropout 0；只适配 q/v。256 条固定校准文本经实际 tokenizer 后长 **10–19 tokens，总计 3,561 tokens**。所有层 attention 输入的 BF16 缓存约 **222.56 MiB**，FP32 约 445.13 MiB（不含其他缓存）；可按层处理。局部注意力求导在当前架构上可行，不需要训练或显式巨型 Jacobian。四个固定输出位置还允许后续只计算相应 query rows，但不是正确性所必需。

本审查没有测真实权重上的 JVP 精度或 GPU 吞吐，不能给出已验证的运行时承诺。上线前最小核验应覆盖 q/v 的 `Phi(0)=0`、缩放/加法线性、与独立局部导数或合理 FP32 中央差分的一致性，以及 GQA/mask/RoPE。修正将改变 A/B/C 系数与后续组织选择，需用独立新运行重新生成共享候选、评价与 Frontier；不能只改现有报告文字或重新标记旧缓存来补齐 JVP 证据。当前独立 D 的真实测量可以保留，但不能据此推断修正后的共享结果。
