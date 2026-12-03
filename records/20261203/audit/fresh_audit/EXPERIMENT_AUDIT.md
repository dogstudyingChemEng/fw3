> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，逐句数据、预测、权重与完整审计输入未提交，详见 [记录说明](../../../README.md)。

# Experiment Audit — terminal review

**日期：2026-12-03（Asia/Shanghai）**  
**Overall verdict：WARN；Integrity status：warn；deterministic evidence checks：PASS。**  
**review_scope_complete=true；reviewer_call_completed=true；review_completed=true。**

两项补实验的审计范围已完成：30个模型/6000步、65个正式生成单元/29883条生成、3份p=0数值见证、历史比较原件、终态表/报告/图及成本账本均已核查。没有发现伪GT、自输出归一化、虚构结果或终态数字不一致。WARN保留研究解释边界，不表示实验还未结束；本报告不升级为无条件PASS。

审阅身份：fresh native Codex，任务`/root/followup_integrity_audit`；requested model=`gpt-6-astra`、requested effort=`ultra`。工具没有返回可验证实际后端model/effort，实际字段均为null，不能拿请求值冒充已验证身份。canonical helpers unavailable，按技能默认Codex路由执行；保证等级为**same-family/provisional**、independence_verified=false，不声称cross-family accepted。审计员未修改科学代码、协议、权重、数据或运行输出；仅写本审计目录，未运行GPU、训练或推理。

## A. Ground-truth provenance — PASS

`scfc_lora/supplement/data.py:50`从原始CrossNER BIO读取tokens/标签，`:62`构造实体，`:91`读取官方train/dev/test文件并将dev命名为val；`runtime.py:370`保存的GT来自`gold_entities(ex)`，与模型raw_generation字段独立。

独立标准库脚本重新解析15份原始BIO，与冻结manifest的5327样本、31187实体逐条比较tokens/text/id/scene/type/start/end，差异0。三划分为700/2121/2506句，无孤立I标签、无dev/test GT类型超出train schema。没有将模型输出生成或包装成参考答案。

本轮正式35个dense dev单元（14847行）、30个alpha test单元（15036行），连同15个旧I8 test（7518行），共80单元/37401行的GT、raw JSON解析、TP/FP/FN、P/R/F1、per_type及辅助指标均独立复算一致。另核旧同秩I2/I4的30单元/15036行全部指标，以及历史dense比较的70个r16/r18 dev单元/29694行两个主指标。去重后**180个引用评估单元、82131条预测**的GT、raw解析及主指标全一致；没有重复计数新增科学样本。

脚本不调用作者dataset loader/parser/metric。证据：`data_metric/final_results.json`、`old_same_rank_raw_final.json`、`dense_comparisons_partial_final.json`。输入读取前后稳定。局限：验证本地BIO→manifest→预测GT链条，没有远程上游字节认证；本地README图中的music test=456与原始文件/manifest的465有陈旧表格差异，不能据此认定加样本。

## B. Score normalization — PASS

`review_supplement/reporting.py:242`取同seed、同域I8 test作为参考；`:200`起逐域计算raw F1与恢复率。`review_supplement/analysis.py:52`为candidate/reference，零分母为None、超过1不截断；不存在除以模型自身最大值或预测统计量的路径。本轮全部参考分母非零。

独立重算所有5方法×3seed×5域×2指标，原始计数、F1、参考F1、恢复率、违约与全五域门槛均匹配最终JSON/CSV。每seed五域macro后再汇总，配对n=3；没有把15个域种子对当15次独立重复。8个配对区间的逐seed差、均值、ddof=1 SD和95% Student-t区间独立复算一致；df=2的临界值用CDF闭式反解计算，未调用作者paired_summary。

| 方法 | 实体全域达标 | 实体违约/15 | 跨度全域达标 | 跨度违约/15 |
|---|---:|---:|---:|---:|
| I8 | 3/3 | 0 | 3/3 | 0 |
| I2-alpha16 | 1/3 | 2 | 0/3 | 6 |
| I2-alpha2r | 0/3 | 5 | 0/3 | 7 |
| I4-alpha16 | 1/3 | 2 | 1/3 | 2 |
| I4-alpha2r | 2/3 | 2 | 0/3 | 7 |

新I2/I4实体macro相对旧同秩的平均差分别−0.017670464901941334、+0.0010702354755500372；跨度差分别−0.006183547255755882、−0.005772477918488094。I4实体达标改善不等于跨度改善或全域等价。部署费用独立读取实际BF16张量与唯一包、routing manifest字节；I2/I4载荷节省75%/50%、实际包节省约74.15%/49.44%，与终态表相符。证据：`final_summary_checks.json`，实现边界见`review_followup/reporting.py:26`。

## C. Files, identities and numbers — PASS

三轮冻结文件**38/1005/87项**逐项重哈希匹配，followup 52项inputs匹配。30个新训练模型均逐个核对：同秩历史config的model路径/rank/steps/派生seed/lr/dropout/batch/length/样本数/排除IDs/训练样本和prompt身份一致，数值训练设置仅alpha16→4或8；200行log为连续1…200、loss有限，首末loss与train_metrics一致，train_memory完成200步。实际部署包32模块、BF16、r2/r4、scale2、模块形状与I8一致，receipt字节和SHA一致。6组训练完成标记均覆盖5模型/1000步。证据：`training_checks_partial_final.json`（文件名保留增量审计身份，内容已完整30/30）。

15份FP32 I8训练源全部为32模块/r8/scale2。预审独立CPU FP64重建7个已保存dense候选、224模块，最大相对差**9.389453718004777e-8**；包SHA与终态summary输入SHA再次一致。使用实际(alpha/r)BA、五域mean、原mask identity及drop/rescale，未调用作者合并函数。逐模块p0汇总复算通过：

| 检查 | 全3seed最大相对Frobenius误差 | 冻结阈值 |
|---|---:|---:|
| dense p=0 vs独立TA | 6.772258423294187e-8 | 1e-6 |
| 未截断thin-QR | 3.327378201752406e-5 | 1e-4 |
| FP32截断 | 3.556933433688972e-5 | 1e-4 |
| BF16部署对照 | 5.361447208090079e-4 | 1e-2 |

代码`dense.py:149`–`:184`实际构造有效矩阵、执行SVD、比较重构；`:222`–`:233`检查原阈值。共有96次dense SVD记录、864个rank/lambda截断比较。审计没有重新执行96次GPU SVD；代码、日志、receipt和模块工件支持其调用记录，CPU独立重建验证保存矩阵。

全部18个正式任务已完成；26个receipt为18成功、6历史失败、2工程，无重复child PID、无终态缺失时间。65个正式生成单元完整覆盖冻结样本，输出不存在以部分dev结果冒充全部完成的问题。`final_disclosure_checks.json`验证150行alpha CSV、28行dense比较CSV、96行模块CSV无缺失、重复或数值差异。

## D. Actual metric execution — PASS

`worker.py:77`–`:83`实际进入alpha/dense；`alpha.py:175`–`:184`重载BF16部署后测试；`dense.py:454`–`:462`在固定完整val上调用同一评测器。`runtime.py:351`真实生成，`:387`调用`compute_span_metrics`，`:393`落盘。现存raw生成独立复算与metrics一致，主指标不是未调用的死代码。

执行口径：`runtime.py:205`允许输入截断到384词元，不能以通用`generative_span.py:34`的另一条路径宣称无截断；训练超长样本按原身份排除。审计没有独立解码generated_token_ids或重新tokenize输入长度，没有重放GPU推理；这些限制不被写成已验证事实。

## E. Scope, selection, pairing and causal interpretation — WARN

历史72个DARE dev配置独立重算选择：seed13 r16/r18均p=.5，seed42均p=.3，seed123为p=.1/.3，全部lambda1；加各seed TA构成2+2+3=7。与`dare/test_freeze.json`及`prepare_review_followup.py:22`、`dense.py:343`的并集一致，没有新test选参。

完整dense与历史同p/lambda/r16/r18的105个dev单元、44541行raw主指标独立核对。14项dense−低秩对照实体差范围[-0.001921188707048549,+0.0036541459713066993]，跨度[-0.0014010389097561908,+0.0019360021017707021]；DARE8项实体[-0.0016126979597712587,+0.0009492632427741676]，跨度[-0.0012346784901568625,+0.0019360021017707021]。原报告与`audit/dense_interpretation.md`正确。

`FINAL_REPORT.md:7`明确历史test已暴露、非新holdout；`:13`区分自定义指标；`:39`起把alpha结论限于本次I2/I4、三seed与固定训练；`:71`、`:75`–`:77`保留dense归因限制。这些结果支持“登记开发集候选没有明显恢复”和“本次固定缩放I2/I4仍未取得实体3/3全域达标”，不支持普遍低秩不可行、DARE普遍失败、严格等价、截断零影响或唯一失败机制。

WARN持续原因：n=3且test历史已暴露；dense沿用旧dev选择、未重新搜索；FP32完整矩阵单次linear与BF16存储因子提升FP32的两次linear同时改变秩约束、量化与运算顺序（`dense.py:37`、`:246`；`lora_composition.py:61`）。差异可能相互抵消，不能单独识别截断因果影响。这是研究范围限制，不是造假指控。

## F. Evaluation type — real_gt / PASS with explicit metric definition

正式alpha为真实dataset test GT的固定末checkpoint对照；dense为真实dataset dev GT的事后诊断；工程full-val smoke也为real_gt但不得并入科学结果。p0是数值构造见证，不是数据集表现评分。

`span_metrics.py:16`的span_multiset按(start,end,type)保留重复；`:20`、`:67`的entity_set按(text,type)去重、忽略位置。官方CrossNER `data/crossner/src/trainer.py:76`调用BIO conll2002 scorer，本轮没有直接使用它。最终报告已明确**不是官方BIO scorer**；不把entity-set F1标成官方CrossNER F1。分类真实GT不等于宣称官方评测完全等价。

## Costs, failures and corrected disclosure

独立`compute_cost_ledger_final.json`、成本子审计及最新`cost_summary.json`一致：

| 类别 | 完成训练 | 完成生成 | job worker墙钟秒 |
|---|---:|---:|---:|
| 正式成功 | 30模型/6000步 | 29883条 | 8310.014200 |
| 工程 | 3模型/204步 | 350条 | 72.439940 |
| 保留失败 | 5份记录各1个完成步；另有中止等待任务 | 无正式完成生成 | 309.740774 |

96次dense SVD记录29.579070575768128秒；另192次thin-QR小核心SVD由绑定构造代码两条模块循环推出，不冒充独立runtime计数，不与96次混为等计算量。SVD计时已包含于build worker，不能再加。

R301归档SHA完整；训练OOM不在原optimizer状态重试单步（`runtime.py:277`），cap改16GiB后保持batch/seed/数值协议并整模型重训。6组成功formal资源记录的allocator_environment均null；工程expandable试验loss/部署未精确一致、passed=false，未进入正式包。被终止的seed13/r2原日志始终为step0内存准入等待，无train_config/完成step记录；计入失败254.453253秒，不能以无step记录等同无成本。

审计发现并促成修正一处终态成本披露错误：allocator曾被称为“outside receipts”。其`engineering_expandable_train/receipt.json`实际执行该脚本，44.536294秒已在工程72.439940秒中；内部36.269455秒测量是子区间，不能再次相加，模型加载已计入wrapper。当前`cost_summary.json`与`FINAL_REPORT.md:93`已正确说明。另四GPU环境witness8.330430秒确实不属于jobs receipt，现已单列；CPU审计/汇总未完整计时。共享GPU并发worker秒之和不是独占卡时、实际GPU计算时间或campaign总墙钟。

子审计最初终态成本报告保留旧摘要哈希作为原始响应；最新修正的SHA与关系由`reporting/cost_final_results.json`和`final_disclosure_checks.json`记录，旧值另存`cost_final_before_disclosure_fix.json`。

## Final report and figure verification

最终5方法表、raw macro均值、配对差、dense表与范围、成本声明均匹配原件。独立复算图1的24个最差域recovery点、图2的42个macro点，共66点；图数据、两份summary、绘图脚本、全部PNG/PDF/SVG与图注SHA均匹配manifest。已实际打开两张PNG检查标签、图例、阈值、坐标、布局和点位；未发现截断点、错误连线或把dev画成test。图注保留三seed、历史test暴露、dev专用及精度混杂；未增加新推断。

## Claim impact and remaining limits

- p=0实际实现退化到TA、保存矩阵/有效scale一致：**supported**，不自动保证跨部署路径逐token一致。
- 登记dense dev诊断没有明显恢复：**supported with qualifier**，非普遍DARE最优性结论或截断的纯因果估计。
- 固定alpha/r后本次I2/I4未取得实体3/3全域达标：**supported with qualifier**，不得推广到未测秩、学习率、alpha或训练时长。
- 新鲜确认性holdout、等价证明、DARE普遍失效、唯一失败机制：**unsupported**，最终作者报告未作这些断言。

没有剩余必须修复的数值/身份问题。对外引用继续保留上述范围和same-family/provisional等级；审计证明所检查文件的一致性，不保证未观察过程绝无问题。未重跑GPU、未独立复原tokenizer长度或上游raw字节、未独立认证基座运行时权重身份。预审与partial快照完整保留，最终完成标志只在本终态审计置true。
