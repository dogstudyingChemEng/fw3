# 补实验执行跟踪表（源零残差修订版）

**日期**：2026-12-02（Asia/Shanghai）  
**对应计划**：`EXPERIMENT_PLAN_20261201_224259.md`；最新入口为`EXPERIMENT_PLAN.md`。  
**状态**：全部33个实验调度节点完成；CrossNER三种子与FewNERD五种子完整结果和独立原始核验已完成。最终两稿、应用记录及独立续审均已完成；当前入口为`artifacts/supplement_20261201_v1/M5_COMPLETION.md`。P在FewNERD仅3/5，I3为5/5且更省；负面结果原样保留。下列行是运行组，同批候选由多个策略复用。

`TODO`＝尚未执行；`IN_PROGRESS`＝正在实现或验证；`COMPLETED`＝有对应证据；`CONDITIONAL`＝满足计划门槛后执行；`NOT_RUN`＝明确未运行的可选后续项；完成时填写实际命令、配置、工件路径和失败记录。不能把文档核查标为模型实验完成。

| Run ID | 里程碑 | 目的 | 系统/变体 | 划分/种子 | 主要指标或交付 | 优先级 | 状态 | 依赖与说明 |
|---|---|---|---|---|---|---|---|---|
| R001 | M0 | 复用性与数字来源核查 | 历史工件/权重库存 | CrossNER旧三种子 | 权重备份、表一重算、修订清单 | MUST | COMPLETED | 已知主目录只存指标；补查备份和版本对应 |
| R002 | M0 | 数据协议 | 官方分区与新增schema | CrossNER；Few-NERD | 样本清单、重复检查、历史暴露记录 | MUST | COMPLETED | 不声称Few-NERD official test未被使用 |
| R003 | M0 | 实现准备与协议冻结 | 源r0、三档merge_rank、双F1、SSR诊断、dev接入与重载 | 开发数据 | 七策略、预算模式、I3规则、计划/跟踪表版本和哈希 | MUST | COMPLETED | M0代码/数据/协议哈希已冻结；正式源完整dev验收在R004进行 |
| R004 | M0预检/M1复测 | 吞吐、源验收与资源估计 | 左填充batch16/32/64/128/256/512；源重构；seed13 I3/I8 dev | train/dev | 分组吞吐/时间账本、源R_val、B4-I3分支决定 | MUST | COMPLETED | 已完成batch256预检及八个源完整开发验收；B4-I3首次test前登记。 |
| R101 | M1–M2 | CrossNER共享候选库 | 目标I8/r1/r2/r4；源I8/r0/历史r2 | 5域；13/42/123 | 15次独立＋39次残差＝54次/8,850步 | MUST | COMPLETED | 54模型/8,850步及完整dev已完成；各策略共用 |
| R102 | M1–M2 | 简单预算内控制 | 每域独立r3 | 5域；13/42/123 | 15次训练/3,000步；先做seed13 dev | MUST | COMPLETED | 三种子15模型及完整dev已完成；单种子dev只决定预声明分支，不证明等价 |
| R103 | M1–M2 | 匹配存储的合并对照 | TA/SSR输出r8/r16/r18 | 与R101同源；冻结网格dev校准 | full校准dev133,623条；matched_only为101,808条 | MUST | COMPLETED | full模式315个开发单元/133,623条生成完成；72合并包及三档输出秩已核验。 |
| R104 | M2 | 保留历史失败对照 | TIES density0.2，输出r8/r16/r18 | 与R101同源 | 默认test22,554条 | MUST | COMPLETED | 固定TIES三档完整test22,554条；开发冒烟与正式选参区分。 |
| R105 | M2 | CrossNER主机制 | I8、F2、F2-src0、V、V2、P、O-P | 完整dev/test；三种子 | 逐域恢复率、选秩、两类成本、违约 | MUST | COMPLETED | 完整CrossNER冻结测试完成，逐域双指标、库存和选择已独立核验。 |
| R106 | M3 | 机制贡献与简单替代 | 全部预定策略 | R105候选库 | 表C；是否触发B4条件 | MUST | COMPLETED | M3为3/3并触发B4；P实体3/3、跨度0/3；V/V2同样可行且平均更省。 |
| R201 | M4 | 新增类型组合外推 | 目标I8/r1/r2/r4；源I8/r0/历史r2 | 1源＋10目标；5种子；1500/500/500 | 210次训练/39,750步；16.5万–21.5万条生成 | CONDITIONAL | COMPLETED | 210核心模型/39,750步完成；正式val107,500条，含I3的全部test并集94,000条。 |
| R202 | M4 | 外推机制消融 | I8、F2、F2-src0、V、V2、P、O-P | R201候选库 | 表D；源也验收、11场景成本分母 | CONDITIONAL | COMPLETED | 完整表D/机制图生成；P实体仅3/5、跨度0/5，未达预定强主张。 |
| R203 | M4 | 更低载荷的独立控制 | B4 I3，固定300步最终checkpoint | 与R201同train/test、5种子；不跑完整val | 另55次训练/16,500步及27,500条test生成 | CONDITIONAL | COMPLETED | 预登记分支已执行：55模型/16,500步、27,500条test；未跑完整val；实体5/5、跨度0/5。 |
| R301 | M5 | 汇总与可复现核查 | 所有已完成结果 | 原始逐句/逐种子 | 表A–D、配对区间、两类F1、包重载 | MUST | COMPLETED | 表A–D、图、失败/成本/字节账本和两稿105项新叙述修改完成；最终应用身份独立核验通过，整体WARN/语义暂定。 |
| R401 | 后续 | 真正未用样本验证 | 可核实未用样本池/新语料 | 待独立协议 | 更强外部效度证据 | OPTIONAL | NOT_RUN | 后续可选项，未运行；当前不指定数据、不预算、不自动启动。 |
| R402 | 后续 | 基线敏感性 | TIES密度、rank20、I4 | 仅dev选择 | 补充边界 | OPTIONAL | NOT_RUN | 后续可选项，未运行；本轮未因测试结果追加敏感性网格。 |

## 启动前工作约定（历史登记）

先完成R001、R002和R003的工程/协议准备；源数值及真实预测验收可能需要小规模开发推理。R004吞吐预检优先前移到M0准备期，确定B1的full或matched_only后冻结；M1若因资源改变网格，先按计划6.1留痕重冻。R102 seed13开发结果在首次正式test前确定R203是否纳入，缓存纳入三种子正式dev，不重复生成。每个块先完成全部种子的源验收、val选择和测试并集冻结，再评test。执行时新建目录，不覆盖历史结果。

M0登记B1可用卡时/作业窗口；full计时估计（含余量）超预算则选matched_only，后者仍不满足则记录未完成。R003核对冻结配置、时间戳计划和跟踪表版本/哈希一致；运行工件引用冻结快照，不能只写latest路径。

## 资源登记（执行前估计，实际成本见账本）

- 撤回B1原3–10小时及据此相加的总小时预算。B1时间按I3训练＋分候选族/split生成量÷实测吞吐＋合并/加载/保存计算；总和另预留约20%工程余量。
- CrossNER核心原6–10小时、Few-NERD核心原10–35小时仅作待校准参考，R004后统一更新；R203删去完整val后按55次训练＋27,500条test＋加载重估，不沿用或直接对半旧4–12小时。目前没有经实测支持的总工期。
- B1 full新增dev139,986条，test75,180–120,288条，合计215,166–260,274条；matched_only保留r8默认dev/test，合计183,351–213,423条。两模式均保留r16/r18完整校准，未运行前不按结果挑模式。
- I8/F2/F2-src0复用R101/R105预测；旧400条视图从完整test截取。TIES不做全dev；若加则另计19,089条。预检/失败重试另记。
- CrossNER核心val24,402条；test16,329–28,779条；共40,731–53,181条，不与B1重复计费。
- B4核心val107,500条；test并集57,500–107,500条；总计165,000–215,000条，不含R203。
- 若B4运行，full模式三块正式生成共420,897–528,455条；R203触发另加27,500条，总计448,397–555,955条。B4核心加R203为192,500–242,500条；开发冒烟另计。不直接以条数推算相同耗时。
- 三档截断、TA新增λ3不增加梯度训练，但新增dev/test生成；不从训练次数直接推断墙钟。
- 用户已明确授权GPU0–3、共享忙卡、增大推理batch和多任务并行；按剩余显存与实测峰值准入，不要求整卡空闲，允许同卡并发。训练有效batch仍8。
- 每个运行记录`planned / started / completed / failed`时间、实际卡时、退出原因、配置和输出位置。旧目录不作为新运行写入目标。

## 汇总判定栏（完成后填写）

| 判定 | 当前状态 |
|---|---|
| C1：CrossNER主机制经验可行且省存储 | 实体集合主指标3/3达标；节省29.96%–54.94%；完整原始预测独立复核中，跨度仍有违约 |
| C2：相近载荷下共享优势仍成立 | 六项已列近载荷比较均正配对CI；不扩展为所有合并方法或相同训练成本，独立复核中 |
| 新组合外推是否成立 | M3 3/3触发，B4训练进行中；暂无外推结论 |
| 重叠筛查是否提供额外价值 | CrossNER结构等价；B4 L组非平凡比较尚未检验 |
| 文稿最终可支持的表述 | 待结果汇总，不能据计划预判 |

## 版本与口径提醒

历史F2与F2-src0分开，分别对应约3.84MB/r18、3.41MB/r16。59.94%/68.12%是全共享源零残差配置的载荷代数，不是P的实测结果。源r0未通过预设验收时保留失败，不降阈值、不隐藏第二份源包。评测器修复后统一标记新版本，旧数字保留历史口径。

I3宏平均比值与最差域0.90门槛只决定是否补跑B4对照，主方法仍按逐域test恢复率0.95验收。当前源在服、目标残差≤r4及固定B/C下，一个目标共享即可正节省参数载荷；不将此推论当作精度达标或实际包大小保证。源SVD只吸收一次scaling，BF16磁盘载荷与运行时FP32显存分列。

B4-I3不按val调参、选checkpoint、早停或筛种子，完整val标not_evaluated；CrossNER I3 dev仍必做。I8/r0应统一实际前向精度设置并记录分叉诊断；实际重载R_val<0.97仍为验收失败，不能以数值来源豁免。文档同步不代表M0已冻结或模型验收已通过。

## 本轮执行证据（以下按原时点保留，当前状态以上表为准）

工件目录：`artifacts/supplement_20261201_v1/`。R001/R002见`m0_data/README.md`及冻结样本清单；环境核验见`environment_witness.json`、`environment_doc_validation.json`；GPU冒烟见`sanity/completed.json`；批量测试见`benchmark_large/`。GPU0–3新授权覆盖原计划的GPU3禁令。源完整dev门槛、B1/B2及条件性B4均未在本栏提前标记完成。

## M0冻结执行登记

冻结时间：2026-12-01T22:42:59。推理batch256、训练batch8、B1 full。91项CPU测试与资源审查通过；GPU1/GPU3同batch640条输出相同。工件目录保留GPU0竞争OOM失败，正式任务使用jobs/*/receipt.json与worker.log记录真实进程和退出状态。R004的正式源验收及I3分支仍未完成，不提前勾选。

正式启动：2026-12-01T22:44:53，CrossNER seed13/42/123分别绑定GPU1/2/3，jobs/crossner_core_seed*_attempt1保存日志和回执；所有卡允许共享，当前GPU0剩余约5GiB，未达到此批任务准入需求。

源验收：三个种子均完成完整dev及分叉审计；seed13/42/123的R_val分别为1.0029379361、0.9971947582、0.9936377246，均通过0.97。目标候选仍训练中，源dev通过不代表完整test可行。GPU0的矩阵内存探测已完成，仅为性能探测，不计正式合并结果。

2026-12-01T23:16:49：seed13/42核心开发完成，I3 seed13和B1 seed13完整dev已由持久调度器并行启动。GPU0已完成seed13/42的24个合并包构建，seed123构建启动。正式test尚未启动。

2026-12-01T23:41:27：R101三种子54模型/8,850步及完整dev全部完成。三个种子共72个合并包已构建；9个TIES固定dev重载冒烟完成，6组SSR诊断各32模块G40均满秩且finite。I3 seed42完整dev完成；seed13前两次资源准入零步失败已保留，经最长8样本容量探测和独立复核后attempt3在GPU1继续真实训练。新任务按分任务峰值与512MiB余量准入；旧merge13/42不中断且沿用原receipt预算。纯资源覆盖见dispatch/resource_overrides.json，不改变冻结科学配置。

2026-12-01T23:49:33：R102三个种子15个I3模型/3,000步及完整dev均完成，实际作业exit=0。seed13宏F1比0.9826785681、最差域比0.9415707876，B4-I3分支已在首次test之前登记enabled=true；是否执行仍依赖M3。GPU1接续seed123合并校准，与GPU2/3的seed13/42并行。正式test尚未开始。

2026-12-02T00:09:44：纯资源更新：独立GPU2 dev容量探测I8/r4/TA-r18各256句exit0，最大allocated约8068MiB、reserved9556MiB；最长prompt236，非384或完整test上界保证。独立审查后仅对尚未启动的三个CrossNER test作业设置12800MiB+512余量，保持batch256及原OOM处理。dispatch/resources_before_20261202_000838保存旧资源/plan/state/events；只重启调度器，merge42/123原worker未中断。当前会话35224。

2026-12-02T00:27:04：三个种子TA/SSR full校准全部exit0，共315个配置×域、133,623条dev预测。crossner/test_freeze.json已冻结159个部署文件及全部选择/并集；test_start_audit.json核对所有merge完成先于freeze、所有test开始晚于freeze完成。正式test共113,421条（seed13/42/123分别33,121/40,204/40,096），当前GPU3/1/2并行；尚无M3结论。成本/图表/主张证据/执行完成核验工具已独立审查；fresh experiment-audit审查启动，待完整结果继续，不视为已通过。

2026-12-02T01:03：三个CrossNER正式test已全部exit0，226个候选×域指标、113,421条预测，summary complete；M3三seed均逐域实体恢复≥0.95且正载荷节省，依次29.963942%/54.939904%/44.951923%，按冻结门槛运行B4。严格跨度三seed仍有违约；P−I3配对CI跨零，不能声称排除低秩替代。完整原始预测独立复核写入integrity_audit/crossner_final_snapshot，初始审计不覆盖。

仅5个B4 I3待启动作业采用经审查的12800+512MiB资源估计；旧plan/state/events归档于dispatch/resources_before_b4_i3_20261201T165858Z。调度会话54295接管GPU3核心seed13，I3 seed13在GPU2训练；I3 seed42在GPU1加载后暂处step0显存准入等待，其他任务继续。训练batch8、推理batch256及所有科学配置不变。两历史文稿的口径修订已应用，记录见manuscript_corrections_applied.md，不代表全部旧结果审计通过。

2026-12-02T01:09:00+08:00：B4 I3 seed13全部11模型/3,300步实际完成，seed42 attempt1在GPU1零步准入超时exit1，完整receipt/failed train_memory归档于dispatch/recovery_b4_i3_20261201T170632Z。非冻结dispatcher新增512MiB启动上下文预筛，通过72项CPU回归与Ruff；仅pending选卡增加预留，冻结wrapper/runtime预算不变。新调度会话43651接管现worker，seed42 attempt2已在GPU2恢复真实训练；不降低batch或余量。GPU3核心seed13的源r0恢复率1.0038066639，通过0.97，目标训练继续。

2026-12-02T01:31:26+08:00：CrossNER完整原始审计已收口，CROSSNER_AUDIT.md保留WARN范围限制，无指标/策略/字节对账阻塞；28,688项核对匹配。CROSSNER_STAGE_REPORT.md已给出导师可读摘要；风险图已纳入真实I3，37项相关测试和独立复核通过，原七策略及表B/C不变。B4 I3四seed13/42/123/2026实际exit0，共44模型/13,200步，最后seed3407尚未启动；GPU3 core13继续。GPU2已启动独立工程全路径容量探测jobs/engineering_core_capacity_gpu2_attempt1（session34721），第一rank8三步峰值reserved12704MiB；源500val/全前缀重放和r4阶段尚未完成，不据此下调core预算。dispatcher暂止，结束后须恢复；hold详情见dispatch/engineering_probe_hold.json。

2026-12-02T01:43:56+08:00：core容量probe 13阶段真实exit0，无OOM；allocated11741.29MiB、reserved13272MiB，后者超过12800估计，最少NVML free221MiB，不称硬界通过。终态独立审查结合44个完整I3模型支持单seed42受控尝试；仅core42登记12800+512（启动另512），其余core不变。旧plan/state/events已归档dispatch/resources_before_core42_trial_20261201T174102Z。调度会话46364已恢复；GPU3 core13与GPU2 core42并行，后者源300步及I8/r0各500val已完成，source replay继续。GPU1纯推理容量probe仍在编写，未启动、未修改B4 test预算。

2026-12-02T01:56:54+08:00：GPU1 inference probe真实exit0，512条val生成、实际maxnew160、无OOM，maxallocated9179.35MiB/reserved10948MiB。终态审查支持未来单test seed13按11520+512（启动另512）受控尝试；现未改test预算，最长输入282而非384/fulltest上界。仅最后pending I3 seed3407登记12544+512（启动另512），依据44完整训练与812MiB allocated余量；资源决定见resource_trial_i3_seed3407.md，旧状态归档dispatch/resources_before_i3_seed3407_20261201T175311Z，真实GPU1训练已开始。调度会话33945运行；core13全42模型/完整dev实际完成exit0后GPU3接续core123，GPU0外部显存释放后自动准入core2026（原预算），core42在GPU2、最后I3在GPU1，四卡均真实并行。core42源r0恢复0.9946622677已通过0.97；其完整core尚未结束，不扩大降预算范围。

2026-12-02T02:16:26.013299+08:00：B4 I3五seed共55模型/16,500步全部实际exit0。core13已完成，其余42/123/2026/3407分别GPU2/3/0/1并行；core3407按独立复核仅其12544+512预算试行，不改其他worker。调度会话29815已接管现有worker；仅pending test seed13登记GPU1 11520+512、启动额外512，依据真实I8/r4最长val282、batch256和160输出容量probe，非完整test上界。全部五seed开发/选择冻结依赖保留，B4 test尚未启动。旧plan/state/资源见dispatch/resources_before_few_test13_trial_20261201T181454Z。M5新增磁盘分账（运行中快照）及P/I3违约案例工具已通过CPU测试/独立复核，完整B4与最终审计仍待完成。

2026-12-02T02:31:31.621877+08:00：B4 core13/42/2026全部实际完成，123/3407仍分别GPU3/1运行；55个I3早已完成。core42完整试行独立复核见engineering_core_capacity_gpu2_v1/FORMAL_CORE42_POSTRUN.md：42模型/7,950步、21,500val、无日志OOM，allocated11738.435MiB/reserved13436MiB，保留“非硬上界”限制。M5表B已加105行逐域专属字节及21组独立全局字典/路由账目，与策略总账精确吻合，48plots测试和独立复核通过。新文稿应用记录接口43tests及父任务复核通过，真实状态仍not_applied；两稿新实验结果尚未写入。最终动作见M5_DELIVERY_READINESS.md。调度会话29815继续运行，所有GPU忙卡授权保持，下一阶段严格等待五seed冻结。

2026-12-02T02:37:52.822952+08:00：发现旧exec会话29815调度器exit143，训练worker不受影响；已核实无重复进程后恢复为detached新session/文件stdio，原PID3136486持续存活4分钟后因资源登记主动重启，当前PID3153103，身份/日志见dispatch/dispatcher_runtime.json（不再使用exec session号监控）。完整core42与纯推理probe的新证据经独立评估后，只新增pending test42/GPU2的12800+512+startup512受控试行；test13/GPU1仍11520，其他test默认预算不变。旧plan/state/资源留在dispatch/resources_before_few_test42_trial_20261201T183700Z；五seed开发冻结依赖、batch和科学规则不变，测试尚未开始。

2026-12-02T02:58:10.168775+08:00：B4五seed核心＋I3全部265模型/56,250步、215×500=107,500val完成；18:47:24UTC选择冻结，325部署文件已核SHA。test并集188单元/94,000行（含I3 27,500），起跑时序见fewnerd/test_start_audit.json。test13/GPU1在H1/i3第二批244条连续3OOM、真实exit1，仅保存256部分预测，无metrics；全部失败缓存及回执/日志归档dispatch/recovery_few_test13_20261201T185447Z。按独立审查登记整seed重评与GPU1→GPU3执行偏差：attempt2在GPU3从零跑完整冻结并集，不复用旧缓存，预算19524+512+startup512；不改冻结规则/批量。test42/GPU2一次OOM后继续，test123/GPU3运行；GPU0新增外部任务后free约12.8GiB不足默认预算，2026/3407待可用空间。当前detached dispatcher PID3213910，状态running。成本helper已把归档失败256行单列formal_failed_evaluation，19CPU tests及父复核通过，避免与正式结果/其他样本混计。

2026-12-02T03:06:05.269598+08:00：B4 test42/GPU2已实际exit0，38单元/19,000预测，全部六种表示，最大allocated11214.386MiB/reserved13498MiB；H1/i3第二批一次OOM后原batch重试成功，不能写成无OOM。依据完整同卡资源证据仅将pending test2026绑定GPU2、12800+512+startup512并已启动，test3407仍默认不绑定；旧计划留档dispatch/resources_before_few_test2026_gpu2_20261201T190357Z。detached dispatcher当前PID3254284；test123继续GPU3，test13 attempt2待GPU3容量。新的fresh FewNERD实验审计已启动，route/request见006-fewnerd相关trace，输出integrity_audit/fewnerd_session；现为中期，不提前认证未完成测试。

2026-12-02T03:24:44.392712+08:00：B4 test42/123/2026全部实际exit0；最后test13整seed重评GPU3与test3407/GPU2并行。test2026同卡完整37单元/18,500预测支持仅最后pending3407的12800+512+startup512资源登记（执行者资源判断，非新增独立审查）；旧状态见dispatch/resources_before_few_test3407_gpu2_20261201T191821Z，当前detached dispatcher PID3319258。独立FewNERD中期审计WARN，897完整单元/419,809原始预测、325部署包及265训练核对无实质不一致，未认证全B4。两稿新实验叙述第一阶段已真实应用，20项可重放修改及唯一before见documentation_history/20261201T191206Z_supplement_narrative_working；B4结论与最终应用记录仍待完成。

2026-12-02T03:37:21.830820+08:00：全部33个调度节点已终态succeeded，执行核验execution_complete/0issues。B4五seed共188正式test单元/94,000行全部落盘；seed13 attempt2整panel来自GPU3，失败GPU1缓存仍单列。两块正式训练334模型/68,100步，正式开发＋测试共1,016单元/479,309行；最终图表、claims、失败案例与成本账本已刷新。P在FewNERD实体仅3/5，未达5/5；I3实体5/5且62.5%载荷节省，P−I3区间跨零；O-P实体5/5但载荷节省9.99%。这些负面结果原样保留，最终文稿仍整合中、独立完整审计仍在收口，不提前宣布M5完成。已核实调度器与最后GPU worker退出，其他进程未中断。

2026-12-02T03:56:51.002711+08:00：M5收口完成。最终文稿与应用身份独立复核无差异，全部17项完成映射见M5_COMPLETION.md；当前审计状态FINAL_AUDIT_STATUS.json保留整体WARN/semantic provisional及未审范围。两稿105项修改、唯一before与精确diff均保留；应用记录SHA19d9512fd55597ac9eae91f895b5607cb000405bf0a9dce9814a312097545f2d。R401/R402为明确未运行的可选后续项，不因本轮负面测试追加实验。所有已要求工作完成，未按假设是否成立改写完成状态。
