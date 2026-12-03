"""Write the completed official-code diagnostic's cost and advisor report."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def finalize(campaign):
    summary = read(campaign / 'summary.json')
    if summary['status'] != 'complete':
        raise ValueError('Raw-validated summary is not complete')
    receipts = [read(p) for p in campaign.glob('jobs/*/receipt.json')]
    if any(r['status'] not in ('completed', 'failed') for r in receipts):
        raise ValueError('A GPU worker is still active')
    complete = [r for r in receipts if r['status'] == 'completed']
    if len(complete) != 15 or any(r['exit_code'] != 0 for r in complete):
        raise ValueError('Require all fifteen completed GPU evaluations')
    raw_count = sum(sum(1 for _ in p.open()) for p in campaign.glob('seed_*/candidates/*/*/val/predictions.jsonl'))
    discarded = sum(sum(1 for _ in p.open()) for p in campaign.glob('failed_attempts/*/*/val/predictions.jsonl'))
    metrics = [read(p) for p in campaign.glob('seed_*/candidates/*/*/val/metrics.json')]
    if raw_count != 31815 or len(metrics) != 75:
        raise ValueError('Wrong formal prediction population')
    started = [datetime.fromisoformat(r['started_utc']) for r in receipts]
    finished = [datetime.fromisoformat(r['finished_utc']) for r in receipts]
    cost = {'status': 'complete', 'formal_candidates': 15, 'formal_eval_units': 75,
            'formal_generated_rows': raw_count, 'discarded_generated_rows': discarded,
            'training_steps': 0, 'upstream_commit': summary['official_source']['commit'],
            'gpu_ids_used': sorted({r['gpu'] for r in receipts}),
            'worker_attempts': {'completed': len(complete), 'failed': len(receipts) - len(complete)},
            'gpu_worker_elapsed_seconds_sum': sum((b - a).total_seconds() for a, b in zip(started, finished)),
            'wall_clock_seconds': (max(finished) - min(started)).total_seconds(),
            'peak_allocated_mib': max(r['peak_allocated_bytes'] for r in metrics) / 2**20,
            'peak_reserved_mib': max(r['peak_reserved_bytes'] for r in metrics) / 2**20,
            'interpretation': 'Wall clock covers GPU-worker stage only, excluding CPU merge preparation. '
                'Worker elapsed sum includes resource waits and terminated attempts; co-located busy GPUs '
                'make it different from exclusive GPU-hours. No new training or SVD was performed.'}
    (campaign / 'cost_summary.json').write_text(json.dumps(cost, ensure_ascii=False, indent=2) + '\n')
    i8_entity = mean(v['I8']['macro_entity_f1'] for v in summary['historical'].values())
    i8_span = mean(v['I8']['macro_span_f1'] for v in summary['historical'].values())
    lines = ['# 作者 DARE 代码复跑：给导师的结果报告', '',
        '**结论：在相同 CrossNER 开发集、固定合并系数下，作者官方实现仍给出约 0.25 的五域合并分数；'
        'p=0.01/0.05 的小比例丢弃没有恢复到独立模型水平。此次核验未发现掩码或重缩放算术错误。**', '',
        '## 实际运行范围', '',
        f'- 作者仓库：[MergeLM](https://github.com/yule-BUAA/MergeLM)，commit `{summary["official_source"]["commit"]}`；'
        '导入原始 `MergingMethod.merging_models`，官方源码保持未修改。',
        '- 复用原15份 I8 训练权重，训练种子13/42/123，完整五域开发集每候选2,121句。'
        '15个合并候选、75个领域评估、31,815条正式预测全部完成，逐句复算与保存指标一致。',
        '- 官方系数为 `0.2 × 更新之和`，对应原协议 `1.0 × 五域平均更新`；掩码种子固定0。'
        '固定系数的诊断不代表对官方DARE完整超参数网格重新寻找最优值。',
        '- 全32个适配层的CPU FP32有效增量作为零参考参数载体，调用官方原生Bernoulli、重缩放与TA；'
        '未经SVD截断，以FP32稠密更新添加到BF16基座。提示、解析器、双指标、batch256和生成上限保持原协议。', '',
        '## 同开发集结果', '',
        '分数先按五域宏平均，再在三个训练种子间平均；跨度为本项目的精确跨度指标。', '',
        '| 方法 | 实体集合 F1 | 精确跨度 F1 |', '|---|---:|---:|',
        f'| 原独立 I8（参照） | {i8_entity:.6f} | {i8_span:.6f} |']
    for name, label in [('p0', '官方 TA / DARE p=0'), ('p0p01', '官方 DARE p=0.01'),
                        ('p0p05', '官方 DARE p=0.05'), ('p0p1', '官方 DARE p=0.10')]:
        record = summary['by_candidate'][name]
        lines.append(f'| {label} | {record["macro_entity_f1"]["mean"]:.6f} | '
                     f'{record["macro_span_f1"]["mean"]:.6f} |')
    lines += ['', '历史所选 p=0.3/0.5 也已复查，但种子覆盖分别为2个和1个，只列入'
        '[完整汇总](summary.md)，不与上述三种子均值直接排名。完整逐种子、逐域及样本标准差见[聚合记录](summary.json)。', '',
        '## 实现核验与新旧结果的关系', '',
        '- 15份官方输出的480个矩阵与独立重放同一掩码的参考计算逐元素一致；'
        '2,400个源×模块掩码检查通过。三个p=0候选与单独调用官方TA的输出也逐元素一致。'
        '见[数值核验](numerical_summary.json)。',
        '- 新旧p=0保存矩阵的最大模块相对Frobenius误差为6.8078×10⁻⁸、最大绝对误差为4.6566×10⁻¹⁰。'
        '相同CPU输入下，新矩阵精确对应“先求和再乘0.2”，旧矩阵精确对应“逐源add_(alpha=0.2)”；'
        '两种浮点累加表达式已完整复现差异。未单独实验验证这些微差对F1的因果影响。'
        '见[p=0逐层比较](p0_vs_historical_numerical.json)。',
        '- 非零p采用官方原生掩码，旧实现使用另一种随机序列；新旧分数差不能直接当作实现错误量。'
        '本轮从未经修改的官方函数取得权重，证明所报告的低分并非仅存在于自行编写的合并代码中。', '',
        '## 可汇报的结论与限制', '',
        '可以说明：这组设置在不丢弃参数时的TA分数已经约为0.25。因此，不能用独立I8的约0.49'
        '作为“DARE丢弃前”的基线，进而把约0.25归因于丢弃10%参数；补跑小p也未观察到恢复。'
        '稠密官方路径仍低分，说明单凭去掉低秩部署约束不足以解决该设置下的性能问题。', '',
        '不能据此声称DARE普遍无效、任何系数均无效，或唯一成因为跨域干扰。'
        '这是作者合并核心接入本项目LoRA更新的开发集诊断，不是作者原始任务脚本的端到端复现。'
        '仅有3个训练种子、1个掩码种子；这是评审后补充诊断，不是新的独立留出验证。'
        '无新测试集选择、无重写历史主表，稠密包也不参与同字节预算比较。', '',
        '## 运行与可复核材料', '',
        f'实际使用GPU0–3并包含同卡并行。正式GPU阶段墙钟约{cost["wall_clock_seconds"] / 60:.1f}分钟；'
        f'各worker墙钟合计{cost["gpu_worker_elapsed_seconds_sum"] / 3600:.2f}小时，包含等待，不能解释为独占卡时。', '',
        f'共{len(receipts)}次GPU worker尝试：15次完成、{len(receipts)-15}次资源处理时终止；'
        f'{discarded}条部分预测已归档排除。R401调整显存估计，R402把末轮任务分配到其他可用GPU；'
        '始终保留batch256并整候选重启，没有依据分数选择重试。'
        '见[成本摘要](cost_summary.json)、[R401](resource_amendment_R401.json)、[R402](resource_amendment_R402.json)。', '',
        '冻结前19项回归通过；汇总脚本后续8项回归及Ruff通过。'
        '所有75单元已从原始预测核验文本/标签身份、解析、指标和权重哈希。'
        '配置与上游身份见[协议](protocol.json)、[源码记录](official_source.json)。'
        '本地完整证据位于 `artifacts/official_dare_20261203_v1/`；共享记录仅含汇总，不含样本、预测或权重。', '']
    (campaign / 'FINAL_REPORT.md').write_text('\n'.join(lines))
    return cost


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(args.campaign.resolve()), ensure_ascii=False))
