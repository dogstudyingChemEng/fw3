"""Refresh the mutable tracker without changing the timestamped plan or M0 inputs."""
from pathlib import Path
import json
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
campaign = ROOT / 'artifacts/review_supplement_20261202_v1'
planning = ROOT / 'refine-logs/peer_review_20261202'
read = lambda path: json.loads(path.read_text())
state = read(campaign/'dispatch/state.json')['jobs']
resume = campaign/'dispatch/resume/state.json'
if resume.exists():
    state.update(read(resume)['jobs'])
retry = campaign/'dispatch/dare_recovery/state.json'
if retry.exists():
    state.update(read(retry)['jobs'])
capped = campaign/'dispatch/capped/state.json'
if capped.exists():
    state = read(capped)['jobs']
stable = campaign/'dispatch/stable/state.json'
if stable.exists():
    state = read(stable)['jobs']
expandable = campaign/'dispatch/expandable/state.json'
if expandable.exists():
    state = read(expandable)['jobs']
for external in ('oom_retry', 'remaining_retry'):
    path = campaign / 'dispatch' / external / 'state.json'
    if path.exists():
        for name, value in read(path)['jobs'].items():
            state[name] = {**state.get(name, {}), **value}


def status(names):
    values = [state[n]['status'] for n in names]
    if all(v == 'completed' for v in values):
        return 'COMPLETED'
    if any(v in ('failed','blocked_dependency') for v in values):
        return 'NEEDS_ATTENTION'
    if any(v in ('running','completed','waiting_for_admission','waiting_external','wrapper_started') for v in values):
        return 'RUNNING'
    return 'TODO'


def matches(prefix, suffix=''):
    return [n for n in state if n.startswith(prefix) and n.endswith(suffix)]


updates = {
 'R200': ('COMPLETED','preflight/r200.json；旧代码/数据/484个部署文件及TA开发记录SHA匹配'),
 'R201': ('COMPLETED','cache_coverage.json；CrossNER缺0、Few缺7；5472项旧计数/包字节回归通过'),
 'R202': ('COMPLETED','95 tests、Ruff；GPU FP32 gesvd与batch256预检；工程生成350条另计'),
 'R203': ('COMPLETED','m0_frozen.json锁定1005文件；R203A–G及D2记录资源修正与整单元重试；新增Few推理采用500条旧val数值一致性验证后的expandable allocator；冻结科学代码未改'),
 'R210': ('COMPLETED' if (campaign/'statistics/counterfactuals.json').exists() and read(campaign/'statistics/counterfactuals.json').get('status')=='complete' else 'TODO','τ表随完整反事实汇总发布'),
 'R211': (status(['b1_bootstrap']),'statistics/：10000次文本簇bootstrap与两基准val噪声'),
 'R212': (status(['b1_counterfactual_freeze']),'counterfactual/test_freeze.json及storage_records.json；先导出实际成本再发布完成标记'),
 'R213': (status(matches('gap_')),'postreview_predictions/；7单元共3500条'),
 'R220': (status(matches('crossner_','_train')),'rank_sweep/crossner/；45模型固定最终checkpoint'),
 'R221': (status(matches('crossner_','_test')),'rank_sweep/crossner/；完整test22554条'),
 'R222': (status(matches('fewnerd_','_train')),'rank_sweep/fewnerd/；110模型固定最终checkpoint'),
 'R223': (status(matches('fewnerd_','_test')),'rank_sweep/fewnerd/；完整test55000条'),
 'R230': (status(matches('dare_build_')+matches('dare_dev_')),'dare/；attempt1 CUDA初始化失败保留，attempt2构造由R203A明确修正'),
 'R231': (status(['dare_freeze']),'dare/test_freeze.json；全部seed开发齐全才统一冻结'),
 'R232': (status(matches('dare_test_')),'dare/；22554条test，仅冻结选择'),
}
text=(planning/'EXPERIMENT_TRACKER_20261202_184912.md').read_text()
text=text.replace('**状态**：计划阶段，以下实验均未启动；不继承旧实验的 COMPLETED 状态。',
    '**状态**：执行中；更新时间 '+datetime.now(timezone.utc).isoformat()+'。完整状态与重试见新工件 dispatch/、jobs/；原计划版本保留。')
text=text.replace('新实验拟使用','新实验使用')
lines=[]
for line in text.splitlines():
    parts=line.split('|')
    if len(parts)==10 and parts[1].strip() in updates:
        new_status,note=updates[parts[1].strip()]
        parts[7]=' '+new_status+' '
        parts[8]=' '+note+' '
        line='|'.join(parts)
    lines.append(line)
text='\n'.join(lines)+'\n'
text=text.replace('- 此表只描述新计划；规划期只读TA/缓存核查不等于R200–R203正式执行，也不表示已启动GPU或已完成文稿修订。',
 '- 此表为执行快照；R200–R203已经执行。文稿尚待完整结果后应用，不能由GPU启动状态推断科学完成。')
(planning/'EXPERIMENT_TRACKER.md').write_text(text)
(campaign/'EXPERIMENT_TRACKER.md').write_text(text)
print('Tracker updated; immutable planning snapshot preserved.')
