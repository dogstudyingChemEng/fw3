"""Report claim evidence from complete frozen summaries, without changing a paper.

This is a report-level consistency check, not a rerun of raw prediction metrics,
a new candidate selection, an equivalence test, or a journal acceptance verdict.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scfc_lora.supplement.decisions import POLICIES, paired_summary  # noqa: E402


PAIRS = [(left, f"{method}-r{rank}-calibrated" if method != "TIES" else f"TIES-r{rank}")
         for left, rank in (("F2-src0", 16), ("F2", 18)) for method in ("TA", "SSR", "TIES")]
APPLICATION_RECORD = "manuscript_supplement_applied.json"
MANUSCRIPTS = ("论文初稿_模式重叠感知的增量实体抽取参数管理.md", "实验总结报告_给导师_20261201.md")
BOUNDARIES = [
    "仅使用完整正式test摘要的顶层per_seed；历史first400视图与旧池结果不作为本轮证据。",
    "3/3或5/5是已观察种子计数，不是未来部署可靠性保证；M3的2/3仅决定B4计算投入。",
    "实体集合F1为主要指标，跨度F1为辅助指标；集合恢复达标不能推断跨度达标。",
    "三或五个种子的t区间不稳定；区间跨零不等于等价，未做等价检验。",
    "相近张量载荷不表示精确字节相等、训练成本相等或表示能力相等；实际包大小另列。",
    "载荷与部署包节省均针对所有在服场景的增量适配器（字典、系数、残差、独立适配器及相应包元数据），共同共享的冻结基座不计入；不是含基座的总模型磁盘或运行显存节省。",
    "TIES的单项弱结果不能证明所有合并方法弱；TA、SSR校准结果必须分别解释。",
    "CrossNER与Few-NERD官方test均有历史使用；Few-NERD新增类型组合不等于全新样本确认。",
    "Few-NERD场景可能共享文本，不能把十目标乘五种子当作50个独立统计样本。",
    "Few-NERD使用既有连续粗类型区间及含目标实体句子构造任务，不保证保留粗类型内部的原始细类型实体边界；定义与受影响样本见DATA_DEFINITION_ADDENDUM.md。",
    "两种F1由自定义评测器计算，未建立官方评测等价性；CrossNER保留官方划分中的重复文本，不能声称完全去重的未见样本确认。",
    "本脚本核对摘要与选择冻结，不重新计算原始预测、不独立重建部署包字节；原始结果审计另行完成。",
    "没有评测未选候选，不构造test神谕、不调整阈值/秩/候选；未选候选保持not_evaluated。",
    "本脚本生成本轮新实验叙述并核对独立应用记录，不编辑论文；历史与新实验修订分列。文件身份与差异匹配不认证文字语义或原始结果审计，不是TMLR录用判断。",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, label, *, f1=False):
    require(not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value),
            f"Nonfinite/non-numeric {label}")
    require(not f1 or 0 <= value <= 1, f"F1 outside [0,1]: {label}")
    return value


def close(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-12)


class Evidence:
    def __init__(self, root):
        self.root = root
        self.hashes = {}

    def text(self, relative):
        raw = (self.root / relative).read_bytes()
        self.hashes[str(relative)] = hashlib.sha256(raw).hexdigest()
        return raw.decode("utf-8")

    def read(self, relative):
        return json.loads(self.text(relative))


def deployment_cost(row, reference):
    cost = row["cost"]
    fields = ("payload_bytes", "package_bytes", "reference_payload_bytes", "reference_package_bytes")
    output = {}
    for field in fields:
        value = finite(cost[field], field)
        require(value >= 0 and int(value) == value, f"Invalid byte count: {field}")
        output[field] = int(value)
    for prefix in ("payload", "package"):
        base = output[f"reference_{prefix}_bytes"]
        require(base > 0 and base == reference["cost"][f"{prefix}_bytes"], f"Wrong I8 {prefix} denominator")
        savings = 1 - output[f"{prefix}_bytes"] / base
        require(close(finite(cost[f"{prefix}_savings"], prefix), savings), f"Inconsistent {prefix} savings")
        output[f"{prefix}_savings"] = savings
    return output


def metric_evidence(row, reference, scenes, *, span=False):
    value = row["span_evaluation"] if span else row
    baseline = reference["span_evaluation"] if span else reference
    require(set(value["per_scene"]) == set(scenes), "Missing or extra scenes")
    per_scene, violations, undefined = {}, [], []
    for scene in scenes:
        observed = value["per_scene"][scene]
        score = finite(observed["f1"], f"{scene}/f1", f1=True)
        ref = finite(observed["i8_f1"], f"{scene}/i8_f1", f1=True)
        require(close(ref, baseline["per_scene"][scene]["f1"]), "Inconsistent same-seed I8 F1")
        recovery = score / ref if ref > 0 else None
        expected = observed.get("recovery")
        require(expected is None if recovery is None else expected is not None and close(expected, recovery),
                "Stored recovery differs from F1 ratio")
        if recovery is None:
            undefined.append(scene)
        elif recovery < 0.95:
            violations.append(scene)
        per_scene[scene] = {"f1": score, "i8_f1": ref, "recovery": recovery,
                            "absolute_loss": ref - score,
                            "threshold_shortfall": max(0, 0.95 - recovery) if recovery is not None else None}
    feasible = not violations and not undefined
    require(value["all_feasible"] is feasible, "Stored all_feasible contradicts per-scene values")
    require(set(value["violation_scenes"]) == set(violations), "Stored violation list differs")
    require(set(value["undefined_reference_scenes"]) == set(undefined), "Stored undefined list differs")
    macro = mean(item["f1"] for item in per_scene.values())
    require(close(finite(value["mean_f1"], "mean_f1", f1=True), macro), "Stored macro F1 differs")
    if span:
        require(close(finite(row["mean_span_f1"], "mean_span_f1", f1=True), macro), "Stored span macro F1 differs")
    return {"mean_f1": macro, "all_feasible": feasible, "violation_scenes": violations,
            "undefined_reference_scenes": undefined, "per_scene": per_scene,
            "reference_status": "undefined_reference" if undefined else "defined",
            "max_relative_loss": max(1 - item["recovery"] for item in per_scene.values()
                                     if item["recovery"] is not None) if not undefined else None}


def load_complete(evidence, protocol, dataset):
    relative = f"{dataset}/summary.json"
    if not (evidence.root / relative).exists():
        return {"status": "pending", "reason": "complete summary absent"}, None
    report = evidence.read(relative)
    if report.get("status") != "complete":
        return {"status": "pending", "reason": "summary is not complete"}, None
    try:
        seeds = list(map(str, protocol[f"{dataset}_seeds"]))
        require(len(seeds) == (3 if dataset == "crossner" else 5) and len(set(seeds)) == len(seeds), "Wrong registered seed count")
        freeze = evidence.read(f"{dataset}/test_freeze.json")
        require(report["dataset"] == freeze["dataset"] == dataset, "Dataset identity mismatch")
        require(report["plan_version"] == freeze["plan_version"] == protocol["plan_version"], "Plan version mismatch")
        require(freeze["protocol"] == protocol, "Frozen protocol differs")
        require(freeze["kind"] == "validation_only_decision_freeze" and freeze["split_used"] == "val", "Selection was not frozen on validation")
        require(list(map(str, report["expected_seeds"])) == list(map(str, freeze["expected_seeds"])) == seeds, "Registered seed order differs")
        require(set(report["per_seed"]) == set(freeze["seeds"]) == set(freeze["test_union"]) == set(seeds), "Missing seed evidence")
        require(report["test_freeze"] == f"{dataset}/test_freeze.json", "Summary references another freeze")
        scenes = list(freeze["schema_types"])
        require(len(scenes) == (5 if dataset == "crossner" else 11), "Incomplete scene inventory")
        require(report["source"] == freeze["source"] and freeze["source"] in scenes, "Source scene mismatch")
        require(set(freeze["policy_ids"]) == set(POLICIES), "Seven policies are not frozen")
        require(type(freeze["i3_branch"]["enabled"]) is bool and freeze["i3_branch"]["frozen_before_test"] is True,
                "I3 branch lacks a frozen boolean decision")
        for seed in seeds:
            methods = report["per_seed"][seed]
            frozen_methods = {**freeze["seeds"][seed]["policies"], **freeze["baselines"][seed]}
            require(set(methods) == set(frozen_methods) and set(POLICIES).issubset(methods), "Incomplete method inventory")
            require(set(freeze["test_union"][seed]) == set(scenes), "Test union omits scenes")
            require("I3" in methods if dataset == "crossner" else ("I3" in methods) is (freeze["i3_branch"]["enabled"] is True), "I3 inventory differs from the registered branch")
            for name, row in methods.items():
                require(set(frozen_methods[name]["choices"]) == set(scenes), "Frozen method omits scenes")
                for scene in scenes:
                    candidate = frozen_methods[name]["choices"][scene]
                    require(row["per_scene"][scene]["candidate"] == candidate, "Summary choice differs from freeze")
                    require(row["span_evaluation"]["per_scene"][scene]["candidate"] == candidate, "Span choice differs from freeze")
                    require(candidate in freeze["test_union"][seed][scene], "Summary uses an unregistered test candidate")
                deployment_cost(row, methods["I8"])
                metric_evidence(row, methods["I8"], scenes)
                metric_evidence(row, methods["I8"], scenes, span=True)
        return {"status": "complete", "summary": relative, "seeds": seeds, "scenes": scenes,
                "source": report["source"], "unselected_candidates": "not_evaluated"}, report
    except (KeyError, ValueError, TypeError, OSError) as error:
        return {"status": "invalid_evidence", "reason": str(error)}, None


def c1_evidence(report, block, method="P"):
    rows = []
    for seed in block["seeds"]:
        methods = report["per_seed"][seed]
        primary = metric_evidence(methods[method], methods["I8"], block["scenes"])
        auxiliary = metric_evidence(methods[method], methods["I8"], block["scenes"], span=True)
        cost = deployment_cost(methods[method], methods["I8"])
        rows.append({"seed": seed, "entity_set": primary, "span_multiset": auxiliary, "cost": cost,
                     "passes_primary_and_positive_payload": primary["all_feasible"] and cost["payload_savings"] > 0})
    passed = [row["seed"] for row in rows if row["passes_primary_and_positive_payload"]]
    return {"status": "supported_in_registered_block" if len(passed) == len(rows) else "strict_criterion_not_met",
            "method": method, "metric": "entity_set", "threshold": 0.95,
            "required_seed_count": len(rows), "eligible_count": len(passed), "eligible_seeds": passed,
            "per_seed": rows, "scope": "empirical registered seeds and scenes only"}


def comparison(report, block, left, right, *, derive=False):
    key = f"{left} minus {right}"
    if any(left not in report["per_seed"][seed] or right not in report["per_seed"][seed] for seed in block["seeds"]):
        return {"comparison": key, "status": "not_evaluated", "reason": "method absent from frozen test inventory"}
    computed = paired_summary({seed: report["per_seed"][seed][left]["mean_f1"] for seed in block["seeds"]},
                              {seed: report["per_seed"][seed][right]["mean_f1"] for seed in block["seeds"]})
    paired = computed if derive else report.get("paired_comparisons", {}).get(key)
    if paired is None:
        return {"comparison": key, "status": "pending", "reason": "registered paired summary missing"}
    try:
        require(paired["n"] == len(block["seeds"]) and set(paired["per_seed"]) == set(block["seeds"]), "Paired seed inventory differs")
        require(paired["difference"] == "left_minus_right", "Wrong paired direction")
        require(paired.get("method") == "paired_seed_student_t" and paired.get("equivalence_claim") is False,
                "Paired method or equivalence metadata differs from the frozen statistic")
        for seed in block["seeds"]:
            require(close(finite(paired["per_seed"][seed], key), computed["per_seed"][seed]), "Paired difference differs from complete F1")
        for field in ("mean", "std_ddof1"):
            require(close(finite(paired[field], field), computed[field]), "Paired summary statistic differs")
        require(len(paired["ci95"]) == 2 and all(close(finite(a, "CI"), b) for a, b in zip(paired["ci95"], computed["ci95"])), "Stored paired CI differs")
    except (KeyError, ValueError, TypeError) as error:
        return {"comparison": key, "status": "invalid_evidence", "reason": str(error)}
    lower, upper = paired["ci95"]
    conclusion = "positive_paired_difference" if lower > 0 else "negative_paired_difference" if upper < 0 else "inconclusive_not_equivalence"
    costs = {seed: {"left": deployment_cost(report["per_seed"][seed][left], report["per_seed"][seed]["I8"]),
                    "right": deployment_cost(report["per_seed"][seed][right], report["per_seed"][seed]["I8"])}
             for seed in block["seeds"]}
    for row in costs.values():
        row["payload_difference_left_minus_right"] = row["left"]["payload_bytes"] - row["right"]["payload_bytes"]
    return {"comparison": key, "status": conclusion, "paired": paired, "actual_cost_per_seed": costs,
            "evidence_source": "frozen paired_summary on existing same-seed F1; reporting only" if derive else "complete summary paired_comparisons",
            "equivalence_claim": False, "generalizes_to_other_merges": False}


def m3_evidence(evidence, cross, c1, seeds):
    if cross is None or not (evidence.root / "m3_go.json").exists():
        return {"status": "pending", "reason": "complete CrossNER evidence and explicit M3 gate are both required"}
    try:
        gate = evidence.read("m3_go.json")
        require(type(gate["run_b4"]) is bool and type(gate["eligible_count"]) is int, "M3 types must be bool/int")
        require(list(map(str, gate["expected_seeds"])) == list(map(str, seeds)) and gate["required_count"] == 2, "M3 registration differs")
        require(gate["eligible_count"] == c1["eligible_count"] and set(gate["eligible_seeds"]) == set(c1["eligible_seeds"]), "M3 eligible seeds differ")
        require(gate["run_b4"] is (c1["eligible_count"] >= 2), "M3 allocation differs from 2/3 rule")
        require(cross["m3_gate"] == gate, "Summary and stored M3 gate differ")
        return {"status": "verified", "run_b4": gate["run_b4"], "eligible_count": gate["eligible_count"],
                "allocation_required_count": 2, "strict_C1_required_count": 3, "interpretation": "compute_allocation_only"}
    except (KeyError, ValueError, TypeError) as error:
        return {"status": "invalid_evidence", "reason": str(error)}


def replacements(result):
    paragraphs = []
    for dataset in ("crossner", "fewnerd"):
        value = result["C1"][dataset]
        if "per_seed" not in value:
            paragraphs.append(f"{dataset} 的C1证据状态为 {value['status']}；暂不填写恢复率、节省或外推结论。")
            continue
        n, k = value["required_seed_count"], value["eligible_count"]
        savings = [row["cost"]["payload_savings"] for row in value["per_seed"]]
        paragraphs.append(f"在冻结规则与完整正式test的{dataset}块中，P有{k}/{n}个种子同时满足包含源场景的所有场景实体集合F1恢复率≥0.95及正张量载荷节省；"
                          f"逐种子载荷节省范围为{min(savings):.2%}至{max(savings):.2%}。"
                          + (f"达到本块{n}/{n}的观察标准，但不构成未来部署保证。" if k == n else f"未达到本块{n}/{n}的严格标准，保留失败及未定义参考场景。"))
    gate = result["M3"]
    if gate["status"] == "verified":
        paragraphs.append(f"CrossNER的M3计算门槛为至少2/3种子达标，本轮为{gate['eligible_count']}/3，"
                          f"因此B4{'按预定规则投入' if gate['run_b4'] else '按预定规则未运行'}；该计算决定不能替代C1的3/3标准。")
    for row in result["C2"]["comparisons"]:
        if "paired" not in row:
            paragraphs.append(f"{row['comparison']}：{row['status']}，不补写优势结论。")
            continue
        pair = row["paired"]
        budgets = "; ".join(f"seed{s}: {cost['left']['payload_bytes']} vs {cost['right']['payload_bytes']} B"
                            for s, cost in row["actual_cost_per_seed"].items())
        interpretation = {"positive_paired_difference": "本项观察支持左侧在该已列对照上的平均精度优势",
                          "negative_paired_difference": "本项观察不支持左侧精度优势",
                          "inconclusive_not_equivalence": "本项证据不足以确认精度优势，也不证明等价"}[row["status"]]
        paragraphs.append(f"{row['comparison']} 的逐种子差为{pair['per_seed']}，均值差{pair['mean']:.6f}、95%配对t区间[{pair['ci95'][0]:.6f}, {pair['ci95'][1]:.6f}]；"
                          f"实际张量载荷为{budgets}。{interpretation}，不可由此推广至所有合并方法。")
    for dataset, value in result["I3_alternative"].items():
        if "measurement" in value:
            measured = value["measurement"]
            budgets = {row["seed"]: row["cost"]["payload_bytes"] for row in measured["per_seed"]}
            paragraphs.append(f"{dataset}的独立I3作为低预算简单替代单列：{measured['eligible_count']}/{measured['required_seed_count']}个种子全域恢复达标且正节省；"
                              f"逐种子实际载荷为{budgets} B。其同种子P/F2/F2-src0配对差见证据表。I3低于I8本身不能证明共享机制优越。")
            principal = result["C1"][dataset].get("per_seed", [])
            if (measured["eligible_count"] == measured["required_seed_count"] and principal
                    and all(budgets[row["seed"]] < row["cost"]["payload_bytes"] for row in principal)):
                paragraphs.append(f"{dataset}中I3已满足本块逐场景验收且每种子载荷均低于P，需明确解释共享机制相对此简单替代的价值，不能仅凭合并对照宣称额外复杂性必要。")
        else:
            paragraphs.append(f"{dataset}的I3证据为{value['status']}；不能声称已排除低秩独立替代。")
    paragraphs.append("Few-NERD结论仅涉及新类型组合下的冻结评估；官方test有历史暴露，跨场景共享文本造成依赖，不能宣称未用样本确认或50个独立观测。")
    return paragraphs


def historical_application(evidence):
    """Describe recorded historical edits without certifying every audit item."""
    paths = ("manuscript_corrections_applied.md", "documentation_history/m5_correction_edits.json")
    result = {"status": "not_recorded", "record_files": list(paths),
              "all_checklist_items_completed": None, "all_audits_passed": None,
              "scope": "Recorded historical edits only; no certification of every checklist item or current paper text."}
    if not any((evidence.root / path).exists() for path in paths):
        return result
    try:
        note = evidence.text(paths[0])
        edits = evidence.read(paths[1])
        require(bool(note.strip()), "Empty historical application note")
        require(isinstance(edits, list) and bool(edits), "No itemized historical edits")
        for edit in edits:
            require(isinstance(edit, dict), "Invalid historical edit record")
            require(all(isinstance(edit.get(key), str) and edit[key].strip()
                        for key in ("file", "scope", "old", "new", "evidence")), "Incomplete historical edit record")
            require(type(edit.get("occurrences")) is int and edit["occurrences"] > 0,
                    "Invalid historical edit occurrence count")
        result.update(status="application_recorded_scope_limited", recorded_edit_count=len(edits),
                      recorded_files=sorted({edit["file"] for edit in edits}))
    except (OSError, ValueError, TypeError) as error:
        result.update(status="incomplete_application_record", reason=str(error))
    result["record_sha256"] = {path: evidence.hashes[path] for path in paths if path in evidence.hashes}
    return result


class StaleApplicationRecord(ValueError):
    pass


def new_narrative_application(evidence, protocol, blocks, evidence_ready):
    """Check external editing evidence; never certify narrative or raw metrics."""
    result = {"status": "not_applied", "record": APPLICATION_RECORD, "applied": False,
              "raw_result_audit_passed": None, "narrative_semantically_verified": None,
              "scope": "External editing declaration, file identities and exact backup-to-current diffs only."}
    if not (evidence.root / APPLICATION_RECORD).exists():
        return result
    checked = {}

    def bound_bytes(path, expected):
        require(isinstance(expected, str) and len(expected) == 64 and
                all(char in "0123456789abcdef" for char in expected), "Invalid SHA256 field")
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        checked[str(path.resolve())] = actual
        if actual != expected:
            raise StaleApplicationRecord(f"Recorded SHA256 is stale: {path}")
        return raw

    def history_file(record):
        relative = Path(record["path"])
        require(not relative.is_absolute() and ".." not in relative.parts and
                relative.parts[:1] == ("documentation_history",), "Backup/diff must be inside documentation_history")
        path = (evidence.root / relative).resolve(strict=True)
        require(path.is_relative_to((evidence.root / "documentation_history").resolve()) and
                path.is_relative_to(evidence.root), "Backup/diff escapes campaign history")
        return bound_bytes(path, record["sha256"])

    try:
        require((evidence.root / APPLICATION_RECORD).resolve().parent == evidence.root,
                "Application record resolves outside campaign root")
        record = evidence.read(APPLICATION_RECORD)
        require(isinstance(record, dict), "Application record must be an object")
        require(type(record.get("schema_version")) is int and record["schema_version"] == 1 and
                record.get("kind") == "supplement_new_narrative_application", "Wrong new-narrative record schema/kind")
        require(record.get("plan_version") == protocol["plan_version"], "Application plan version differs")
        documents = record["documents"]
        require(isinstance(documents, list), "documents must be a list")
        if record.get("new_narrative_editing_complete") is not True or len(documents) != len(MANUSCRIPTS) or any(
                not isinstance(item, dict) or item.get("new_narrative_complete") is not True for item in documents):
            result.update(status="incomplete_application_record", reason="Both new narratives must be explicitly completed")
            return result
        require({item["path"] for item in documents} == set(MANUSCRIPTS), "Record must bind exactly the two repository manuscripts")
        if not evidence_ready or any(blocks[name]["status"] != "complete" for name in ("crossner", "fewnerd")):
            result.update(status="blocked_incomplete_results", reason="Both complete, consistent experimental blocks are required")
            return result
        protocol_raw = bound_bytes(evidence.root / "protocol.json", record["protocol_sha256"])
        require(hashlib.sha256(protocol_raw).hexdigest() == evidence.hashes["protocol.json"], "Protocol changed during report")
        frozen = json.loads(bound_bytes(evidence.root / "m0_frozen.json", record["m0_frozen_sha256"]))
        require(frozen["ready_for_formal_runs"] is True and frozen["plan_version"] == protocol["plan_version"] and
                frozen["protocol_sha256"] == record["protocol_sha256"], "Current protocol does not match M0 freeze")
        require(set(record["summary_sha256"]) == {"crossner", "fewnerd"}, "Bind both complete summary hashes")
        for dataset in ("crossner", "fewnerd"):
            relative = f"{dataset}/summary.json"
            raw = bound_bytes(evidence.root / relative, record["summary_sha256"][dataset])
            require(hashlib.sha256(raw).hexdigest() == evidence.hashes[relative], "Summary changed during report")
        for document in documents:
            relative = document["path"]
            path = ROOT / relative
            require(path.resolve() == ROOT.resolve() / relative, "Manuscript must resolve to its fixed repository path")
            current = bound_bytes(path, document["sha256"])
            before = history_file(document["backup"])
            recorded_diff = history_file(document["diff"])
            require(before != current, "Backup equals current manuscript; no applied edits demonstrated")
            expected_diff = "".join(difflib.unified_diff(
                before.decode("utf-8").splitlines(keepends=True), current.decode("utf-8").splitlines(keepends=True),
                fromfile=f"a/{relative}", tofile=f"b/{relative}")).encode("utf-8")
            require(recorded_diff == expected_diff, "Diff does not exactly represent backup-to-current manuscript edits")
        result.update(status="applied_record_verified", applied=True,
                      document_paths=list(MANUSCRIPTS), record_sha256=evidence.hashes[APPLICATION_RECORD])
    except StaleApplicationRecord as error:
        result.update(status="stale_application_record", reason=str(error))
    except OSError as error:
        result.update(status="incomplete_application_record", reason=str(error))
    except (KeyError, TypeError, ValueError, UnicodeError) as error:
        result.update(status="invalid_application_record", reason=str(error))
    finally:
        result["checked_file_sha256"] = checked
    return result


def build_report(campaign):
    evidence = Evidence(Path(campaign).resolve())
    protocol = evidence.read("protocol.json")
    cross_block, cross = load_complete(evidence, protocol, "crossner")
    cross_c1 = c1_evidence(cross, cross_block) if cross else {"status": cross_block["status"]}
    gate = m3_evidence(evidence, cross, cross_c1, protocol["crossner_seeds"])
    few = None
    if gate["status"] != "verified":
        few_block = {"status": "pending", "reason": "M3 allocation gate is not verified"}
    elif not gate["run_b4"]:
        few_block = {"status": "not_evaluated_by_predeclared_gate", "table_D": "not_evaluated"}
        if (evidence.root / "fewnerd/summary.json").exists():
            few_block = {"status": "invalid_evidence", "reason": "B4 summary exists after negative gate; not analyzed"}
    else:
        few_block, few = load_complete(evidence, protocol, "fewnerd")
    pairs = [comparison(cross, cross_block, left, right) if cross else
             {"comparison": f"{left} minus {right}", "status": "pending"} for left, right in PAIRS]
    alternatives = {}
    for dataset, report, block in (("crossner", cross, cross_block), ("fewnerd", few, few_block)):
        if report is None:
            alternatives[dataset] = {"status": "not_evaluated" if block["status"].startswith("not_evaluated") else "pending"}
        elif "I3" not in report["per_seed"][block["seeds"][0]]:
            alternatives[dataset] = {"status": "not_evaluated_by_registered_branch"}
        else:
            alternatives[dataset] = {"status": "measured", "measurement": c1_evidence(report, block, "I3"),
                "comparisons": [comparison(report, block, "P", "I3"),
                                comparison(report, block, "F2", "I3", derive=True),
                                comparison(report, block, "F2-src0", "I3", derive=True)]}
    checklist_path = "manuscript_revision_checklist.md"
    checklist = evidence.text(checklist_path) if (evidence.root / checklist_path).exists() else None
    old_items = [line[6:].strip() for line in (checklist or "").splitlines() if line.startswith("- [ ] ")]
    application = historical_application(evidence)
    ready = cross is not None and gate["status"] == "verified" and (few is not None or few_block["status"] == "not_evaluated_by_predeclared_gate")
    ready = ready and all("paired" in row for row in pairs)
    ready = ready and all(all("paired" in row for row in value.get("comparisons", [])) for value in alternatives.values())
    narrative = new_narrative_application(evidence, protocol, {"crossner": cross_block, "fewnerd": few_block}, ready)
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "plan_version": protocol["plan_version"],
              "status": "evidence_available" if ready else "pending", "paper_edits_applied": narrative["applied"],
              "paper_edits_applied_scope": "external_new_narrative_application_record",
              "new_experiment_narrative_status": narrative["status"], "new_experiment_application": narrative,
              "tmlr_acceptance_assessment": False, "blocks": {"crossner": cross_block, "fewnerd": few_block},
              "C1": {"crossner": cross_c1, "fewnerd": c1_evidence(few, few_block) if few else {"status": few_block["status"]}},
              "M3": gate, "C2": {"comparisons": pairs, "scope": "six separate near-budget comparisons; no universal merge verdict"},
              "I3_alternative": alternatives, "limitations": BOUNDARIES,
              "historical_checklist": {"source": checklist_path, "status": "loaded" if checklist is not None else "missing",
                                       "original_open_items": old_items,
                                       "item_status_scope": "Original audit checklist; boxes are not current application status.",
                                       "application": application},
              "pending_paper_actions": [
                  {"section": "摘要/结论", "status": "not_applied", "action": "按本轮C1逐种子验收替换headline；不能继承旧55%/19.97%/11.6%为新P结果。"},
                  {"section": "表A/同预算讨论", "status": "not_applied", "action": "分别替换F2-src0/r16与F2/r18的TA、SSR校准和TIES结果，附原始逐seed差、CI、actual payload/package与训练成本边界。"},
                  {"section": "简单替代", "status": "not_applied", "action": "单列实测I3及P/F2/F2-src0对I3配对证据；不因I3低于I8就推断共享更好。"},
                  {"section": "表D/外推范围", "status": "not_applied", "action": "只在B4 complete时填写5/5判据；否则保留pending或预定未运行，并披露历史test暴露和共享文本依赖。"},
                  {"section": "统计/附录", "status": "not_applied", "action": "保留实体与跨度指标、违约/undefined及负节省；旧400视图独立，CI跨零不用等价措辞。"},
              ], "evidence_sha256": evidence.hashes}
    if narrative["applied"]:
        for action in result["pending_paper_actions"]:
            action["status"] = "application_record_verified_not_semantic_review"
    result["proposed_replacement_paragraphs"] = replacements(result)
    return result


def markdown(report):
    narrative = report["new_experiment_application"]
    application_note = ("本轮新实验叙述的外部应用记录及当前文件身份已核对；文字语义和原始结果审计未由此认证。"
                        if narrative["applied"] else "本轮新实验叙述尚未应用或应用证据未通过核对。")
    lines = ["# 主张—证据与待应用文稿修订", "", f"计划：{report['plan_version']}；状态：{report['status']}。",
             f"本脚本未修改论文；{application_note}历史修正的另行应用记录见下文，不等于全部审计通过。缺失块不得补写结论。", "",
             "## 本轮新文稿应用状态", "", f"记录：`{narrative['record']}`；状态：`{narrative['status']}`。",
             narrative.get("reason", "文件核对不替代语义审稿或原始结果审计。"), "",
             "## C1与M3", "", "| 数据集 | C1状态 | 严格达标种子 |", "|---|---|---:|"]
    for name, row in report["C1"].items():
        ratio = f"{row['eligible_count']}/{row['required_seed_count']}" if "eligible_count" in row else "pending / not_evaluated"
        lines.append(f"| {name} | {row['status']} | {ratio} |")
    lines += ["", f"M3：{report['M3']}。其2/3门槛只分配计算，不等于CrossNER的3/3主张标准。", "",
              "## 依据当前证据生成的参考叙述（不自动写入文稿）", ""] + report["proposed_replacement_paragraphs"]
    lines += ["", "## 逐seed C1违约与未定义参考", "", "| 数据集 | 种子 | 实体违约 | 实体undefined | 跨度违约 | 跨度undefined | payload B / 节省 | package B / 节省 |",
              "|---|---|---|---|---|---|---:|---:|"]
    for dataset, claim in report["C1"].items():
        for row in claim.get("per_seed", []):
            cost = row["cost"]
            lines.append(f"| {dataset} | {row['seed']} | {row['entity_set']['violation_scenes']} | {row['entity_set']['undefined_reference_scenes']} | {row['span_multiset']['violation_scenes']} | {row['span_multiset']['undefined_reference_scenes']} | {cost['payload_bytes']} / {cost['payload_savings']:.2%} | {cost['package_bytes']} / {cost['package_savings']:.2%} |")
    lines += ["", "## 限制", ""] + [f"- {item}" for item in report["limitations"]]
    lines += ["", "## 本轮新实验修改范围", ""]
    lines += [f"- {'[x]' if narrative['applied'] else '[ ]'} {item['section']}：{item['action']}"
              for item in report["pending_paper_actions"]]
    if narrative["applied"]:
        lines.append("以上勾选仅表示两稿编辑完成声明、SHA 与精确差异记录通过核对，逐段语义仍需审阅。")
    history = report["historical_checklist"]
    application = history["application"]
    lines += ["", "## 历史修正应用记录与原审计清单", "",
              f"应用记录状态：{application['status']}。"]
    if application["status"] == "application_recorded_scope_limited":
        lines.append(f"已另有{application['recorded_edit_count']}项历史修正记录，涉及{len(application['recorded_files'])}份文稿；不据此认定全部清单已完成或全部审计通过。")
    else:
        lines.append("应用记录缺失或不完整，不能仅凭文件存在认定历史修正完成。")
    for path, digest in application.get("record_sha256", {}).items():
        lines.append(f"- [{path}]({path})；SHA256：`{digest}`")
    lines += ["", f"以下保留 `{history['source']}` 在审计时的原清单；原未勾选状态不代表当前仍未应用。具体应用范围、未认证项与后续复核以应用记录为准。", ""]
    lines += [f"- {item}" for item in history["original_open_items"]]
    lines += ["", "原始逐seed配对差、CI、两侧actual payload/package及I3详细证据见同名JSON；仅使用正式完整test面板。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = build_report(args.campaign)
    output = args.out or args.campaign / "claim_evidence.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    output.with_suffix(".md").write_text(markdown(report))
    print(json.dumps({"status": report["status"], "output": str(output.resolve()), "blocks": report["blocks"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
